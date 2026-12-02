"""AI Hub 묶음 박스(탑승 상태 3클래스) → kickboard / person 2클래스 자동 라벨 (사람 검수 없는 v0).

입력은 EXP-002에서 만든 rider_trial_v0 형식이다: images/<split>/*.jpg, labels/<split>/*.txt,
라벨 클래스 0=single_rider(1인), 1=multi_rider(2인 이상), 2=pushed(끌고 감). 박스는 킥보드+사람 묶음이다.

방법:
1. 사람: COCO yolo26x로 전체 이미지와 '묶음 박스 주변을 잘라 확대한 이미지'를 모두 검출해 합친다.
   1920x1080에서 탑승자가 작고 뒷사람이 가려지므로, 확대 검출이 뒷사람을 더 잘 잡는다.
2. 탑승자 연결: roboflow_autolabel.assign_riders(발 위치가 묶음 박스 안 + 절반 이상 겹침).
3. 일치 검사: 묶음 박스마다 탑승자 수가 라벨의 탑승 상태와 맞아야 한다(1인·끌고 감=1명, 2인 이상=2명 이상).
   하나라도 맞지 않으면 그 이미지는 버린다. 사람이 빠진 라벨로 학습하면 '사람이 아니다'를 배우기 때문이다.
4. 킥보드: roboflow_autolabel.draft_kickboard(묶음 박스 좌우·아래 + 탑승자 키의 handlebar_ratio 지점부터).

이 라벨은 사람 검수를 거치지 않았으므로 평가 정답으로 쓰지 않는다(Project_Rule.md 6.4절).
모델 성능은 별도의 영상 이벤트 정답(다각도 CCTV 2인 탑승 영상)으로 판단한다.

사용 예:
    python -m src.data.aihub_autolabel --src C:/kickboard_data/rider_trial_v0 --out C:/kickboard_data/auto_v0 \
        --weights C:/kickboard_data/weights/yolo26x.pt
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

from src.data.roboflow_autolabel import KICKBOARD, PERSON, Box, assign_riders, box_to_yolo, draft_kickboard, yolo_to_box

SPLITS = ("train", "val", "test")
STATE_NAMES = ("single_rider", "multi_rider", "pushed")
MULTI = 1

# (이미지 경로, 잘라낼 영역 목록) → (전체 이미지 사람, 영역별 사람). 영역별 좌표는 원본 이미지 기준이다.
PersonDetector = Callable[[Path, Sequence[Box]], tuple[list[Box], list[list[Box]]]]


def rider_count_ok(state: int, n_riders: int) -> bool:
    """탑승 상태와 검출된 탑승자 수가 맞는지. 2인 이상은 2명 이상, 그 밖(1인, 끌고 감)은 정확히 1명."""
    return n_riders >= 2 if state == MULTI else n_riders == 1


def expand_box(box: Box, ratio: float, width: int, height: int) -> Box:
    """중심을 유지하며 가로·세로를 ratio배로 넓히고 이미지 안으로 자른다."""
    cx, cy = (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2
    hw, hh = box.w * ratio / 2, box.h * ratio / 2
    return Box(max(0.0, cx - hw), max(0.0, cy - hh), min(float(width), cx + hw), min(float(height), cy + hh))


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def merge_persons(groups: Sequence[Sequence[Box]], iou_thres: float) -> list[Box]:
    """여러 검출 결과를 합친다. 겹치는(IoU ≥ iou_thres) 박스는 신뢰도가 높은 하나만 남긴다."""
    kept: list[Box] = []
    for b in sorted((b for g in groups for b in g), key=lambda b: -b.conf):
        if all(iou(b, k) < iou_thres for k in kept):
            kept.append(b)
    return kept


def label_image(
    states_groups: Sequence[tuple[int, Box]],
    persons: Sequence[Box],
    handlebar_ratio: float,
) -> tuple[list[str] | None, list[int], str]:
    """한 이미지의 2클래스 라벨(픽셀 박스, 아직 YOLO 문자열 아님)과 묶음별 탑승자 수, 결과 사유.

    돌려주는 값: (라벨 [(cls, Box)] 또는 버리면 None, 묶음별 탑승자 수, 사유)
    """
    labels: list = []
    counts: list[int] = []
    reason = "ok"
    for state, group in states_groups:
        riders = assign_riders(group, persons)
        counts.append(len(riders))
        if not rider_count_ok(state, len(riders)):
            reason = f"mismatch_{STATE_NAMES[state]}_{min(len(riders), 3)}"
        labels.append((KICKBOARD, draft_kickboard(group, riders, handlebar_ratio)))
    if reason != "ok":
        return None, counts, reason
    labels += [(PERSON, p) for p in persons]
    return labels, counts, reason


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)  # 같은 드라이브면 공간을 쓰지 않는 하드 링크
    except OSError:
        shutil.copy2(src, dst)


def run(
    src: Path,
    out: Path,
    detect: PersonDetector,
    image_size: Callable[[Path], tuple[int, int]],
    expand_ratio: float = 1.6,
    merge_iou: float = 0.6,
    handlebar_ratio: float = 0.4,
    limit: int | None = None,
) -> dict:
    """rider_trial 형식 데이터 전체를 자동 라벨링해 out/images|labels/<split>/와 data.yaml, report.json을 만든다."""
    stats: Counter[str] = Counter()
    rows = []
    for split in SPLITS:
        imgs = sorted((src / "images" / split).glob("*.jpg"))[:limit]
        for img in imgs:
            w, h = image_size(img)
            lbl = src / "labels" / split / f"{img.stem}.txt"
            states_groups = [yolo_to_box(l, w, h) for l in lbl.read_text(encoding="utf-8").splitlines() if l.strip()]
            regions = [expand_box(g, expand_ratio, w, h) for _, g in states_groups]
            full, per_region = detect(img, regions)
            persons = merge_persons([full, *per_region], merge_iou)
            labels, counts, reason = label_image(states_groups, persons, handlebar_ratio)
            stats[f"{split}:{reason}"] += 1
            rows.append({"split": split, "image": img.name, "reason": reason, "riders": counts,
                         "states": [s for s, _ in states_groups]})
            if labels is None:
                continue
            _link_or_copy(img, out / "images" / split / img.name)
            text = "\n".join(box_to_yolo(c, b, w, h) for c, b in labels)
            dst = out / "labels" / split / f"{img.stem}.txt"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(text + "\n", encoding="utf-8")
            stats[f"{split}:kept"] += 1
            stats[f"{split}:multi_kept"] += any(s == MULTI for s, _ in states_groups)
    out.mkdir(parents=True, exist_ok=True)
    (out / "data.yaml").write_text(
        f"# src/data/aihub_autolabel.py 자동 라벨 v0 (사람 검수 없음, 평가 정답으로 쓰지 않음)\n"
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n  0: kickboard\n  1: person\n",
        encoding="utf-8",
    )
    report = {"settings": {"expand_ratio": expand_ratio, "merge_iou": merge_iou, "handlebar_ratio": handlebar_ratio},
              "stats": dict(sorted(stats.items())), "images": rows}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report["stats"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AI Hub 묶음 박스 → kickboard/person 자동 라벨 v0")
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", default="yolo26x.pt", help="COCO 사전학습 사람 검출 가중치")
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--imgsz", type=int, default=1280, help="전체 이미지 검출 해상도")
    p.add_argument("--crop-imgsz", type=int, default=640, help="잘라낸 영역 검출 해상도(작은 영역은 확대된다)")
    p.add_argument("--expand-ratio", type=float, default=1.6)
    p.add_argument("--handlebar-ratio", type=float, default=0.4)
    p.add_argument("--limit", type=int, help="분할마다 앞에서 이 수만 (시험용)")
    p.add_argument("--device", default="0")
    return p


def main(argv: list[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)
    import cv2
    from ultralytics import YOLO

    model = YOLO(args.weights)
    cache: dict[str, tuple[int, int]] = {}

    def _boxes(res, dx: float = 0.0, dy: float = 0.0) -> list[Box]:
        return [Box(b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy, float(c))
                for b, c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist())]

    def detect(img: Path, regions: Sequence[Box]) -> tuple[list[Box], list[list[Box]]]:
        im = cv2.imread(str(img))
        cache[str(img)] = (im.shape[1], im.shape[0])
        common = {"classes": [0], "conf": args.conf, "device": args.device, "verbose": False}
        full = _boxes(model.predict(im, imgsz=args.imgsz, **common)[0])
        crops, offs = [], []
        for r in regions:
            x1, y1, x2, y2 = int(r.x1), int(r.y1), int(r.x2), int(r.y2)
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                crops.append(im[y1:y2, x1:x2]); offs.append((x1, y1))
        per = []
        if crops:
            for res, (ox, oy) in zip(model.predict(crops, imgsz=args.crop_imgsz, **common), offs):
                per.append(_boxes(res, ox, oy))
        return full, per

    def image_size(img: Path) -> tuple[int, int]:
        if str(img) not in cache:
            im = cv2.imread(str(img))
            cache[str(img)] = (im.shape[1], im.shape[0])
        return cache[str(img)]

    stats = run(args.src, args.out, detect, image_size, args.expand_ratio, 0.6, args.handlebar_ratio, args.limit)
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    return stats


if __name__ == "__main__":
    main()
