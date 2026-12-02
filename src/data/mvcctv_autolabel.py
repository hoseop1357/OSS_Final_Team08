"""AI Hub 다각도 CCTV '전동킥보드 앞뒤 2인 탑승' 영상 → kickboard / person 2클래스 자동 라벨 (사람 검수 없음).

1차 모델(EXP-004, AI Hub PM 이미지로 학습)은 이 CCTV 영상에서 킥보드를 절반 가까이 놓쳤다(도메인 차이:
거리 방향으로 내려다보는 각도, 작은 객체, 야간 적외선). 이 스크립트는 CCTV 영상 자체에서 학습 프레임을 만든다.

입력 라벨에는 시점(view)마다 위반 구간('프레임 범위 a~b')과 탑승자 묶음 박스 3개(keyframe, xyxy 픽셀)가 있다.

방법:
1. 분할: 촬영 위치(videos[].cctv_distribution) 단위로 train/val/test를 나눈다(Project_Rule.md 6.3절).
2. 탑승자 위치 안내 박스: 첫 keyframe부터 마지막 keyframe까지 묶음 박스를 선형 보간한다.
3. 사람: COCO yolo26x로 전체 프레임과 '안내 박스 주변을 잘라 확대한 영역'을 함께 검출해 합친다.
   한 사람의 일부만 감싼 중복 박스는 뺀다(drop_parts).
4. 탑승자: 발 위치(박스 하단 중앙)가 넓힌 안내 박스 안에 있는 사람. 없거나, 탑승자 묶음이 안내 박스와
   충분히 겹치지 않으면 그 프레임은 버린다(보간이 빗나갔거나 사람을 못 잡은 프레임).
5. 킥보드: roboflow_autolabel.draft_kickboard(탑승자 묶음 좌우 + 손잡이 높이부터) 아래를 바퀴만큼 조금 늘린다.
6. 배경: 위반 구간 밖에서 사람이 하나도 안 잡힌 프레임을 영상마다 몇 장 넣는다(빈 라벨).

라벨은 검수 전이므로 평가 정답으로 쓰지 않는다(6.4절). test 분할 위치의 영상은 이벤트 Recall 평가
(src/train/eval_events.py --only)에만 쓴다.

사용 예:
    python -m src.data.mvcctv_autolabel --labels C:/kickboard_data/mvcctv/labels_val \
        --videos C:/kickboard_data/mvcctv/videos_val --out C:/kickboard_data/cctv_v0 \
        --weights C:/kickboard_data/weights/yolo26x.pt
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from src.data.aihub_autolabel import expand_box, iou, merge_persons
from src.data.roboflow_autolabel import KICKBOARD, PERSON, Box, box_to_yolo, draft_kickboard
from src.train.eval_events import RANGE_RE

SPLITS = ("train", "val", "test")
# 2026-11-29 val 라벨 47개 사건 기준. 학습에 쓸 프레임이 많이 남는 P6을 train에 두고, 야간·원거리가 많은 P18은 평가에 남긴다.
DEFAULT_SPLIT = {"train": ["P6", "P5"], "val": ["P2", "P3"], "test": ["P18", "P11", "P10"]}


@dataclass(frozen=True)
class ViewLabel:
    """시점 영상 하나의 정답: 위반 구간과 탑승자 묶음 keyframe."""

    video: str
    location: str
    start_frame: int
    end_frame: int
    keyframes: tuple[tuple[int, Box], ...]


def parse_views(path: Path) -> list[ViewLabel]:
    """라벨 JSON 하나에서 시점별 정답을 읽는다. 구간이나 keyframe이 없는 시점은 건너뛴다."""
    data = json.loads(path.read_text(encoding="utf-8"))
    vids = {v["view"]: v for v in data.get("videos", [])}
    out = []
    for view, ev in (data.get("annotations", {}).get("evidence") or {}).items():
        m = RANGE_RE.search(ev.get("evidence_text", ""))
        if not m or view not in vids:
            continue
        kfs = sorted((int(f), Box(*map(float, b))) for f, b in zip(ev.get("frame_id", []), ev.get("obj_bbox", [])))
        if not kfs:
            continue
        v = vids[view]
        out.append(ViewLabel(v["filename"], v.get("cctv_distribution", "unknown"), int(m.group(1)), int(m.group(2)),
                             tuple(kfs)))
    return out


def split_of(location: str, split_map: dict[str, Sequence[str]]) -> str | None:
    for split, locs in split_map.items():
        if location in locs:
            return split
    return None


def guide_box(keyframes: Sequence[tuple[int, Box]], frame: int) -> Box | None:
    """keyframe 사이를 선형 보간한 탑승자 위치. 첫·마지막 keyframe 밖이면 None."""
    if not keyframes or frame < keyframes[0][0] or frame > keyframes[-1][0]:
        return None
    for (f0, a), (f1, b) in zip(keyframes, keyframes[1:]):
        if f0 <= frame <= f1:
            t = 0.0 if f1 == f0 else (frame - f0) / (f1 - f0)
            return Box(*(pa + (pb - pa) * t for pa, pb in zip((a.x1, a.y1, a.x2, a.y2), (b.x1, b.y1, b.x2, b.y2))))
    return keyframes[-1][1] if frame == keyframes[-1][0] else None


def foot_inside(p: Box, region: Box) -> bool:
    fx, fy = (p.x1 + p.x2) / 2, p.y2
    return region.x1 <= fx <= region.x2 and region.y1 <= fy <= region.y2


def union(boxes: Sequence[Box]) -> Box:
    return Box(min(b.x1 for b in boxes), min(b.y1 for b in boxes), max(b.x2 for b in boxes), max(b.y2 for b in boxes))


def drop_parts(persons: Sequence[Box], inside: float = 0.9, height_ratio: float = 0.75) -> list[Box]:
    """한 사람의 일부(상반신, 다리)만 감싼 중복 박스를 뺀다.

    확대 영역 검출은 같은 사람을 통째로 한 번, 일부만 한 번 더 잡는 경우가 있다. 다른 박스 안에 거의 다
    들어가 있고(면적 inside 이상) 키가 그 박스의 height_ratio 미만이면 일부 박스로 본다.
    가려진 뒷사람은 원근 때문에 머리가 앞사람보다 위로 나오거나 키가 비슷해 이 조건에 잘 걸리지 않는다."""
    def ioa(a: Box, b: Box) -> float:
        ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
        iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
        return ix * iy / a.area if a.area > 0 else 0.0

    return [p for p in persons
            if not any(q is not p and ioa(p, q) >= inside and p.h < height_ratio * q.h for q in persons)]


def same_kickboard(p: Box, main: Box, dx_ratio: float = 0.5, dy_ratio: float = 0.25) -> bool:
    """p가 main과 같은 킥보드에 탄 사람으로 보이는지: 가로 중심과 발 높이가 main 키에 비해 가깝다.

    앞뒤 2인 탑승에서 뒷사람은 앞사람 바로 뒤(가로 중심이 거의 같고 발 위치가 조금 위)에 있다.
    옆을 지나는 보행자·자전거는 가로로 멀거나 발 높이가 크게 달라 걸러진다."""
    dx = abs((p.x1 + p.x2) / 2 - (main.x1 + main.x2) / 2)
    return dx <= dx_ratio * main.w and abs(p.y2 - main.y2) <= dy_ratio * main.h


def label_frame(
    guide: Box,
    persons: Sequence[Box],
    width: int,
    height: int,
    foot_expand: float = 1.3,
    min_iou: float = 0.3,
    handlebar_ratio: float = 0.4,
    wheel_ratio: float = 0.06,
) -> tuple[list[tuple[int, Box]] | None, int, str]:
    """위반 구간 프레임 하나의 라벨 [(cls, Box)], 탑승자 수, 사유. 버리면 라벨이 None이다.

    안내 박스와 가장 많이 겹치는 사람을 앞 탑승자로 보고, 발이 넓힌 안내 박스 안에 있으면서
    앞 탑승자와 같은 킥보드 위치에 있는 사람만 함께 탄 사람으로 센다."""
    region = expand_box(guide, foot_expand, width, height)
    cands = [p for p in persons if foot_inside(p, region)]
    if not cands:
        return None, 0, "no_rider"
    main = max(cands, key=lambda p: iou(p, guide))
    if iou(main, guide) < min_iou:
        return None, len(cands), "guide_mismatch"
    riders = [main] + [p for p in cands if p is not main and same_kickboard(p, main)]
    bundle = union(riders)
    kb = draft_kickboard(bundle, riders, handlebar_ratio)
    rider_h = max(r.h for r in riders)
    kb = Box(kb.x1, kb.y1, kb.x2, min(float(height), kb.y2 + wheel_ratio * rider_h))
    return [(KICKBOARD, kb)] + [(PERSON, p) for p in persons], len(riders), "ok"


# (프레임 이미지, 잘라낼 영역 목록) → 사람 박스 (원본 좌표)
PersonDetector = Callable[[object, Sequence[Box]], list[Box]]


def iter_frames(video: Path, wanted: set[int]):
    """영상에서 wanted 프레임만 (번호, 이미지)로 순서대로 읽는다."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    last = max(wanted) if wanted else -1
    i = 0
    try:
        while i <= last:
            if i in wanted:
                ok, img = cap.read()
                if not ok:
                    break
                yield i, img
            elif not cap.grab():
                break
            i += 1
    finally:
        cap.release()


def run(
    labels_dir: Path,
    videos_dir: Path,
    out: Path,
    detect: PersonDetector,
    split_map: dict[str, Sequence[str]] = DEFAULT_SPLIT,
    step: int = 3,
    bg_per_video: int = 4,
    crop_expand: float = 2.0,
    limit: int | None = None,
    only_splits: Sequence[str] = SPLITS,
) -> dict:
    """모든 시점 영상을 라벨링해 out/images|labels/<split>/와 data.yaml, report.json(분할·통계)을 만든다.

    only_splits에 없는 분할의 영상은 videos_<split>.txt 목록에만 넣고 프레임은 만들지 않는다."""
    import cv2

    views = [v for p in sorted(labels_dir.rglob("*.json")) for v in parse_views(p)][:limit]
    stats: Counter[str] = Counter()
    split_videos: dict[str, list[str]] = {s: [] for s in SPLITS}
    rows = []
    for view in views:
        split = split_of(view.location, split_map)
        if split is None:
            stats["skip_location"] += 1
            continue
        split_videos[split].append(view.video)
        if split not in only_splits:
            continue
        matches = list(videos_dir.rglob(view.video))
        if not matches:
            stats["missing_video"] += 1
            continue
        cap = cv2.VideoCapture(str(matches[0]))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        kf0, kf1 = view.keyframes[0][0], view.keyframes[-1][0]
        ride = set(range(kf0, kf1 + 1, step)) | {f for f, _ in view.keyframes}
        outside = [f for f in range(0, n_frames, 15) if f < view.start_frame - 30 or f > view.end_frame + 30]
        bg = set(outside[:: max(1, len(outside) // max(bg_per_video, 1))][:bg_per_video]) if bg_per_video else set()
        n_bg = 0
        for idx, img in iter_frames(matches[0], ride | bg):
            h, w = img.shape[:2]
            guide = guide_box(view.keyframes, idx) if idx in ride else None
            regions = [expand_box(guide, crop_expand, w, h)] if guide else []
            persons = detect(img, regions)
            if guide is None:
                if persons or n_bg >= bg_per_video:
                    continue
                labels, n_riders, reason = [], 0, "background"
                n_bg += 1
            else:
                labels, n_riders, reason = label_frame(guide, persons, w, h)
            stats[f"{split}:{reason}"] += 1
            if labels is None:
                continue
            stats[f"{split}:kept"] += 1
            stats[f"{split}:riders_{min(n_riders, 2)}"] += reason == "ok"
            name = f"{Path(view.video).stem}_{idx:05d}"
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            text = "\n".join(box_to_yolo(c, b, w, h) for c, b in labels)
            (out / "labels" / split / f"{name}.txt").write_text(text + ("\n" if text else ""), encoding="utf-8")
            rows.append({"split": split, "image": name, "reason": reason, "riders": n_riders})
    out.mkdir(parents=True, exist_ok=True)
    (out / "data.yaml").write_text(
        f"# src/data/mvcctv_autolabel.py 자동 라벨 (사람 검수 없음, 평가 정답으로 쓰지 않음)\n"
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n  0: kickboard\n  1: person\n",
        encoding="utf-8",
    )
    for split, vids in split_videos.items():
        (out / f"videos_{split}.txt").write_text("\n".join(sorted(vids)) + "\n", encoding="utf-8")
    report = {"split_map": {k: list(v) for k, v in split_map.items()}, "step": step,
              "stats": dict(sorted(stats.items())), "images": rows}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report["stats"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="다각도 CCTV 2인 탑승 영상 → kickboard/person 자동 라벨")
    p.add_argument("--labels", type=Path, default=Path("C:/kickboard_data/mvcctv/labels_val"))
    p.add_argument("--videos", type=Path, default=Path("C:/kickboard_data/mvcctv/videos_val"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", default="yolo26x.pt", help="COCO 사전학습 사람 검출 가중치")
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--crop-imgsz", type=int, default=640)
    p.add_argument("--step", type=int, default=3, help="위반 구간에서 몇 프레임마다 뽑을지 (30fps에서 3이면 초당 10장)")
    p.add_argument("--limit", type=int, help="앞에서 이 수의 시점 영상만 (시험용)")
    p.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS, help="프레임을 만들 분할")
    p.add_argument("--device", default="0")
    return p


def main(argv: list[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)
    from ultralytics import YOLO

    model = YOLO(args.weights)
    common = {"classes": [0], "conf": args.conf, "device": args.device, "verbose": False}

    def _boxes(res, dx: float = 0.0, dy: float = 0.0) -> list[Box]:
        return [Box(b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy, float(c))
                for b, c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist())]

    def detect(img, regions: Sequence[Box]) -> list[Box]:
        groups = [_boxes(model.predict(img, imgsz=args.imgsz, **common)[0])]
        for r in regions:
            x1, y1, x2, y2 = int(r.x1), int(r.y1), int(r.x2), int(r.y2)
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                groups.append(_boxes(model.predict(img[y1:y2, x1:x2], imgsz=args.crop_imgsz, **common)[0], x1, y1))
        return drop_parts(merge_persons(groups, 0.6))

    stats = run(args.labels, args.videos, args.out, detect, step=args.step, limit=args.limit, only_splits=args.splits)
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    return stats


if __name__ == "__main__":
    main()
