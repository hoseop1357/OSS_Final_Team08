"""탑승 인원 분류(1명 / 2명 이상) 데이터셋 만들기.

킥보드 한 대와 그 탑승자를 함께 감싼 영역(ROI)을 잘라 정사각형으로 패딩해 저장한다.
추론할 때도 같은 함수(rider_roi, square_crop)로 자르므로 학습과 추론의 입력이 같다.

출처
- AI Hub 묶음 박스(rider_trial_v0): 0=single_rider -> single, 1=multi_rider -> multi, 2=pushed는 버림.
  묶음 박스가 이미 킥보드와 탑승자를 함께 감싸므로 그대로 ROI로 쓴다.
- 다각도 CCTV 자동 라벨(cctv_v0, cctv_v0_dense): 정답 구간(2인 탑승) 프레임의 킥보드 박스 + 발이 그 안에 있는 사람 -> multi.
  이 영상은 전부 2인 탑승이므로 자동 라벨에 사람이 1명만 있어도 multi다(뒷사람이 가려졌을 뿐).
  킥보드와 연결되지 않은 행인(충분히 큰 사람)은 CCTV 화면의 '1명' 예시로 single에 넣는다(개수 상한).

출력: <out>/{train,val,test}/{single,multi}/<출처>_<이미지>_<번호>.jpg 와 report.json (Ultralytics 분류 형식)

사용 예:
    python -m src.train.rider_count_data --out C:/kickboard_data/count_v0
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

import cv2
import numpy as np

from src.logic.box_utils import expand_for_foot, foot_point, point_in_box

Box = tuple[float, float, float, float]
SPLITS = ("train", "val", "test")
CLASSES = ("single", "multi")
AIHUB_MAP = {0: "single", 1: "multi"}  # 2(pushed)는 탑승이 아니므로 버린다
FRAME_RE = re.compile(r"^(?P<video>.+_c\d+)_(?P<frame>\d+)$")


def union(boxes: Iterable[Box]) -> Box:
    bs = list(boxes)
    return (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))


def riders_of(kickboard: Box, persons: Sequence[Box], foot_margin_ratio: float) -> list[Box]:
    """발 위치가 하단을 넓힌 킥보드 박스 안에 있는 사람(연관 로직과 같은 기준)."""
    area = expand_for_foot(kickboard, foot_margin_ratio)
    return [p for p in persons if point_in_box(foot_point(p), area)]


def rider_roi(kickboard: Box, riders: Sequence[Box], up_ratio: float = 0.8) -> Box:
    """킥보드와 탑승자를 함께 감싼 영역. 탑승자가 없으면 킥보드 박스를 위로 늘려 사람이 들어갈 자리를 만든다."""
    if riders:
        return union([kickboard, *riders])
    x1, y1, x2, y2 = kickboard
    return (x1, y1 - up_ratio * (y2 - y1), x2, y2)


def mosaic_top(crop: np.ndarray, ratio: float, blocks: int) -> np.ndarray:
    """잘라낸 영역의 위쪽 ratio(머리 부분)를 가로 blocks칸 모자이크로 바꾼다.
    출처마다 얼굴 모자이크 유무가 달라 모델이 그 차이를 단서로 삼지 않도록 모든 입력에 똑같이 적용한다."""
    if ratio <= 0:
        return crop
    out = crop.copy()
    h, w = out.shape[:2]
    th = max(1, int(h * ratio))
    bw = max(1, min(blocks, w))
    bh = max(1, round(th * bw / w))
    small = cv2.resize(out[:th], (bw, bh), interpolation=cv2.INTER_AREA)
    out[:th] = cv2.resize(small, (w, th), interpolation=cv2.INTER_NEAREST)
    return out


def degrade(crop: np.ndarray, rng: np.random.Generator, min_side: int = 36, max_side: int = 110) -> np.ndarray:
    """CCTV처럼 멀고 흐린 대상을 흉내 낸다: 긴 변을 min_side~max_side 픽셀로 줄였다 되돌리고 JPEG 압축.
    AI Hub(가깝고 선명)로 학습한 모델이 CCTV(작고 흐림)로 옮겨 가도록 돕는 증강이다."""
    h, w = crop.shape[:2]
    side = int(rng.integers(min_side, max_side + 1))
    s = min(1.0, side / max(h, w))
    small = cv2.resize(crop, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 80))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else out


def square_crop(img: np.ndarray, roi: Box, pad_ratio: float = 0.1, size: int = 256, mosaic_ratio: float = 0.0,
                mosaic_blocks: int = 8, rng: np.random.Generator | None = None) -> np.ndarray | None:
    """ROI를 여백(pad_ratio)과 함께 잘라 비율을 유지한 채 size×size로 패딩한다(회색 114).
    분류 학습의 중앙 자르기가 위아래(뒷사람 머리)를 잘라내지 않게 정사각형으로 만든다.
    mosaic_ratio > 0이면 잘라낸 영역의 위쪽을 모자이크한다(mosaic_top)."""
    h, w = img.shape[:2]
    bw, bh = roi[2] - roi[0], roi[3] - roi[1]
    if bw <= 1 or bh <= 1:
        return None
    x1, y1 = max(0, int(roi[0] - pad_ratio * bw)), max(0, int(roi[1] - pad_ratio * bh))
    x2, y2 = min(w, int(roi[2] + pad_ratio * bw)), min(h, int(roi[3] + pad_ratio * bh))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    crop = img[y1:y2, x1:x2]
    if rng is not None:  # 저화질 증강은 모자이크보다 먼저(추론 때도 모자이크가 마지막이므로)
        crop = degrade(crop, rng)
    crop = mosaic_top(crop, mosaic_ratio, mosaic_blocks)
    s = size / max(crop.shape[:2])
    crop = cv2.resize(crop, (max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s))),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    out = np.full((size, size, 3), 114, np.uint8)
    oy, ox = (size - crop.shape[0]) // 2, (size - crop.shape[1]) // 2
    out[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    return out


def read_yolo(path: Path, w: int, h: int) -> list[tuple[int, Box]]:
    """YOLO txt -> [(클래스, 픽셀 박스)]."""
    out = []
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").split("\n"):
        p = line.split()
        if len(p) != 5:
            continue
        c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:])
        out.append((c, ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)))
    return out


def frame_of(stem: str) -> tuple[str, int] | None:
    """'st_e4668_c1_00072' -> ('st_e4668_c1', 72)."""
    m = FRAME_RE.match(stem)
    return (m.group("video"), int(m.group("frame"))) if m else None


def overlaps(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def cctv_crops(labels: Sequence[tuple[int, Box]], gt: tuple[int, int] | None, frame: int, foot_margin_ratio: float,
               min_person_h: float) -> tuple[list[Box], list[Box]]:
    """CCTV 한 프레임의 (multi ROI 목록, 행인 single ROI 목록)."""
    kbs = [b for c, b in labels if c == 0]
    persons = [b for c, b in labels if c == 1]
    multi, used = [], set()
    in_gt = gt is not None and gt[0] <= frame <= gt[1]
    for kb in kbs:
        rs = riders_of(kb, persons, foot_margin_ratio)
        used.update(rs)
        if in_gt and rs:
            multi.append(rider_roi(kb, rs))
    rois = [rider_roi(kb, riders_of(kb, persons, foot_margin_ratio)) for kb in kbs]
    walkers = [p for p in persons if p not in used and p[3] - p[1] >= min_person_h
               and not any(overlaps(p, r) for r in rois)]
    return multi, walkers


def load_gt(label_dirs: Sequence[Path]) -> dict[str, tuple[int, int]]:
    """다각도 CCTV 라벨 JSON들 -> {영상 stem: (시작, 끝)}."""
    from src.data.mvcctv_autolabel import parse_views

    gt = {}
    for d in label_dirs:
        for p in d.rglob("*.json"):
            for v in parse_views(p):
                gt[Path(v.video).stem] = (v.start_frame, v.end_frame)
    return gt


def build(out: Path, aihub: Path, cctv_sources: dict[str, Sequence[Path]], gt: dict[str, tuple[int, int]],
          foot_margin_ratio: float = 0.10, min_box_h: float = 40.0, min_person_h: float = 60.0,
          cctv_step: dict[str, int] | None = None, walker_ratio: float = 0.5, aihub_multi_repeat: int = 2,
          mosaic_ratio: float = 0.0, pushed_as_single: bool = False, degrade_copies: int = 0) -> dict:
    """데이터셋을 만들고 통계를 돌려준다.
    pushed_as_single: AI Hub의 '끌고 감'(사람 1명 + 킥보드)을 single로 넣는다(인원 기준으로는 1명).
    degrade_copies: AI Hub train 조각마다 저화질 증강본(degrade)을 이만큼 더 저장한다."""
    cctv_step = cctv_step or {}
    stats: Counter = Counter()
    rng = np.random.default_rng(0)
    aihub_map = {**AIHUB_MAP, 2: "single"} if pushed_as_single else AIHUB_MAP

    def crop_of(img: np.ndarray, roi: Box, degraded: bool = False) -> np.ndarray | None:
        return square_crop(img, roi, mosaic_ratio=mosaic_ratio, rng=rng if degraded else None)

    def save(split: str, cls: str, name: str, img: np.ndarray, roi: Box, degraded: bool = False) -> bool:
        crop = crop_of(img, roi, degraded)
        if crop is None:
            return False
        d = out / split / cls
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / f"{name}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return True

    # AI Hub 묶음 박스
    for split in SPLITS:
        for img_path in sorted((aihub / "images" / split).glob("*.jpg")):
            labels_raw = (aihub / "labels" / split / f"{img_path.stem}.txt")
            if not labels_raw.is_file():
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            for k, (c, b) in enumerate(read_yolo(labels_raw, w, h)):
                cls = aihub_map.get(c)
                if cls is None or b[3] - b[1] < min_box_h:
                    continue
                src = "aihubpush" if c == 2 else "aihub"
                reps = aihub_multi_repeat if (split == "train" and cls == "multi") else 1
                for r in range(reps):
                    if save(split, cls, f"{src}_{img_path.stem}_{k}" + (f"_r{r}" if r else ""), img, b):
                        stats[f"{split}/{cls}/{src}"] += 1
                if split == "train":
                    for r in range(degrade_copies * reps):
                        if save(split, cls, f"{src}_{img_path.stem}_{k}_d{r}", img, b, degraded=True):
                            stats[f"{split}/{cls}/{src}_degraded"] += 1

    # 다각도 CCTV
    for split, roots in cctv_sources.items():
        walkers_all: list[tuple[str, np.ndarray, Box]] = []
        n_multi = 0
        for root in roots:
            step = cctv_step.get(str(root), 1)
            for i, img_path in enumerate(sorted((root / "images" / split).glob("*.jpg"))):
                if i % step:
                    continue
                vf = frame_of(img_path.stem)
                if vf is None:
                    continue
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                h, w = img.shape[:2]
                multi, walkers = cctv_crops(read_yolo(root / "labels" / split / f"{img_path.stem}.txt", w, h),
                                            gt.get(vf[0]), vf[1], foot_margin_ratio, min_person_h)
                for k, roi in enumerate(multi):
                    if save(split, "multi", f"cctv_{img_path.stem}_{k}", img, roi):
                        stats[f"{split}/multi/cctv"] += 1
                        n_multi += 1
                for k, roi in enumerate(walkers):
                    # 행인은 이미지 대신 잘라낸 결과만 들고 있다가 상한만큼만 저장한다
                    crop = crop_of(img, roi)
                    if crop is not None:
                        walkers_all.append((f"cctvwalk_{img_path.stem}_{k}", crop, roi))
        cap = int(walker_ratio * n_multi)
        rng = np.random.default_rng(0)
        pick = rng.permutation(len(walkers_all))[:cap] if walkers_all else []
        for j in pick:
            name, crop, _ = walkers_all[j]
            d = out / split / "single"
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{name}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            stats[f"{split}/single/cctv_walker"] += 1
    report = {"stats": dict(sorted(stats.items())), "foot_margin_ratio": foot_margin_ratio,
              "min_box_h": min_box_h, "min_person_h": min_person_h, "walker_ratio": walker_ratio,
              "aihub_multi_repeat": aihub_multi_repeat, "cctv_step": cctv_step, "mosaic_ratio": mosaic_ratio,
              "pushed_as_single": pushed_as_single, "degrade_copies": degrade_copies}
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="탑승 인원 분류(1명/2명 이상) 데이터셋 만들기")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--aihub", type=Path, default=Path("C:/kickboard_data/rider_trial_v0"))
    p.add_argument("--cctv", type=Path, default=Path("C:/kickboard_data/cctv_v0"), help="val/test(와 train) 프레임")
    p.add_argument("--cctv-dense", type=Path, default=Path("C:/kickboard_data/cctv_v0_dense"), help="train 프레임(1프레임 간격)")
    p.add_argument("--dense-step", type=int, default=2)
    p.add_argument("--gt-labels", type=Path, nargs="+", default=[Path("C:/kickboard_data/mvcctv/labels_val")])
    p.add_argument("--mosaic-ratio", type=float, default=0.0, help="ROI 위쪽 모자이크 비율(0이면 안 함)")
    p.add_argument("--no-cctv", action="store_true", help="CCTV 조각을 넣지 않는다(AI Hub만, CCTV는 평가 전용)")
    p.add_argument("--pushed-as-single", action="store_true", help="AI Hub '끌고 감'을 single로 넣는다")
    p.add_argument("--degrade-copies", type=int, default=0, help="AI Hub train 조각마다 저화질 증강본 개수")
    args = p.parse_args(argv)
    from src.logic.config import load_logic_config

    cfg = load_logic_config()
    sources = {} if args.no_cctv else {"train": [args.cctv_dense], "val": [args.cctv], "test": [args.cctv]}
    rep = build(args.out, args.aihub, sources, load_gt(args.gt_labels), foot_margin_ratio=cfg.foot_margin_ratio,
                cctv_step={str(args.cctv_dense): args.dense_step}, mosaic_ratio=args.mosaic_ratio,
                pushed_as_single=args.pushed_as_single, degrade_copies=args.degrade_copies)
    print(json.dumps(rep["stats"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
