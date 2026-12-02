"""추적 단위 특징 추출: 다각도 CCTV 영상의 킥보드 추적마다 '정답 추적인지'와 프레임별 인원 분류 확률·선명도를 저장한다.

정답 추적: 라벨의 키프레임 3장(프레임 번호 + 탑승자 박스) 중 하나라도, 그 프레임 근처의 추적 ROI가 탑승자 박스를
min_cover 이상 덮으면 정답(다중 탑승) 추적이다. 나머지 추적은 '정답 아님'이다. 이 영상들의 다른 킥보드는 대부분
1인 탑승이지만 사람이 검수한 것은 아니므로, 정답 아님 추적으로 잰 정밀도는 참고값이다.

--export를 주면 학습용 crop(분류 모델 입력과 같은 자르기, 위쪽 모자이크)을 저장한다.
  multi: 정답 추적의 정답 구간 안 프레임 / single: 정답과 시간·공간이 모두 떨어진 추적의 프레임

사용 예:
    python -m src.train.track_feats --cache outputs/eval/cctv_v1 --count-weights runs/classify/<실행>/weights/best.pt \
        --only C:/kickboard_data/cctv_v0/videos_test.txt --out outputs/eval/tracks_v1
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from src.logic.association import Box
from src.logic.config import load_logic_config
from src.train.count_judge import TrackObs, collect, is_candidate
from src.train.eval_events import frames_from_cache
from src.train.pipeline_v2 import sharpness
from src.train.rider_count_data import rider_roi, square_crop

VIDEO_ROOT = Path("C:/kickboard_data/mvcctv/videos_val")
LABEL_ROOT = Path("C:/kickboard_data/mvcctv/labels_val")


def load_keyframes(label_root: Path, video_name: str) -> tuple[tuple[int, int] | None, list[tuple[int, Box]]]:
    """라벨에서 (정답 프레임 범위, [(키프레임, 탑승자 박스)])."""
    stem = Path(video_name).stem
    event, view = stem.rsplit("_", 1)
    p = label_root / event / f"{event}.json"
    if not p.is_file():
        return None, []
    ev = json.loads(p.read_text(encoding="utf-8"))["annotations"]["evidence"].get(view) or {}
    m = re.search(r"(\d+)\s*~\s*(\d+)", ev.get("evidence_text", ""))
    rng = (int(m.group(1)), int(m.group(2))) if m else None
    kfs = [(int(f), tuple(float(v) for v in b)) for f, b in zip(ev.get("frame_id", []), ev.get("obj_bbox", []))]
    return rng, kfs


def cover(roi: Box, gt: Box) -> float:
    """gt 박스 넓이 중 roi와 겹치는 비율."""
    ix = max(0.0, min(roi[2], gt[2]) - max(roi[0], gt[0]))
    iy = max(0.0, min(roi[3], gt[3]) - max(roi[1], gt[1]))
    area = max(1e-6, (gt[2] - gt[0]) * (gt[3] - gt[1]))
    return ix * iy / area


def obs_roi(o: TrackObs) -> Box:
    return rider_roi(o.kickboard_box, o.rider_boxes)


def match_track(obs: list[TrackObs], kfs: list[tuple[int, Box]], tol: int, min_cover: float) -> int:
    """키프레임 중 이 추적이 탑승자 박스를 덮은 수."""
    by_f = {o.frame_idx: o for o in obs}
    n = 0
    for f, b in kfs:
        near = [by_f[g] for g in range(f - tol, f + tol + 1) if g in by_f]
        if any(cover(obs_roi(o), b) >= min_cover for o in near):
            n += 1
    return n


def far_from_gt(obs: list[TrackObs], rng: tuple[int, int] | None, kfs: list[tuple[int, Box]], margin: int) -> bool:
    """정답 구간과 시간이 겹치지 않거나, 겹치는 동안 정답 박스와 공간적으로 멀리 떨어진 추적인지(1인 후보로 쓸 수 있는지)."""
    if rng is None:
        return False
    s, e = obs[0].frame_idx, obs[-1].frame_idx
    if e < rng[0] - margin or s > rng[1] + margin:
        return True
    for o in obs:
        if rng[0] - margin <= o.frame_idx <= rng[1] + margin:
            r = obs_roi(o)
            for _, b in kfs:
                if cover(r, b) > 0 or cover(b, r) > 0:
                    return False
                cx, bx = (r[0] + r[2]) / 2, (b[0] + b[2]) / 2
                if abs(cx - bx) < 1.5 * max(r[2] - r[0], b[2] - b[0]):
                    return False
    return True


def process_video(stem: str, cache: Path, clf, cfg, args, export: Path | None) -> dict:
    fps, frames = frames_from_cache(cache / f"{stem}.json")
    meta = json.loads((cache / f"{stem}.json").read_text(encoding="utf-8"))
    w, h = int(meta.get("width", 1920)), int(meta.get("height", 1080))
    _, tracks = collect(frames, cfg)
    rng, kfs = load_keyframes(args.labels, f"{stem}.mp4")
    tol = round(args.kf_tol_sec * fps)
    keep = {t: o for t, o in tracks.items() if sum(1 for x in o if x.rider_boxes) >= args.min_rider_frames}
    info = {}
    for t, obs in keep.items():
        n_kf = match_track(obs, kfs, tol, args.min_cover)
        info[t] = {"track_id": t, "start": obs[0].frame_idx, "end": obs[-1].frame_idx,
                   "n_rider_frames": sum(1 for x in obs if x.rider_boxes),
                   "moved": is_candidate(obs, 1, cfg.min_move_ratio), "kf_match": n_kf, "gt": n_kf > 0,
                   "far": n_kf == 0 and far_from_gt(obs, rng, kfs, round(fps)), "frames": []}
    # 프레임 번호 → 그 프레임에서 볼 추적 관측
    todo: dict[int, list[TrackObs]] = defaultdict(list)
    for t, obs in keep.items():
        ridden = [o for o in obs if o.rider_boxes]
        for o in ridden[:: args.stride]:
            todo[o.frame_idx].append((t, o))
    pending: list[tuple[int, dict, np.ndarray]] = []

    def flush():
        if not pending:
            return
        res = clf.model.predict([c for _, _, c in pending], imgsz=clf.imgsz, device=clf.device, verbose=False)
        for (_, row, _), r in zip(pending, res):
            row["prob"] = round(float(r.probs.data[clf.multi]), 4)
        pending.clear()

    cap = cv2.VideoCapture(str(args.videos / stem.rsplit("_", 1)[0] / f"{stem}.mp4"))
    idx, last = 0, max(todo, default=-1)
    n_export = defaultdict(int)
    while idx <= last:
        if idx not in todo:
            if not cap.grab():
                break
            idx += 1
            continue
        ok, img = cap.read()
        if not ok:
            break
        for t, o in todo[idx]:
            roi = obs_roi(o)
            crop = square_crop(img, roi, mosaic_ratio=clf.mosaic_ratio)
            if crop is None:
                continue
            x1, y1 = max(0, int(roi[0])), max(0, int(roi[1]))
            raw = img[y1:max(y1 + 2, int(roi[3])), x1:max(x1 + 2, int(roi[2]))]
            edge = roi[0] <= 4 or roi[1] <= 4 or roi[2] >= w - 4 or roi[3] >= h - 4
            row = {"f": idx, "sharp": round(sharpness(raw), 1), "area": round((roi[2] - roi[0]) * (roi[3] - roi[1])),
                   "edge": bool(edge), "conf": round(o.conf, 3), "riders": len(o.rider_boxes), "prob": 0.0}
            info[t]["frames"].append(row)
            pending.append((t, row, crop))
            if export is not None:
                tr = info[t]
                cls = None
                if tr["gt"] and rng and rng[0] <= idx <= rng[1] and idx % args.export_every == 0:
                    cls = "multi"
                elif tr["far"] and tr["moved"] and idx % args.single_every == 0:
                    cls = "single"
                if cls:
                    d = export / cls
                    d.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(d / f"cctvtrk_{stem}_t{t}_f{idx}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    n_export[cls] += 1
        if len(pending) >= 256:
            flush()
        idx += 1
    cap.release()
    flush()
    return {"video": stem, "fps": fps, "width": w, "height": h, "gt_range": rng, "keyframes": kfs,
            "tracks": list(info.values()), "exported": dict(n_export)}


def main() -> None:
    ap = argparse.ArgumentParser(description="추적 단위 특징 추출(정답 추적 매칭 + 프레임별 인원 확률·선명도)")
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--count-weights", type=Path, required=True)
    ap.add_argument("--only", type=Path, required=True, help="영상 이름 목록(한 줄에 하나)")
    ap.add_argument("--out", type=Path, required=True, help="영상별 결과 JSON 폴더")
    ap.add_argument("--videos", type=Path, default=VIDEO_ROOT)
    ap.add_argument("--labels", type=Path, default=LABEL_ROOT)
    ap.add_argument("--stride", type=int, default=2, help="탑승자 관측을 이 간격으로 분류")
    ap.add_argument("--min-rider-frames", type=int, default=3)
    ap.add_argument("--kf-tol-sec", type=float, default=0.2)
    ap.add_argument("--min-cover", type=float, default=0.3)
    ap.add_argument("--mosaic-ratio", type=float, default=0.3)
    ap.add_argument("--export", type=Path, help="학습용 crop 저장 폴더(이 아래 multi/, single/)")
    ap.add_argument("--export-every", type=int, default=3, help="multi crop 간격(프레임)")
    ap.add_argument("--single-every", type=int, default=3, help="single crop 간격(프레임). 1인 추적이 적으면 줄인다")
    args = ap.parse_args()
    from src.train.count_model import CountClassifier

    cfg = load_logic_config()
    clf = CountClassifier(args.count_weights, args.mosaic_ratio)
    args.out.mkdir(parents=True, exist_ok=True)
    names = [Path(x).stem for x in args.only.read_text(encoding="utf-8").split()]
    for i, stem in enumerate(names, 1):
        if not (args.cache / f"{stem}.json").is_file():
            print(f"[feats] 캐시 없음, 건너뜀: {stem}")
            continue
        r = process_video(stem, args.cache, clf, cfg, args, args.export)
        (args.out / f"{stem}.json").write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
        g = [t for t in r["tracks"] if t["gt"]]
        print(f"[feats] {i}/{len(names)} {stem} 추적 {len(r['tracks'])} 정답 추적 {len(g)} 내보냄 {r['exported']}")


if __name__ == "__main__":
    main()
