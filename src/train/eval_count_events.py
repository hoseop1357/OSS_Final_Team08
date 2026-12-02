"""파이프라인 v2(추적 단위 인원 분류) 영상 단위 평가: 다각도 CCTV 2인 탑승 영상의 이벤트 Recall.

탐지·추적은 eval_events.py가 저장한 캐시(outputs/eval/<이름>/<영상>.json)를 다시 쓰고,
후보 추적의 대표 프레임만 영상에서 읽어 인원 분류 모델에 넣는다. 확률을 저장해 두므로 임계값을 바꿔 다시 셀 수 있다.
맞힘: 의심 추적의 구간(시작~끝 프레임)이 정답 구간(앞뒤 tolerance)과 겹치면.
extra: 정답 구간과 겹치지 않는 의심 추적 수(이 영상들에는 위반 아닌 장면의 정답이 없어 오탐이라 단정할 수는 없다).

사용 예:
    python -m src.train.eval_count_events --cache outputs/eval/cctv_v1 --count-weights runs/classify/<실행>/weights/best.pt \
        --only C:/kickboard_data/cctv_v0/videos_test.txt --out-name count_v2_test.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from src.logic.config import load_logic_config
from src.train.count_judge import collect, decide, is_candidate, select_frames
from src.train.eval_events import frames_from_cache, overlaps

VIDEO_ROOT = Path("C:/kickboard_data/mvcctv/videos_val")


def read_selected(video: Path, wanted: set[int]) -> dict[int, object]:
    """필요한 프레임만 순서대로 읽는다."""
    cap = cv2.VideoCapture(str(video))
    out, idx = {}, 0
    last = max(wanted, default=-1)
    while idx <= last:
        ok = cap.grab()
        if not ok:
            break
        if idx in wanted:
            ok, img = cap.retrieve()
            if ok:
                out[idx] = img
        idx += 1
    cap.release()
    return out


def score(rows: list[dict], threshold: float, min_votes: int, tol_sec: float = 1.0) -> dict:
    hit = extra = n_suspect = 0
    for r in rows:
        tol = round(tol_sec * r["fps"])
        sus = []
        for t in r["tracks"]:
            ok, _ = decide(t["frames"], t["probs"], threshold, min_votes)
            if ok:
                sus.append((t["start"], t["end"]))
        n_suspect += len(sus)
        h = [s for s in sus if overlaps(s, tuple(r["gt"]), tol)]
        hit += bool(h)
        extra += len(sus) - len(h)
    n = len(rows)
    return {"threshold": threshold, "min_votes": min_votes, "videos": n, "hit": hit,
            "recall": round(hit / n, 3) if n else 0.0, "suspect_tracks": n_suspect, "extra": extra}


def main() -> None:
    ap = argparse.ArgumentParser(description="파이프라인 v2 영상 단위 평가")
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--count-weights", type=Path, required=True)
    ap.add_argument("--only", type=Path, help="평가할 영상 이름 목록(한 줄에 하나)")
    ap.add_argument("--out-name", default="count_events.json")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--min-rider-frames", type=int, default=5)
    ap.add_argument("--mosaic-ratio", type=float, default=0.3)
    args = ap.parse_args()
    from src.train.count_model import CountClassifier

    cfg = load_logic_config()
    clf = CountClassifier(args.count_weights, args.mosaic_ratio)
    src = args.cache / "eval_events_heldout.json"
    res = json.loads((src if src.is_file() else args.cache / "eval_events.json").read_text(encoding="utf-8"))
    gts = {Path(v["video"]).stem: v["gt"] for v in res["videos"]}
    names = [Path(x).stem for x in args.only.read_text(encoding="utf-8").split()] if args.only else sorted(gts)
    rows = []
    for i, stem in enumerate(names):
        if stem not in gts or not (args.cache / f"{stem}.json").is_file():
            continue
        fps, frames = frames_from_cache(args.cache / f"{stem}.json")
        data = json.loads((args.cache / f"{stem}.json").read_text(encoding="utf-8"))
        w, h = int(data.get("width", 1920)), int(data.get("height", 1080))
        _, tracks = collect(frames, cfg)
        cands = {tid: obs for tid, obs in tracks.items() if is_candidate(obs, args.min_rider_frames, cfg.min_move_ratio)}
        chosen = {tid: select_frames(obs, args.k, w, h) for tid, obs in cands.items()}
        imgs = read_selected(VIDEO_ROOT / stem.rsplit("_", 1)[0] / f"{stem}.mp4",
                             {o.frame_idx for os_ in chosen.values() for o in os_})
        tr = []
        for tid, os_ in chosen.items():
            items = [(imgs[o.frame_idx], o) for o in os_ if o.frame_idx in imgs]
            probs = clf.probs(items)
            tr.append({"track_id": tid, "start": cands[tid][0].frame_idx, "end": cands[tid][-1].frame_idx,
                       "frames": [o.frame_idx for _, o in items], "probs": [round(p, 4) for p in probs]})
        rows.append({"video": stem, "fps": fps, "gt": gts[stem], "tracks": tr})
        print(f"[eval] {i + 1}/{len(names)} {stem} 후보 {len(tr)} 최대확률 "
              f"{max((max(t['probs'], default=0) for t in tr), default=0):.2f}")
    sweep = [score(rows, t, v) for t in (0.5, 0.6, 0.7, 0.8, 0.9) for v in (1, 2, 3)]
    out = {"count_weights": str(args.count_weights), "k": args.k, "sweep": sweep, "videos": rows}
    (args.cache / args.out_name).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for s in sweep:
        print(s)


if __name__ == "__main__":
    main()
