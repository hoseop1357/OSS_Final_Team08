"""추적 단위 평가: track_feats.py 결과로 판정 규칙(후보 조건, 대표 프레임 고르기, 임계값, 표 수)을 바꿔 가며 센다.

맞힘(영상): 정답 추적(라벨 탑승자 박스와 겹친 추적)이 의심으로 판정되면. 엉뚱한 킥보드를 잡은 것은 맞힘이 아니다.
오탐(추적): 정답이 아닌 후보 추적이 의심으로 판정된 수. far_fp는 정답과 시간·공간이 떨어진 추적만 센 것(더 확실한 오탐).
정답 아님 추적은 사람이 검수하지 않았으므로 정밀도는 참고값이다.

사용 예:
    python -m src.train.eval_count_tracks --feats outputs/eval/tracks_v2_test --out outputs/eval/tracks_v2_test_sweep.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path


def frame_score(r: dict) -> float:
    return r["conf"] * math.sqrt(r["area"]) * (0.3 if r["edge"] else 1.0) * (1.0 + 0.15 * (r["riders"] - 1))


def chunks(rows: list[dict], k: int) -> list[list[dict]]:
    k = max(1, min(k, len(rows)))
    return [rows[i * len(rows) // k:(i + 1) * len(rows) // k] for i in range(k)]


def select(rows: list[dict], k: int, how: str, min_area_ratio: float = 0.7) -> list[dict]:
    """대표 프레임 k장. chunk: 시간 k등분 + 신뢰도×크기 점수 / sharp: 크게 잡힌 프레임만 남겨 k등분 + 선명도."""
    rows = sorted(rows, key=lambda r: r["f"])
    if not rows:
        return []
    if how == "sharp":
        top = max(r["area"] for r in rows)
        big = [r for r in rows if r["area"] >= min_area_ratio * top and not r["edge"]] or rows
        return [max(c, key=lambda r: r["sharp"]) for c in chunks(big, k) if c]
    return [max(c, key=frame_score) for c in chunks(rows, k) if c]


def is_suspect(track: dict, fps: float, p: dict) -> bool:
    if track["n_rider_frames"] < p["min_rider_frames"] or not track["moved"]:
        return False
    if (track["end"] - track["start"]) / fps < p["min_dur_sec"]:
        return False
    chosen = select(track["frames"], p["k"], p["select"])
    return sum(1 for r in chosen if r["prob"] >= p["threshold"]) >= p["min_votes"]


def is_candidate(track: dict, fps: float, p: dict) -> bool:
    return track["n_rider_frames"] >= p["min_rider_frames"] and track["moved"] and \
        (track["end"] - track["start"]) / fps >= p["min_dur_sec"]


def score(videos: list[dict], p: dict) -> dict:
    hit = found = tp_tracks = fp = far_fp = neg = far_neg = 0
    for v in videos:
        fps = v["fps"]
        gts = [t for t in v["tracks"] if t["gt"] and is_candidate(t, fps, p)]
        found += bool(gts)
        sus_gt = [t for t in gts if is_suspect(t, fps, p)]
        hit += bool(sus_gt)
        tp_tracks += len(sus_gt)
        for t in v["tracks"]:
            if t["gt"] or not is_candidate(t, fps, p):
                continue
            neg += 1
            far_neg += t["far"]
            if is_suspect(t, fps, p):
                fp += 1
                far_fp += t["far"]
    n = len(videos)
    return {**p, "videos": n, "gt_found": found, "hit": hit, "recall": round(hit / n, 3) if n else 0.0,
            "neg_tracks": neg, "fp": fp, "far_neg": far_neg, "far_fp": far_fp,
            "precision": round(tp_tracks / (tp_tracks + fp), 3) if tp_tracks + fp else 0.0}


GRID = {"min_rider_frames": [5, 15], "min_dur_sec": [0.0, 1.0], "select": ["chunk", "sharp"], "k": [5],
        "threshold": [0.5, 0.7, 0.8, 0.9], "min_votes": [1, 2, 3]}


def main() -> None:
    ap = argparse.ArgumentParser(description="추적 단위 판정 규칙 평가")
    ap.add_argument("--feats", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    videos = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.feats.glob("*.json"))]
    keys = list(GRID)
    rows = [score(videos, dict(zip(keys, vals))) for vals in itertools.product(*GRID.values())]
    base = score(videos, {"min_rider_frames": 5, "min_dur_sec": 0.0, "select": "chunk", "k": 5, "threshold": 0.8,
                          "min_votes": 1})
    print("현재 규칙:", base)
    print(f"{'R':>3} {'D':>4} {'sel':>5} {'th':>4} {'v':>2} | {'hit':>7} {'recall':>6} | {'fp/neg':>8} {'farfp':>7} {'prec':>5}")
    for r in sorted(rows, key=lambda r: (-r["hit"], r["fp"]))[:30]:
        print(f"{r['min_rider_frames']:>3} {r['min_dur_sec']:>4} {r['select']:>5} {r['threshold']:>4} {r['min_votes']:>2} | "
              f"{r['hit']:>3}/{r['videos']:<3} {r['recall']:>6} | {r['fp']:>3}/{r['neg_tracks']:<4} "
              f"{r['far_fp']:>3}/{r['far_neg']:<3} {r['precision']:>5}")
    if args.out:
        args.out.write_text(json.dumps({"current": base, "sweep": rows}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
