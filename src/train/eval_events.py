"""영상 이벤트 단위 평가: AI Hub 다각도 CCTV '전동킥보드 앞뒤 2인 탑승' 영상에서 다중 탑승 이벤트 Recall을 잰다.

정답: 라벨 JSON의 annotations.evidence[view].evidence_text에 적힌 '프레임 범위 a~b'(영상별 위반 구간 1개).
예측: pipeline.analyze가 만든 ViolationEvent. 예측 구간이 정답 구간(앞뒤 tolerance_sec 여유)과 겹치면 맞힌 것이다.

- Recall = 맞힌 정답 구간 수 / 정답 구간 수 (핵심 지표)
- 정답과 겹치지 않는 예측은 extra로 센다. 이 영상들에는 위반이 아닌 장면의 정답이 없으므로
  extra를 곧바로 오탐이라고 할 수는 없지만(다른 2인 탑승일 수도 있다), 오탐 경향을 보는 참고값이다.
- 위반 없는 영상이 없어 오탐률(Precision)은 이 평가로 잴 수 없다.

탐지 결과는 영상별 JSON으로 저장해 두고(--cache), 판정 임계값만 바꿀 때는 탐지를 다시 돌리지 않는다.

사용 예:
    python -m src.train.eval_events --weights best.pt --videos C:/kickboard_data/mvcctv/videos_val \
        --labels C:/kickboard_data/mvcctv/labels_val --cache outputs/eval/auto_v0
"""
from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.logic.association import Detection
from src.logic.config import LogicConfig, load_logic_config
from src.train.pipeline import analyze
from src.train.predict import (
    PredictError, VideoDetector, frame_to_dict, iter_video, load_predict_config, read_video_info, write_json,
)

RANGE_RE = re.compile(r"프레임 범위\s*(\d+)\s*~\s*(\d+)")


@dataclass(frozen=True)
class GroundTruth:
    """영상 하나의 정답 위반 구간."""

    video: str
    start_frame: int
    end_frame: int


def parse_label(path: Path) -> list[GroundTruth]:
    """라벨 JSON 하나에서 시점(view)별 정답 구간을 읽는다. 구간을 못 읽은 시점은 건너뛴다."""
    data = json.loads(path.read_text(encoding="utf-8"))
    files = {v["view"]: v["filename"] for v in data.get("videos", [])}
    out = []
    for view, ev in (data.get("annotations", {}).get("evidence") or {}).items():
        m = RANGE_RE.search(ev.get("evidence_text", ""))
        if m and view in files:
            out.append(GroundTruth(files[view], int(m.group(1)), int(m.group(2))))
    return out


def load_ground_truth(labels_dir: Path) -> dict[str, GroundTruth]:
    """폴더 안 모든 라벨 JSON의 정답을 {영상 파일 이름: 정답}으로."""
    return {gt.video: gt for p in sorted(labels_dir.rglob("*.json")) for gt in parse_label(p)}


def overlaps(a: tuple[int, int], b: tuple[int, int], tol: int) -> bool:
    """두 프레임 구간이 tol 여유를 두고 겹치는지."""
    return a[0] <= b[1] + tol and b[0] <= a[1] + tol


def score_video(gt: GroundTruth, events: Sequence[tuple[int, int]], tol: int) -> dict[str, Any]:
    """영상 하나의 결과: 정답을 맞혔는지, 정답과 겹치지 않는 예측 수, 처음 맞힌 예측의 시작 지연(프레임)."""
    hits = [e for e in events if overlaps(e, (gt.start_frame, gt.end_frame), tol)]
    return {
        "video": gt.video,
        "gt": [gt.start_frame, gt.end_frame],
        "pred": [list(e) for e in events],
        "hit": bool(hits),
        "extra": len(events) - len(hits),
        "delay_frames": (min(e[0] for e in hits) - gt.start_frame) if hits else None,
    }


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    hits = sum(r["hit"] for r in rows)
    return {"videos": n, "hit": hits, "recall": round(hits / n, 3) if n else 0.0,
            "extra_events": sum(r["extra"] for r in rows),
            "videos_with_extra": sum(1 for r in rows if r["extra"])}


def frames_from_cache(path: Path) -> tuple[float, list[tuple[int, list[Detection]]]]:
    """저장해 둔 탐지 JSON을 (fps, [(프레임 번호, Detection 목록)])으로 읽는다."""
    data = json.loads(path.read_text(encoding="utf-8"))
    frames = [(f["frame_idx"], [Detection(d["cls"], tuple(d["box"]), d["conf"], d["track_id"]) for d in f["detections"]])
              for f in data["frames"]]
    return float(data["fps"]), frames


def judge_cached(path: Path, cfg: LogicConfig) -> list[tuple[int, int]]:
    fps, frames = frames_from_cache(path)
    return [(e.start_frame, e.end_frame) for e in analyze(frames, cfg, fps)[1]]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="다각도 CCTV 2인 탑승 영상 이벤트 Recall")
    p.add_argument("--weights", type=Path, help="없으면 --cache의 탐지 결과만 다시 판정")
    p.add_argument("--predict-config", type=Path, default=Path("configs/train_predict.yaml"))
    p.add_argument("--videos", type=Path, default=Path("C:/kickboard_data/mvcctv/videos_val"))
    p.add_argument("--labels", type=Path, default=Path("C:/kickboard_data/mvcctv/labels_val"))
    p.add_argument("--cache", type=Path, required=True, help="영상별 탐지 JSON 저장 폴더")
    p.add_argument("--logic-config", type=Path, help="판정 임계값 파일 (기본 configs/logic.yaml)")
    p.add_argument("--tolerance-sec", type=float, default=1.0)
    p.add_argument("--limit", type=int, help="앞에서 이 수의 영상만 (시험용)")
    p.add_argument("--only", type=Path, help="이 파일에 한 줄씩 적힌 영상 파일 이름만 평가 (예: cctv_v0/videos_test.txt)")
    p.add_argument("--out-name", default="eval_events.json", help="--cache 폴더 안 결과 파일 이름")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_logic_config(args.logic_config) if args.logic_config else load_logic_config()
    gts = load_ground_truth(args.labels)
    if args.only:
        keep = {l.strip() for l in args.only.read_text(encoding="utf-8").splitlines() if l.strip()}
        gts = {k: v for k, v in gts.items() if k in keep}
    videos = sorted(v for v in args.videos.rglob("*.mp4") if v.name in gts)[: args.limit]
    pcfg = load_predict_config(args.predict_config) if args.weights else None
    rows = []
    for i, v in enumerate(videos, 1):
        cache = args.cache / f"{v.stem}.json"
        if args.weights and not cache.is_file():
            try:
                info = read_video_info(v)
                det = VideoDetector(args.weights, pcfg)  # 영상마다 새로 만들어 추적 ID를 초기화
            except PredictError as exc:
                raise SystemExit(str(exc)) from exc
            frames = [frame_to_dict(f.frame_idx, f.detections) for f in iter_video(v, det)]
            write_json({"video": v.name, "fps": info.fps, "width": info.width, "height": info.height,
                        "frames": frames}, cache)
        if not cache.is_file():
            print(f"[eval] 탐지 결과 없음, 건너뜀: {v.name}")
            continue
        fps = json.loads(cache.read_text(encoding="utf-8"))["fps"]
        row = score_video(gts[v.name], judge_cached(cache, cfg), round(args.tolerance_sec * fps))
        rows.append(row)
        print(f"[eval] {i}/{len(videos)} {v.name} hit={row['hit']} pred={row['pred']} gt={row['gt']}")
    summary = summarize(rows)
    write_json({"summary": summary, "logic": cfg.__dict__, "tolerance_sec": args.tolerance_sec, "videos": rows},
               args.cache / args.out_name)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
