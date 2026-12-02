"""영상 한 개를 끝까지 처리해 대시보드가 읽는 결과를 만든다: 탐지·추적 → 연관 → 판정 → 캡처·하이라이트 클립.

흐름 (영상을 두 번 읽는다):
1. 1차: 프레임마다 탐지·추적(predict.VideoDetector) → 연관(logic.associate) → 판정(logic.ViolationJudge).
   프레임별 박스와 '그 시점에 확정된 킥보드 ID'만 기억하고 이미지는 버린다(긴 영상에서도 메모리가 늘지 않게).
2. 2차: 위반 이벤트마다 캡처 1장과 하이라이트 클립(위반 구간 앞뒤 여유 포함)을 저장한다.
   클립에서는 위반 킥보드를 위반 구간 내내 빨강으로 따라가며 그린다. 선택하면 전체 결과 영상도 만든다.
3. outputs/events.json에 대시보드(app/events.py) 형식으로 이벤트를 쓴다. 같은 영상의 이전 결과는 바꿔 쓴다.

개인정보: 캡처·클립·결과 영상 모두 render.render_frame을 거치므로 모든 사람 머리 모자이크 → 박스 순서다.
판정 임계값은 configs/logic.yaml, 탐지 설정은 configs/train_predict*.yaml, 클립 설정은 configs/train_pipeline.yaml.

사용 예:
    python -m src.train.pipeline --weights runs/train/<실행>/weights/best.pt --video demo.mp4 \
        --camera cam-01 --start-time 2025-09-03T07:40:50+09:00 --save-video
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from src.logic.association import PERSON, Box, Detection, RiderAssociation, associate
from src.logic.config import LogicConfig, load_logic_config
from src.logic.violation import ViolationEvent, ViolationJudge
from src.train.predict import PredictError, VideoDetector, iter_video, load_predict_config, read_frames, read_video_info
from src.utils.render import RenderConfig, load_render_config, render_frame, save_snapshot, snapshot_association

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "train_pipeline.yaml"
LOCAL_TZ = datetime.now().astimezone().tzinfo


@dataclass(frozen=True)
class ClipConfig:
    """하이라이트 클립 설정."""

    pre_sec: float
    post_sec: float
    fourcc: str
    ext: str
    max_width: int


@dataclass(frozen=True)
class PipelineConfig:
    """결과 묶음 설정 (configs/train_pipeline.yaml)."""

    output_dir: Path
    camera_id: str
    clip: ClipConfig


def load_pipeline_config(path: Path | str = DEFAULT_CONFIG) -> PipelineConfig:
    """YAML 설정을 읽는다. 키가 빠지면 KeyError. output_dir가 상대 경로면 저장소 루트 기준이다."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    clip = raw["clip"]
    if len(str(clip["fourcc"])) != 4:
        raise ValueError(f"fourcc는 4글자여야 합니다: {clip['fourcc']}")
    out = Path(raw["output_dir"])
    return PipelineConfig(
        output_dir=out if out.is_absolute() else ROOT / out,
        camera_id=str(raw["camera_id"]),
        clip=ClipConfig(float(clip["pre_sec"]), float(clip["post_sec"]), str(clip["fourcc"]), str(clip["ext"]),
                        int(clip["max_width"])),
    )


@dataclass(frozen=True)
class FrameRecord:
    """1차 처리에서 프레임 하나에 대해 기억하는 것(이미지 제외)."""

    associations: tuple[RiderAssociation, ...]
    person_boxes: tuple[Box, ...]   # 모자이크 대상: conf와 관계없이 탐지된 모든 사람
    confirmed: frozenset[int]       # 이 프레임 시점에 위반이 확정되어 열려 있던 킥보드 ID


def analyze(
    frames: Iterable[tuple[int, Sequence[Detection]]], cfg: LogicConfig, fps: float
) -> tuple[list[FrameRecord], list[ViolationEvent]]:
    """프레임별 탐지 결과를 연관·판정한다. frames는 0부터 빠짐없이 이어진 순서여야 한다.

    돌려주는 값: (프레임 번호 순 기록, 시작 프레임 순 위반 이벤트)
    """
    judge = ViolationJudge(cfg, fps)
    records: list[FrameRecord] = []
    events: list[ViolationEvent] = []
    for idx, dets in frames:
        if idx != len(records):
            raise ValueError(f"프레임 번호가 이어지지 않습니다: {len(records)} 다음에 {idx}")
        assocs = associate(dets, cfg, idx)
        events.extend(judge.update(idx, assocs))
        records.append(FrameRecord(
            tuple(assocs), tuple(d.box for d in dets if d.cls == PERSON), frozenset(judge.confirmed_ids())
        ))
    events.extend(judge.flush())
    return records, sorted(events, key=lambda e: (e.start_frame, e.kickboard_id))


def clip_range(event: ViolationEvent, fps: float, n_frames: int, cfg: ClipConfig) -> tuple[int, int]:
    """하이라이트 클립의 (첫 프레임, 마지막 프레임). 위반 구간 앞뒤로 여유를 두고 영상 범위 안으로 자른다."""
    start = max(0, event.start_frame - round(cfg.pre_sec * fps))
    end = min(n_frames - 1, event.end_frame + round(cfg.post_sec * fps))
    return start, max(start, end)


def highlight_ids(record: FrameRecord, event: ViolationEvent, frame_idx: int) -> set[int]:
    """클립 프레임에서 빨강으로 그릴 킥보드: 그 시점에 확정된 킥보드 + 위반 구간 안이면 이 이벤트의 킥보드."""
    ids = set(record.confirmed)
    if event.start_frame <= frame_idx <= event.end_frame:
        ids.add(event.kickboard_id)
    return ids


def fit_width(image: np.ndarray, max_width: int) -> np.ndarray:
    """가로가 max_width보다 크면 비율을 유지해 줄인다."""
    h, w = image.shape[:2]
    if max_width <= 0 or w <= max_width:
        return image
    return cv2.resize(image, (max_width, round(h * max_width / w)), interpolation=cv2.INTER_AREA)


class _Writer:
    """처음 프레임이 들어올 때 크기를 정해 여는 VideoWriter."""

    def __init__(self, path: Path, fps: float, cfg: ClipConfig) -> None:
        self.path, self.fps, self.cfg = path, fps, cfg
        self._w: cv2.VideoWriter | None = None

    def write(self, image: np.ndarray) -> None:
        image = fit_width(image, self.cfg.max_width)
        if self._w is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            h, w = image.shape[:2]
            self._w = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*self.cfg.fourcc), self.fps, (w, h))
            if not self._w.isOpened():
                raise RuntimeError(f"영상을 쓸 수 없습니다(코덱 {self.cfg.fourcc}): {self.path}")
        self._w.write(image)

    def close(self) -> None:
        if self._w is not None:
            self._w.release()
            self._w = None


@dataclass(frozen=True)
class EventFiles:
    """이벤트 하나의 결과 파일(output_dir 기준 상대 경로)."""

    snapshot: str
    clip: str
    clip_start_frame: int
    clip_end_frame: int


def render_outputs(
    frames: Iterable[tuple[int, np.ndarray]],
    records: Sequence[FrameRecord],
    events: Sequence[ViolationEvent],
    event_ids: Sequence[str],
    fps: float,
    out_dir: Path,
    clip_cfg: ClipConfig,
    render_cfg: RenderConfig,
    full_video: Path | None = None,
) -> list[EventFiles]:
    """2차 처리: 영상을 다시 읽으며 이벤트별 캡처·클립과 (선택) 전체 결과 영상을 저장한다."""
    ranges = [clip_range(ev, fps, len(records), clip_cfg) for ev in events]
    files = [
        EventFiles(f"snapshots/{eid}.jpg", f"clips/{eid}{clip_cfg.ext}", s, e)
        for eid, (s, e) in zip(event_ids, ranges)
    ]
    writers = [_Writer(out_dir / f.clip, fps, clip_cfg) for f in files]
    full = _Writer(full_video, fps, clip_cfg) if full_video else None
    try:
        for idx, image in frames:
            if idx >= len(records):
                break
            rec = records[idx]
            for ev, f, w in zip(events, files, writers):
                if idx == ev.snapshot_frame:
                    save_snapshot(image, snapshot_association(ev), rec.person_boxes, render_cfg, out_dir / f.snapshot)
                if f.clip_start_frame <= idx <= f.clip_end_frame:
                    w.write(render_frame(image, rec.associations, rec.person_boxes, highlight_ids(rec, ev, idx), render_cfg))
                if idx == f.clip_end_frame:
                    w.close()
            if full is not None:
                full.write(render_frame(image, rec.associations, rec.person_boxes, set(rec.confirmed), render_cfg))
    finally:
        for w in writers:
            w.close()
        if full is not None:
            full.close()
    return files


def event_record(
    event: ViolationEvent,
    event_id: str,
    files: EventFiles,
    fps: float,
    video_name: str,
    camera_id: str,
    start_time: datetime,
    time_source: str,
) -> dict[str, Any]:
    """대시보드(app/events.py) 형식의 이벤트 dict. scooter_number는 대여 조회가 생기기 전까지 비워 둔다."""
    d = event.to_dict(fps)
    return {
        "event_id": event_id,
        **d,
        "occurred_at": (start_time + timedelta(seconds=d["start_sec"])).isoformat(timespec="seconds"),
        "time_source": time_source,
        "camera_id": camera_id,
        "video": video_name,
        "scooter_number": None,
        "snapshot": files.snapshot,
        "clip": files.clip,
        "clip_start_frame": files.clip_start_frame,
        "clip_end_frame": files.clip_end_frame,
        "status": "unreviewed",
    }


def merge_events(existing: Sequence[dict[str, Any]], new: Sequence[dict[str, Any]], video_name: str) -> list[dict[str, Any]]:
    """기존 이벤트에서 같은 영상의 결과를 빼고 새 결과를 더한다(같은 영상을 다시 돌려도 중복되지 않게)."""
    kept = [e for e in existing if e.get("video") != video_name]
    return sorted([*kept, *new], key=lambda e: (e["occurred_at"], e["event_id"]))


def write_events(path: Path, new: Sequence[dict[str, Any]], video_name: str) -> list[dict[str, Any]]:
    """events.json에 합쳐 쓴다. 파일이 없으면 새로 만든다."""
    existing: list[dict[str, Any]] = []
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        existing = data.get("events", []) if isinstance(data, dict) else data
    merged = merge_events(existing, new, video_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"note": "src/train/pipeline.py가 만든 실제 판정 결과", "is_mock": False, "events": merged}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return merged


def parse_start_time(text: str | None) -> tuple[datetime, str]:
    """영상 시작 시각. 주어지면 'configured', 없으면 지금 시각을 쓰고 'demo'로 표시한다(시각을 지어내지 않는다)."""
    if text:
        t = datetime.fromisoformat(text)
        return (t if t.tzinfo else t.replace(tzinfo=LOCAL_TZ)), "configured"
    return datetime.now(LOCAL_TZ).replace(microsecond=0), "demo"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="영상 → 다중 탑승 이벤트·캡처·하이라이트 클립 → outputs/events.json")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--predict-config", type=Path, default=ROOT / "configs" / "train_predict.yaml")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--camera", help="카메라 id (기본: 설정의 camera_id)")
    p.add_argument("--start-time", help="영상 시작 시각 ISO 형식, 예: 2025-09-03T07:40:50+09:00. 없으면 시연용 현재 시각")
    p.add_argument("--save-video", action="store_true", help="박스를 그린 전체 결과 영상도 저장")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_pipeline_config(args.config)
    logic_cfg, render_cfg = load_logic_config(), load_render_config()
    try:
        info = read_video_info(args.video)
        detector = VideoDetector(args.weights, load_predict_config(args.predict_config))
    except PredictError as exc:
        raise SystemExit(str(exc)) from exc
    camera = args.camera or cfg.camera_id
    start_time, time_source = parse_start_time(args.start_time)
    stem = args.video.stem

    def _pass1() -> Iterable[tuple[int, list[Detection]]]:
        for f in iter_video(args.video, detector):
            if f.frame_idx % 300 == 0:
                print(f"[pipeline] 탐지 {f.frame_idx}프레임")
            yield f.frame_idx, f.detections

    records, events = analyze(_pass1(), logic_cfg, info.fps)
    ids = [f"{stem}-{i + 1:03d}" for i in range(len(events))]
    full = cfg.output_dir / "videos" / f"{stem}{cfg.clip.ext}" if args.save_video else None
    files = render_outputs(read_frames(args.video), records, events, ids, info.fps, cfg.output_dir, cfg.clip,
                           render_cfg, full)
    new = [event_record(ev, eid, f, info.fps, args.video.name, camera, start_time, time_source)
           for ev, eid, f in zip(events, ids, files)]
    merged = write_events(cfg.output_dir / "events.json", new, args.video.name)
    print(f"[pipeline] 프레임 {len(records)}개, 위반 이벤트 {len(new)}건 → {cfg.output_dir / 'events.json'} (전체 {len(merged)}건)")
    if full:
        print(f"[pipeline] 결과 영상 → {full}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
