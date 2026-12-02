"""추적 후처리: 끊긴 추적 ID 잇기.

ByteTrack은 킥보드가 가려지거나 탐지가 잠깐 빠지면 같은 킥보드에 새 ID를 준다. 그러면 판정이 한 킥보드를
두 이벤트로 나누거나(중복), 짧은 조각만 보고 후보에서 빠뜨린다. 이 모듈은 추적이 끝난 뒤 ID 조각들을 보고
'앞 조각이 끝난 곳 가까이에서 곧바로 시작한 뒤 조각'을 같은 킥보드로 이어 붙인다.

잇는 조건 (모두 configs/logic.yaml의 stitch 절에서 읽는다):
- 시간: 앞 조각의 마지막 프레임 뒤에 뒤 조각이 시작하고, 그 사이가 max_gap_sec 이하. 시간이 겹치는 두 조각은
  같은 화면에 동시에 있었으므로 다른 킥보드로 본다.
- 위치: 앞 조각 마지막 박스 중심과 뒤 조각 첫 박스 중심의 거리가 (두 박스 평균 너비 × max_dist_ratio) 이하.
  원근 때문에 먼 킥보드는 작게 움직이므로 픽셀 고정값 대신 박스 너비 비율을 쓴다(정차 판정과 같은 이유).
- 크기: 두 박스 너비의 비(큰 쪽 / 작은 쪽)가 max_size_ratio 이하.
후보가 여럿이면 시간 간격이 짧은 쪽, 같으면 거리가 가까운 쪽, 같으면 ID가 작은 쪽. 조각 하나는 앞뒤로 한 번씩만 이어진다.

모델 없이 동작하는 순수 함수다. 박스 형식은 (x1, y1, x2, y2) 픽셀 좌표.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

from src.logic.association import KICKBOARD, Box, Detection
from src.logic.box_utils import box_center
from src.logic.config import DEFAULT_PATH


@dataclass(frozen=True)
class StitchConfig:
    """추적 잇기 임계값 (configs/logic.yaml의 stitch 절)."""

    max_gap_sec: float
    max_dist_ratio: float
    max_size_ratio: float


def load_stitch_config(path: Path | str = DEFAULT_PATH) -> StitchConfig:
    """configs/logic.yaml의 stitch 절을 읽는다. 절이나 키가 없으면 KeyError."""
    with open(path, encoding="utf-8") as f:
        raw = (yaml.safe_load(f) or {}).get("stitch")
    if not isinstance(raw, dict):
        raise KeyError("configs/logic.yaml에 stitch 절이 없습니다")
    keys = ("max_gap_sec", "max_dist_ratio", "max_size_ratio")
    missing = [k for k in keys if k not in raw]
    if missing:
        raise KeyError(f"configs/logic.yaml stitch 절에 없는 키: {missing}")
    return StitchConfig(**{k: float(raw[k]) for k in keys})


@dataclass(frozen=True)
class TrackSegment:
    """추적 ID 하나가 화면에 있었던 구간과 처음·마지막 박스."""

    track_id: int
    start_frame: int
    end_frame: int
    first_box: Box
    last_box: Box


def segments_from_frames(frames: Iterable[tuple[int, Sequence[Detection]]], cls: str = KICKBOARD) -> list[TrackSegment]:
    """(frame_idx, 탐지 목록)들에서 cls 클래스의 추적 ID별 구간을 모은다. track_id가 없는 탐지는 건너뛴다.

    frames는 frame_idx 오름차순이어야 한다. 결과는 start_frame, track_id 순.
    """
    seen: dict[int, list] = {}
    for idx, dets in frames:
        for d in dets:
            if d.cls != cls or d.track_id is None:
                continue
            s = seen.get(d.track_id)
            if s is None:
                seen[d.track_id] = [idx, idx, d.box, d.box]
            else:
                s[1], s[3] = idx, d.box
    segs = [TrackSegment(t, s[0], s[1], s[2], s[3]) for t, s in seen.items()]
    return sorted(segs, key=lambda s: (s.start_frame, s.track_id))


def _width(b: Box) -> float:
    return max(b[2] - b[0], 0.0)


def _link_cost(prev: TrackSegment, nxt: TrackSegment, cfg: StitchConfig, fps: float) -> tuple[int, float] | None:
    """prev 뒤에 nxt를 이을 수 있으면 (간격 프레임, 거리), 없으면 None."""
    gap = nxt.start_frame - prev.end_frame
    if gap <= 0 or gap > cfg.max_gap_sec * fps:
        return None
    w1, w2 = _width(prev.last_box), _width(nxt.first_box)
    if w1 <= 0 or w2 <= 0 or max(w1, w2) / min(w1, w2) > cfg.max_size_ratio:
        return None
    (x1, y1), (x2, y2) = box_center(prev.last_box), box_center(nxt.first_box)
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist > (w1 + w2) / 2 * cfg.max_dist_ratio:
        return None
    return gap, dist


def stitch_tracks(segments: Sequence[TrackSegment], cfg: StitchConfig, fps: float) -> dict[int, int]:
    """끊긴 추적 조각을 이어 {원래 track_id: 대표 track_id}를 돌려준다. 대표는 이어진 조각 중 가장 먼저 시작한 조각의 ID.

    이어지지 않은 조각은 자기 자신을 대표로 가진다. fps가 0 이하면 ValueError.
    """
    if fps <= 0:
        raise ValueError(f"fps는 0보다 커야 합니다: {fps}")
    order = sorted(segments, key=lambda s: (s.start_frame, s.track_id))
    root = {s.track_id: s.track_id for s in order}
    tails: dict[int, TrackSegment] = {}  # 대표 ID → 그 사슬의 마지막 조각 (아직 뒤가 비어 있음)
    for seg in order:
        best: tuple[tuple[int, float, int], int] | None = None
        for rid, tail in tails.items():
            cost = _link_cost(tail, seg, cfg, fps)
            if cost is not None:
                key = (cost[0], cost[1], tail.track_id)
                if best is None or key < best[0]:
                    best = (key, rid)
        if best is None:
            tails[seg.track_id] = seg
        else:
            rid = best[1]
            root[seg.track_id] = rid
            tails[rid] = seg
    return root


def relabel(dets: Sequence[Detection], mapping: dict[int, int]) -> list[Detection]:
    """탐지의 track_id를 stitch_tracks 결과의 대표 ID로 바꾼 새 목록. 매핑에 없는 ID와 None은 그대로 둔다."""
    return [replace(d, track_id=mapping.get(d.track_id, d.track_id)) if d.track_id is not None else d for d in dets]
