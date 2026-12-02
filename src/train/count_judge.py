"""추적 단위 인원 분류 판정(파이프라인 v2)의 순수 함수.

1. 프레임별 탐지·추적 결과를 킥보드 추적 ID별 관측(TrackObs)으로 모은다(연관은 src/logic.associate 그대로).
2. 탑승자가 있고 움직인 추적만 후보(초록)로 본다.
3. 후보마다 추적 구간을 k등분해 구간별로 가장 잘 보이는 프레임을 대표 프레임으로 고른다.
4. 대표 프레임 ROI를 인원 분류 모델(1명/2명 이상)에 넣고, '2명 이상' 확률이 threshold 이상인 프레임이
   min_votes장 이상이면 다중 탑승 의심(빨강)으로 확정한다. 확정 시점은 그 표가 채워진 대표 프레임이다.
모델 호출은 여기서 하지 않는다(가짜 확률로 테스트할 수 있게).
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from src.logic.association import PERSON, Box, Detection, RiderAssociation, associate
from src.logic.config import LogicConfig
from src.train.rider_count_data import rider_roi


@dataclass(frozen=True)
class TrackObs:
    """킥보드 추적 ID 하나의 한 프레임 관측."""

    frame_idx: int
    kickboard_box: Box
    rider_boxes: tuple[Box, ...]
    conf: float


@dataclass(frozen=True)
class FrameInfo:
    """프레임 하나에서 화면 그리기에 필요한 것(이미지 제외)."""

    associations: tuple[RiderAssociation, ...]
    person_boxes: tuple[Box, ...]


@dataclass(frozen=True)
class TrackDecision:
    """후보 추적 하나의 판정 결과."""

    track_id: int
    start_frame: int
    end_frame: int
    frames: tuple[int, ...]        # 대표 프레임 번호(시간 순)
    probs: tuple[float, ...]       # 대표 프레임별 '2명 이상' 확률
    suspect: bool
    decision_frame: int | None     # 빨강으로 바뀌는 프레임(의심일 때)

    @property
    def max_prob(self) -> float:
        return max(self.probs, default=0.0)


def collect(frames: Iterable[tuple[int, Sequence[Detection]]], cfg: LogicConfig
            ) -> tuple[list[FrameInfo], dict[int, list[TrackObs]]]:
    """프레임별 연관 결과와 킥보드 추적 ID별 관측. frames는 0부터 이어진 순서여야 한다."""
    infos: list[FrameInfo] = []
    tracks: dict[int, list[TrackObs]] = defaultdict(list)
    for idx, dets in frames:
        if idx != len(infos):
            raise ValueError(f"프레임 번호가 이어지지 않습니다: {len(infos)} 다음에 {idx}")
        assocs = associate(dets, cfg, idx)
        conf = {d.track_id: d.conf for d in dets if d.cls != PERSON and d.track_id is not None}
        for a in assocs:
            if a.kickboard_id is not None:
                tracks[a.kickboard_id].append(TrackObs(idx, a.kickboard_box, tuple(a.rider_boxes), conf.get(a.kickboard_id, 0.0)))
        infos.append(FrameInfo(tuple(assocs), tuple(d.box for d in dets if d.cls == PERSON)))
    return infos, dict(tracks)


def _center(b: Box) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def is_candidate(obs: Sequence[TrackObs], min_rider_frames: int, min_move_ratio: float) -> bool:
    """탑승자가 붙은 프레임이 충분하고, 추적 동안 킥보드가 움직였는지(정차 제외, 고정 카메라 전제)."""
    ridden = [o for o in obs if o.rider_boxes]
    if len(ridden) < min_rider_frames:
        return False
    (x0, y0), (x1, y1) = _center(ridden[0].kickboard_box), _center(ridden[-1].kickboard_box)
    mean_w = sum(o.kickboard_box[2] - o.kickboard_box[0] for o in ridden) / len(ridden)
    return math.hypot(x1 - x0, y1 - y0) >= min_move_ratio * mean_w


def frame_score(o: TrackObs, width: int, height: int, edge_px: float = 4.0) -> float:
    """대표 프레임 점수: 신뢰도 × ROI 크기 × (가장자리에 잘리지 않음) × (사람 박스가 여럿이면 가산)."""
    roi = rider_roi(o.kickboard_box, o.rider_boxes)
    area = max(0.0, roi[2] - roi[0]) * max(0.0, roi[3] - roi[1])
    cut = roi[0] <= edge_px or roi[1] <= edge_px or roi[2] >= width - edge_px or roi[3] >= height - edge_px
    return o.conf * math.sqrt(area) * (0.3 if cut else 1.0) * (1.0 + 0.15 * (len(o.rider_boxes) - 1))


def select_frames(obs: Sequence[TrackObs], k: int, width: int, height: int) -> list[TrackObs]:
    """탑승자가 붙은 관측을 시간 순으로 k등분해 구간마다 점수가 가장 높은 관측 하나(시간 순)."""
    ridden = [o for o in obs if o.rider_boxes]
    if not ridden:
        return []
    k = max(1, min(k, len(ridden)))
    out = []
    for i in range(k):
        chunk = ridden[i * len(ridden) // k:(i + 1) * len(ridden) // k]
        if chunk:
            out.append(max(chunk, key=lambda o: frame_score(o, width, height)))
    return out


def decide(frames: Sequence[int], probs: Sequence[float], threshold: float, min_votes: int) -> tuple[bool, int | None]:
    """'2명 이상' 확률이 threshold 이상인 대표 프레임이 min_votes장 이상이면 의심. 확정 시점은 그 표가 채워진 프레임."""
    votes = 0
    for f, p in sorted(zip(frames, probs)):
        if p >= threshold:
            votes += 1
            if votes >= min_votes:
                return True, f
    return False, None


def judge_track(track_id: int, obs: Sequence[TrackObs], chosen: Sequence[TrackObs], probs: Sequence[float],
                threshold: float, min_votes: int) -> TrackDecision:
    frames = tuple(o.frame_idx for o in chosen)
    suspect, at = decide(frames, probs, threshold, min_votes)
    return TrackDecision(track_id, obs[0].frame_idx, obs[-1].frame_idx, frames, tuple(probs), suspect, at)
