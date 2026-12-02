"""대시보드 데이터: 카메라(가상 계약 지점)와 위반 이벤트 읽기, 날짜별 집계. 화면 코드와 분리한 순수 함수다.

이벤트 JSON은 판정 결과(src/logic/violation.py의 ViolationEvent.to_dict)에 카메라·시각 정보를 붙인 형식이다.
- kickboard_track_id: 영상 추적 번호(판정 로직의 킥보드 ID)
- scooter_number: 대여 킥보드 번호. 지금은 모의 번호만 쓴다(실제 운영사 데이터 없음).
- status: unreviewed(미확인) / confirmed(위반 확인) / false_positive(오탐). 오탐은 집계와 지도 활성화에서 뺀다.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, tzinfo
from pathlib import Path
from typing import Any, Optional

import yaml

FALSE_POSITIVE = "false_positive"
STATUS_LABELS = {"unreviewed": "미확인", "confirmed": "위반 확인", FALSE_POSITIVE: "오탐"}
_EARTH_RADIUS_M = 6_371_000.0


@dataclass(frozen=True)
class Camera:
    """지도에 표시할 카메라(가상 계약 지점) 하나."""

    id: str
    name: str
    lat: float
    lon: float
    location_source: str = "default"
    place: str = ""  # 화면에 보이는 위치 이름(교차로 등). 없으면 좌표만 보인다

    @property
    def is_default_location(self) -> bool:
        return self.location_source != "configured"


@dataclass(frozen=True)
class Event:
    """대시보드에 표시할 위반 이벤트 하나."""

    event_id: str
    occurred_at: datetime
    camera_id: str
    kickboard_track_id: Optional[int]
    scooter_number: Optional[str]
    rider_count: int
    confidence: float
    status: str
    snapshot: Optional[str]
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)
    review_note: str = ""  # 운영자가 위반 확인·오탐을 누를 때 적은 사유(outputs/reviews.json)

    @property
    def counted(self) -> bool:
        """집계·지도 활성화에 넣는지(오탐은 뺀다)."""
        return self.status != FALSE_POSITIVE

    @property
    def status_label(self) -> str:
        return STATUS_LABELS.get(self.status, self.status)

    # --- 형식 v2(추적 단위 인원 분류 판정)의 선택 항목. 없으면 기존 샘플처럼 비어 있다. ---
    @property
    def evidence(self) -> list[dict[str, Any]]:
        """대표 프레임 목록: [{"image": 경로, "frame_idx": int, "prob": float}, ...]"""
        return list(self.raw.get("evidence") or [])

    @property
    def seg_image(self) -> Optional[str]:
        """사람별로 색을 나눈 segmentation 근거 이미지 경로."""
        return self.raw.get("seg_image")

    @property
    def judge(self) -> dict[str, Any]:
        """판정 정보: {"method", "model", "prob", "threshold"}. 기존 형식이면 빈 dict."""
        return dict(self.raw.get("judge") or {})

    @property
    def track_span(self) -> Optional[tuple[float, float]]:
        """영상 안에서 이 킥보드가 추적된 구간(초). 없으면 None."""
        t = self.raw.get("track") or {}
        return (float(t["start_sec"]), float(t["end_sec"])) if {"start_sec", "end_sec"} <= t.keys() else None

    @property
    def video(self) -> Optional[str]:
        """이벤트가 나온 원본 영상 이름(추적 영상 탭과 연결)."""
        return self.raw.get("video")


@dataclass(frozen=True)
class Track:
    """처리한 영상 하나의 추적 ID 하나. status: candidate(후보, 초록) / suspect(다중 탑승 의심, 빨강)."""

    track_id: int
    status: str
    max_prob: float
    start_sec: float
    end_sec: float
    event_id: Optional[str] = None


@dataclass(frozen=True)
class VideoTracks:
    """tracks.json 하나: 영상 메타와 추적 목록. 경로는 tracks.json 기준 상대 경로."""

    video: str
    camera_id: str
    fps: float
    annotated: Optional[str]
    tracks: list[Track]
    base_dir: Path = field(default=Path("."), compare=False)

    @property
    def n_suspect(self) -> int:
        return sum(1 for t in self.tracks if t.status == "suspect")


def load_tracks(path: Path | str) -> VideoTracks:
    """outputs/videos/<영상>/tracks.json을 읽는다."""
    path = Path(path)
    d = json.loads(path.read_text(encoding="utf-8"))
    tracks = [Track(int(t["track_id"]), str(t["status"]), float(t.get("max_prob", 0.0)), float(t["start_sec"]),
                    float(t["end_sec"]), t.get("event_id")) for t in d.get("tracks", [])]
    return VideoTracks(str(d["video"]), str(d["camera_id"]), float(d.get("fps", 30.0)), d.get("annotated"),
                       sorted(tracks, key=lambda t: t.start_sec), path.parent)


def find_tracks(videos_dir: Path | str) -> list[VideoTracks]:
    """videos_dir 아래의 모든 tracks.json."""
    return [load_tracks(p) for p in sorted(Path(videos_dir).glob("*/tracks.json"))]


def load_cameras(path: Path | str) -> list[Camera]:
    """cameras.yaml을 읽는다. 좌표가 빠진 카메라는 default_location을 쓰고 location_source를 default로 둔다."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    default = raw.get("default_location") or {}
    cameras = []
    for c in raw.get("cameras") or []:
        has_coord = "lat" in c and "lon" in c
        if not has_coord and not {"lat", "lon"} <= default.keys():
            raise KeyError(f"카메라 {c.get('id')}에 좌표가 없고 default_location도 없습니다")
        cameras.append(Camera(
            id=str(c["id"]),
            name=str(c.get("name", c["id"])),
            lat=float(c["lat"] if has_coord else default["lat"]),
            lon=float(c["lon"] if has_coord else default["lon"]),
            location_source=str(c.get("location_source", "configured")) if has_coord else "default",
            place=str(c.get("place", "")),
        ))
    return cameras


def load_events(path: Path | str) -> list[Event]:
    """이벤트 JSON을 읽는다. {"events": [...]} 또는 이벤트 리스트 형식을 받는다."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data.get("events", []) if isinstance(data, dict) else data
    return [
        Event(
            event_id=str(e["event_id"]),
            occurred_at=datetime.fromisoformat(e["occurred_at"]),
            camera_id=str(e["camera_id"]),
            kickboard_track_id=e.get("kickboard_track_id"),
            scooter_number=e.get("scooter_number"),
            rider_count=int(e["rider_count"]),
            confidence=float(e.get("confidence", 0.0)),
            status=str(e.get("status", "unreviewed")),
            snapshot=e.get("snapshot"),
            raw=e,
        )
        for e in items
    ]


def events_on(events: list[Event], day: date) -> list[Event]:
    """그날 일어난 집계 대상 이벤트(오탐 제외)를 시각 순으로."""
    return sorted((e for e in events if e.counted and e.occurred_at.date() == day), key=lambda e: e.occurred_at)


def daily_report(events: list[Event], day: date) -> dict[str, Any]:
    """리포트 숫자: 그날 건수, 그날까지 누적 건수, 그날 카메라별 건수, 그날 오탐 건수."""
    today = events_on(events, day)
    return {
        "day_total": len(today),
        "cumulative_total": sum(1 for e in events if e.counted and e.occurred_at.date() <= day),
        "by_camera": dict(Counter(e.camera_id for e in today)),
        "false_positives": sum(1 for e in events if not e.counted and e.occurred_at.date() == day),
    }


def active_camera_ids(events: list[Event], day: date) -> set[str]:
    """그날 다중 탑승이 확정된(오탐 제외) 이벤트가 있는 카메라. 지도에서 활성화(클릭 가능)할 대상이다."""
    return {e.camera_id for e in events_on(events, day)}


def events_for_camera(events: list[Event], camera_id: str, day: date) -> list[Event]:
    """그날 해당 카메라의 집계 대상 이벤트를 시각 순으로."""
    return [e for e in events_on(events, day) if e.camera_id == camera_id]


def _local(dt: datetime, tz: Optional[tzinfo]) -> datetime:
    """tz가 주어지면 그 시간대 시각으로(시간대 없는 시각은 tz 시각으로 본다). 없으면 그대로."""
    if tz is None:
        return dt
    return dt.astimezone(tz) if dt.tzinfo else dt.replace(tzinfo=tz)


def filter_events(
    events: list[Event], start: date, end: date,
    camera_ids: Optional[set[str]] = None, statuses: Optional[set[str]] = None, tz: Optional[tzinfo] = None,
) -> list[Event]:
    """기간(양 끝 포함)·카메라·상태로 거른 이벤트를 최신 순으로. camera_ids·statuses가 None이면 그 조건은 거르지 않는다."""
    return sorted(
        (e for e in events
         if start <= _local(e.occurred_at, tz).date() <= end
         and (camera_ids is None or e.camera_id in camera_ids)
         and (statuses is None or e.status in statuses)),
        key=lambda e: e.occurred_at, reverse=True,
    )


def hourly_counts(events: list[Event], day: date, tz: Optional[tzinfo] = None) -> list[int]:
    """그날 시간대(0~23시)별 집계 대상 건수(오탐 제외)."""
    counts = [0] * 24
    for e in events:
        t = _local(e.occurred_at, tz)
        if e.counted and t.date() == day:
            counts[t.hour] += 1
    return counts


def daily_counts(events: list[Event], start: date, end: date, tz: Optional[tzinfo] = None) -> dict[date, int]:
    """기간 안 날짜별 집계 대상 건수(오탐 제외). 이벤트가 없는 날도 0으로 넣는다."""
    days = {date.fromordinal(o): 0 for o in range(start.toordinal(), end.toordinal() + 1)}
    for e in events:
        d = _local(e.occurred_at, tz).date()
        if e.counted and d in days:
            days[d] += 1
    return days


def camera_ranking(events: list[Event], start: date, end: date, tz: Optional[tzinfo] = None) -> list[tuple[str, int]]:
    """기간 안 카메라별 집계 대상 건수(오탐 제외)를 많은 순으로. 건수가 같으면 카메라 id 순."""
    c = Counter(e.camera_id for e in events if e.counted and start <= _local(e.occurred_at, tz).date() <= end)
    return sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))


def status_counts(events: list[Event]) -> dict[str, int]:
    """상태별 건수(미확인·위반 확인·오탐 순서, 없는 상태도 0)."""
    c = Counter(e.status for e in events)
    return {s: c.get(s, 0) for s in STATUS_LABELS}


def latest_event_day(events: list[Event]) -> Optional[date]:
    """이벤트가 있는 가장 최근 날짜. 화면의 기본 날짜로 쓴다."""
    days = [e.occurred_at.date() for e in events if e.counted]
    return max(days) if days else None


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """두 좌표 사이 거리(미터)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * _EARTH_RADIUS_M * math.asin(math.sqrt(a))


def nearest_camera(cameras: list[Camera], lat: float, lon: float, max_distance_m: float) -> Optional[Camera]:
    """지도에서 클릭한 좌표와 가장 가까운 카메라. max_distance_m보다 멀면 None."""
    best = min(cameras, key=lambda c: haversine_m(lat, lon, c.lat, c.lon), default=None)
    if best is None or haversine_m(lat, lon, best.lat, best.lon) > max_distance_m:
        return None
    return best


def dong_of(camera: Camera) -> str:
    """카메라가 속한 동 이름. place의 첫 낱말이 '동'으로 끝나면 그 낱말, 아니면 '기타'."""
    first = camera.place.split()[0] if camera.place.strip() else ""
    return first if first.endswith("동") and len(first) > 1 else "기타"


@dataclass(frozen=True)
class DongGroup:
    """지도를 멀리서 볼 때 한 동의 카메라를 묶어 보여 주는 표시. 위치는 카메라 좌표의 평균."""

    name: str
    lat: float
    lon: float
    camera_ids: tuple[str, ...]


def group_by_dong(cameras: list[Camera]) -> list[DongGroup]:
    """카메라를 동별로 묶는다. 동 순서는 그 동 첫 카메라의 순서."""
    groups: dict[str, list[Camera]] = {}
    for c in cameras:
        groups.setdefault(dong_of(c), []).append(c)
    return [DongGroup(n, sum(c.lat for c in cs) / len(cs), sum(c.lon for c in cs) / len(cs), tuple(c.id for c in cs))
            for n, cs in groups.items()]


def dong_counts(events: list[Event], cameras: list[Camera]) -> dict[str, int]:
    """집계 대상 이벤트(오탐 제외)의 동별 건수, 많은 순(같으면 이름 순). 카메라를 모르는 이벤트는 '기타'."""
    dong = {c.id: dong_of(c) for c in cameras}
    c = Counter(dong.get(e.camera_id, "기타") for e in events if e.counted)
    return dict(sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))
