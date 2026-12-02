"""모의 대여 기록 만들기(실제 운영사 데이터가 없는 동안). 검출 이벤트마다 그 시각·카메라 근처를 지난 킥보드 기록을 만든다.

- 이벤트마다 1대는 검출 시각 전후로 카메라 앞을 지나간다(대부분 matched).
- 일부 이벤트에는 근처를 같이 지난 킥보드를 1대 더 만든다(ambiguous: 화면은 하나로 정하지 않는다).
- 관계없는 대여 기록도 섞는다. 같은 이벤트는 항상 같은 번호·ID가 나오도록 event_id로 난수를 고정한다.
일련번호·이용자 ID는 실제 형식을 흉내 낸 가짜 값이며 실제 사람과 관계없다.

사용: python -m app.mock_rentals   (outputs/events.json → outputs/rentals.json)
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from app.events import load_cameras, load_events

ROOT = Path(__file__).resolve().parents[1]
M_PER_DEG_LAT = 111_000.0


def _rng(key: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha1(key.encode()).hexdigest()[:12], 16))


def _ids(rng: np.random.Generator) -> tuple[str, str]:
    return f"SJ-{int(rng.integers(10, 99))}-{int(rng.integers(10000, 99999))}", f"u_{rng.bytes(4).hex()}"


def _pass_by(rng: np.random.Generator, at: datetime, lat: float, lon: float, offset_m: float, dt_sec: float) -> list[dict]:
    """at+dt_sec에 카메라에서 offset_m 떨어진 지점을 지나는 직선 이동 기록(5초 간격, ±40초)."""
    ang = rng.uniform(0, 2 * math.pi)
    speed = rng.uniform(3.0, 5.5)  # m/s
    m_lon = M_PER_DEG_LAT * math.cos(math.radians(lat))
    pts = []
    for s in range(-40, 41, 5):
        d = speed * s
        dx, dy = d * math.cos(ang) + offset_m * math.cos(ang + math.pi / 2), d * math.sin(ang) + offset_m * math.sin(ang + math.pi / 2)
        pts.append({"at": (at + timedelta(seconds=dt_sec + s)).isoformat(timespec="seconds"),
                    "lat": round(lat + dy / M_PER_DEG_LAT, 6), "lon": round(lon + dx / m_lon, 6)})
    return pts


def build(events_path: Path, cameras_path: Path, n_noise: int = 30) -> list[dict]:
    cams = {c.id: c for c in load_cameras(cameras_path)}
    events = load_events(events_path) if events_path.is_file() else []
    out = []
    for e in events:
        cam = cams.get(e.camera_id)
        if cam is None:
            continue
        rng = _rng(e.event_id)
        sn, uid = _ids(rng)
        out.append({"scooter_number": sn, "user_id": uid,
                    "positions": _pass_by(rng, e.occurred_at, cam.lat, cam.lon, rng.uniform(0, 8), rng.uniform(-3, 3))})
        if rng.random() < 0.25:
            sn2, uid2 = _ids(rng)
            out.append({"scooter_number": sn2, "user_id": uid2,
                        "positions": _pass_by(rng, e.occurred_at, cam.lat, cam.lon, rng.uniform(15, 40), rng.uniform(-12, 12))})
    rng = _rng("noise")
    base = datetime.now().astimezone().replace(hour=6, minute=0, second=0, microsecond=0)
    ids = list(cams)
    for _ in range(n_noise):
        cam = cams[ids[int(rng.integers(len(ids)))]]
        sn, uid = _ids(rng)
        at = base + timedelta(minutes=float(rng.uniform(0, 16 * 60)))
        out.append({"scooter_number": sn, "user_id": uid,
                    "positions": _pass_by(rng, at, cam.lat + rng.uniform(-0.01, 0.01), cam.lon + rng.uniform(-0.01, 0.01), 0, 0)})
    return out


def write(events_path: Path = ROOT / "outputs" / "events.json", cameras_path: Path = ROOT / "app" / "config" / "cameras.yaml",
          out_path: Path = ROOT / "outputs" / "rentals.json") -> int:
    data = build(events_path, cameras_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return len(data)


if __name__ == "__main__":
    print(f"대여 기록 {write()}건 → outputs/rentals.json")
