"""검출 시각·카메라 위치로 그 근처를 지난 킥보드(대여 기록)를 조회한다.

영상에서 번호나 사람을 알아내는 것이 아니라, 대여 기록의 GPS 위치를 시각과 거리로 맞춘다.
결과: matched(1건) / ambiguous(여러 건, 하나로 정하지 않음) / not_found.
대여 기록 파일 형식(app/sample_data/rentals.json):
    [{"scooter_number": "...", "user_id": "...", "positions": [{"at": ISO 시각, "lat": .., "lon": ..}, ...]}]
조회는 find_rentals 한 함수 뒤에 두어 실제 운영사 API로 바꿀 수 있게 한다.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from app.events import haversine_m


@dataclass(frozen=True)
class RentalHit:
    scooter_number: str
    user_id: str
    distance_m: float
    time_diff_sec: float


def load_rentals(path: Path | str) -> list[dict]:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []


def find_rentals(rentals: list[dict], occurred_at: datetime, lat: float, lon: float, max_distance_m: float = 60.0,
                 max_time_sec: float = 20.0) -> tuple[str, list[RentalHit]]:
    """허용 거리·시간 안에 있었던 대여 건. 킥보드마다 가장 가까운 기록 하나만 쓴다."""
    hits = []
    for r in rentals:
        best = None
        for p in r.get("positions", []):
            dt = abs((datetime.fromisoformat(p["at"]) - occurred_at).total_seconds())
            d = haversine_m(lat, lon, float(p["lat"]), float(p["lon"]))
            if dt <= max_time_sec and d <= max_distance_m and (best is None or (d, dt) < (best[0], best[1])):
                best = (d, dt)
        if best:
            hits.append(RentalHit(r["scooter_number"], r["user_id"], round(best[0], 1), round(best[1], 1)))
    hits.sort(key=lambda h: (h.distance_m, h.time_diff_sec))
    return ("matched" if len(hits) == 1 else "ambiguous" if hits else "not_found"), hits
