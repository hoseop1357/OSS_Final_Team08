"""운영자 확인 결과(위반 확인 / 오탐 / 미확인) 저장.

판정 결과(events.json)는 고치지 않고, 운영자가 누른 상태만 outputs/reviews.json에 따로 남긴다.
화면은 이벤트를 읽은 뒤 apply_reviews로 상태를 덮어쓴다. 오탐으로 표시한 이벤트는 다음 학습·오탐 분석용 목록이 된다.
"""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from app.events import FALSE_POSITIVE, Event

STATUSES = ("unreviewed", "confirmed", FALSE_POSITIVE)


def load_reviews(path: Path | str) -> dict[str, str]:
    """{event_id: status}. 파일이 없으면 빈 dict."""
    path = Path(path)
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: v["status"] for k, v in data.items() if v.get("status") in STATUSES}


def load_review_notes(path: Path | str) -> dict[str, str]:
    """{event_id: 운영자가 적은 판정 사유}. 사유가 빈 이벤트는 넣지 않는다."""
    path = Path(path)
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: v["note"].strip() for k, v in data.items() if str(v.get("note", "")).strip()}


def save_review(path: Path | str, event_id: str, status: str, note: str | None = None) -> None:
    """한 이벤트의 상태를 저장한다(시각 함께 기록). note가 None이면 이전에 적은 사유를 그대로 둔다."""
    if status not in STATUSES:
        raise ValueError(f"알 수 없는 상태: {status}")
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    old_note = (data.get(event_id) or {}).get("note", "")
    data[event_id] = {"status": status, "note": (old_note if note is None else note.strip()),
                      "reviewed_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def apply_reviews(events: list[Event], reviews: dict[str, str], notes: dict[str, str] | None = None) -> list[Event]:
    """저장된 운영자 상태(와 판정 사유)로 덮어쓴 새 목록."""
    notes = notes or {}
    out = []
    for e in events:
        if e.event_id in reviews:
            e = replace(e, status=reviews[e.event_id])
        if e.event_id in notes:
            e = replace(e, review_note=notes[e.event_id])
        out.append(e)
    return out
