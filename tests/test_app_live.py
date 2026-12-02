"""운영자 판정 사유 저장·적용, 발생 시각 전 이벤트 숨기기(시연 재생의 실시간 표시)."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.events import load_events
from app.reviews import apply_reviews, load_review_notes, load_reviews, save_review

SAMPLE = Path("app/sample_data/events.json")


def test_save_review_keeps_note_and_status(tmp_path):
    p = tmp_path / "reviews.json"
    save_review(p, "e1", "confirmed", "  뒤에 한 명 더 서 있음 ")
    assert load_reviews(p) == {"e1": "confirmed"}
    assert load_review_notes(p) == {"e1": "뒤에 한 명 더 서 있음"}
    save_review(p, "e1", "false_positive")  # 사유를 안 주면 이전 사유 유지
    assert load_review_notes(p) == {"e1": "뒤에 한 명 더 서 있음"}
    save_review(p, "e1", "unreviewed", "")
    assert load_review_notes(p) == {}


def test_old_review_file_without_note_still_loads(tmp_path):
    p = tmp_path / "reviews.json"
    p.write_text(json.dumps({"e1": {"status": "confirmed", "reviewed_at": "2026-12-01T10:00:00+09:00"}}), encoding="utf-8")
    assert load_reviews(p) == {"e1": "confirmed"} and load_review_notes(p) == {}


def test_apply_reviews_sets_note():
    ev = load_events(SAMPLE)[:2]
    out = apply_reviews(ev, {ev[0].event_id: "confirmed"}, {ev[0].event_id: "사유"})
    assert out[0].status == "confirmed" and out[0].review_note == "사유"
    assert out[1].review_note == ""


def test_load_all_hides_future_events(tmp_path, monkeypatch):
    data = json.loads(SAMPLE.read_text(encoding="utf-8"))
    events = data if isinstance(data, list) else data["events"]
    future = (datetime.now(timezone.utc) + timedelta(hours=2)).isoformat(timespec="seconds")
    events[0]["occurred_at"] = future
    p = tmp_path / "events.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("KB_EVENTS_FILE", str(p))
    from app.common import load_all

    _, shown, _ = load_all()
    ids = {e.event_id for e in shown}
    assert events[0]["event_id"] not in ids
    assert len(shown) == len(events) - 1
