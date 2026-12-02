"""기록·통계 화면용 집계 함수(app/events.py)와 화면 실행 테스트. 가짜 이벤트만 쓴다."""
from datetime import date, timedelta, timezone
from pathlib import Path

import pytest

from app.events import camera_ranking, daily_counts, filter_events, hourly_counts, status_counts
from tests.test_app_events import ev, write_events

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_EVENTS = ROOT / "app" / "sample_data" / "events.json"
KST = timezone(timedelta(hours=9))
D24, D25 = date(2026, 11, 24), date(2026, 11, 25)

EVENTS = write_events([
    ev("a", "2026-11-24T10:00:00+09:00", "cam-01"),
    ev("b", "2026-11-25T09:00:00+09:00", "cam-01", status="confirmed"),
    ev("c", "2026-11-25T09:30:00+09:00", "cam-02"),
    ev("d", "2026-11-25T11:00:00+09:00", "cam-03", status="false_positive"),
    ev("e", "2026-11-25T23:30:00+00:00", "cam-02"),  # UTC 23:30 = 한국 시각 11-26 08:30
])


# --- filter_events ---

def test_filter_by_period_newest_first():
    assert [e.event_id for e in filter_events(EVENTS, D24, D25, tz=KST)] == ["d", "c", "b", "a"]
    # tz 없이는 이벤트에 적힌 시간대의 날짜를 그대로 쓴다(e는 UTC 11-25)
    assert [e.event_id for e in filter_events(EVENTS, D24, D25)] == ["e", "d", "c", "b", "a"]


def test_filter_by_camera_and_status():
    assert [e.event_id for e in filter_events(EVENTS, D24, D25, camera_ids={"cam-01"})] == ["b", "a"]
    assert [e.event_id for e in filter_events(EVENTS, D24, D25, statuses={"false_positive"})] == ["d"]
    assert filter_events(EVENTS, D24, D25, camera_ids={"cam-99"}) == []


def test_filter_empty_period_and_no_events():
    assert filter_events(EVENTS, date(2026, 11, 1), date(2026, 11, 2)) == []
    assert filter_events([], D24, D25) == []


def test_filter_uses_given_timezone():
    # UTC로 찍힌 이벤트 e는 한국 시각으로 보면 11-26이다
    assert "e" not in [x.event_id for x in filter_events(EVENTS, D25, D25, tz=KST)]
    assert "e" in [x.event_id for x in filter_events(EVENTS, date(2026, 11, 26), date(2026, 11, 26), tz=KST)]


# --- hourly_counts ---

def test_hourly_counts_excludes_false_positive():
    h = hourly_counts(EVENTS, D25, tz=KST)
    assert len(h) == 24 and h[9] == 2 and h[11] == 0 and sum(h) == 2


def test_hourly_counts_empty_day():
    assert hourly_counts(EVENTS, date(2026, 11, 1)) == [0] * 24


# --- daily_counts ---

def test_daily_counts_fills_empty_days():
    dc = daily_counts(EVENTS, date(2026, 11, 23), date(2026, 11, 26), tz=KST)
    assert list(dc) == [date(2026, 11, 23), D24, D25, date(2026, 11, 26)]
    assert list(dc.values()) == [0, 1, 2, 1]


def test_daily_counts_single_day():
    assert daily_counts(EVENTS, D24, D24) == {D24: 1}


# --- camera_ranking ---

def test_camera_ranking_order_and_tie_break():
    # 11-24~25(한국 시각): cam-01 2건, cam-02 1건(c), cam-03은 오탐뿐이라 없음
    assert camera_ranking(EVENTS, D24, D25, tz=KST) == [("cam-01", 2), ("cam-02", 1)]
    tie = write_events([ev("x", "2026-11-25T09:00:00+09:00", "cam-02"), ev("y", "2026-11-25T10:00:00+09:00", "cam-01")])
    assert camera_ranking(tie, D25, D25) == [("cam-01", 1), ("cam-02", 1)]


def test_camera_ranking_no_events():
    assert camera_ranking([], D24, D25) == []


# --- status_counts ---

def test_status_counts_all_statuses_present():
    assert status_counts(EVENTS) == {"unreviewed": 3, "confirmed": 1, "false_positive": 1}
    assert status_counts([]) == {"unreviewed": 0, "confirmed": 0, "false_positive": 0}


# --- 화면 실행 ---

def test_stats_page_runs(monkeypatch):
    monkeypatch.setenv("KB_EVENTS_FILE", str(SAMPLE_EVENTS))
    pytest.importorskip("streamlit")
    pytest.importorskip("streamlit_folium")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60)
    at.session_state["user"] = "test"
    at.run()
    at.switch_page("views/stats.py").run()
    assert not at.exception
    texts = " ".join(m.value for m in at.markdown)
    assert "시간대별" in texts and "지점 순위" in texts
