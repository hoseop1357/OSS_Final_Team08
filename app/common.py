"""화면 공용: 설정, 한국 시각, 데이터 읽기(파일이 바뀌면 다시 읽음), 테마 CSS."""
from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402
import yaml  # noqa: E402

from app.events import Camera, Event, load_cameras, load_events  # noqa: E402
from app.reviews import apply_reviews, load_reviews  # noqa: E402

APP_CFG = yaml.safe_load((ROOT / "app" / "config" / "app.yaml").read_text(encoding="utf-8"))
KST = ZoneInfo(APP_CFG.get("timezone", "Asia/Seoul"))
WEEKDAYS = "월화수목금토일"

GREEN, GREEN_DARK, GREEN_SOFT, RED = "#12A150", "#0B6B36", "#E9F7EF", "#E03131"


def path_of(key: str) -> Path:
    return ROOT / APP_CFG["data"][key]


def now_kst() -> datetime:
    return datetime.now(KST)


def korean_date(d: datetime) -> str:
    return f"{d:%Y년 %m월 %d일} ({WEEKDAYS[d.weekday()]})"


def events_source() -> Path:
    override = os.environ.get("KB_EVENTS_FILE")  # 테스트에서 샘플 파일을 강제로 쓰기 위함
    if override:
        return Path(override)
    real = path_of("events")
    return real if real.is_file() else path_of("sample_events")


def data_signature() -> tuple:
    """이벤트·리뷰 파일의 수정 시각. 바뀌면 화면이 데이터를 다시 읽는다."""
    files = [events_source(), path_of("reviews"), path_of("cameras")]
    return tuple((str(p), p.stat().st_mtime if p.is_file() else 0.0) for p in files)


@st.cache_data(show_spinner=False)
def _load(signature: tuple) -> tuple[list[Camera], list[Event], str]:
    src = events_source()
    events = apply_reviews(load_events(src), load_reviews(path_of("reviews")))
    return load_cameras(path_of("cameras")), events, str(src.parent)


def load_all() -> tuple[list[Camera], list[Event], Path]:
    cams, events, base = _load(data_signature())
    return cams, events, Path(base)


def to_kst(dt: datetime) -> datetime:
    return dt.astimezone(KST) if dt.tzinfo else dt.replace(tzinfo=KST)


THEME_CSS = f"""
<style>
  .block-container {{ padding-top: 4.2rem; }}
  .kb-card {{ background: #fff; border: 1px solid #d7eadf; border-radius: 14px; padding: 18px 20px; }}
  .kb-hero {{ background: linear-gradient(135deg, {GREEN} 0%, {GREEN_DARK} 100%); color: #fff;
             border-radius: 16px; padding: 22px 24px; }}
  .kb-hero .date {{ opacity: .85; font-size: .95rem; }}
  .kb-hero .msg {{ font-size: 1.35rem; font-weight: 700; margin-top: 6px; line-height: 1.45; }}
  .kb-hero .num {{ font-size: 2.1rem; }}
  .kb-pill {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .78rem; font-weight: 600; }}
  .kb-pill.red {{ background: #fdecec; color: {RED}; }}
  .kb-pill.green {{ background: {GREEN_SOFT}; color: {GREEN_DARK}; }}
  .kb-pill.gray {{ background: #eef0f2; color: #5c6670; }}
  .kb-muted {{ color: #66736b; font-size: .85rem; }}
  .kb-kv {{ display: grid; grid-template-columns: 7.5rem 1fr; row-gap: 6px; font-size: .95rem; }}
  .kb-kv div:nth-child(odd) {{ color: #66736b; }}
</style>
"""


def apply_theme() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)
