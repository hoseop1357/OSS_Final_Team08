"""접근 제어: 비밀 링크. 주소 뒤에 ?key=<접근 키>가 붙은 링크로 들어온 사람만 화면을 본다.

- 접근 키는 outputs/access_key.txt(Git 제외)에 있다. scripts/start_service.ps1이 시작할 때마다 새로 만든다.
  파일이 바뀌면 앱을 다시 시작하지 않아도 새 키가 적용되고, 이전 링크는 새로 접속할 때부터 막힌다.
- 한 번 통과하면 같은 브라우저 세션 동안 유지된다(페이지 이동, 새로고침 시 링크의 key로 다시 확인).
- 키 파일이 없으면 화면을 열지 않는다(열린 채로 두지 않음).
"""
from __future__ import annotations

import hmac
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEY_FILE = ROOT / "outputs" / "access_key.txt"


def read_key(path: Path = KEY_FILE) -> str | None:
    try:
        key = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    return key or None


def key_ok(given: str | None, expected: str | None) -> bool:
    return bool(given) and bool(expected) and hmac.compare_digest(str(given), str(expected))


def new_key(path: Path = KEY_FILE) -> str:
    """새 접근 키를 만들어 저장한다."""
    key = secrets.token_urlsafe(24)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(key, encoding="utf-8")
    return key


def require_access() -> None:
    """비밀 링크로 들어오지 않았으면 안내만 보여 주고 멈춘다."""
    import streamlit as st

    expected = read_key()
    if st.session_state.get("user") and (st.session_state.get("access_key") in (None, expected)):
        return
    given = st.query_params.get("key")
    if key_ok(given, expected):
        st.session_state["user"] = "link"
        st.session_state["access_key"] = expected
        return
    st.session_state.pop("user", None)
    _, mid, _ = st.columns([1, 1.4, 1])
    with mid:
        st.write("")
        st.markdown("### 접근 권한이 필요합니다")
        st.markdown("발급받은 접속 링크로 다시 들어와 주세요. 링크가 만료되었다면 관리자에게 새 링크를 요청하세요.")
    st.stop()


if __name__ == "__main__":
    print(new_key())
