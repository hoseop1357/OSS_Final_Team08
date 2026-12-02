"""Double Check(킥보드 다중 탑승 관제) 웹 화면 진입점. 이름은 '두 명 탑승(Double)을 확인(Check)한다'는 뜻.

실행 (저장소 루트에서):
    streamlit run app/streamlit_app.py

- 관제 지도(app/views/main.py): 세종시 지도 위 CCTV, 오늘(한국 시각) 리포트. 다중 탑승이 검출된 CCTV만 활성화된다.
- 검출 영상(app/views/camera.py): 활성 CCTV를 누르면 이동. 검출 영상, 하이라이트·인원 분리 이미지, 위치·시각, 킥보드·대여 이용자 조회.
- 기록·통계(app/views/stats.py): 기간·CCTV·상태로 거른 검출 목록(CSV), 시간대별·날짜별·지점별·처리 현황.
- 데이터: outputs/events.json(판정 결과)이 있으면 그것을, 없으면 app/sample_data/events.json을 쓴다.
- 지도 바탕은 OpenStreetMap에서 받아오며(초록 톤은 CSS 필터), 지도 서비스에는 화면 좌표만 넘긴다(캡처·번호·ID는 넘기지 않는다).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # streamlit run은 app/만 경로에 넣으므로 저장소 루트를 추가한다
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.auth import require_access  # noqa: E402
from app.common import apply_theme  # noqa: E402

st.set_page_config(page_title="Double Check · 킥보드 다중 탑승 관제", page_icon=":material/done_all:", layout="wide")
st.logo(str(ROOT / "app" / "assets" / "logo.svg"), size="large", icon_image=str(ROOT / "app" / "assets" / "mark.svg"))
apply_theme()
require_access()  # 비밀 링크(?key=...)로 들어온 사람만

pages = [
    st.Page("views/main.py", title="관제 지도", icon=":material/map:", default=True),
    st.Page("views/camera.py", title="검출 영상", icon=":material/videocam:", url_path="camera"),
    st.Page("views/stats.py", title="기록·통계", icon=":material/bar_chart:", url_path="stats"),
]
st.navigation(pages, position="top").run()
