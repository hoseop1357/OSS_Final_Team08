"""관제 지도: 왼쪽 세종시 지도(CCTV), 오른쪽 오늘 리포트. '오늘'은 한국 시각 기준 실제 날짜다."""
from __future__ import annotations

from collections import Counter
from datetime import timedelta

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from app.common import APP_CFG, GREEN, RED, korean_date, live_signature, load_all, now_kst, to_kst
from app.events import nearest_camera

CAM_SVG = ('<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="#fff" stroke-width="2.2" '
           'stroke-linecap="round" stroke-linejoin="round"><path d="M3 7h11l3 3v4l-3 3H3z"/>'
           '<path d="M17 11l4-2v6l-4-2"/></svg>')
MAP_CSS = f"""<style>
.leaflet-tile-pane {{ filter: grayscale(.6) sepia(.3) hue-rotate(65deg) saturate(1.25) brightness(1.05); }}
.kb-cam {{ width: 30px; height: 30px; border-radius: 50%; display: flex; align-items: center; justify-content: center;
          border: 2px solid #fff; box-shadow: 0 1px 4px rgba(0,0,0,.35); }}
.kb-cam.off {{ background: #9aa5ae; }}
.kb-cam.on {{ background: {RED}; animation: kbpulse 1.6s infinite; }}
@keyframes kbpulse {{ 0% {{ box-shadow: 0 0 0 0 rgba(224,49,49,.55); }} 70% {{ box-shadow: 0 0 0 14px rgba(224,49,49,0); }}
                    100% {{ box-shadow: 0 0 0 0 rgba(224,49,49,0); }} }}
</style>"""


def cam_icon(active: bool) -> folium.DivIcon:
    return folium.DivIcon(html=f'<div class="kb-cam {"on" if active else "off"}">{CAM_SVG}</div>',
                          icon_size=(30, 30), icon_anchor=(15, 15))


def open_camera(camera_id: str, event_id: str | None = None) -> None:
    st.session_state["camera_id"] = camera_id
    st.session_state["event_id"] = event_id
    st.switch_page("views/camera.py")


cameras, events, _ = load_all()
cam_by_id = {c.id: c for c in cameras}
now = now_kst()
today = now.date()
today_events = sorted((e for e in events if e.counted and to_kst(e.occurred_at).date() == today),
                      key=lambda e: e.occurred_at, reverse=True)
by_cam = Counter(e.camera_id for e in today_events)
active = set(by_cam)
if st.session_state.pop("new_alert", 0) and today_events:
    e0 = today_events[0]
    c0 = cam_by_id.get(e0.camera_id)
    st.toast(f"새 다중 탑승 검출 · {c0.name if c0 else e0.camera_id} {to_kst(e0.occurred_at):%H:%M:%S}", icon="🚨")

map_col, report_col = st.columns([3, 2], gap="large")

with map_col:
    m = folium.Map(location=APP_CFG["map"]["center"], zoom_start=APP_CFG["map"]["zoom"], tiles="OpenStreetMap",
                   control_scale=True)
    m.get_root().header.add_child(folium.Element(MAP_CSS))
    for c in cameras:
        n = by_cam.get(c.id, 0)
        label = f"{c.name} · {c.place}" if c.place else c.name
        tip = f"{label} · 오늘 다중 탑승 {n}건 · 눌러서 영상 보기" if n else f"{label} · 이상 없음"
        folium.Marker((c.lat, c.lon), tooltip=tip, icon=cam_icon(c.id in active)).add_to(m)
    clicked = st_folium(m, height=620, use_container_width=True, returned_objects=["last_object_clicked"], key="map")
    click = (clicked or {}).get("last_object_clicked")
    if click and click != st.session_state.get("last_click"):
        st.session_state["last_click"] = click
        hit = nearest_camera([cam_by_id[i] for i in active], click["lat"], click["lng"], APP_CFG["map"]["click_match_m"])
        if hit is not None:
            open_camera(hit.id)
    st.markdown('<span class="kb-pill red">● 다중 탑승 검출</span>&nbsp; <span class="kb-pill gray">● 이상 없음</span>'
                '&nbsp; <span class="kb-muted">지도 © OpenStreetMap 기여자</span>', unsafe_allow_html=True)

with report_col:
    st.markdown(
        f'<div class="kb-hero"><div class="date">{korean_date(now)} · 금일 리포트</div>'
        f'<div class="msg">오늘 발생한 중복 감지는 <span class="num">{len(today_events)}</span>건이에요.</div></div>',
        unsafe_allow_html=True)
    st.write("")

    @st.fragment(run_every=APP_CFG.get("refresh_sec", 10))
    def live_status() -> None:
        """주기적으로 새 검출을 확인한다. 파일이 바뀌면(새 검출, 운영자 확인) 화면 전체를 새로 그린다."""
        sig = live_signature()
        old = st.session_state.setdefault("data_sig", sig)
        if old != sig:
            st.session_state["data_sig"] = sig
            if sig[-1] > old[-1]:
                st.session_state["new_alert"] = sig[-1] - old[-1]
            st.rerun(scope="app")
        st.caption(f"실시간 감시 중 · 마지막 확인 {now_kst():%H:%M:%S}")

    live_status()

    st.markdown("##### 오늘 검출 목록")
    if not today_events:
        st.markdown('<div class="kb-card kb-muted">오늘은 아직 다중 탑승이 검출되지 않았어요.</div>', unsafe_allow_html=True)
    else:
        with st.container(height=300, border=False):
            for e in today_events:
                cam = cam_by_id.get(e.camera_id)
                with st.container(border=True):
                    a, b = st.columns([3, 1], vertical_alignment="center")
                    pill = {"confirmed": "red", "unreviewed": "green"}.get(e.status, "gray")
                    a.markdown(f"**{to_kst(e.occurred_at):%H:%M:%S}** · {cam.name if cam else e.camera_id} · "
                               f"{e.rider_count}명 탑승 &nbsp;<span class='kb-pill {pill}'>{e.status_label}</span>",
                               unsafe_allow_html=True)
                    if b.button("영상 보기", key=f"open-{e.event_id}", width="stretch"):
                        open_camera(e.camera_id, e.event_id)

    st.markdown("##### 최근 7일 추이")
    days = [today - timedelta(days=i) for i in range(6, -1, -1)]
    cnt = Counter(to_kst(e.occurred_at).date() for e in events if e.counted)
    st.bar_chart(pd.DataFrame({"건수": [cnt.get(d, 0) for d in days]}, index=[f"{d:%m-%d}" for d in days]),
                 color=GREEN, height=180)
