"""관제 지도: 왼쪽 세종시 지도(CCTV), 오른쪽 오늘 리포트. '오늘'은 한국 시각 기준 실제 날짜다."""
from __future__ import annotations

from collections import Counter
from datetime import timedelta

import altair as alt
import folium
import pandas as pd
import streamlit as st
from branca.element import MacroElement
from jinja2 import Template
from streamlit_folium import st_folium

from app.common import APP_CFG, GREEN, RED, korean_date, live_signature, load_all, now_kst, to_kst
from app.events import dong_counts, group_by_dong, nearest_camera

# 동별 원그래프 색: 기준 팔레트의 범주색을 정한 순서대로(돌려 쓰지 않음), 8번째부터는 '기타'(중립 회색)로 묶는다.
DONG_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
OTHER_COLOR = "#9aa5ae"

CAM_SVG = ('<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="#fff" stroke-width="2.2" '
           'stroke-linecap="round" stroke-linejoin="round"><path d="M3 7h11l3 3v4l-3 3H3z"/>'
           '<path d="M17 11l4-2v6l-4-2"/></svg>')
MAP_CSS = f"""<style>
.leaflet-tile-pane {{ filter: grayscale(.6) sepia(.3) hue-rotate(65deg) saturate(1.25) brightness(1.05); }}
.kb-cam {{ width: 30px; height: 30px; border-radius: 50%; display: flex; align-items: center; justify-content: center;
          border: 2px solid #fff; box-shadow: 0 1px 4px rgba(0,0,0,.35); }}
.kb-cam.off {{ background: #9aa5ae; }}
.kb-cam.on {{ background: {RED}; animation: kbpulse 1.6s infinite; }}
.kb-dong {{ position: absolute; transform: translate(-50%, -50%); display: flex; align-items: center; gap: 6px;
           padding: 5px 11px 5px 8px; border-radius: 999px; border: 2px solid #fff; color: #fff; white-space: nowrap;
           font: 600 13px/1.2 sans-serif; box-shadow: 0 1px 5px rgba(0,0,0,.35); cursor: pointer; }}
.kb-dong small {{ opacity: .85; font-weight: 500; }}
.kb-dong b {{ background: #fff; color: {RED}; border-radius: 999px; padding: 0 7px; font-size: 12px; }}
.kb-dong.off {{ background: #b5bdc4; opacity: .6; cursor: default; pointer-events: none; font-size: 12px; }}
.kb-dong.on {{ background: {RED}; animation: kbpulse 1.6s infinite; }}
@keyframes kbpulse {{ 0% {{ box-shadow: 0 0 0 0 rgba(224,49,49,.55); }} 70% {{ box-shadow: 0 0 0 14px rgba(224,49,49,0); }}
                    100% {{ box-shadow: 0 0 0 0 rgba(224,49,49,0); }} }}
</style>"""


def cam_icon(active: bool) -> folium.DivIcon:
    return folium.DivIcon(html=f'<div class="kb-cam {"on" if active else "off"}">{CAM_SVG}</div>',
                          icon_size=(30, 30), icon_anchor=(15, 15))


def dong_icon(name: str, n_cams: int, n_events: int) -> folium.DivIcon:
    badge = f'<b>{n_events}</b>' if n_events else ""
    return folium.DivIcon(html=f'<div class="kb-dong {"on" if n_events else "off"}">{CAM_SVG}<span>{name}</span>'
                               f'<small>{n_cams}대</small>{badge}</div>', icon_size=(0, 0), icon_anchor=(0, 0))


class ZoomSwitch(MacroElement):
    """멀리서는 동 묶음, detail_zoom 이상에서는 카메라 하나하나를 보인다(브라우저에서 바로 전환).
    동 묶음을 누르면 그 동으로 확대한다. 마커를 지도에서 빼지 않고 숨기기만 한다: st_folium은 처음 그릴 때 지도에 있는
    마커에만 클릭 신호를 연결하므로, 빼 두면 나중에 보여도 카메라를 눌렀을 때 페이지가 넘어가지 않는다."""

    _template = Template("""
    {% macro script(this, kwargs) %}
    (function () {
      var map = {{ this._parent.get_name() }};
      var dong = {{ this.dong.get_name() }}, cam = {{ this.cam.get_name() }}, z = {{ this.z }};
      function show(layer, on) {
        layer.eachLayer(function (l) { var el = l.getElement && l.getElement(); if (el) el.style.display = on ? '' : 'none'; });
      }
      function sync() { var detail = map.getZoom() >= z; show(dong, !detail); show(cam, detail); }
      dong.eachLayer(function (l) { l.on('click', function (e) { map.setView(e.latlng, z); }); });
      map.on('zoomend', sync);
      map.whenReady(sync);
      setTimeout(sync, 0);
    })();
    {% endmacro %}
    """)

    def __init__(self, dong: folium.FeatureGroup, cam: folium.FeatureGroup, z: int) -> None:
        super().__init__()
        self._name = "ZoomSwitch"
        self.dong, self.cam, self.z = dong, cam, int(z)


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
    detail_zoom = int(APP_CFG["map"].get("detail_zoom", 15))
    dong_layer = folium.FeatureGroup(name="동", control=False)
    cam_layer = folium.FeatureGroup(name="카메라", control=False)
    for g in group_by_dong(cameras):
        n = sum(by_cam.get(i, 0) for i in g.camera_ids)
        if n:
            folium.Marker((g.lat, g.lon), tooltip=f"{g.name} · 카메라 {len(g.camera_ids)}대 · 오늘 다중 탑승 {n}건 · 눌러서 확대",
                          icon=dong_icon(g.name, len(g.camera_ids), n)).add_to(dong_layer)
        else:  # 오늘 검출이 없는 동은 비활성(누르거나 가리켜도 반응하지 않음)
            folium.Marker((g.lat, g.lon), icon=dong_icon(g.name, len(g.camera_ids), 0), interactive=False).add_to(dong_layer)
    for c in cameras:
        n = by_cam.get(c.id, 0)
        label = f"{c.name} · {c.place}" if c.place else c.name
        tip = f"{label} · 오늘 다중 탑승 {n}건 · 눌러서 영상 보기" if n else f"{label} · 이상 없음"
        folium.Marker((c.lat, c.lon), tooltip=tip, icon=cam_icon(c.id in active)).add_to(cam_layer)
    dong_layer.add_to(m)
    cam_layer.add_to(m)
    m.add_child(ZoomSwitch(dong_layer, cam_layer, detail_zoom))
    clicked = st_folium(m, height=620, use_container_width=True, returned_objects=["last_object_clicked", "zoom"], key="map")
    click = (clicked or {}).get("last_object_clicked")
    zoom = (clicked or {}).get("zoom") or APP_CFG["map"]["zoom"]
    if click and click != st.session_state.get("last_click"):
        st.session_state["last_click"] = click
        if zoom >= detail_zoom:  # 멀리서 누른 것은 동 묶음(확대만 한다)
            hit = nearest_camera([cam_by_id[i] for i in active], click["lat"], click["lng"], APP_CFG["map"]["click_match_m"])
            if hit is not None:
                open_camera(hit.id)
    st.markdown('<span class="kb-pill red">● 다중 탑승 검출</span>&nbsp; <span class="kb-pill gray">● 이상 없음</span>'
                '&nbsp; <span class="kb-muted">동을 누르거나 확대하면 도로별 카메라가 보여요 · 지도 © OpenStreetMap 기여자</span>',
                unsafe_allow_html=True)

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

    st.markdown("##### 동별 검출 비율 · 오늘")
    dc = dong_counts(today_events, cameras)
    if not dc:
        st.markdown('<div class="kb-card kb-muted">오늘 검출된 동이 아직 없어요.</div>', unsafe_allow_html=True)
    else:
        items = list(dc.items())
        if len(items) > len(DONG_COLORS):
            items = items[:len(DONG_COLORS) - 1] + [("기타", sum(n for _, n in items[len(DONG_COLORS) - 1:]))]
        total = sum(n for _, n in items)
        pie = pd.DataFrame([{"동": k, "건수": n, "비율": n / total, "범례": f"{k}  {n}건 · {n / total:.0%}"} for k, n in items])
        colors = [OTHER_COLOR if k == "기타" else DONG_COLORS[i] for i, (k, _) in enumerate(items)]
        base = alt.Chart(pie).encode(theta=alt.Theta("건수:Q", stack=True))
        arcs = base.mark_arc(innerRadius=58, outerRadius=96, stroke="#ffffff", strokeWidth=2).encode(
            color=alt.Color("범례:N", sort=list(pie["범례"]), scale=alt.Scale(domain=list(pie["범례"]), range=colors),
                            legend=alt.Legend(title=None, orient="right", labelFontSize=12, symbolType="circle",
                                              labelColor="#1B2A21")),
            order=alt.Order("건수:Q", sort="descending"),
            tooltip=[alt.Tooltip("동:N"), alt.Tooltip("건수:Q", format="d"), alt.Tooltip("비율:Q", format=".0%")])
        center = alt.Chart(pd.DataFrame({"t": [f"{total}건"]})).mark_text(
            fontSize=20, fontWeight="bold", color="#1B2A21").encode(text="t:N")
        st.altair_chart((arcs + center).properties(height=220).configure_view(stroke=None), use_container_width=True)

    st.markdown("##### 최근 7일 추이")
    days = [today - timedelta(days=i) for i in range(6, -1, -1)]
    cnt = Counter(to_kst(e.occurred_at).date() for e in events if e.counted)
    st.bar_chart(pd.DataFrame({"건수": [cnt.get(d, 0) for d in days]}, index=[f"{d:%m-%d}" for d in days]),
                 color=GREEN, height=180)
