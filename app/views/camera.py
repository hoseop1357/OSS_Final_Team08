"""검출 영상: 선택한 CCTV의 다중 탑승 검출. 영상(빨강=다중 탑승, 초록=정상 킥보드), 하이라이트·인원 분리 이미지,
위치·검출 시각, 그 시각 근처를 지난 킥보드 일련번호와 대여 이용자(검토용) 조회, 운영자 확인."""
from __future__ import annotations

import streamlit as st

from app.common import APP_CFG, korean_date, load_all, path_of, to_kst
from app.demo_snapshots import resolve, snapshot_path
from app.rentals import find_rentals, load_rentals
from app.reviews import save_review
from src.utils.render import load_render_config

cameras, events, base_dir = load_all()
cam_by_id = {c.id: c for c in cameras}

with_events = sorted({e.camera_id for e in events if e.counted or e.status == "false_positive"})
cam_id = st.session_state.get("camera_id")
if cam_id not in cam_by_id:
    cam_id = with_events[0] if with_events else None
if cam_id is None:
    st.info("검출 기록이 있는 CCTV가 없습니다.")
    st.stop()

top_l, top_r = st.columns([3, 1], vertical_alignment="bottom")
with top_r:
    if st.button("← 관제 지도로", width="stretch"):
        st.switch_page("views/main.py")
    cam_id = st.selectbox("CCTV", with_events or [cam_id], index=(with_events.index(cam_id) if cam_id in with_events else 0),
                          format_func=lambda i: cam_by_id[i].name if i in cam_by_id else i)
cam = cam_by_id[cam_id]
cam_events = sorted((e for e in events if e.camera_id == cam_id), key=lambda e: e.occurred_at, reverse=True)
if not cam_events:
    st.info("이 CCTV에는 검출 기록이 없습니다.")
    st.stop()
ids = [e.event_id for e in cam_events]
want = st.session_state.get("event_id")
ev_id = st.selectbox("검출 기록", ids, index=ids.index(want) if want in ids else 0,
                     format_func=lambda i: next(f"{to_kst(e.occurred_at):%Y-%m-%d %H:%M:%S} · {e.rider_count}명 · "
                                                f"{e.status_label}" for e in cam_events if e.event_id == i))
ev = next(e for e in cam_events if e.event_id == ev_id)
at = to_kst(ev.occurred_at)
with top_l:
    st.markdown(f"## {cam.name}")
    st.markdown(f"<span class='kb-muted'>세종특별자치시 {cam.place or f'{cam.lat:.5f}, {cam.lon:.5f}'} · 검출 {korean_date(at)} "
                f"{at:%H:%M:%S}</span>", unsafe_allow_html=True)

video_col, side_col = st.columns([3, 2], gap="large")
with video_col:
    clip = resolve(ev.raw.get("clip"), base_dir)
    if clip is not None:
        st.video(str(clip), autoplay=True, muted=True, loop=True)
    else:
        st.image(str(snapshot_path(ev, path_of("demo_snapshot_dir"), load_render_config(), base_dir)), width="stretch")
    st.markdown("<span class='kb-pill red'>■ 다중 탑승 킥보드</span>&nbsp;<span class='kb-pill green'>■ 정상 킥보드</span>"
                "&nbsp;<span class='kb-muted'>얼굴 영역은 자동으로 가려집니다</span>", unsafe_allow_html=True)

with side_col:
    st.markdown("##### 하이라이트 · 탑승 인원 분리")
    seg = resolve(ev.seg_image, base_dir)
    hl = seg or resolve((ev.evidence[0] if ev.evidence else {}).get("image"), base_dir)
    if hl is None:
        hl = snapshot_path(ev, path_of("demo_snapshot_dir"), load_render_config(), base_dir)
    st.image(str(hl), width="stretch")
    prob = ev.judge.get("prob", ev.confidence)
    n_seg = ev.raw.get("n_seg")
    if seg is not None and (ev.raw.get("highlight") or {}).get("enhanced"):
        st.caption("추적 구간에서 가장 선명한 장면을 AI로 4배 확대한 보정 이미지예요. 판정은 원본 영상으로 했어요.")
    st.markdown(f"<span class='kb-pill red'>다중 탑승 의심 {prob:.0%}</span>&nbsp;"
                + (f"<span class='kb-muted'>분리된 사람 {n_seg}명 · 앞사람에 가려진 탑승자는 따로 분리되지 않을 수 있어요</span>"
                   if n_seg is not None else ""), unsafe_allow_html=True)
    if ev.evidence:
        cols = st.columns(min(5, len(ev.evidence)))
        for c, item in zip(cols, ev.evidence[:5]):
            p = resolve(item.get("image"), base_dir)
            if p is not None:
                c.image(str(p), caption=f"{item.get('prob', 0):.0%}", width="stretch")

st.write("")
info_col, rent_col, act_col = st.columns([4, 5, 3], gap="large")
with info_col:
    st.markdown("##### 검출 정보")
    span = ev.track_span
    st.markdown(
        "<div class='kb-card kb-kv'>"
        f"<div>검출 시각</div><div>{at:%Y-%m-%d %H:%M:%S}</div>"
        f"<div>카메라</div><div>{cam.name} ({cam.id})</div>"
        + (f"<div>위치</div><div>{cam.place}</div>" if cam.place else "")
        + f"<div>좌표</div><div>{cam.lat:.5f}, {cam.lon:.5f}</div>"
        f"<div>추적 번호</div><div>#{ev.kickboard_track_id}</div>"
        + (f"<div>추적 구간</div><div>{span[0]:.1f}초 ~ {span[1]:.1f}초</div>" if span else "")
        + "</div>", unsafe_allow_html=True)

with rent_col:
    st.markdown("##### 킥보드 · 대여 이용자 조회")
    status, hits = find_rentals(load_rentals(path_of("rentals")), at, cam.lat, cam.lon,
                                APP_CFG["rental"]["max_distance_m"], APP_CFG["rental"]["max_time_sec"])
    if status == "not_found":
        st.markdown(f"<div class='kb-card kb-muted'>검출 시각 ±{APP_CFG['rental']['max_time_sec']:.0f}초, "
                    f"반경 {APP_CFG['rental']['max_distance_m']:.0f}m 안에서 대여 기록을 찾지 못했어요.</div>",
                    unsafe_allow_html=True)
    else:
        if status == "ambiguous":
            st.caption(f"후보 {len(hits)}대 · 하나로 확정하지 않고 모두 보여 줍니다.")
        st.dataframe([{"킥보드 일련번호": h.scooter_number, "대여 이용자(추정)": h.user_id, "거리": f"{h.distance_m:.0f}m",
                       "시각 차": f"{h.time_diff_sec:.0f}초"} for h in hits], hide_index=True, width="stretch")
        st.caption("같은 킥보드의 대여자라도 실제 탑승자인지는 영상과 함께 검토해야 합니다.")

with act_col:
    st.markdown("##### 운영자 확인")
    st.markdown(f"현재 상태: **{ev.status_label}**")
    b1, b2 = st.columns(2)
    if b1.button("위반 확인", type="primary", width="stretch", disabled=ev.status == "confirmed"):
        save_review(path_of("reviews"), ev.event_id, "confirmed")
        st.rerun()
    if b2.button("오탐", width="stretch", disabled=ev.status == "false_positive"):
        save_review(path_of("reviews"), ev.event_id, "false_positive")
        st.rerun()
    if ev.status != "unreviewed" and st.button("되돌리기", width="stretch"):
        save_review(path_of("reviews"), ev.event_id, "unreviewed")
        st.rerun()
