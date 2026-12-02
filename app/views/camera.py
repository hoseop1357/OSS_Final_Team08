"""검출 영상: 선택한 CCTV의 다중 탑승 검출. 영상(빨강=다중 탑승, 초록=정상 킥보드), 하이라이트·인원 분리 이미지,
위치·검출 시각, 그 시각 근처를 지난 킥보드 일련번호와 대여 이용자(검토용) 조회, 운영자 확인."""
from __future__ import annotations

from pathlib import Path

import cv2
import streamlit as st

from app.common import APP_CFG, korean_date, load_all, path_of, to_kst
from app.demo_snapshots import resolve, snapshot_path
from app.rentals import find_rentals, load_rentals
from app.reviews import save_review
from src.utils.render import load_render_config

@st.cache_data(show_spinner=False)
def _aspect_hw(path: str, is_video: bool, mtime: float) -> float:
    if is_video:
        cap = cv2.VideoCapture(path)
        w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        cap.release()
    else:
        img = cv2.imread(path)
        h, w = (img.shape[:2] if img is not None else (0, 0))
    return h / w if w and h else 9 / 16


def aspect_hw(path: str, is_video: bool) -> float:
    """영상·이미지의 세로/가로 비. 읽지 못하면 16:9로 본다."""
    p = Path(path)
    return _aspect_hw(path, is_video, p.stat().st_mtime if p.is_file() else 0.0)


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

clip = resolve(ev.raw.get("clip"), base_dir)
still = None if clip is not None else snapshot_path(ev, path_of("demo_snapshot_dir"), load_render_config(), base_dir)
seg = resolve(ev.seg_image, base_dir)
hl = seg or resolve((ev.evidence[0] if ev.evidence else {}).get("image"), base_dir)
if hl is None:
    hl = snapshot_path(ev, path_of("demo_snapshot_dir"), load_render_config(), base_dir)

# 영상과 하이라이트 이미지의 세로 길이를 맞춘다: 둘 다 열 너비에 꽉 차므로, 열 너비 비를 (세로/가로) 비의 역수로 정한다.
main_share, info_share = 7.4, 2.6
k = aspect_hw(str(clip) if clip is not None else str(still), clip is not None) / aspect_hw(str(hl), False)
video_col, hl_col, info_col = st.columns([main_share / (1 + k), main_share * k / (1 + k), info_share], gap="small")
with video_col:
    if clip is not None:
        st.video(str(clip), autoplay=True, muted=True, loop=True)
    else:
        st.image(str(still), width="stretch")
    st.markdown("<span class='kb-pill red'>■ 다중 탑승 킥보드</span>&nbsp;<span class='kb-pill green'>■ 정상 킥보드</span>"
                "&nbsp;<span class='kb-muted'>얼굴 영역은 자동으로 가려집니다</span>", unsafe_allow_html=True)

with hl_col:
    st.image(str(hl), width="stretch")
    st.markdown("<span class='kb-muted'>하이라이트</span>", unsafe_allow_html=True)

with info_col:
    prob = ev.judge.get("prob", ev.confidence)
    n_seg = ev.raw.get("n_seg")
    span = ev.track_span
    enhanced = seg is not None and (ev.raw.get("highlight") or {}).get("enhanced")
    st.markdown(f"<span class='kb-pill red'>다중 탑승 의심 {prob:.0%}</span>", unsafe_allow_html=True)
    st.markdown(
        "<div class='kb-card kb-kv'>"
        f"<div>검출 시각</div><div>{at:%Y-%m-%d %H:%M:%S}</div>"
        f"<div>카메라</div><div>{cam.name} ({cam.id})</div>"
        + (f"<div>위치</div><div>{cam.place}</div>" if cam.place else "")
        + f"<div>좌표</div><div>{cam.lat:.5f}, {cam.lon:.5f}</div>"
        f"<div>추적 번호</div><div>#{ev.kickboard_track_id}</div>"
        + (f"<div>추적 구간</div><div>{span[0]:.1f}초 ~ {span[1]:.1f}초</div>" if span else "")
        + (f"<div>분리된 사람</div><div>{n_seg}명</div>" if n_seg is not None else "")
        + "</div>", unsafe_allow_html=True)
    notes = (["하이라이트는 가장 선명한 장면을 AI로 4배 확대한 보정 이미지이며, 판정은 원본 영상으로 했어요."] if enhanced else []) \
        + (["앞사람에 가려진 탑승자는 따로 분리되지 않을 수 있어요."] if n_seg is not None else [])
    if notes:
        st.caption(" ".join(notes))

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

    st.markdown("##### 운영자 확인")
    st.markdown(f"현재 상태: **{ev.status_label}**")
    note = st.text_area("판정 사유", value=ev.review_note, key=f"note-{ev.event_id}", height=90,
                        placeholder="예: 발판 뒤쪽에 한 명이 더 서 있음",
                        help="위반 확인·오탐을 누를 때 함께 저장되며, 기록·통계의 '위반 사유'에서 볼 수 있어요.")
    b1, b2 = st.columns(2)
    if b1.button("위반 확인", type="primary", width="stretch"):
        save_review(path_of("reviews"), ev.event_id, "confirmed", note)
        st.rerun()
    if b2.button("오탐", width="stretch"):
        save_review(path_of("reviews"), ev.event_id, "false_positive", note)
        st.rerun()
    if ev.status != "unreviewed" and st.button("되돌리기", width="stretch"):
        save_review(path_of("reviews"), ev.event_id, "unreviewed", "")
        st.rerun()
