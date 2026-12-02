"""검출 영상: 선택한 CCTV의 다중 탑승 검출. 영상(빨강=다중 탑승, 초록=정상 킥보드), 하이라이트·인원 분리 이미지,
위치·검출 시각, 그 시각 근처를 지난 킥보드 일련번호와 대여 이용자(검토용) 조회, 운영자 확인.

오른쪽 열(하이라이트 1장 + 검출 정보 + 운영자 버튼)은 왼쪽 영상 열과 위아래 길이가 같다. 오른쪽 열을 행 높이로 늘리고
하이라이트 이미지가 남는 높이를 채운다(이미지는 절대 위치라 열 높이를 키우지 않는다). 판정 근거 프레임은 아래로 옮겼다."""
from __future__ import annotations

from html import escape

import streamlit as st

from app.common import APP_CFG, korean_date, load_all, path_of, to_kst
from app.demo_snapshots import resolve, snapshot_path
from app.media import encode_image
from app.rentals import find_rentals, load_rentals
from app.reviews import save_review
from src.utils.render import load_render_config

PAGE = APP_CFG.get("camera_page", {})


@st.cache_data(show_spinner=False, max_entries=64)
def _image_uri(path: str, mtime: float, max_side: int) -> str:
    """하이라이트 이미지 data URI. 파일이 바뀌면(mtime) 다시 만든다."""
    return encode_image(path, max_side)


# 오른쪽 열을 영상 열과 같은 높이로 늘린다. Streamlit 열은 기본이 위쪽 정렬이라 행 높이까지 늘어나지 않는다.
st.markdown(f"""
<style>
  .stHorizontalBlock:has(.kb-side) {{ align-items: stretch; }}
  .stColumn:has(.kb-side) .stVerticalBlock:has(.kb-side) {{ min-height: 100%; display: flex; flex-direction: column; }}
  .stElementContainer:has(.kb-side) {{ flex: 1 0 auto; }}  /* 줄어들지 않음: 내용이 길면 겹치지 않고 행이 늘어난다 */
  .stElementContainer:has(.kb-side) {{ display: flex; flex-direction: column; }}
  .stElementContainer:has(.kb-side) div:has(.kb-side) {{ flex: 1 0 auto; display: flex; flex-direction: column; }}
  .kb-side {{ flex: 1 0 auto; display: flex; flex-direction: column; gap: 10px; }}
  .kb-side h5 {{ margin: 0; padding: 0; font-size: 1.05rem; }}
  .kb-side-img {{ position: relative; flex: 1 1 auto; min-height: {int(PAGE.get("highlight_min_px", 180))}px;
                  background: #0f1a14; border-radius: 12px; overflow: hidden; }}
  .kb-side-img img {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; }}
  .kb-side-img .note {{ position: absolute; left: 0; right: 0; bottom: 0; padding: 14px 12px 6px; font-size: .74rem;
                        color: #f1f5f2; background: linear-gradient(transparent, rgba(0, 0, 0, .72)); }}
  .kb-side .kb-card {{ padding: 10px 14px; }}
  .kb-side .kb-kv {{ grid-template-columns: 4.6rem 1fr 4.6rem 1fr; column-gap: 10px; row-gap: 5px; font-size: .86rem; }}
  .kb-side .kb-kv .wide {{ grid-column: span 3; }}
  @media (max-width: 1500px) {{  /* 오른쪽 열이 좁으면 한 칸 배열(이름, 값) */
    .kb-side .kb-kv {{ grid-template-columns: 4.6rem 1fr; }}
    .kb-side .kb-kv .wide {{ grid-column: auto; }}
  }}
</style>
""", unsafe_allow_html=True)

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
    seg = resolve(ev.seg_image, base_dir)
    hl = seg or resolve((ev.evidence[0] if ev.evidence else {}).get("image"), base_dir)
    if hl is None:
        hl = snapshot_path(ev, path_of("demo_snapshot_dir"), load_render_config(), base_dir)
    uri = _image_uri(str(hl), hl.stat().st_mtime, int(PAGE.get("highlight_max_px", 1280)))
    prob = ev.judge.get("prob", ev.confidence)
    n_seg = ev.raw.get("n_seg")
    enhanced = seg is not None and (ev.raw.get("highlight") or {}).get("enhanced")
    span = ev.track_span
    # 두 칸 배열(이름, 값, 이름, 값). 장소는 길어서 한 줄을 다 쓴다.
    cells = [("검출 시각", f"{at:%Y-%m-%d %H:%M:%S}"), ("카메라", f"{escape(cam.name)} ({escape(cam.id)})"),
             ("장소", escape(cam.place) if cam.place else "-", "wide"),
             ("좌표", f"{cam.lat:.5f}, {cam.lon:.5f}"), ("처리 상태", f"<b>{escape(ev.status_label)}</b>"),
             ("판정", f"<span class='kb-pill red'>의심 {prob:.0%}</span>"
                      + (f" <span class='kb-muted'>분리 {n_seg}명</span>" if n_seg is not None else "")),
             ("추적", f"#{ev.kickboard_track_id}" + (f" · {span[0]:.1f}~{span[1]:.1f}초" if span else ""))]
    kv = "".join(f"<div>{c[0]}</div><div class='{c[2] if len(c) > 2 else ''}'>{c[1]}</div>" for c in cells)
    notes = (["AI 4배 확대 보정 이미지 · 판정은 원본 영상 기준"] if enhanced else [])         + (["앞사람에 가려진 탑승자는 따로 분리되지 않을 수 있어요"] if n_seg is not None else [])
    note = f"<div class='note'>{' · '.join(notes)}</div>" if notes else ""
    st.markdown(
        "<div class='kb-side'>"
        "<h5>하이라이트 · 탑승 인원 분리</h5>"
        f"<div class='kb-side-img'><img src='{uri}' alt='하이라이트 이미지'>{note}</div>"
        f"<div class='kb-card kb-kv'>{kv}</div>"
        "</div>", unsafe_allow_html=True)
    b1, b2, b3 = st.columns(3)
    if b1.button("위반 확인", type="primary", width="stretch", disabled=ev.status == "confirmed"):
        save_review(path_of("reviews"), ev.event_id, "confirmed")
        st.rerun()
    if b2.button("오탐", width="stretch", disabled=ev.status == "false_positive"):
        save_review(path_of("reviews"), ev.event_id, "false_positive")
        st.rerun()
    if b3.button("되돌리기", width="stretch", disabled=ev.status == "unreviewed"):
        save_review(path_of("reviews"), ev.event_id, "unreviewed")
        st.rerun()

st.write("")
rent_col, evid_col = st.columns([3, 2], gap="large")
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

with evid_col:
    st.markdown("##### 판정 근거 프레임")
    shown = [(resolve(item.get("image"), base_dir), item) for item in ev.evidence[:5]]
    shown = [(p, item) for p, item in shown if p is not None]
    if shown:
        with st.expander(f"인원 분류에 쓴 대표 프레임 {len(shown)}장", expanded=False):
            cols = st.columns(len(shown))
            for c, (p, item) in zip(cols, shown):
                c.image(str(p), caption=f"{item.get('prob', 0):.0%}", width="stretch")
    else:
        st.markdown("<div class='kb-card kb-muted'>이 검출에는 판정 근거 프레임이 없어요.</div>", unsafe_allow_html=True)
