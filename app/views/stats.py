"""기록·통계: 기간·지점·상태로 거른 검출 목록(CSV 내려받기, 영상 보기)과 시간대별·날짜별·지점별·처리 현황 통계.

feat/dashboard-ui(2026-11-25, 미병합)의 목록·통계 탭을 2026-12-01 개편 구조(상단 메뉴 페이지)로 옮긴 것이다.
날짜는 모두 한국 시각(app.yaml timezone) 기준이다. 오탐은 통계 건수에서 빼고, 처리 현황에만 보인다.
"""
from __future__ import annotations

from datetime import timedelta

import pandas as pd
import streamlit as st

from app.common import APP_CFG, GREEN, KST, load_all, now_kst, path_of, to_kst
from app.events import STATUS_LABELS, Event, camera_ranking, daily_counts, filter_events, hourly_counts, status_counts
from app.rentals import find_rentals, load_rentals

cameras, events, _ = load_all()
cam_by_id = {c.id: c for c in cameras}
rentals = load_rentals(path_of("rentals"))
REASON_COL = "위반 사유"


def rider_of(e: Event) -> tuple[str, str]:
    """검출 시각·카메라 근처의 대여 기록에서 (킥보드 번호, 회원 ID). 후보가 여럿이면 '외 N대', 없으면 '-'."""
    cam = cam_by_id.get(e.camera_id)
    if cam is None:
        return "-", "-"
    status, hits = find_rentals(rentals, e.occurred_at, cam.lat, cam.lon,
                                APP_CFG["rental"]["max_distance_m"], APP_CFG["rental"]["max_time_sec"])
    if not hits:
        return "-", "-"
    more = f" 외 {len(hits) - 1}" if status == "ambiguous" and len(hits) > 1 else ""
    return hits[0].scooter_number + more, hits[0].user_id + more


@st.dialog("위반 사유")
def show_reason(e: Event) -> None:
    cam = cam_by_id.get(e.camera_id)
    st.markdown(f"**{to_kst(e.occurred_at):%Y-%m-%d %H:%M:%S}** · {cam.name if cam else e.camera_id} · {e.status_label}")
    st.markdown(f"<div class='kb-card'>{e.review_note or '적힌 사유가 없어요.'}</div>", unsafe_allow_html=True)
    if st.button("검출 영상 보기", type="primary", width="stretch"):
        st.session_state["camera_id"] = e.camera_id
        st.session_state["event_id"] = e.event_id
        st.switch_page("views/camera.py")
range_days = int(APP_CFG.get("stats", {}).get("range_days", 7))

counted_days = [to_kst(e.occurred_at).date() for e in events if e.counted]
end_default = max(counted_days) if counted_days else now_kst().date()

st.markdown("## 기록 · 통계")
f1, f2, f3 = st.columns([2, 3, 3])
rng = f1.date_input("기간", value=(end_default - timedelta(days=range_days - 1), end_default))
start, end = (rng[0], rng[-1]) if isinstance(rng, (list, tuple)) and rng else (end_default, end_default)
cams_sel = f2.multiselect("CCTV", [c.id for c in cameras], format_func=lambda i: cam_by_id[i].name,
                          placeholder="전체 CCTV")
stat_sel = f3.multiselect("상태", list(STATUS_LABELS), default=["unreviewed", "confirmed"],
                          format_func=lambda s: STATUS_LABELS[s])

tab_list, tab_stats = st.tabs(["검출 목록", "통계"])

with tab_list:
    listed = filter_events(events, start, end, set(cams_sel) or None, set(stat_sel) or None, tz=KST)
    st.caption(f"{start:%m-%d} ~ {end:%m-%d} · {len(listed)}건 · '{REASON_COL}' 칸을 누르면 운영자가 적은 사유가 열리고, "
               "다른 칸을 누르면 그 검출의 영상으로 갈 수 있어요. 킥보드 번호·회원 ID는 모의 대여 기록이에요.")
    if not listed:
        st.markdown('<div class="kb-card kb-muted">조건에 맞는 검출이 없어요.</div>', unsafe_allow_html=True)
    else:
        rows_ = []
        for e in listed:
            sn, uid = rider_of(e)
            rows_.append({
                "검출 시각": f"{to_kst(e.occurred_at):%m-%d %H:%M:%S}",
                "CCTV": cam_by_id[e.camera_id].name if e.camera_id in cam_by_id else e.camera_id,
                "킥보드 번호": sn,
                "회원 ID": uid,
                "탑승 인원": e.rider_count,
                "판정 신뢰도": e.confidence,
                "상태": e.status_label,
                REASON_COL: "사유 보기 ▸" if e.review_note else "",
            })
        table = pd.DataFrame(rows_)
        picked = st.dataframe(
            table, hide_index=True, width="stretch", height=420, on_select="rerun", selection_mode="single-cell",
            key="event_table",
            column_config={
                "탑승 인원": st.column_config.NumberColumn("탑승 인원", format="%d명"),
                "판정 신뢰도": st.column_config.ProgressColumn("판정 신뢰도", format="percent", min_value=0, max_value=1),
            },
        )
        csv = table.assign(**{REASON_COL: [e.review_note for e in listed]})
        st.download_button("CSV 내려받기", csv.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"multi_rider_{start}_{end}.csv", mime="text/csv")
        cells = list(picked.selection.cells) if picked else []
        if cells:
            row, col = cells[0]
            e = listed[row]
            key = (e.event_id, col)
            if col == REASON_COL:
                if e.review_note and st.session_state.get("reason_open") != key:
                    st.session_state["reason_open"] = key  # 같은 칸을 고른 채 다시 그려질 때 창이 또 뜨지 않게
                    show_reason(e)
            else:
                st.session_state.pop("reason_open", None)
                if st.button(f"{to_kst(e.occurred_at):%H:%M:%S} 검출 영상 보기", type="primary"):
                    st.session_state["camera_id"] = e.camera_id
                    st.session_state["event_id"] = e.event_id
                    st.switch_page("views/camera.py")
        else:
            st.session_state.pop("reason_open", None)

with tab_stats:
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(f"**시간대별 건수 · {end:%m-%d}**")
        st.bar_chart(pd.DataFrame({"건수": hourly_counts(events, end, tz=KST)}, index=[f"{h:02d}시" for h in range(24)]),
                     color=GREEN, height=240)
        st.markdown(f"**날짜별 추이 · {start:%m-%d} ~ {end:%m-%d}**")
        dc = daily_counts(events, start, end, tz=KST)
        st.line_chart(pd.DataFrame({"건수": list(dc.values())}, index=[f"{d:%m-%d}" for d in dc]), color=GREEN, height=240)
    with right:
        st.markdown(f"**지점 순위 · {start:%m-%d} ~ {end:%m-%d}**")
        rank = camera_ranking(events, start, end, tz=KST)
        if rank:
            st.bar_chart(pd.DataFrame({"건수": [n for _, n in rank]},
                                      index=[cam_by_id[i].name if i in cam_by_id else i for i, _ in rank]),
                         color=GREEN, horizontal=True, height=240)
        else:
            st.caption("이 기간에는 검출이 없어요.")
        st.markdown("**처리 현황**")
        sc = status_counts(filter_events(events, start, end, tz=KST))
        st.dataframe(pd.DataFrame({"건수": list(sc.values())}, index=[STATUS_LABELS[s] for s in sc]), width="stretch")
        st.caption("오탐으로 표시한 검출은 위 통계 건수에서 빠지고, 다음 학습·오탐 분석 자료로 쓰입니다.")
