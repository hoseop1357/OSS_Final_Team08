"""기록·통계: 기간·지점·상태로 거른 검출 목록(CSV 내려받기, 영상 보기)과 시간대별·날짜별·지점별·처리 현황 통계.

feat/dashboard-ui(2026-11-25, 미병합)의 목록·통계 탭을 2026-12-01 개편 구조(상단 메뉴 페이지)로 옮긴 것이다.
날짜는 모두 한국 시각(app.yaml timezone) 기준이다. 오탐은 통계 건수에서 빼고, 처리 현황에만 보인다.
"""
from __future__ import annotations

from datetime import timedelta

import pandas as pd
import streamlit as st

from app.common import APP_CFG, GREEN, KST, load_all, now_kst, to_kst
from app.events import STATUS_LABELS, camera_ranking, daily_counts, filter_events, hourly_counts, status_counts

cameras, events, _ = load_all()
cam_by_id = {c.id: c for c in cameras}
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
    st.caption(f"{start:%m-%d} ~ {end:%m-%d} · {len(listed)}건 · 행을 고르면 그 검출의 영상으로 갈 수 있어요.")
    if not listed:
        st.markdown('<div class="kb-card kb-muted">조건에 맞는 검출이 없어요.</div>', unsafe_allow_html=True)
    else:
        table = pd.DataFrame([{
            "검출 시각": f"{to_kst(e.occurred_at):%m-%d %H:%M:%S}",
            "CCTV": cam_by_id[e.camera_id].name if e.camera_id in cam_by_id else e.camera_id,
            "탑승 인원": e.rider_count,
            "추적 번호": e.kickboard_track_id,
            "판정 신뢰도": e.confidence,
            "상태": e.status_label,
        } for e in listed])
        picked = st.dataframe(
            table, hide_index=True, width="stretch", height=420, on_select="rerun", selection_mode="single-row",
            key="event_table",
            column_config={
                "탑승 인원": st.column_config.NumberColumn("탑승 인원", format="%d명"),
                "판정 신뢰도": st.column_config.ProgressColumn("판정 신뢰도", format="percent", min_value=0, max_value=1),
            },
        )
        st.download_button("CSV 내려받기", table.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"multi_rider_{start}_{end}.csv", mime="text/csv")
        rows = picked.selection.rows if picked else []
        if rows:
            e = listed[rows[0]]
            if st.button(f"{to_kst(e.occurred_at):%H:%M:%S} 검출 영상 보기", type="primary"):
                st.session_state["camera_id"] = e.camera_id
                st.session_state["event_id"] = e.event_id
                st.switch_page("views/camera.py")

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
