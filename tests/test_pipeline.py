"""결과 묶음(pipeline) 테스트: 모델 없이 가짜 박스와 합성 영상으로 판정 → 캡처·클립 → events.json을 확인한다."""
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
import pytest

from src.logic.association import Detection
from src.logic.config import load_logic_config
from src.train import pipeline as PL
from src.train.predict import read_frames
from src.utils.render import load_render_config

FPS = 10.0
CLIP = PL.ClipConfig(pre_sec=0.5, post_sec=0.5, fourcc="VP80", ext=".webm", max_width=0)


def _frame_dets(i: int, riders: int, moving: bool = True) -> list[Detection]:
    """i번째 프레임: 오른쪽으로 움직이는 킥보드(ID 7)와 그 위의 탑승자 riders명, 멀리 걷는 행인 1명."""
    x = 20 + (5 * i if moving else 0)
    dets = [Detection("kickboard", (x, 100, x + 40, 130), 0.9, 7)]
    for r in range(riders):
        dets.append(Detection("person", (x + 5 + 10 * r, 40, x + 20 + 10 * r, 128), 0.9, 20 + r))
    dets.append(Detection("person", (400, 40, 415, 128), 0.9, 99))
    return dets


def _seq(n: int, riders: int, moving: bool = True):
    return [(i, _frame_dets(i, riders, moving)) for i in range(n)]


def test_2인_탑승은_이벤트_하나():
    records, events = PL.analyze(_seq(30, 2), load_logic_config(), FPS)
    assert len(records) == 30 and len(events) == 1
    ev = events[0]
    assert ev.kickboard_id == 7 and ev.rider_count == 2
    assert 7 in records[-1].confirmed       # 창이 채워진 뒤에는 확정
    assert not records[0].confirmed         # 첫 프레임에는 확정하지 않음
    assert len(records[0].person_boxes) == 3  # 행인도 모자이크 대상


@pytest.mark.parametrize("riders,moving", [(1, True), (0, True), (2, False)])
def test_1인_무인_정차는_이벤트_없음(riders, moving):
    assert PL.analyze(_seq(30, riders, moving), load_logic_config(), FPS)[1] == []


def test_프레임_번호가_빠지면_오류():
    with pytest.raises(ValueError):
        PL.analyze([(0, []), (2, [])], load_logic_config(), FPS)


def test_클립_범위는_여유를_두고_영상_안으로():
    _, events = PL.analyze(_seq(30, 2), load_logic_config(), FPS)
    ev = events[0]
    s, e = PL.clip_range(ev, FPS, 30, CLIP)
    assert s == max(0, ev.start_frame - 5) and e == min(29, ev.end_frame + 5)
    assert PL.clip_range(ev, FPS, 1, CLIP) == (0, 0)


def test_클립에서는_위반_구간_내내_빨강():
    records, events = PL.analyze(_seq(30, 2), load_logic_config(), FPS)
    ev = events[0]
    assert 7 in PL.highlight_ids(records[ev.start_frame], ev, ev.start_frame)  # 확정 전 프레임이라도 구간 안이면 빨강
    assert 7 not in PL.highlight_ids(PL.FrameRecord((), (), frozenset()), ev, ev.end_frame + 1)


def test_가로_축소():
    img = np.zeros((100, 400, 3), np.uint8)
    assert PL.fit_width(img, 200).shape[:2] == (50, 200)
    assert PL.fit_width(img, 0) is img and PL.fit_width(img, 800) is img


def _write_video(path, n: int) -> None:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (480, 200))
    for i in range(n):
        w.write(np.full((200, 480, 3), 30 + i, np.uint8))
    w.release()


def test_캡처_클립_전체영상_저장(tmp_path):
    video = tmp_path / "demo.avi"
    _write_video(video, 30)
    records, events = PL.analyze(_seq(30, 2), load_logic_config(), FPS)
    full = tmp_path / "out" / "videos" / "demo.webm"
    files = PL.render_outputs(read_frames(video), records, events, ["demo-001"], FPS, tmp_path / "out", CLIP,
                              load_render_config(), full)
    assert files[0].snapshot == "snapshots/demo-001.jpg" and files[0].clip == "clips/demo-001.webm"
    for p in (tmp_path / "out" / files[0].snapshot, tmp_path / "out" / files[0].clip, full):
        assert p.is_file() and p.stat().st_size > 0
    clip = list(read_frames(tmp_path / "out" / files[0].clip))
    assert len(clip) == files[0].clip_end_frame - files[0].clip_start_frame + 1


def test_이벤트_형식과_같은_영상_다시쓰기(tmp_path):
    _, events = PL.analyze(_seq(30, 2), load_logic_config(), FPS)
    start = datetime(2025, 9, 3, 7, 40, 50, tzinfo=timezone(timedelta(hours=9)))
    files = PL.EventFiles("snapshots/a-001.jpg", "clips/a-001.webm", 0, 29)
    rec = PL.event_record(events[0], "a-001", files, FPS, "a.mp4", "cam-01", start, "configured")
    assert rec["occurred_at"] == (start + timedelta(seconds=rec["start_sec"])).isoformat()
    assert rec["camera_id"] == "cam-01" and rec["status"] == "unreviewed" and rec["scooter_number"] is None

    path = tmp_path / "events.json"
    PL.write_events(path, [rec], "a.mp4")
    other = {**rec, "event_id": "b-001", "video": "b.mp4"}
    PL.write_events(path, [other], "b.mp4")
    merged = PL.write_events(path, [rec], "a.mp4")       # a를 다시 돌려도 중복되지 않는다
    assert sorted(e["event_id"] for e in merged) == ["a-001", "b-001"]

    from app.events import load_events                    # 대시보드가 그대로 읽을 수 있어야 한다
    assert {e.event_id for e in load_events(path)} == {"a-001", "b-001"}


def test_시작_시각():
    t, src = PL.parse_start_time("2025-09-03T07:40:50+09:00")
    assert src == "configured" and t.hour == 7
    assert PL.parse_start_time(None)[1] == "demo"
    assert PL.parse_start_time("2025-09-03T07:40:50")[0].tzinfo is not None


def test_저장소_설정_로딩():
    cfg = PL.load_pipeline_config()
    assert cfg.clip.fourcc == "VP80" and cfg.output_dir.name == "outputs"
