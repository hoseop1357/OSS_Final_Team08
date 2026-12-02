"""끊긴 추적 ID 잇기(src/logic/tracker.py) 단위 테스트. 가짜 박스만 쓴다."""
from pathlib import Path

import pytest

from src.logic.association import Detection
from src.logic.tracker import (
    StitchConfig, TrackSegment, load_stitch_config, relabel, segments_from_frames, stitch_tracks,
)

CFG = StitchConfig(max_gap_sec=1.0, max_dist_ratio=1.5, max_size_ratio=1.5)
FPS = 10.0  # 1초 = 10프레임


def seg(tid, start, end, first_x, last_x=None, w=40.0, y=100.0):
    """가로로 움직이는 킥보드 조각. 박스 너비 w, 왼쪽 x 좌표로 위치를 준다."""
    last_x = first_x if last_x is None else last_x
    return TrackSegment(tid, start, end, (first_x, y, first_x + w, y + 30), (last_x, y, last_x + w, y + 30))


# --- 설정 ---

def test_load_stitch_config_from_repo():
    cfg = load_stitch_config()
    assert cfg.max_gap_sec > 0 and cfg.max_dist_ratio > 0 and cfg.max_size_ratio >= 1


def test_load_stitch_config_missing(tmp_path: Path):
    p = tmp_path / "logic.yaml"
    p.write_text("conf_thres: 0.25\n", encoding="utf-8")
    with pytest.raises(KeyError):
        load_stitch_config(p)
    p.write_text("stitch:\n  max_gap_sec: 1.0\n", encoding="utf-8")
    with pytest.raises(KeyError):
        load_stitch_config(p)


# --- 잇기 ---

def test_close_gap_is_stitched():
    m = stitch_tracks([seg(1, 0, 20, 0, 100), seg(5, 25, 40, 120)], CFG, FPS)
    assert m == {1: 1, 5: 1}


def test_gap_too_long_not_stitched():
    m = stitch_tracks([seg(1, 0, 20, 0, 100), seg(5, 31, 40, 110)], CFG, FPS)  # 11프레임 > 1초
    assert m == {1: 1, 5: 5}


def test_gap_exactly_at_limit_is_stitched():
    assert stitch_tracks([seg(1, 0, 20, 0, 100), seg(5, 30, 40, 110)], CFG, FPS)[5] == 1  # 10프레임 = 1초


def test_far_away_not_stitched():
    m = stitch_tracks([seg(1, 0, 20, 0, 100), seg(5, 25, 40, 400)], CFG, FPS)  # 300px > 40 x 1.5
    assert m[5] == 5


def test_different_size_not_stitched():
    m = stitch_tracks([seg(1, 0, 20, 0, 100, w=40), seg(5, 25, 40, 105, w=80)], CFG, FPS)  # 너비 2배
    assert m[5] == 5


def test_overlapping_in_time_not_stitched():
    # 같은 시각에 함께 보인 두 조각은 다른 킥보드
    m = stitch_tracks([seg(1, 0, 20, 0, 100), seg(5, 20, 40, 100)], CFG, FPS)
    assert m[5] == 5


def test_chain_of_three_uses_first_id():
    m = stitch_tracks([seg(3, 0, 10, 0, 50), seg(7, 14, 30, 60, 150), seg(9, 35, 50, 160)], CFG, FPS)
    assert m == {3: 3, 7: 3, 9: 3}


def test_two_kickboards_each_keep_their_own_continuation():
    # 킥보드 A(위쪽 y=100)와 B(아래쪽 y=400)가 동시에 끊겼다가 다시 잡힘
    segs = [seg(1, 0, 20, 0, 100, y=100), seg(2, 0, 20, 0, 100, y=400),
            seg(8, 24, 40, 110, y=400), seg(9, 24, 40, 110, y=100)]
    assert stitch_tracks(segs, CFG, FPS) == {1: 1, 2: 2, 8: 2, 9: 1}


def test_one_tail_links_only_once_and_prefers_shorter_gap():
    # 조각 1 뒤에 이을 수 있는 후보가 둘이면 간격이 짧은 쪽(5)만 잇는다. 6은 5 뒤로도 못 이음(시간 겹침)
    m = stitch_tracks([seg(1, 0, 20, 0, 100), seg(5, 23, 40, 110), seg(6, 26, 40, 110)], CFG, FPS)
    assert m == {1: 1, 5: 1, 6: 6}


def test_empty_and_single():
    assert stitch_tracks([], CFG, FPS) == {}
    assert stitch_tracks([seg(4, 0, 10, 0)], CFG, FPS) == {4: 4}


def test_zero_width_box_not_stitched():
    m = stitch_tracks([seg(1, 0, 20, 0, 100, w=0), seg(5, 25, 40, 100, w=0)], CFG, FPS)
    assert m[5] == 5


def test_invalid_fps():
    with pytest.raises(ValueError):
        stitch_tracks([seg(1, 0, 10, 0)], CFG, 0)


# --- 탐지에서 조각 만들기, ID 바꾸기 ---

def kb(tid, x):
    return Detection("kickboard", (x, 100, x + 40, 130), 0.9, tid)


def test_segments_from_frames_ignores_person_and_untracked():
    frames = [
        (0, [kb(1, 0), Detection("person", (0, 0, 10, 10), 0.9, 1), kb(None, 300)]),
        (1, [kb(1, 10)]),
        (5, [kb(2, 60)]),
    ]
    s1, s2 = segments_from_frames(frames)
    assert (s1.track_id, s1.start_frame, s1.end_frame, s1.first_box[0], s1.last_box[0]) == (1, 0, 1, 0, 10)
    assert (s2.track_id, s2.start_frame, s2.end_frame) == (2, 5, 5)


def test_segments_from_no_frames():
    assert segments_from_frames([]) == []


def test_relabel_keeps_unknown_and_none():
    dets = [kb(5, 0), kb(None, 0), kb(42, 0)]
    out = relabel(dets, {5: 1})
    assert [d.track_id for d in out] == [1, None, 42]
    assert dets[0].track_id == 5  # 원본은 그대로
