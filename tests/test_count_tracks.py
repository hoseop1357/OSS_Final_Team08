"""추적 단위 정답 매칭(track_feats)과 판정 규칙 평가(eval_count_tracks). 가짜 박스와 가짜 특징만 쓴다."""
import json

from src.train.count_judge import TrackObs
from src.train.eval_count_tracks import score, select
from src.train.track_feats import cover, far_from_gt, load_keyframes, match_track

KB = (100, 300, 140, 340)
RIDER = (95, 180, 145, 330)


def obs(f, kb=KB, riders=(RIDER,)):
    return TrackObs(f, kb, tuple(riders), 0.9)


def test_cover_ratio_of_gt_box():
    assert cover((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert cover((0, 0, 5, 10), (0, 0, 10, 10)) == 0.5
    assert cover((20, 20, 30, 30), (0, 0, 10, 10)) == 0.0


def test_match_track_needs_overlap_near_keyframe():
    track = [obs(f) for f in range(10, 20)]
    assert match_track(track, [(12, RIDER)], tol=2, min_cover=0.3) == 1
    assert match_track(track, [(40, RIDER)], tol=2, min_cover=0.3) == 0  # 키프레임 근처에 관측 없음
    assert match_track(track, [(12, (900, 100, 950, 200))], tol=2, min_cover=0.3) == 0  # 다른 위치


def test_far_from_gt_by_time_or_space():
    kfs = [(50, RIDER)]
    early = [obs(f) for f in range(0, 10)]
    same_time_far = [obs(f, kb=(1500, 300, 1540, 340), riders=((1495, 180, 1545, 330),)) for f in range(45, 55)]
    same_time_near = [obs(f) for f in range(45, 55)]
    assert far_from_gt(early, (40, 60), kfs, 5)
    assert far_from_gt(same_time_far, (40, 60), kfs, 5)
    assert not far_from_gt(same_time_near, (40, 60), kfs, 5)
    assert not far_from_gt(early, None, kfs, 5)


def test_load_keyframes_parses_range(tmp_path):
    d = tmp_path / "st_e1"
    d.mkdir()
    ev = {"annotations": {"evidence": {"c1": {"evidence_text": "프레임 범위 72~252에서 ...", "frame_id": [72, 122],
                                              "obj_bbox": [[1, 2, 3, 4], [5, 6, 7, 8]]}}}}
    (d / "st_e1.json").write_text(json.dumps(ev, ensure_ascii=False), encoding="utf-8")
    rng, kfs = load_keyframes(tmp_path, "st_e1_c1.mp4")
    assert rng == (72, 252) and kfs == [(72, (1, 2, 3, 4)), (122, (5, 6, 7, 8))]
    assert load_keyframes(tmp_path, "st_e9_c1.mp4") == (None, [])


def row(f, prob, sharp=10.0, area=1000, edge=False):
    return {"f": f, "prob": prob, "sharp": sharp, "area": area, "edge": edge, "conf": 0.9, "riders": 1}


def test_select_sharp_prefers_sharp_large_frames():
    rows = [row(0, 0.1, sharp=5), row(1, 0.9, sharp=50), row(2, 0.2, sharp=99, area=100)]
    assert [r["f"] for r in select(rows, 1, "sharp")] == [1]  # 작은 프레임(2)은 후보에서 빠짐


def test_score_counts_hit_only_on_gt_track():
    p = {"min_rider_frames": 1, "min_dur_sec": 0.0, "select": "chunk", "k": 1, "threshold": 0.5, "min_votes": 1}
    gt = {"gt": True, "far": False, "moved": True, "n_rider_frames": 5, "start": 0, "end": 30, "frames": [row(0, 0.1)]}
    wrong = {"gt": False, "far": True, "moved": True, "n_rider_frames": 5, "start": 0, "end": 30, "frames": [row(0, 0.9)]}
    r = score([{"fps": 30, "tracks": [gt, wrong]}], p)
    assert r["hit"] == 0 and r["fp"] == 1 and r["far_fp"] == 1 and r["gt_found"] == 1
