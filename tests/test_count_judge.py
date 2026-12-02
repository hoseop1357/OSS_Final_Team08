"""추적 단위 인원 분류 판정: 후보 선정, 대표 프레임 선택, 투표."""
from src.logic.association import Detection
from src.logic.config import load_logic_config
from src.train import count_judge as J


def obs(i, x, riders=1, conf=0.8, w=40):
    kb = (x, 200, x + w, 300)
    rs = tuple((x, 100 + 5 * r, x + w, 295) for r in range(riders))
    return J.TrackObs(i, kb, rs, conf)


def test_수집은_킥보드_ID별로_모은다():
    cfg = load_logic_config()
    frames = [(i, [Detection("kickboard", (100 + i, 200, 140 + i, 300), 0.9, 7),
                   Detection("person", (100 + i, 100, 140 + i, 295), 0.9, 8)]) for i in range(3)]
    infos, tracks = J.collect(frames, cfg)
    assert len(infos) == 3 and list(tracks) == [7]
    assert [o.frame_idx for o in tracks[7]] == [0, 1, 2] and all(o.rider_boxes for o in tracks[7])


def test_후보는_탑승자와_이동이_있어야():
    moving = [obs(i, 100 + 10 * i) for i in range(10)]
    parked = [obs(i, 100) for i in range(10)]
    empty = [obs(i, 100 + 10 * i, riders=0) for i in range(10)]
    assert J.is_candidate(moving, 5, 0.3)
    assert not J.is_candidate(parked, 5, 0.3)      # 정차
    assert not J.is_candidate(empty, 5, 0.3)       # 탑승자 없음
    assert not J.is_candidate(moving[:3], 5, 0.3)  # 너무 짧음


def test_대표_프레임은_구간마다_하나_가장자리는_피한다():
    track = [obs(i, 100 + 10 * i) for i in range(10)]
    track[1] = obs(1, 110, conf=0.99)                 # 첫 구간에서 신뢰도 최고
    track[7] = obs(7, 0, conf=0.99)                   # 화면 왼쪽 끝에 잘림
    chosen = J.select_frames(track, 2, 1920, 1080)
    assert [o.frame_idx for o in chosen][0] == 1
    assert chosen[1].frame_idx != 7
    assert J.select_frames([obs(0, 0, riders=0)], 3, 1920, 1080) == []


def test_투표와_확정_시점():
    assert J.decide([10, 20, 30], [0.9, 0.2, 0.85], 0.8, 2) == (True, 30)
    assert J.decide([30, 10, 20], [0.85, 0.9, 0.2], 0.8, 2) == (True, 30)   # 시간 순으로 센다
    assert J.decide([10, 20], [0.9, 0.5], 0.8, 2) == (False, None)
    d = J.judge_track(7, [obs(5, 100), obs(40, 300)], [obs(10, 100), obs(30, 200)], [0.9, 0.95], 0.8, 2)
    assert d.suspect and d.decision_frame == 30 and (d.start_frame, d.end_frame) == (5, 40) and d.max_prob == 0.95
