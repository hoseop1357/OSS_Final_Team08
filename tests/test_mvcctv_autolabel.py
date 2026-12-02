"""다각도 CCTV 자동 라벨 테스트: 라벨 읽기, 위치 분할, keyframe 보간, 탑승자 선택, 킥보드 박스."""
import json

import pytest

from src.data import mvcctv_autolabel as M
from src.data.roboflow_autolabel import KICKBOARD, PERSON, Box

LABEL = {
    "videos": [
        {"filename": "st_1_c1.mp4", "view": "c1", "cctv_distribution": "P6"},
        {"filename": "st_1_c2.mp4", "view": "c2", "cctv_distribution": "P6"},
    ],
    "annotations": {"evidence": {
        "c1": {"evidence_text": "프레임 범위 10~50에서 객체 1,2번이 연속 추적됨.", "frame_id": [30, 10],
               "obj_bbox": [[200, 200, 300, 400], [100, 100, 200, 300]]},
        "c2": {"evidence_text": "구간 정보 없음", "frame_id": [1], "obj_bbox": [[0, 0, 1, 1]]},
    }},
}


def test_라벨_읽기와_분할(tmp_path):
    p = tmp_path / "st_1.json"
    p.write_text(json.dumps(LABEL, ensure_ascii=False), encoding="utf-8")
    (v,) = M.parse_views(p)
    assert (v.video, v.location, v.start_frame, v.end_frame) == ("st_1_c1.mp4", "P6", 10, 50)
    assert [f for f, _ in v.keyframes] == [10, 30]  # 프레임 순서로 정렬
    assert M.split_of("P6", M.DEFAULT_SPLIT) == "train" and M.split_of("P99", M.DEFAULT_SPLIT) is None


def test_keyframe_보간():
    kfs = ((10, Box(100, 100, 200, 300)), (30, Box(200, 200, 300, 400)))
    assert M.guide_box(kfs, 20) == Box(150, 150, 250, 350)
    assert M.guide_box(kfs, 30) == Box(200, 200, 300, 400)
    assert M.guide_box(kfs, 9) is None and M.guide_box(kfs, 31) is None


def test_같은_킥보드_판정():
    main = Box(100, 100, 150, 300)
    assert M.same_kickboard(Box(105, 90, 150, 280), main)       # 바로 뒤 사람
    assert not M.same_kickboard(Box(300, 100, 350, 300), main)  # 옆 보행자
    assert not M.same_kickboard(Box(100, 0, 150, 150), main)    # 멀리 앞선 사람(발 높이 차이)


def test_프레임_라벨_앞뒤_2인과_보행자():
    guide = Box(100, 100, 150, 300)
    front, rear, walker = Box(100, 100, 150, 300), Box(108, 90, 148, 285), Box(400, 100, 450, 300)
    labels, n, reason = M.label_frame(guide, [front, rear, walker], 1920, 1080)
    assert reason == "ok" and n == 2
    kb = [b for c, b in labels if c == KICKBOARD]
    assert len(kb) == 1 and len([b for c, b in labels if c == PERSON]) == 3  # 보행자도 person 라벨
    k = kb[0]
    assert k.x1 == 100 and k.x2 == 150
    assert k.y1 == pytest.approx(90 + 0.4 * 195)      # 손잡이 높이: 탑승자 중 가장 높은 머리 + 키의 40%
    assert k.y2 == pytest.approx(300 + 0.06 * 200)    # 바퀴만큼 아래로


def test_일부만_감싼_중복_박스_제거():
    whole = Box(100, 100, 150, 300)
    upper = Box(105, 105, 145, 200)         # 같은 사람 상반신: 안에 다 들어가고 키가 절반
    rear = Box(108, 80, 148, 280)           # 뒷사람: 머리가 위로 나와 있음
    walker = Box(400, 100, 450, 300)
    assert M.drop_parts([whole, upper, rear, walker]) == [whole, rear, walker]


def test_프레임_라벨_버림():
    guide = Box(100, 100, 150, 300)
    assert M.label_frame(guide, [], 1920, 1080)[2] == "no_rider"
    assert M.label_frame(guide, [Box(60, 250, 190, 330)], 1920, 1080)[2] == "guide_mismatch"
