"""AI Hub 자동 라벨 v0 테스트: 탑승 인원 일치 검사, 박스 합치기, 이미지 단위 라벨."""
from src.data import aihub_autolabel as A
from src.data.roboflow_autolabel import KICKBOARD, PERSON, Box

GROUP = Box(100, 100, 200, 300)
FRONT = Box(110, 100, 160, 295, 0.9)
REAR = Box(140, 110, 190, 298, 0.6)
WALKER = Box(500, 100, 550, 300, 0.9)


def test_인원_일치():
    assert A.rider_count_ok(0, 1) and not A.rider_count_ok(0, 2) and not A.rider_count_ok(0, 0)
    assert A.rider_count_ok(1, 2) and A.rider_count_ok(1, 3) and not A.rider_count_ok(1, 1)
    assert A.rider_count_ok(2, 1) and not A.rider_count_ok(2, 0)


def test_넓히기와_자르기():
    assert A.expand_box(GROUP, 2.0, 1000, 1000) == Box(50, 0, 250, 400)
    assert A.expand_box(Box(0, 0, 10, 10), 3.0, 20, 20) == Box(0, 0, 20, 20)


def test_겹친_박스는_신뢰도_높은_쪽():
    dup = Box(111, 101, 161, 296, 0.5)
    assert A.merge_persons([[dup], [FRONT, WALKER]], 0.6) == [FRONT, WALKER]


def test_2인_탑승_이미지():
    labels, counts, reason = A.label_image([(1, GROUP)], [FRONT, REAR, WALKER], 0.4)
    assert reason == "ok" and counts == [2]
    assert [c for c, _ in labels] == [KICKBOARD, PERSON, PERSON, PERSON]  # 행인도 person으로 남긴다


def test_뒷사람을_못_찾으면_버림():
    labels, counts, reason = A.label_image([(1, GROUP)], [FRONT, WALKER], 0.4)
    assert labels is None and counts == [1] and reason == "mismatch_multi_rider_1"


def test_1인인데_두명이면_버림():
    assert A.label_image([(0, GROUP)], [FRONT, REAR], 0.4)[0] is None
