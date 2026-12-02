"""탑승 인원 분류 데이터: ROI, 정사각형 자르기, CCTV 프레임 분류."""
import numpy as np

from src.train import rider_count_data as R


def test_탑승자_ROI():
    kb = (100, 200, 140, 300)
    front, rear, walker = (98, 120, 142, 295), (104, 110, 138, 290), (400, 120, 440, 300)
    rs = R.riders_of(kb, [front, rear, walker], 0.1)
    assert rs == [front, rear]
    assert R.rider_roi(kb, rs) == (98, 110, 142, 300)
    assert R.rider_roi(kb, []) == (100, 200 - 0.8 * 100, 140, 300)  # 탑승자 없으면 위로 늘림


def test_정사각형_자르기는_비율을_유지():
    img = np.zeros((1080, 1920, 3), np.uint8)
    img[100:300, 500:550] = 255  # 세로로 긴 흰 영역
    out = R.square_crop(img, (500, 100, 550, 300), pad_ratio=0.0, size=256)
    assert out.shape == (256, 256, 3)
    assert out[128, 128].tolist() == [255, 255, 255]      # 가운데는 내용
    assert out[128, 5].tolist() == [114, 114, 114]        # 좌우는 패딩
    assert R.square_crop(img, (10, 10, 10, 50)) is None   # 폭 0


def test_위쪽_모자이크():
    img = np.random.default_rng(0).integers(0, 255, (100, 40, 3), dtype=np.uint8)
    out = R.mosaic_top(img, 0.3, 4)
    assert (out[30:] == img[30:]).all()                    # 아래는 그대로
    assert len(np.unique(out[:30, :, 0])) <= 4 * 3 + 1     # 위쪽은 큰 칸 몇 개로 뭉개짐
    assert (R.mosaic_top(img, 0.0, 4) == img).all()


def test_저화질_증강은_크기를_유지하고_세부를_뭉갠다():
    rng = np.random.default_rng(0)
    img = np.random.default_rng(1).integers(0, 255, (300, 120, 3), dtype=np.uint8)
    out = R.degrade(img, rng, 36, 40)
    assert out.shape == img.shape
    assert out.astype(float).std() < img.astype(float).std()  # 고주파(잡음) 성분이 줄어듦


def test_프레임_이름():
    assert R.frame_of("st_e4668_c1_00072") == ("st_e4668_c1", 72)
    assert R.frame_of("garbage") is None


def test_CCTV_프레임_분류():
    labels = [(0, (100, 200, 140, 300)), (1, (98, 120, 142, 295)), (1, (400, 100, 440, 300)), (1, (700, 700, 710, 720))]
    multi, walkers = R.cctv_crops(labels, (50, 80), 60, 0.1, 60)
    assert multi == [(98, 120, 142, 300)]
    assert walkers == [(400, 100, 440, 300)]              # 작은 사람(20px)은 뺀다
    multi, _ = R.cctv_crops(labels, (50, 80), 90, 0.1, 60)
    assert multi == []                                     # 정답 구간 밖이면 multi로 쓰지 않는다
