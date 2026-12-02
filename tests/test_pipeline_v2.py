"""pipeline_v2의 하이라이트 보조 함수(선명도, 박스 이동, 설정 읽기). 모델·영상 없이 시험한다."""
import cv2
import numpy as np

from src.train.count_judge import TrackObs
from src.train.pipeline_v2 import load_config, long_enough, sharpness, shift_boxes


def test_sharpness_prefers_sharp_image():
    rng = np.random.default_rng(0)
    img = (rng.random((200, 100, 3)) * 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(img, (15, 15), 5)
    assert sharpness(img) > sharpness(blurred)


def test_sharpness_handles_empty_crop():
    assert sharpness(np.zeros((0, 0, 3), np.uint8)) == 0.0


def test_shift_boxes_to_upscaled_crop():
    assert shift_boxes([(110, 220, 130, 260)], (100, 200), 4) == [(40, 80, 120, 240)]


def test_config_has_highlight_and_smaller_clips():
    cfg = load_config()
    assert 0 < cfg.highlight["min_area_ratio"] <= 1
    assert cfg.clip.max_width <= 960


def test_long_enough_by_track_span():
    kb, rider = (100, 300, 140, 340), (95, 180, 145, 330)
    obs = [TrackObs(f, kb, (rider,), 0.9) for f in (0, 10, 29)]
    assert not long_enough(obs, 30.0, 1.0)  # 29프레임 = 0.97초
    assert long_enough(obs + [TrackObs(30, kb, (rider,), 0.9)], 30.0, 1.0)
    assert not long_enough([], 30.0, 0.0)


def test_service_uses_recommended_rule():
    c = load_config().count
    assert (c["min_rider_frames"], c["min_dur_sec"], c["threshold"], c["min_votes"]) == (15, 1.0, 0.8, 2)
