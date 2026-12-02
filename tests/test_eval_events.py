"""영상 이벤트 평가 테스트: 정답 구간 읽기, 겹침 판정, 집계, 탐지 캐시로 다시 판정."""
import json

from src.logic.config import load_logic_config
from src.train import eval_events as E
from src.train.predict import frame_to_dict, write_json
from tests.test_pipeline import _seq

LABEL = {
    "videos": [{"filename": "st_1_c1.mp4", "view": "c1"}, {"filename": "st_1_c2.mp4", "view": "c2"}],
    "annotations": {"evidence": {
        "c1": {"evidence_text": "프레임 범위 72~252에서 객체 1,2번이 연속 추적됨."},
        "c2": {"evidence_text": "구간 정보 없음"},
    }},
}


def test_정답_구간_읽기(tmp_path):
    p = tmp_path / "st_1.json"
    p.write_text(json.dumps(LABEL, ensure_ascii=False), encoding="utf-8")
    assert E.parse_label(p) == [E.GroundTruth("st_1_c1.mp4", 72, 252)]
    assert set(E.load_ground_truth(tmp_path)) == {"st_1_c1.mp4"}


def test_겹침과_여유():
    assert E.overlaps((10, 20), (20, 30), 0)
    assert not E.overlaps((10, 19), (25, 30), 5) and E.overlaps((10, 20), (25, 30), 5)


def test_영상_점수와_집계():
    gt = E.GroundTruth("a.mp4", 100, 200)
    hit = E.score_video(gt, [(120, 150), (400, 450)], 10)
    miss = E.score_video(gt, [], 10)
    assert hit["hit"] and hit["extra"] == 1 and hit["delay_frames"] == 20
    assert not miss["hit"] and miss["delay_frames"] is None
    assert E.summarize([hit, miss]) == {"videos": 2, "hit": 1, "recall": 0.5, "extra_events": 1, "videos_with_extra": 1}


def test_캐시로_다시_판정(tmp_path):
    path = tmp_path / "v.json"
    write_json({"fps": 10.0, "frames": [frame_to_dict(i, d) for i, d in _seq(30, 2)]}, path)
    events = E.judge_cached(path, load_logic_config())
    assert len(events) == 1 and events[0][0] <= events[0][1]
