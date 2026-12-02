"""대시보드 형식 v2: 이벤트의 판정 근거 항목, tracks.json 읽기, 운영자 확인 저장."""
import json

from app.events import Event, find_tracks, load_events, load_tracks
from app.reviews import apply_reviews, load_reviews, save_review

V2 = {"event_id": "evt-1", "occurred_at": "2026-12-01T10:00:00+09:00", "camera_id": "cam-01",
      "kickboard_track_id": 7, "rider_count": 2, "confidence": 0.91, "video": "st_e4751_c1.mp4",
      "track": {"start_frame": 30, "end_frame": 300, "start_sec": 1.0, "end_sec": 10.0},
      "judge": {"method": "count_cls", "model": "count-v2", "prob": 0.91, "threshold": 0.8},
      "evidence": [{"image": "evidence/evt-1_0.jpg", "frame_idx": 120, "prob": 0.91}],
      "seg_image": "evidence/evt-1_seg.jpg"}


def test_v2_항목과_기존_형식(tmp_path):
    old = {k: V2[k] for k in ("event_id", "occurred_at", "camera_id", "rider_count")}
    p = tmp_path / "events.json"
    p.write_text(json.dumps({"events": [V2, old]}), encoding="utf-8")
    new_e, old_e = load_events(p)
    assert new_e.track_span == (1.0, 10.0) and new_e.judge["prob"] == 0.91
    assert new_e.evidence[0]["frame_idx"] == 120 and new_e.seg_image.endswith("seg.jpg")
    assert new_e.video == "st_e4751_c1.mp4"
    assert old_e.evidence == [] and old_e.track_span is None and old_e.judge == {} and old_e.seg_image is None


def test_tracks_읽기(tmp_path):
    d = tmp_path / "st_e4751_c1"
    d.mkdir()
    (d / "tracks.json").write_text(json.dumps({
        "video": "st_e4751_c1.mp4", "camera_id": "cam-01", "fps": 30, "annotated": "annotated.webm",
        "tracks": [{"track_id": 9, "status": "candidate", "max_prob": 0.2, "start_sec": 5, "end_sec": 8},
                   {"track_id": 7, "status": "suspect", "max_prob": 0.9, "start_sec": 1, "end_sec": 10,
                    "event_id": "evt-1"}]}), encoding="utf-8")
    vt = load_tracks(d / "tracks.json")
    assert [t.track_id for t in vt.tracks] == [7, 9]       # 시작 시각 순
    assert vt.n_suspect == 1 and vt.base_dir == d
    assert len(find_tracks(tmp_path)) == 1


def test_모의_대여_기록은_검출과_맞물린다(tmp_path):
    from app.events import load_cameras, load_events
    from app.mock_rentals import build
    from app.rentals import find_rentals
    from pathlib import Path

    cams = Path(__file__).resolve().parents[1] / "app" / "config" / "cameras.yaml"
    p = tmp_path / "events.json"
    p.write_text(json.dumps({"events": [V2]}), encoding="utf-8")
    rentals = build(p, cams, n_noise=5)
    assert build(p, cams, n_noise=5)[0]["scooter_number"] == rentals[0]["scooter_number"]  # 같은 이벤트 → 같은 번호
    (e,) = load_events(p)
    cam = {c.id: c for c in load_cameras(cams)}["cam-01"]
    status, hits = find_rentals(rentals, e.occurred_at, cam.lat, cam.lon, 60, 20)
    assert status in ("matched", "ambiguous") and hits[0].scooter_number == rentals[0]["scooter_number"]


def test_비밀_링크_키(tmp_path):
    from app.auth import key_ok, new_key, read_key

    p = tmp_path / "access_key.txt"
    assert read_key(p) is None
    k = new_key(p)
    assert read_key(p) == k and len(k) >= 30
    assert key_ok(k, k) and not key_ok("x", k) and not key_ok(None, k) and not key_ok(k, None)


def test_운영자_확인_저장(tmp_path):
    p = tmp_path / "reviews.json"
    save_review(p, "evt-1", "false_positive")
    e = Event("evt-1", None, "cam-01", 7, None, 2, 0.9, "unreviewed", None)
    (r,) = apply_reviews([e], load_reviews(p))
    assert r.status == "false_positive" and not r.counted
