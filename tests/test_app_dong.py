"""지도 동 묶음(동 이름 추출, 동별 묶기·건수)."""
from app.events import Camera, dong_counts, dong_of, group_by_dong, load_events


def cam(i, place, lat=36.5, lon=127.2):
    return Camera(id=i, name=i, lat=lat, lon=lon, place=place)


def test_dong_of_reads_first_word():
    assert dong_of(cam("a", "소담동 한누리대로·소담로 교차로")) == "소담동"
    assert dong_of(cam("b", "")) == "기타"
    assert dong_of(cam("c", "세종로 교차로")) == "기타"


def test_group_by_dong_centroid_and_order():
    cs = [cam("a", "종촌동 x", 36.0, 127.0), cam("b", "소담동 y", 36.4, 127.4), cam("c", "종촌동 z", 36.2, 127.2)]
    g = group_by_dong(cs)
    assert [x.name for x in g] == ["종촌동", "소담동"]
    assert g[0].camera_ids == ("a", "c") and abs(g[0].lat - 36.1) < 1e-9 and abs(g[0].lon - 127.1) < 1e-9


def test_dong_counts_skips_false_positive():
    ev = load_events("app/sample_data/events.json")
    cams = [cam(e.camera_id, "가동 x") for e in ev]
    total = sum(1 for e in ev if e.counted)
    assert dong_counts(ev, cams) == ({"가동": total} if total else {})
