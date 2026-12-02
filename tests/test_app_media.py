"""검출 영상 페이지: 하이라이트 이미지 data URI 변환과 페이지 렌더링."""
import base64
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.media import encode_image

ROOT = Path(__file__).resolve().parents[1]


def _decode(uri: str) -> np.ndarray:
    assert uri.startswith("data:image/jpeg;base64,")
    raw = base64.b64decode(uri.split(",", 1)[1])
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def _write(path: Path, h: int, w: int) -> None:
    ok, buf = cv2.imencode(".png", np.full((h, w, 3), 127, np.uint8))
    buf.tofile(str(path))  # 한글 경로에도 쓰기


def test_큰_이미지는_긴_변을_줄인다(tmp_path):
    p = tmp_path / "하이라이트.png"  # 한글 파일 이름
    _write(p, 3200, 1600)
    img = _decode(encode_image(p, 1000))
    assert img.shape[:2] == (1000, 500)


def test_작은_이미지는_키우지_않는다(tmp_path):
    p = tmp_path / "small.png"
    _write(p, 120, 200)
    assert _decode(encode_image(p, 1000)).shape[:2] == (120, 200)


def test_읽을_수_없는_파일(tmp_path):
    p = tmp_path / "broken.jpg"
    p.write_bytes(b"not an image")
    with pytest.raises(ValueError):
        encode_image(p, 1000)


def test_검출_영상_페이지가_샘플_이벤트로_그려진다(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("KB_EVENTS_FILE", str(ROOT / "app" / "sample_data" / "events.json"))
    at = AppTest.from_file(str(ROOT / "app" / "views" / "camera.py"), default_timeout=60).run()
    assert not at.exception
    labels = [b.label for b in at.button]
    assert {"위반 확인", "오탐", "되돌리기"} <= set(labels)
    assert any("kb-side-img" in m.value for m in at.markdown)  # 하이라이트는 한 장, 오른쪽 패널 안에
