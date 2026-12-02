"""화면용 이미지 변환: 로컬 이미지 파일을 HTML <img>에 바로 넣을 수 있는 data URI로 바꾼다.

st.image는 높이를 지정할 수 없어 하이라이트 이미지가 열 너비만큼 커진다. 검출 영상 페이지는 하이라이트를
HTML로 그려 옆의 영상 높이에 맞추므로, 이미지를 data URI로 넘긴다. 전송량을 줄이려고 긴 변을 줄이고 JPEG로 다시 저장한다.
"""
from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np


def encode_image(path: Path | str, max_side: int, quality: int = 88) -> str:
    """이미지 파일을 긴 변 max_side 이하의 JPEG data URI로 바꾼다. 작은 이미지는 키우지 않는다.

    Windows 한글 경로에서도 읽히도록 cv2.imread 대신 np.fromfile + cv2.imdecode를 쓴다.
    """
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"이미지를 읽을 수 없습니다: {path}")
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError(f"JPEG로 바꾸지 못했습니다: {path}")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
