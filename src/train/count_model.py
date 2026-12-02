"""인원 분류 모델(YOLO26n-cls) 래퍼: 프레임과 킥보드 관측을 받아 '2명 이상' 확률을 돌려준다.
학습 데이터와 같은 자르기(rider_roi + square_crop, 위쪽 모자이크)를 쓴다."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.train.count_judge import TrackObs
from src.train.rider_count_data import rider_roi, square_crop


class CountClassifier:
    def __init__(self, weights: Path | str, mosaic_ratio: float = 0.3, imgsz: int = 224, device: int | str = 0) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.multi = next(k for k, v in self.model.names.items() if v == "multi")
        self.mosaic_ratio, self.imgsz, self.device = mosaic_ratio, imgsz, device

    def crop(self, image: np.ndarray, o: TrackObs) -> np.ndarray | None:
        return square_crop(image, rider_roi(o.kickboard_box, o.rider_boxes), mosaic_ratio=self.mosaic_ratio)

    def probs(self, items: Sequence[tuple[np.ndarray, TrackObs]]) -> list[float]:
        """[(프레임 이미지, 관측)] -> '2명 이상' 확률 목록. 자를 수 없는 관측은 0."""
        crops = [self.crop(img, o) for img, o in items]
        valid = [c for c in crops if c is not None]
        out = iter(self.model.predict(valid, imgsz=self.imgsz, device=self.device, verbose=False)) if valid else iter(())
        return [float(next(out).probs.data[self.multi]) if c is not None else 0.0 for c in crops]
