"""탑승 인원 분류 모델 학습 (YOLO26n-cls).

사용 예:
    python -m src.train.train_count --config configs/train_count_v0.yaml
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    p = argparse.ArgumentParser(description="탑승 인원 분류(1명/2명 이상) 학습")
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "train_count_v0.yaml")
    p.add_argument("--data", type=Path, help="설정 파일의 data 대신 쓸 분류 데이터 폴더")
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    from ultralytics import YOLO

    name = f"{datetime.now():%Y%m%d-%H%M}_{cfg['experiment']['name']}_{cfg['train']['imgsz']}"
    model = YOLO(cfg["model"])
    model.train(data=str(args.data or cfg["data"]), project=str(ROOT / cfg["output"]["project"]), name=name,
                **cfg["train"])


if __name__ == "__main__":
    main()
