"""탑승 인원 분류 평가: 출처별(aihub / cctv / cctvwalk) multi 클래스 Precision·Recall·F1.

사용 예:
    python -m src.train.eval_count --weights runs/classify/<실행>/weights/best.pt --data C:/kickboard_data/count_v0 --split test
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser(description="탑승 인원 분류 출처별 평가")
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--thres", type=float, nargs="+", default=[0.5, 0.7, 0.9], help="multi 확률 임계값")
    args = ap.parse_args()
    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    multi_idx = [k for k, v in model.names.items() if v == "multi"][0]
    rows = []  # (출처, 정답 multi?, multi 확률)
    for cls in ("single", "multi"):
        files = sorted((args.data / args.split / cls).glob("*.jpg"))
        for i in range(0, len(files), 256):
            for f, r in zip(files[i:i + 256], model.predict([str(x) for x in files[i:i + 256]], verbose=False, imgsz=224)):
                rows.append((f.name.split("_")[0], cls == "multi", float(r.probs.data[multi_idx])))
    out = {}
    for t in args.thres:
        by = defaultdict(lambda: [0, 0, 0, 0])  # tp fp fn tn
        for src, y, p in rows:
            for key in (src, "all"):
                c = by[key]
                c[0 if y and p >= t else 1 if (not y) and p >= t else 2 if y else 3] += 1
        out[str(t)] = {k: {**prf(*v[:3]), "tp": v[0], "fp": v[1], "fn": v[2], "tn": v[3]} for k, v in sorted(by.items())}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (args.weights.parent.parent / f"eval_count_{args.split}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                                             encoding="utf-8")


if __name__ == "__main__":
    main()
