"""파이프라인 v2: 영상 → 탐지·추적 → 추적 단위 대표 프레임 인원 분류 → 다중 탑승 의심(빨강) / 정상(초록)
→ 결과 영상·하이라이트 클립·근거 이미지(대표 프레임, 사람별 segmentation) → outputs/events.json, tracks.json.

판정 규칙은 src/train/count_judge.py(순수 함수), 설정은 configs/train_pipeline_v2.yaml.
개인정보: 저장하는 모든 이미지·영상은 사람 머리 모자이크(render.blur_heads)를 먼저 거친다. 원본 프레임은 저장하지 않는다.

사용 예:
    python -m src.train.pipeline_v2 --weights runs/train/<탐지 실행>/weights/best.pt \
        --predict-config configs/train_predict_auto.yaml --video <영상.mp4> --camera cam-01 --save-video
    # 이미 저장한 탐지 캐시(eval_events.py 형식)가 있으면 --cache로 탐지를 건너뛴다
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from src.logic.association import Box, Detection
from src.logic.config import load_logic_config
from src.train.count_judge import FrameInfo, TrackDecision, collect, is_candidate, judge_track, select_frames
from src.train.pipeline import ClipConfig, _Writer, parse_start_time, write_events
from src.train.predict import PredictError, VideoDetector, iter_video, load_predict_config, read_frames, read_video_info
from src.train.rider_count_data import rider_roi
from src.utils.render import RenderConfig, blur_heads, load_render_config, save_image

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "train_pipeline_v2.yaml"
RED, GREEN = (49, 49, 224), (80, 175, 18)          # BGR (화면 테마의 빨강·초록)
SEG_COLORS = [(60, 76, 231), (219, 152, 52), (113, 204, 46), (15, 196, 241), (182, 89, 155)]
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass(frozen=True)
class V2Config:
    output_dir: Path
    camera_id: str
    count: dict[str, Any]
    seg: dict[str, Any]
    pad_ratio: float
    clip: ClipConfig
    highlight: dict[str, Any] = None  # type: ignore[assignment]


def load_config(path: Path | str = DEFAULT_CONFIG) -> V2Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    c = raw["clip"]
    out = Path(raw["output_dir"])
    return V2Config(out if out.is_absolute() else ROOT / out, str(raw["camera_id"]), dict(raw["count"]), dict(raw["seg"]),
                    float(raw["evidence"]["pad_ratio"]),
                    ClipConfig(float(c["pre_sec"]), float(c["post_sec"]), str(c["fourcc"]), str(c["ext"]), int(c["max_width"])),
                    dict(raw.get("highlight") or {}))


def sharpness(crop: np.ndarray) -> float:
    """폭 128로 맞춘 뒤 라플라시안 분산(클수록 선명). 크기가 달라도 비교할 수 있게 정규화한다."""
    if crop.size == 0:
        return 0.0
    g = cv2.cvtColor(cv2.resize(crop, (128, max(1, round(128 * crop.shape[0] / crop.shape[1])))), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def _area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def load_upscaler(cfg: V2Config) -> Any:
    """표시용 초해상도. 가중치가 없거나 불러오지 못하면 None(단순 확대로 대체)."""
    p = (cfg.highlight or {}).get("sr_weights")
    if not p or not Path(p).is_file():
        return None
    from src.train.sr import Upscaler

    return Upscaler(p)


def shift_boxes(boxes: Iterable[Box], off: tuple[int, int], scale: float) -> list[Box]:
    return [((b[0] - off[0]) * scale, (b[1] - off[1]) * scale, (b[2] - off[0]) * scale, (b[3] - off[1]) * scale) for b in boxes]


def _clip_box(b: Box, w: int, h: int) -> tuple[int, int, int, int] | None:
    x1, y1, x2, y2 = max(0, int(b[0])), max(0, int(b[1])), min(w, int(b[2])), min(h, int(b[3]))
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def draw_frame(image: np.ndarray, info: FrameInfo, red: dict[int, float], render_cfg: RenderConfig) -> np.ndarray:
    """머리 모자이크 → 킥보드·탑승자 박스. red: 이 프레임에서 빨강으로 그릴 킥보드 ID → 확률."""
    out = blur_heads(image, info.person_boxes, render_cfg)
    h, w = out.shape[:2]
    t = render_cfg.line_thickness
    for a in info.associations:
        is_red = a.kickboard_id in red
        color = RED if is_red else GREEN
        label = f"MULTI-RIDER {red[a.kickboard_id]:.0%}" if is_red else "OK"
        roi = _clip_box(rider_roi(a.kickboard_box, a.rider_boxes), w, h)
        if roi is None:
            continue
        cv2.rectangle(out, roi[:2], roi[2:], color, t + (1 if is_red else 0))
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.6, 2)
        y = max(th + 6, roi[1])
        cv2.rectangle(out, (roi[0], y - th - 6), (roi[0] + tw + 8, y), color, -1)
        cv2.putText(out, label, (roi[0] + 4, y - 4), FONT, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def crop_with_pad(image: np.ndarray, box: Box, pad: float) -> tuple[np.ndarray, tuple[int, int]]:
    h, w = image.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    x1, y1 = max(0, int(box[0] - pad * bw)), max(0, int(box[1] - pad * bh))
    x2, y2 = min(w, int(box[2] + pad * bw)), min(h, int(box[3] + pad * bh))
    return image[y1:y2, x1:x2].copy(), (x1, y1)


def upscale(img: np.ndarray, min_side: int = 360) -> np.ndarray:
    s = min_side / max(1, min(img.shape[:2]))
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) if s > 1 else img


def seg_overlay(seg_model: Any, raw_crop: np.ndarray, shown_crop: np.ndarray, conf: float, imgsz: int) -> tuple[np.ndarray, int]:
    """원본 ROI에서 사람 마스크를 구해, 모자이크된 ROI 위에 사람마다 다른 색으로 칠한다. (이미지, 분리된 사람 수)
    shown_crop은 raw_crop을 확대한 것이어도 된다(마스크는 원본에서 구해 shown 크기로 맞춘다)."""
    shown = upscale(shown_crop)
    raw = cv2.resize(raw_crop, (shown.shape[1], shown.shape[0]), interpolation=cv2.INTER_CUBIC)
    res = seg_model.predict(raw, classes=[0], conf=conf, imgsz=imgsz, verbose=False)[0]
    out = shown.copy()
    polys = res.masks.xy if res.masks is not None else []
    order = sorted(range(len(polys)), key=lambda i: float(polys[i][:, 0].mean()) if len(polys[i]) else 0)
    for n, i in enumerate(order):
        p = polys[i].astype(np.int32)
        if len(p) < 3:
            continue
        layer = out.copy()
        cv2.fillPoly(layer, [p], SEG_COLORS[n % len(SEG_COLORS)])
        out = cv2.addWeighted(layer, 0.45, out, 0.55, 0)
        cv2.polylines(out, [p], True, SEG_COLORS[n % len(SEG_COLORS)], 2, cv2.LINE_AA)
        x, y = int(p[:, 0].min()), int(p[:, 1].min())
        cv2.circle(out, (x + 12, y + 12), 12, SEG_COLORS[n % len(SEG_COLORS)], -1)
        cv2.putText(out, str(n + 1), (x + 6, y + 18), FONT, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return out, len(order)


def long_enough(obs: Sequence[Any], fps: float, min_dur_sec: float) -> bool:
    """추적 구간(첫 관측~마지막 관측)이 min_dur_sec초 이상인지. 짧게 스친 추적·끊긴 ID 조각을 후보에서 뺀다."""
    return bool(obs) and (obs[-1].frame_idx - obs[0].frame_idx) / max(fps, 1e-6) >= min_dur_sec


def decide_tracks(frames: Iterable[tuple[int, Sequence[Detection]]], video: Path, width: int, height: int, cfg: V2Config,
                  clf: Any, fps: float = 30.0) -> tuple[list[FrameInfo], list[TrackDecision]]:
    """1차: 연관·후보 선정 → 대표 프레임만 읽어 인원 분류 → 추적별 판정."""
    logic = load_logic_config()
    infos, tracks = collect(frames, logic)
    c = cfg.count
    min_dur = float(c.get("min_dur_sec", 0.0))
    cands = {t: o for t, o in tracks.items() if is_candidate(o, int(c["min_rider_frames"]), logic.min_move_ratio)
             and long_enough(o, fps, min_dur)}
    chosen = {t: select_frames(o, int(c["k"]), width, height) for t, o in cands.items()}
    wanted = {o.frame_idx for os_ in chosen.values() for o in os_}
    imgs = {i: img for i, img in read_frames(video) if i in wanted} if wanted else {}
    decisions = []
    for t, os_ in chosen.items():
        items = [(imgs[o.frame_idx], o) for o in os_ if o.frame_idx in imgs]
        probs = clf.probs(items)
        decisions.append(judge_track(t, cands[t], [o for _, o in items], probs, float(c["threshold"]), int(c["min_votes"])))
    return infos, sorted(decisions, key=lambda d: d.start_frame)


def render_and_save(video: Path, infos: Sequence[FrameInfo], decisions: Sequence[TrackDecision], event_ids: dict[int, str],
                    tracks_obs: dict[int, dict[int, Any]], fps: float, cfg: V2Config, render_cfg: RenderConfig,
                    seg_model: Any, full_path: Path | None, upscaler: Any = None) -> dict[int, dict[str, Any]]:
    """2차: 영상을 다시 읽으며 결과 영상, 클립, 캡처, 근거 이미지를 저장한다. 의심 추적 ID → 파일 정보.
    하이라이트(인원 분리) 이미지는 킥보드가 크게 잡힌 프레임 중 가장 선명한 프레임에서 만든다(영상을 다 읽은 뒤)."""
    out_dir, clip = cfg.output_dir, cfg.clip
    n = len(infos)
    sus = {d.track_id: d for d in decisions if d.suspect}
    ranges = {t: (max(0, d.start_frame - round(clip.pre_sec * fps)), min(n - 1, d.end_frame + round(clip.post_sec * fps)))
              for t, d in sus.items()}
    writers = {t: _Writer(out_dir / "clips" / f"{event_ids[t]}{clip.ext}", fps, clip) for t in sus}
    full = _Writer(full_path, fps, clip) if full_path else None
    files: dict[int, dict[str, Any]] = {t: {"evidence": [], "seg_image": None, "snapshot": None, "n_seg": 0} for t in sus}
    min_ratio = float((cfg.highlight or {}).get("min_area_ratio", 0.7))
    max_area = {t: max((_area(o.kickboard_box) for o in tracks_obs[t].values() if o.rider_boxes), default=0.0) for t in sus}
    # 추적별 하이라이트 후보: (선명도, 프레임, 원본 ROI(메모리에만), 오프셋, 사람 박스, 캡처 이미지(모자이크 후))
    best: dict[int, tuple] = {}
    try:
        for idx, image in read_frames(video):
            if idx >= n:
                break
            red = {t: d.max_prob for t, d in sus.items() if d.decision_frame is not None and d.decision_frame <= idx <= d.end_frame}
            shown = draw_frame(image, infos[idx], red, render_cfg)
            if full is not None:
                full.write(shown)
            for t, d in sus.items():
                eid = event_ids[t]
                s, e = ranges[t]
                if s <= idx <= e:
                    writers[t].write(shown)
                if idx == e:
                    writers[t].close()
                o = tracks_obs[t].get(idx)
                if o is not None and o.rider_boxes and _area(o.kickboard_box) >= min_ratio * max_area[t]:
                    raw, off = crop_with_pad(image, rider_roi(o.kickboard_box, o.rider_boxes), cfg.pad_ratio)
                    sc = sharpness(raw)
                    if t not in best or sc > best[t][0]:
                        snap = draw_frame(image, infos[idx], {t: d.max_prob}, render_cfg)
                        best[t] = (sc, idx, raw, off, infos[idx].person_boxes, snap)
                if idx in d.frames:
                    o = tracks_obs[t][idx]
                    roi = rider_roi(o.kickboard_box, o.rider_boxes)
                    blurred = blur_heads(image, infos[idx].person_boxes, render_cfg)
                    crop, _ = crop_with_pad(blurred, roi, cfg.pad_ratio)
                    j = d.frames.index(idx)
                    rel = f"evidence/{eid}_{j}.jpg"
                    save_image(upscale(crop, 240), out_dir / rel)
                    files[t]["evidence"].append({"image": rel, "frame_idx": idx, "prob": round(d.probs[j], 4)})
    finally:
        for w in writers.values():
            w.close()
        if full is not None:
            full.close()
    for t in sus:
        files[t]["clip"] = f"clips/{event_ids[t]}{clip.ext}"
        if t not in best:
            continue
        eid = event_ids[t]
        _, idx, raw, off, pboxes, snap = best[t]
        if upscaler is not None:  # 표시용 4배 확대 → 머리 모자이크(확대 후에 해야 모자이크가 번지지 않음)
            shown = blur_heads(upscaler(raw), shift_boxes(pboxes, off, upscaler.scale), render_cfg)
        else:
            shown = blur_heads(raw, shift_boxes(pboxes, off, 1.0), render_cfg)
        seg_img, n_seg = seg_overlay(seg_model, raw, shown, float(cfg.seg["conf"]), int(cfg.seg["imgsz"]))
        files[t].update(seg_image=f"evidence/{eid}_seg.jpg", n_seg=n_seg, snapshot=f"snapshots/{eid}.jpg",
                        highlight={"frame_idx": idx, "enhanced": upscaler is not None})
        save_image(seg_img, out_dir / files[t]["seg_image"])
        save_image(snap, out_dir / files[t]["snapshot"])
    return files


def event_dict(d: TrackDecision, eid: str, f: dict[str, Any], fps: float, video_name: str, camera: str,
               start_time: datetime, time_source: str, cfg: V2Config) -> dict[str, Any]:
    at = start_time + timedelta(seconds=(d.decision_frame or d.start_frame) / fps)
    return {
        "event_id": eid, "type": "multi_rider", "occurred_at": at.isoformat(timespec="seconds"), "time_source": time_source,
        "camera_id": camera, "video": video_name, "kickboard_track_id": d.track_id, "scooter_number": None,
        "rider_count": max(2, int(f["n_seg"])), "confidence": round(d.max_prob, 4),
        "start_frame": d.start_frame, "end_frame": d.end_frame, "decision_frame": d.decision_frame,
        "track": {"start_frame": d.start_frame, "end_frame": d.end_frame, "start_sec": round(d.start_frame / fps, 2),
                  "end_sec": round(d.end_frame / fps, 2)},
        "judge": {"method": "count_cls", "model": Path(str(cfg.count["weights"])).parts[-3] if len(Path(str(cfg.count["weights"])).parts) >= 3 else str(cfg.count["weights"]),
                  "prob": round(d.max_prob, 4), "threshold": float(cfg.count["threshold"]), "min_votes": int(cfg.count["min_votes"])},
        "evidence": f["evidence"], "seg_image": f["seg_image"], "n_seg": f["n_seg"], "snapshot": f["snapshot"], "clip": f["clip"],
        "highlight": f.get("highlight"), "status": "unreviewed",
    }


def tracks_json(decisions: Sequence[TrackDecision], event_ids: dict[int, str], fps: float, video_name: str, camera: str,
                annotated: str | None) -> dict[str, Any]:
    return {"video": video_name, "camera_id": camera, "fps": fps, "annotated": annotated,
            "tracks": [{"track_id": d.track_id, "status": "suspect" if d.suspect else "candidate",
                        "max_prob": round(d.max_prob, 4), "start_sec": round(d.start_frame / fps, 2),
                        "end_sec": round(d.end_frame / fps, 2), "decision_sec": round(d.decision_frame / fps, 2) if d.decision_frame else None,
                        "event_id": event_ids.get(d.track_id)} for d in decisions]}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="파이프라인 v2: 추적 단위 인원 분류 → outputs/events.json, tracks.json")
    p.add_argument("--weights", type=Path, help="탐지 가중치(--cache가 없을 때 필요)")
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--predict-config", type=Path, default=ROOT / "configs" / "train_predict_auto.yaml")
    p.add_argument("--cache", type=Path, help="저장된 탐지 캐시 JSON(eval_events.py 형식). 있으면 탐지를 건너뜀")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--camera")
    p.add_argument("--start-time", help="영상 시작 시각 ISO. 없으면 지금 시각")
    p.add_argument("--save-video", action="store_true", help="박스를 그린 전체 결과 영상(추적 영상 탭용)도 저장")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    render_cfg = load_render_config()
    info = read_video_info(args.video)
    camera = args.camera or cfg.camera_id
    start_time, time_source = parse_start_time(args.start_time)
    stem = args.video.stem

    if args.cache:
        from src.train.eval_events import frames_from_cache

        _, frames = frames_from_cache(args.cache)
    else:
        if not args.weights:
            raise SystemExit("--weights 또는 --cache가 필요합니다")
        try:
            detector = VideoDetector(args.weights, load_predict_config(args.predict_config))
        except PredictError as exc:
            raise SystemExit(str(exc)) from exc
        frames = ((f.frame_idx, f.detections) for f in iter_video(args.video, detector))

    from ultralytics import YOLO

    from src.train.count_model import CountClassifier

    clf = CountClassifier(ROOT / cfg.count["weights"], float(cfg.count["mosaic_ratio"]))
    infos, decisions = decide_tracks(frames, args.video, info.width, info.height, cfg, clf, info.fps)
    sus = [d for d in decisions if d.suspect]
    event_ids = {d.track_id: f"{stem}-{i + 1:03d}" for i, d in enumerate(sus)}
    tracks_obs: dict[int, dict[int, Any]] = {}
    for d in sus:
        tracks_obs[d.track_id] = {}
    for idx, fi in enumerate(infos):
        for a in fi.associations:
            if a.kickboard_id in tracks_obs:
                from src.train.count_judge import TrackObs

                tracks_obs[a.kickboard_id][idx] = TrackObs(idx, a.kickboard_box, tuple(a.rider_boxes), 0.0)
    vdir = cfg.output_dir / "videos" / stem
    full = vdir / f"annotated{cfg.clip.ext}" if args.save_video else None
    seg_model = YOLO(str(cfg.seg["weights"]))
    files = render_and_save(args.video, infos, decisions, event_ids, tracks_obs, info.fps, cfg, render_cfg, seg_model, full,
                            load_upscaler(cfg) if sus else None)
    new = [event_dict(d, event_ids[d.track_id], files[d.track_id], info.fps, args.video.name, camera, start_time, time_source, cfg)
           for d in sus]
    merged = write_events(cfg.output_dir / "events.json", new, args.video.name)
    vdir.mkdir(parents=True, exist_ok=True)
    tj = tracks_json(decisions, event_ids, info.fps, args.video.name, camera, full.name if full else None)
    (vdir / "tracks.json").write_text(json.dumps(tj, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[v2] {stem}: 후보 {len(decisions)} · 의심 {len(sus)} → {cfg.output_dir / 'events.json'} (전체 {len(merged)}건)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
