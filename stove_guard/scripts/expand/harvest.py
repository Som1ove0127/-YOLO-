"""Harvest candidate flame/cookware frames from the local videos.

Sampling: fixed time step per video, near-duplicate frames dropped by a mean
absolute difference on a downscaled grayscale thumbnail.

Auto-labelling: the current default models (R18S flame + R15 cookware) run on
every kept frame; their boxes are written as a starting point that a human then
corrects in scripts/expand/review.py.

Output layout (default data/processed/r19/raw):
    images/<video>_<seconds>.jpg
    labels/<video>_<seconds>.txt   (YOLO, class 0 = flame, class 1 = cookware)
    manifest.jsonl                 one JSON per frame: source video, time, boxes
    previews/<video>_<seconds>.jpg  boxes drawn, for quick eyeballing
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
INCOMING = ROOT / "data" / "incoming"
OUT_DEFAULT = ROOT / "data" / "processed" / "r19"

LONG_VIDEOS = [
    ("kaggle_kitchen_video_restaurants/restaurant_1.mp4", 2.0),
    ("videos/D级_厨房意外监控盘点_8分01秒_BV1W24y1P7ir.mp4", 2.0),
    ("videos/C级_家庭厨房_失明爷爷做饭全过程_5分30秒_BV12A411t7br.mp4", 2.0),
    ("videos/C级_固定机位炒菜_无人物出镜_4分25秒_BV18Q4y1e75A.mp4", 2.0),
]
BLUE_DIR = "hf_smartdeer_blue_flame"


def thumb_diff(prev, cur):
    a = cv2.cvtColor(cv2.resize(prev, (64, 48)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = cv2.cvtColor(cv2.resize(cur, (64, 48)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(np.abs(a - b).mean())


def load_models(device):
    from ultralytics import YOLO

    sys_path = ROOT
    flame_w = sys_path / "models/runs/r18_flame_s_42/weights/best.pt"
    pot_w = sys_path / "models/runs/r15_review_cookware/weights/best.pt"
    flame = YOLO(str(flame_w)) if flame_w.is_file() else None
    pot = YOLO(str(pot_w)) if pot_w.is_file() else None
    return flame, pot


def detect(model, frame, imgsz, conf):
    if model is None:
        return []
    res = model.predict(frame, imgsz=imgsz, conf=conf, verbose=False)[0]
    out = []
    h, w = frame.shape[:2]
    for box in res.boxes:
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
        out.append({
            "cx": (x1 + x2) / 2 / w,
            "cy": (y1 + y2) / 2 / h,
            "w": (x2 - x1) / w,
            "h": (y2 - y1) / h,
            "conf": float(box.conf[0]),
            "xyxy": [x1, y1, x2, y2],
        })
    return out


def draw(frame, boxes, color):
    img = frame.copy()
    for b in boxes:
        x1, y1, x2, y2 = [int(v) for v in b["xyxy"]]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, "%.2f" % b["conf"], (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return img


def harvest_video(rel, step_s, out, flame, pot, conf, max_frames, diff_thresh, seen_hash):
    path = INCOMING / rel
    if not path.is_file():
        print("missing", path)
        return 0
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * step_s)))
    stem = path.stem
    idx = 0
    kept = 0
    prev = None
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            if prev is not None and thumb_diff(prev, frame) < diff_thresh:
                prev = frame
                idx += 1
                continue
            prev = frame
            secs = idx / fps
            h, w = frame.shape[:2]
            imgsz = 960 if w >= 960 else 640
            fb = detect(flame, frame, imgsz, conf)
            pb = detect(pot, frame, imgsz, conf)
            key = "%s_%06.1f" % (stem, secs)
            if key not in seen_hash:
                seen_hash.add(key)
                jpg = out / "images" / (key + ".jpg")
                cv2.imwrite(str(jpg), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                lines = []
                for b in fb:
                    lines.append("0 %.6f %.6f %.6f %.6f" % (b["cx"], b["cy"], b["w"], b["h"]))
                for b in pb:
                    lines.append("1 %.6f %.6f %.6f %.6f" % (b["cx"], b["cy"], b["w"], b["h"]))
                (out / "labels" / (key + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                prev_img = draw(draw(frame, fb, (0, 0, 255)), pb, (0, 255, 0))
                cv2.imwrite(str(out / "previews" / (key + ".jpg")), prev_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                rec = {
                    "key": key,
                    "video": rel,
                    "seconds": round(secs, 2),
                    "size": [w, h],
                    "flame": len(fb),
                    "pot": len(pb),
                    "flame_max_conf": round(max([b["conf"] for b in fb], default=0.0), 3),
                    "pot_max_conf": round(max([b["conf"] for b in pb], default=0.0), 3),
                }
                with (out / "manifest.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept += 1
                if kept % 25 == 0:
                    print("  %s kept=%d (%.1fs)" % (stem[:28], kept, time.time() - t0), flush=True)
            if kept >= max_frames:
                break
        idx += 1
    cap.release()
    print("%-52s kept=%d in %.1fs" % (path.name[:52], kept, time.time() - t0))
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--max-per-video", type=int, default=160)
    ap.add_argument("--diff", type=float, default=1.5)
    ap.add_argument("--device", default="0")
    ap.add_argument("--skip-long", action="store_true")
    args = ap.parse_args()

    out = Path(args.out) / "raw"
    for sub in ("images", "labels", "previews"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if (out / "manifest.jsonl").exists():
        (out / "manifest.jsonl").unlink()

    flame, pot = load_models(args.device)
    print("flame model:", "loaded" if flame else "MISSING", "| pot:", "loaded" if pot else "MISSING")

    seen = set()
    total = 0
    if not args.skip_long:
        for rel, step in LONG_VIDEOS:
            total += harvest_video(rel, step, out, flame, pot, args.conf, args.max_per_video, args.diff, seen)
    for p in sorted((INCOMING / BLUE_DIR).glob("*.mp4")):
        total += harvest_video(str(p.relative_to(INCOMING)).replace("\\", "/"), 0.4, out, flame, pot,
                               args.conf, 6, 0.3, seen)
    print("total frames:", total)


if __name__ == "__main__":
    main()
