"""Check visible flame presence on two reviewed excerpts of one 360-degree clip."""
import json
import os
from pathlib import Path

import cv2

from stove_guard.dataset_integrity import sha256
from stove_guard.detector import DetectorConfig, StoveDetector
from stove_guard.profiles import FLAME

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "outputs/defense_videos/nist_kitchen_fire_360_silent.mp4"
DIGEST = "9881b622f3910199e129fc20f982b2570195607bb7c9c665b699db7c9fa683bf"
ROI = (.28, .12, .55, .86)
STARTS = {"no_visible_flame": 50, "large_fire": 80}


def sample():
    cap = cv2.VideoCapture(str(VIDEO))
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - 24) > .001:
            raise ValueError("Expected the reviewed 24 fps clip")
        for label, start in STARTS.items():
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, start * 24):
                raise RuntimeError("Seek failed")
            for offset in range(300):
                if not cap.grab():
                    raise RuntimeError("Unexpected end of excerpt")
                if offset % 6 == 0:
                    ok, image = cap.retrieve()
                    if not ok or image.shape[:2] != (540, 1080):
                        raise RuntimeError("Invalid sample")
                    yield label, start + offset / 24, image
    finally:
        cap.release()


def check(key, weights=None):
    if weights is None:
        weights = ROOT / FLAME[key]
    detector = StoveDetector(DetectorConfig(
        weights=str(weights), coco_model=str(ROOT / "models/pretrained/yolo11n.pt"),
        device="0", flame_conf=.45, imgsz=640, use_flame_heuristic=False, stove_zoom=False,
    ))
    detector.load()
    status = detector.status()
    if status["mode"] != "custom" or status["error"]:
        raise RuntimeError(status)
    left, top, right, bottom = ROI
    hits = {label: [] for label in STARTS}
    for label, t, frame in sample():
        result = detector.detect(frame, t)
        if not result.valid:
            raise RuntimeError(result.error)
        for box in result.boxes:
            if box.label.casefold() not in {"flame", "gas-stove-flame", "flame-under-pot"}:
                continue
            x = (box.x1 + box.x2) / (2 * result.frame_width)
            y = (box.y1 + box.y2) / (2 * result.frame_height)
            if left <= x <= right and top <= y <= bottom:
                hits[label].append(t)
                break
    return dict(weights_sha256=sha256(weights), hit_seconds=hits,
                false_positive_frames=len(hits["no_visible_flame"]),
                missed_frames=50-len(hits["large_fire"]))


def main():
    if sha256(VIDEO) != DIGEST:
        raise ValueError("Review applies only to the original local clip")
    report = dict(video_sha256=DIGEST, roi_xyxy=ROI, start_seconds=STARTS,
                  frames_per_excerpt=50, step_seconds=.25, conf=.45, imgsz=640,
                  scope="Correlated samples, visible fire in ROI by box center, no temporal filter")
    for key in ("v7", "r13"):
        report[key] = check(key)
        print(key, report[key], flush=True)
    out = ROOT / "outputs/round17/frames.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    main()
