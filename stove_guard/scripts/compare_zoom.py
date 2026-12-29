"""Paired video windows, fixed crop per file. Evaluate only annotated endpoints."""

import argparse
import json
from pathlib import Path

import cv2
from check_replay_pipeline import STOVE
from compare_blue import EXTRA, HASHES
from compare_refinement import REGIONS, ROOT, RUN, read

from stove_guard.dataset_integrity import sha256
from stove_guard.detector import DetectorConfig, StoveDetector, Zone
from stove_guard.sources import FramePacket
from stove_guard.temporal import TemporalFilter


def rect(x, y, r, b):
    return [[x, y], [r, y], [r, b], [x, b]]


def main(folder):
    weights = RUN / "flame_v7/weights/best.pt"
    blue = RUN / "flame_v9_composite/weights/best.pt"
    zones = {
        "monitor_47s": STOVE,
        "quiz_48s": rect(0.32, 0.08, 0.91, 1),
        "vfd": rect(0.08, 0.55, 0.75, 1),
    }
    default = rect(0.18, 0.15, 0.82, 0.9)
    reference = read(ROOT / "docs/evidence/local_video_review.json")["inference"]
    out = {
        "scope": "Reviewed development windows. Fixed ROI per file; generic central crop on uncalibrated controls. Not AP or independent testing.",
        "weights": sha256(weights),
        "blue_weights": sha256(blue),
        "videos": {},
        "rows": [],
    }
    detector = StoveDetector(
        DetectorConfig(
            weights=str(weights),
            blue_weights=str(blue),
            device="0",
            coco_model="unused.pt",
            use_flame_heuristic=False,
        )
    )
    assert detector.load() and detector.mode == "custom"
    for name, targets in {**REGIONS, **EXTRA}.items():
        path = folder / (name + ".mp4")
        digest = HASHES.get(name) or reference[name + "_recognition"]["video_sha256"]
        assert sha256(path) == digest
        points = zones.get(name, default)
        detector.set_zones(Zone.from_dict(points), None)
        out["videos"][name] = {"sha256": digest, "zone": points}
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(5)
        for sec, label, region in targets:
            images = []
            for i in range(6, -1, -1):
                idx = round((sec - i * 0.2) * fps)
                cap.set(1, idx)
                ok, image = cap.read()
                assert ok
                images.append(FramePacket(image, idx / fps, idx))
            row = {"file": name, "sec": sec, "label": label, "region": region}
            for zoom in (False, True):
                detector.config = detector.config.copy(stove_zoom=zoom)
                filt = TemporalFilter(detector)
                obs, evidence = [], []
                for p in images:
                    obs.append(filt.process(p, p.ts))
                    evidence.append(filt._pending[2] if filt._pending else 0)
                last = obs[-1]
                h, w = image.shape[:2]
                centers = [
                    [192 * (b.x1 + b.x2) / w, 108 * (b.y1 + b.y2) / h]
                    for b in last.boxes
                    if b.label == "flame" and detector._flame_in_stove_zone(b, w, h)
                ]
                hit = (
                    any(
                        region[0] <= x <= region[2] and region[1] <= y <= region[3]
                        for x, y in centers
                    )
                    if region
                    else bool(centers)
                )
                row["zoom" if zoom else "base"] = {
                    "valid": last.valid,
                    "consistent_detection_streak": evidence,
                    "displayed_boxes": ["local" if o.flame_source == "stove_zoom" else "primary"
                                 if any(b.label == "flame" and detector._flame_in_stove_zone(b,w,h)
                                        for b in o.boxes) else "none" for o in obs],
                    "localized": hit,
                    "vote": last.flame,
                    "local_frames": sum(o.flame_source == "stove_zoom" for o in obs),
                    "centers": centers,
                }
            out["rows"].append(row)
        cap.release()
    out["calls"] = detector.status()["zoom_calls"]
    out["blue_calls"] = detector.status()["blue_calls"]
    out["errors"] = detector.status()["zoom_errors"]
    (ROOT / "outputs/compare_zoom.json").write_text(
        json.dumps(out, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
