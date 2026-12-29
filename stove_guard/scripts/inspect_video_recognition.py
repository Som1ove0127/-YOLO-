"""Sample a real video with three actual models. Output is inference evidence, not accuracy."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2

from stove_guard.detector import DetectorConfig, StoveDetector
from stove_guard.visualization import draw_boxes


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--flame", type=Path, required=True)
    parser.add_argument("--pot", type=Path, required=True)
    parser.add_argument("--person", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not 2 <= args.samples <= 200:
        parser.error("samples must be between 2 and 200")
    for path in (args.video, args.flame, args.pot, args.person):
        if not path.is_file():
            parser.error(f"missing file {path}")
    args.output.mkdir(parents=True, exist_ok=True)
    detector = StoveDetector(DetectorConfig(weights=str(args.flame.resolve()), cookware_weights=str(args.pot.resolve()),
        coco_model=str(args.person.resolve()), device=args.device, use_flame_heuristic=False))
    cap = cv2.VideoCapture(str(args.video))
    fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or fps <= 0 or count < 2:
        raise ValueError("video cannot be decoded")
    records = []
    try:
        for i in range(args.samples):
            index = round(i * (count - 1) / (args.samples - 1))
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                records.append({"frame": index, "seconds": index/fps, "decode_error": True})
                continue
            started = time.perf_counter()
            result = detector.detect(frame, time.time())
            record = {"frame": index, "seconds": round(index/fps, 3), "valid": result.valid,
                "error": result.error, "flame": result.flame_present, "person": result.person_present,
                "pot": result.pot_present, "source": result.source,
                "elapsed_ms_including_first_load": round((time.perf_counter()-started)*1000, 2),
                "boxes": [{"label": b.label, "confidence": round(b.confidence, 4), "xyxy": b.as_list()} for b in result.boxes]}
            cv2.imwrite(str(args.output/f"sample_{i:02d}.jpg"), draw_boxes(frame, result.boxes))
            records.append(record)
    finally:
        cap.release()
    report = {"purpose": "Real inference evidence on sampled frames. No ground truth, no accuracy or continuous-event validation.",
        "regions": "whole image, uncalibrated, no away-timer validation", "sampling": "uniform encoded-frame indices",
        "video_sha256": sha256(args.video),
        "models": [{"file": p.name, "sha256": sha256(p)} for p in (args.flame, args.pot, args.person)],
        "thresholds": {"flame": .45, "person": .40, "pot": .35}, "device": args.device,
        "detector": detector.status(), "samples": records,
        "summary": {"sampled_frames": len(records), "valid_frames": sum(bool(r.get('valid')) for r in records),
                    **{key+'_positive_samples': sum(bool(r.get(key)) for r in records) for key in ('flame','person','pot')}}}
    (args.output/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report['summary']))
    print("Evidence written. No precision/recall claim without ground truth.")


if __name__ == '__main__':
    main()
