"""Diagnose existing reviewed failures without selecting or deploying weights.

Previously viewed diagnostic images cannot serve as a new independent test.
Run from the stove_guard directory. No downloads or app configuration changes.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stove_guard.dataset_integrity import sha256
from stove_guard.detection_evaluation import match_boxes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/live-monitor-review/model_failure_probe.json")
    args = parser.parse_args()
    from PIL import Image
    from ultralytics import YOLO

    dataset = ROOT / "data/processed/flame_candidate_v3_reviewed"
    if not (dataset / "manifest.json").is_file():
        raise SystemExit("Missing reviewed diagnostic dataset. Do not recreate it as an independent test.")
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "Failure diagnosis only. Existing viewed diagnostic images, no model selection or deployment.",
        "app_default_changed": False,
        "settings": {"minimum_prediction_confidence": .05, "nms_iou": .7, "match_iou": .5},
        "flame": [], "cookware_false_positive_region": [],
    }
    for name, relative in (
        ("baseline", "gc_kitchen_v6_baseline_10ep_noamp/weights/best.pt"),
        ("candidate_v3", "flame_candidate_v3_reviewed_10ep_noamp/weights/last.pt"),
    ):
        weights = ROOT / "models/runs" / relative
        model = YOLO(str(weights))
        names = model.names
        flame_ids = {int(k) for k, v in names.items() if v == "flame"}
        for size in (640, 960, 1280):
            rows = []
            for image in sorted((dataset / "images/test").glob("*.jpg")):
                with Image.open(image) as source:
                    width, height = source.size
                targets = []
                for line in (dataset / "labels/test" / (image.stem + ".txt")).read_text().splitlines():
                    if not line.strip():
                        continue
                    _, x, y, w, h = map(float, line.split())
                    targets.append({"xyxy": [(x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height]})
                result = model.predict(str(image), conf=.05, iou=.7, imgsz=size, device=args.device, verbose=False)[0]
                predictions = [{"confidence": float(b.conf.item()), "xyxy": b.xyxy[0].tolist()}
                               for b in result.boxes if int(b.cls.item()) in flame_ids]
                rows.append({"image": image.name, "predictions": predictions, "targets": targets})
            thresholds = []
            for conf in (.1, .25, .35, .45, .55, .65):
                totals = {"tp": 0, "fp": 0, "fn": 0}
                for row in rows:
                    matched = match_boxes([p for p in row["predictions"] if p["confidence"] >= conf], row["targets"])
                    for key in totals:
                        totals[key] += matched[key]
                thresholds.append({"confidence": conf, **totals})
            report["flame"].append({"model": name, "weights_sha256": sha256(weights), "imgsz": size,
                                     "thresholds": thresholds, "images": rows})
            print(name, size, thresholds, flush=True)

    image = ROOT / "outputs/defense_demo_pack/inputs/13_cookware.jpg"
    if image.is_file():
        weights = ROOT / "models/runs/kitchen_safety_pot_v2_grouped_30ep_noamp/weights/best.pt"
        model = YOLO(str(weights))
        # This region was visually reviewed as cloth in the browser. It is a
        # regional failure observation, not exhaustive whole-image ground truth.
        report["cookware_region_review"] = {
            "image": str(image.relative_to(ROOT)), "image_sha256": sha256(image),
            "weights_sha256": sha256(weights), "region_xyxy": [249.8, 255.8, 542.7, 340.5],
            "review": "Assistant visual review of oven-front cloth, not a full reannotation or independent evaluation.",
        }
        for size in (640, 960, 1280):
            result = model.predict(str(image), conf=.05, iou=.7, imgsz=size, device=args.device, verbose=False)[0]
            rows = [{"confidence": float(b.conf.item()), "xyxy": b.xyxy[0].tolist()} for b in result.boxes]
            report["cookware_false_positive_region"].append({"imgsz": size, "predictions": rows})
            print("cookware", size, rows, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
