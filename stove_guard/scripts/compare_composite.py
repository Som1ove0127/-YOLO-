"""Audit incoming photos and score real images separately from synthetic training data."""

import argparse
import json
from pathlib import Path

import cv2
from compare_blue import EXTRA, HASHES
from compare_refinement import ROOT, RUN, compare_flames, read, sha256
from train_synthetic_flame import CONTROL, NAME, NEW, OUT, START, inbox, photo
from ultralytics import YOLO

from stove_guard.dataset_integrity import phash
from stove_guard.detection_evaluation import match_boxes

# Reviewed at 240 x 135. Exclude ambiguous kettle, NC, ND, duplicates and non-stove scenes.
BOXES = {
    0: [51, 37, 201, 99],
    1: [0, 31, 240, 134],
    2: [27, 9, 216, 125],
    16: [92, 46, 220, 78],
    17: [31, 9, 238, 113],
    20: [0, 40, 240, 115],
    21: [43, 18, 240, 94],
    22: [76, 32, 150, 89],
    23: [27, 24, 226, 89],
    30: [5, 47, 240, 123],
    35: [6, 38, 240, 131],
    38: [16, 49, 230, 135],
    41: [11, 18, 229, 56],
    42: [16, 33, 222, 87],
    43: [0, 50, 240, 114],
    45: [68, 48, 177, 93],
    47: [65, 80, 194, 113],
    25: [],
}


def audit():
    items = inbox()
    train = [phash(p) for p in (OUT / "images/train").glob("*.jpg")]
    hashes = {}
    rows = []
    for i, x in enumerate(items):
        p = photo(x)
        digest = sha256(p)
        if not cv2.imread(str(p)).size:
            raise ValueError(p)
        role = "train" if i in NEW else "check" if i in BOXES else "excluded"
        row = {
            "id": i,
            "sha256": digest,
            "role": role,
            "license_reported": x["license"],
        }
        if digest in hashes:
            if role != "excluded":
                raise ValueError("Duplicate entered experiment")
            row["duplicate_of"] = hashes[digest]
        hashes[digest] = i
        if role != "excluded":
            row.update(
                creator=x.get("artist") or x.get("creator"),
                source=x.get("page") or x.get("foreign_landing_url"),
                title=x.get("title"),
            )
        if role == "check":
            h = phash(p)
            row["min_train_distance"] = min((h ^ value).bit_count() for value in train)
            if row["min_train_distance"] <= 8:
                raise ValueError(i)
        rows.append(row)
    return rows


def score(path, threshold=0.45, size=640):
    model = YOLO(path)
    items = inbox()
    result = []
    for i, b in BOXES.items():
        image = cv2.imread(str(photo(items[i])))
        h, w = image.shape[:2]
        preds = model.predict(image, conf=threshold, imgsz=size, device=0, verbose=False)[0]
        boxes = [
            {
                "xyxy": [x * 240 / w, y * 135 / h, r * 240 / w, s * 135 / h],
                "confidence": conf,
            }
            for x, y, r, s, conf, _ in preds.boxes.data.tolist()
        ]
        match = match_boxes(boxes, [{"xyxy": b}] if b else [])
        result.append(
            {
                "id": i,
                "annotation": b,
                "predictions": boxes,
                "tp": match["tp"],
                "fp": match["fp"],
                "fn": match["fn"],
            }
        )
    dark = []
    for p in read(ROOT / "docs/evidence/night_negatives.json"):
        dark.append(
            len(
                model.predict(
                    cv2.imread(str(ROOT / p)),
                    conf=threshold,
                    imgsz=size,
                    device=0,
                    verbose=False,
                )[0].boxes
            )
        )
    return {
        "photos": result,
        "night_negative_boxes": dark,
        "counts": {k: sum(x[k] for x in result) for k in ("tp", "fp", "fn")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    rows = audit()
    weights = [
        ("v7", START),
        ("control_best", RUN / CONTROL / "weights/best.pt"),
        ("control_last", RUN / CONTROL / "weights/last.pt"),
        ("v9_best", RUN / NAME / "weights/best.pt"),
        ("v9_last", RUN / NAME / "weights/last.pt"),
    ]
    report = compare_flames(args.folder, weights, EXTRA, HASHES)
    report["intake"] = rows
    report["photo_scope"] = (
        "Manual boxes in 240x135 coordinates, IoU .5, confidence .45. Correlated photos, development only."
    )
    for k, path in weights:
        s = score(path)
        report["models"][k]["intake_eval"] = s
        print(k, s["counts"], "night FP", sum(s["night_negative_boxes"]))
    (ROOT / "outputs/compare_composite.json").write_text(
        json.dumps(report, indent=1), encoding="utf8"
    )
