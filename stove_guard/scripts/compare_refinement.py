"""Compare fixed candidates on identical inputs. No video frame is used for training."""

import argparse
import json
from pathlib import Path

import cv2
from train_refinement import BLUE, POT, ROOT, RUN, WEIGHTS, read
from ultralytics import YOLO

from stove_guard.dataset_integrity import sha256
from stove_guard.detection_evaluation import match_boxes
from stove_guard.detector import flame_input_size

# Approximate visible-fire regions manually reviewed on 384 x 216 contact sheets.
# This is a localization diagnostic, not box AP or a blind experiment.
REGIONS = {
    "quiz_48s": [
        (19, "blue", [259, 168, 293, 180]),
        (26, "blue", [207, 175, 297, 201]),
        (26.4, "blue", [207, 175, 297, 201]),
        (31, "warm", [235, 12, 327, 116]),
        (32, "warm", [240, 20, 325, 117]),
        (38, "warm", [152, 40, 278, 150]),
        (40, "warm", [175, 36, 280, 146]),
        (112.48, "negative", []),
    ],
    "vfd": [(69, "blue", [85, 197, 218, 216]), (71, "blue", [85, 197, 218, 216])],
    "monitor_47s": [
        (62, "negative", []),
        (95, "negative", []),
        (100, "negative", []),
        (104, "warm", [227, 59, 330, 165]),
        (108, "warm", [230, 91, 320, 158]),
        (111, "warm", [228, 92, 320, 160]),
        (115, "warm", [228, 69, 318, 164]),
        (122, "warm", [226, 65, 324, 158]),
        (126, "warm", [221, 65, 325, 150]),
    ],
    "drill_70s": [(57.366, "negative", [])],
}


def compare_flames(folder, candidates=None, extra=None, hashes=None, size=640, conf=0.45):
    cases = []
    reference = read(ROOT / "docs/evidence/local_video_review.json")["inference"]
    for name, frames in {**REGIONS, **(extra or {})}.items():
        video = folder / (name + ".mp4")
        expected = (hashes or {}).get(name) or reference[name + "_recognition"][
            "video_sha256"
        ]
        if sha256(video) != expected:
            raise ValueError(name)
        cap = cv2.VideoCapture(str(video))
        try:
            for sec, label, roi in frames:
                idx = round(sec * cap.get(5))
                cap.set(1, idx)
                ok, image = cap.read()
                if not ok:
                    raise ValueError(idx)
                cases.append((name, idx, label, roi, image))
        finally:
            cap.release()
    report = {
        "scope": "Viewed development frames, approximate center-in-region hits at 384x216, no AP or field estimate",
        "models": {},
    }
    for key, weights in candidates or [
        ("baseline", RUN / "gc_kitchen_v6_baseline_10ep_noamp/weights/best.pt"),
        ("v6", WEIGHTS["flame_v7"]),
        ("v7", RUN / "flame_v7/weights/last.pt"),
        ("v7_best", RUN / "flame_v7/weights/best.pt"),
    ]:
        model = YOLO(weights)
        out = {"sha256": sha256(weights), "rows": [], "counts": {}}
        for name, idx, label, roi, image in cases:
            actual_size = (
                flame_input_size(image, 640, True) if size == "low_light" else size
            )
            pred = model.predict(
                image,
                conf=conf,
                classes=[0],
                device=0,
                imgsz=actual_size,
                verbose=False,
            )[0]
            boxes = pred.boxes.data.tolist()
            h, w = image.shape[:2]
            hit = bool(
                roi
                and any(
                    roi[0] <= 192 * (a + c) / w <= roi[2]
                    and roi[1] <= 108 * (b + d) / h <= roi[3]
                    for a, b, c, d, *_ in boxes
                )
            )
            counts = out["counts"].setdefault(label, [0, 0])
            counts[0] += int(hit if roi else bool(boxes))
            counts[1] += 1
            out["rows"].append(
                {
                    "file": name,
                    "input_size": actual_size,
                    "idx": idx,
                    "label": label,
                    "region": roi,
                    "boxes": boxes,
                    "hit": hit,
                }
            )
        for split in ("val", "test"):
            out[split] = evaluate(model, BLUE, split, conf, size)
        report["models"][key] = out
        print(
            key, out["counts"], out["val"]["counts"], out["test"]["counts"], flush=True
        )
    return report


def evaluate(model, base, split, conf, size=640):
    files = sorted((base / "images" / split).glob("*.jpg"))
    if not files:
        raise ValueError(split)
    counts = {"tp": 0, "fp": 0, "fn": 0}
    rows = []
    step = 1 if size == "low_light" else 8
    for i in range(0, len(files), step):
        batch = files[i : i + step]
        images = [cv2.imread(str(p)) for p in batch]
        actual_size = (
            flame_input_size(images[0], 640, True) if size == "low_light" else size
        )
        results = model.predict(
            images,
            classes=[0],
            conf=conf,
            device=0,
            verbose=False,
            imgsz=actual_size,
        )
        for p, result in zip(batch, results, strict=True):
            h, w = result.orig_shape
            truth = []
            for s in (
                (base / "labels" / split / p.with_suffix(".txt").name)
                .read_text()
                .splitlines()
            ):
                if s.strip():
                    _, x, y, a, b = map(float, s.split())
                    truth.append(
                        {
                            "xyxy": [
                                (x - a / 2) * w,
                                (y - b / 2) * h,
                                (x + a / 2) * w,
                                (y + b / 2) * h,
                            ]
                        }
                    )
            preds = [
                {"xyxy": r[:4], "confidence": r[4]} for r in result.boxes.data.tolist()
            ]
            m = match_boxes(preds, truth)
            for k in counts:
                counts[k] += m[k]
            rows.append([p.name, m["tp"], m["fp"], m["fn"]])
    return {
        "images": len(rows),
        "counts": counts,
        "rows": rows,
        "conf": conf,
        "match_iou": 0.5,
    }


def pots():
    report = {
        "scope": "Grouped public cookware, fixed threshold, not AP. Columns file, TP, FP, FN.",
        "models": {},
    }
    for key, p in [
        ("pot_v2", WEIGHTS["pot_v3"]),
        ("pot_v3", RUN / "pot_v3/weights/last.pt"),
    ]:
        model = YOLO(p)
        result = {"sha256": sha256(p)}
        for split in ("val", "test"):
            result[split] = evaluate(model, POT, split, 0.35)
            print(key, split, result[split]["counts"], flush=True)
        report["models"][key] = result
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["flame", "pot"])
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    report = compare_flames(args.folder) if args.kind == "flame" else pots()
    (ROOT / "outputs" / f"{args.kind}_refinement.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
