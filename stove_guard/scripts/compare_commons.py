"""Compare locked best weights with V7 and V11. No tuning on held-out images."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import ultralytics
from compare_blue import EXTRA, HASHES
from compare_composite import score
from compare_refinement import compare_flames, evaluate
from stove_guard.dataset_integrity import sha256
from train_commons import ROOT, RUN, SPLIT, START, YOLO, fingerprint, read, manifest_digest

# Fixed frame indices from kitchen shots. Arms alone have no person-presence truth.
# Boxes are approximate xyxy annotations in a 240 x 135 reference view.
PEOPLE = {
    "ankeny": {286: [[125, 17, 214, 135]], 1433: None, 2006: [[141, 5, 240, 135]], 2580: []},
    "prevent": {2005: [], 3342: [[88, 21, 148, 135]]},
    "quiz_48s": {718: [], 2156: None},
    "vfd": {2285: [], 3808: None, 5331: []},
    "water": {1560: [[25, 7, 83, 135], [95, 13, 140, 135]]},
}


def people(folder):
    from stove_guard.detection_evaluation import match_boxes

    weights = ROOT / "models/pretrained/yolo11n.pt"
    model = YOLO(weights)
    report = dict(weights=sha256(weights), conf=.40, size=640, rows=[])
    for name, frames in PEOPLE.items():
        path = folder / (name + ".mp4")
        cap = cv2.VideoCapture(str(path))
        try:
            for idx, boxes in frames.items():
                cap.set(1, idx)
                ok, im = cap.read()
                if not ok:
                    raise ValueError(idx)
                result = model.predict(im, imgsz=640, conf=.40, classes=[0], device=0, verbose=False)[0]
                h, w = im.shape[:2]
                pred = [dict(xyxy=[a*240/w, b*135/h, c*240/w, d*135/h], confidence=p)
                        for a, b, c, d, p, _ in result.boxes.data.tolist()]
                counts = None if boxes is None else match_boxes(pred, [dict(xyxy=b) for b in boxes])
                report["rows"].append(dict(name=name, frame=idx, truth=boxes, predictions=pred, match=counts))
        finally:
            cap.release()
    report["counts"] = {k: sum(r["match"][k] for r in report["rows"] if r["match"])
                        for k in ("tp", "fp", "fn")}
    return report


def main(folder):
    audit = read(SPLIT / "audit.json")
    if audit["digest"] != fingerprint() or audit["manifest"] != manifest_digest():
        raise ValueError("Split changed")
    weights = [("v7", START), ("v11", RUN / "flame_v11_context/weights/best.pt")]
    for key in ("v12", "v13"):
        path = RUN / f"flame_{key}_commons_b4"
        with (path / "results.csv").open() as f:
            rows = list(csv.DictReader(f))
        print(key, len(rows), "epochs")
        weights.append((key, path / "weights/best.pt"))
    result = compare_flames(folder, weights, EXTRA, HASHES)
    result.update(extra_video_sha256=HASHES, split=audit, ultralytics=ultralytics.__version__)
    for key, path in weights:
        rec = result["models"][key]
        rec["intake"] = score(path)
        model = YOLO(path)
        for split in ("val", "test"):
            rec["commons_" + split] = evaluate(model, SPLIT, split, .45)
        print(key, rec["commons_test"]["counts"], rec["intake"]["counts"])
    result["person_diagnostic"] = people(folder)
    print("person", result["person_diagnostic"]["counts"])
    (ROOT / "outputs/round12/comparison.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
