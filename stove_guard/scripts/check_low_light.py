"""Exercise the deployed detector on reviewed low light controls and labelled frames."""

import json

import cv2
from train_refinement import BLUE, ROOT, RUN, read, sha256

from stove_guard.detection_evaluation import match_boxes
from stove_guard.detector import DetectorConfig, StoveDetector


def run():
    manifest = read(ROOT / "docs/evidence/night_negatives.json")
    controls = [ROOT / p for p in manifest]
    for p, digest in manifest.items():
        if sha256(ROOT / p) != digest:
            raise ValueError(p)
    weight = RUN / "flame_v7/weights/best.pt"
    report = {
        "sha256": sha256(weight),
        "scope": "Reviewed dark frames, correlated scenes. No visible flame in controls. Not a field estimate.",
    }
    for enabled in (False, True):
        detector = StoveDetector(
            DetectorConfig(
                weights=str(weight),
                coco_model=str(ROOT / "models/pretrained/yolo11n.pt"),
                device="0",
                low_light=enabled,
                use_flame_heuristic=False,
            )
        )
        rows = []
        for p in (
            controls
            + sorted((BLUE / "images/val").glob("*.jpg"))
            + [min((BLUE / "images/test").glob("*.jpg"))]
        ):
            image = cv2.imread(str(p))
            result = detector.detect(image, 0)
            status = detector.status()
            assert not result.error and status["mode"] == "custom"
            bright = p.parent.name == "test"
            assert status["flame_input_size"] == (
                832 if enabled and not bright else 640
            )
            truth = []
            if p.parent.name == "val":
                h, w = image.shape[:2]
                for line in (
                    (BLUE / "labels/val" / p.with_suffix(".txt").name)
                    .read_text()
                    .strip()
                    .splitlines()
                ):
                    _, x, y, bw, bh = map(float, line.split())
                    truth.append(
                        {
                            "xyxy": [
                                (x - bw / 2) * w,
                                (y - bh / 2) * h,
                                (x + bw / 2) * w,
                                (y + bh / 2) * h,
                            ]
                        }
                    )
            boxes = [
                {"xyxy": b.as_list(), "confidence": b.confidence}
                for b in result.boxes
                if b.label == "flame"
            ]
            rows.append(
                {
                    "file": p.name,
                    "size": status["flame_input_size"],
                    "boxes": boxes,
                    "matches": None if bright else match_boxes(boxes, truth),
                }
            )
        report["adaptive" if enabled else "fixed"] = rows
        print(
            enabled,
            "control frames with boxes",
            sum(bool(r["boxes"]) for r in rows[: len(controls)]),
            "val TP",
            sum(r["matches"]["tp"] for r in rows[len(controls) : -1]),
        )
    (ROOT / "outputs/night_runtime.json").write_text(
        json.dumps(report, indent=1), encoding="utf8"
    )


if __name__ == "__main__":
    run()
