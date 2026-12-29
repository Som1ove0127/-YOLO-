"""Inspect small flame localisation across scales without changing deployment."""

import argparse
import json
from pathlib import Path

import cv2
from train_refinement import BLUE, ROOT, RUN
from ultralytics import YOLO

from stove_guard.dataset_integrity import sha256
from stove_guard.detection_evaluation import match_boxes


def probe(weights):
    model = YOLO(weights)
    report = {"sha256": sha256(weights), "runs": []}
    for split in ("test", "val"):
        for size in (640, 960, 1280):
            counts = []
            for path in sorted((BLUE / "images" / split).glob("*.jpg")):
                frame = cv2.imread(str(path))
                h, w = frame.shape[:2]
                truth = []
                for line in (
                    (BLUE / "labels" / split / path.with_suffix(".txt").name)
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
                pred = model.predict(
                    frame, conf=0.05, imgsz=size, device=0, verbose=False
                )[0]
                boxes = [
                    {"xyxy": r[:4], "confidence": r[4]}
                    for r in pred.boxes.data.tolist()
                ]
                at = {
                    str(t): match_boxes(
                        [b for b in boxes if b["confidence"] >= t], truth
                    )
                    for t in (0.05, 0.25, 0.45)
                }
                counts.append(
                    {
                        "image": path.name,
                        "truth": truth,
                        "predictions": boxes,
                        "matches": at,
                    }
                )
            report["runs"].append({"split": split, "size": size, "rows": counts})
            print(
                split,
                size,
                [
                    [
                        sum(x["matches"][str(t)][k] for x in counts)
                        for k in ("tp", "fp", "fn")
                    ]
                    for t in (0.05, 0.25, 0.45)
                ],
                flush=True,
            )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "weights", type=Path, nargs="?", default=RUN / "flame_v7/weights/best.pt"
    )
    path = parser.parse_args().weights
    (ROOT / "outputs" / f"probe_{path.parents[1].name}_{path.stem}.json").write_text(
        json.dumps(probe(path)), encoding="utf8"
    )
