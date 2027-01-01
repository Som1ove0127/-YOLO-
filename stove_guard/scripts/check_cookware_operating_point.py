"""Compare the deployed box threshold on labelled single-class validation images."""

import argparse
import json
import os
from pathlib import Path

from expand.audit_r19 import rank
from stove_guard.dataset_integrity import sha256
from stove_guard.detector import _YoloBackend
from stove_guard.profiles import POT


ROOT = Path(__file__).resolve().parents[1]


def evaluate(folder, key, size):
    import cv2
    import torch

    # Match single-image inference, without ROI or video tracking.
    weights = ROOT / POT[key]
    digest = sha256(weights)
    model = _YoloBackend(str(weights), size, "cpu", iou=.35)
    if model.class_names != {0: "cookware"}:
        raise ValueError(model.class_names)
    model._model.add_callback("on_predict_start", lambda _: torch.set_num_threads(2))
    inventory, gt, preds = {}, [], []
    for path in sorted((folder / "images/val").iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(path)
        height, width = image.shape[:2]
        label = folder / "labels/val" / (path.stem + ".txt")
        rows = [line.split() for line in label.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        inventory[path.name] = len(rows)
        for cls, *xywh in rows:
            x, y, w, h = map(float, xywh)
            gt.append((path.name, cls, (x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height))
        for _, score, box in model.predict(image, .35):
            preds.append((path.name, score, *box))
    if not gt or sha256(weights) != digest:
        raise RuntimeError("Missing validation boxes or changed weights")
    ranked = rank(gt, preds, inventory)
    tp = sum(hit for _, _, hit in ranked)
    return dict(model=key, sha256=digest, size=size, conf=.35, nms_iou=.35, match_iou=.5,
                images=len(inventory), boxes=len(gt), tp=tp, fp=len(preds)-tp, fn=len(gt)-tp,
                empty=sum(n == 0 for n in inventory.values()),
                empty_with_predictions=len({n for _, n, _ in ranked if not inventory[n]}),
                precision=tp / max(1, len(preds)), recall=tp / len(gt), f1=2*tp / (len(preds) + len(gt)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Cookware dataset root with images/val and labels/val")
    parser.add_argument("--models", choices=POT, nargs="+", default=["r15", "r19-pot-640-2", "r19-pot-ft"])
    parser.add_argument("--size", type=int, choices=(640, 960), default=640)
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true")
    import cv2
    import torch

    cv2.setNumThreads(0)
    torch.set_num_threads(2)
    for key in args.models:
        print(json.dumps(evaluate(args.folder, key, args.size)), flush=True)


if __name__ == "__main__":
    main()
