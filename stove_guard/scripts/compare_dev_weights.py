"""Compare completed checkpoints at fixed image sizes, using only a local development split."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import yaml

from stove_guard.dataset_integrity import sha256
from stove_guard.profiles import FLAME, POT


ROOT = Path(__file__).resolve().parents[1]


def inventory(folder):
    """Fingerprint both image bytes and labels in deterministic filename order."""
    digest = hashlib.sha256()
    images = sorted(p for p in (folder / "images/val").iterdir()
                    if p.suffix.lower() in {".jpeg", ".jpg", ".png", ".webp"})
    boxes = positives = 0
    for image in images:
        label = folder / "labels/val" / (image.stem + ".txt")
        digest.update(f"{image.name}\t{sha256(image)}\t{sha256(label)}\n".encode())
        lines = [s.split() for s in label.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
        if any(len(row) != 5 or row[0] != "0" for row in lines):
            raise ValueError(label)
        positives += bool(lines)
        boxes += len(lines)
    if not boxes:
        raise ValueError("Missing validation boxes")
    return dict(images=len(images), positives=positives, labels=boxes, val_sha256=digest.hexdigest())


def compare(folder, task, names, sizes, output):
    import cv2
    import torch
    import ultralytics

    cv2.setNumThreads(0)
    torch.set_num_threads(2)
    catalog = FLAME if task == "flame" else POT
    data = folder / "data.yaml"
    config = yaml.safe_load(data.read_text(encoding="utf-8"))
    if (Path(config["path"]) / config["val"]).resolve() != folder / "images/val":
        raise ValueError("Expected local images/val. Check data.yaml after moving the dataset.")
    if config["names"] != [task]:
        raise ValueError(f"Expected single class {task}")
    split = inventory(folder)
    output.mkdir(parents=True, exist_ok=False)
    for name in names:
        path = ROOT / catalog[name]
        digest = sha256(path)
        for size in sizes:
            key = f"{name}_{size}"
            model = ultralytics.YOLO(str(path))
            model.add_callback("on_val_start", lambda _: torch.set_num_threads(2))
            metrics = model.val(data=str(data), split="val", imgsz=size, batch=4, workers=0,
                                device="cpu", half=False, conf=.001, iou=.70, rect=True,
                                plots=False, verbose=False, project=str(output), name=key)
            if (sha256(path) != digest or inventory(folder) != split or
                    int(metrics.nt_per_class.sum()) != split["labels"] or
                    int(metrics.nt_per_image.sum()) != split["positives"] or
                    len(metrics.box.image_metrics) != split["images"]):
                raise RuntimeError("Checkpoint, split or validator counts changed")
            row = dict(ultralytics=ultralytics.__version__, task=task, weight=catalog[name],
                       sha256=digest, size=size, batch=4, conf=.001, iou=.70, **split,
                       map50=float(metrics.box.map50), map50_95=float(metrics.box.map),
                       precision=float(metrics.box.mp), recall=float(metrics.box.mr))
            (output / f"{key}.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
            print(key, row, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("flame", "cookware"))
    parser.add_argument("folder", type=Path, help="Dataset with data.yaml, images/val and labels/val")
    parser.add_argument("output", type=Path, help="New directory for results")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--sizes", type=int, nargs="+", choices=(640, 960), default=[640, 960])
    args = parser.parse_args()
    catalog = FLAME if args.task == "flame" else POT
    for key in args.models:
        if key not in catalog or not (ROOT / catalog[key]).is_file():
            parser.error(f"Missing {args.task} model: {key}")
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true")
    compare(args.folder.resolve(), args.task, args.models, args.sizes, args.output.resolve())


if __name__ == "__main__":
    main()
