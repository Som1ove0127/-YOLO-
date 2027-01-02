"""Collect fixed-protocol frozen-val predictions for EIPM. No train or test mode."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("E", "M", "P", "I")
VIEWS = {"base": (640, False), "flip": (640, True), "large": (800, False)}
PARAMS = dict(batch=8, conf=0.001, iou=0.7, max_det=300, rect=False, half=False, device=0)


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def save_rows(path, rows):
    # Flat arrays avoid executable pickle data. Empty images keep their position.
    np.savez_compressed(path, boxes=np.concatenate(rows), offsets=np.cumsum([0] + list(map(len, rows))))


def truth(image, path=None):
    if path is None:
        path = image.parent.parent / "labels" / (image.stem + ".txt")
    lines = path.read_text(encoding="utf8").splitlines() if path.exists() else []
    boxes = []
    for line in filter(str.strip, lines):
        cls, x, y, w, h = map(float, line.split())
        if cls != 0:
            raise ValueError("Expected a single flame class")
        boxes.append([x - w/2, y - h/2, x + w/2, y + h/2])
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def predict(weights, images, view):
    import cv2
    import torch
    from ultralytics import YOLO

    size, flip = VIEWS[view]
    model = YOLO(str(weights))
    rows = []
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for i in range(0, len(images), PARAMS["batch"]):
        frames = [cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
                  for p in images[i:i + PARAMS["batch"]]]
        if flip:
            frames = [cv2.flip(frame, 1) for frame in frames]
        predictions = model.predict(frames, imgsz=size, verbose=False, save=False, **PARAMS)
        for _, r in zip(frames, predictions, strict=True):
            b = r.boxes
            arr = torch.cat((b.xyxyn, b.conf[:, None]), dim=1).cpu().numpy()
            if flip:
                arr[:, [0, 2]] = 1 - arr[:, [2, 0]]
            rows.append(arr)
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / (1024**2)
    del model, predictions
    gc.collect()
    torch.cuda.empty_cache()
    return rows, dict(seconds=elapsed, peak_allocated_mib=peak)


def collect(run, out):
    import torch
    import ultralytics

    plan = json.loads((run / "plan.json").read_bytes())
    ext = json.loads((run / "extension/status.json").read_bytes())
    if ext["status"] != "complete" or ext["best"]["arm"] != "E":
        raise ValueError("This comparison requires completed EIPM training with E leading")
    val = ROOT / "data/frozen" / run.name / "val/images"
    images = sorted(p for p in val.iterdir() if p.suffix.lower() in
                    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"})
    gt = [truth(p) for p in images]
    save_rows(out / "truth.npz", gt)
    metadata = dict(snapshot=run.name, sha256=plan["sha256"], split="val", params=PARAMS,
                    views=VIEWS, images=len(images), targets=sum(map(len, gt)), weights={},
                    torch=torch.__version__, ultralytics=ultralytics.__version__,
                    device=torch.cuda.get_device_name(0), passes={})
    paths = {}
    for arm in ARMS:
        folder = Path(ext["best"]["folder"]) if arm == "E" else run / arm
        weight = folder / "weights/best.pt"
        paths[arm] = weight
        metadata["weights"][arm] = dict(path=weight.relative_to(run).as_posix(),
                                        sha256=hashlib.sha256(weight.read_bytes()).hexdigest())
    write(out / "protocol.json", metadata)
    total = len(VIEWS) * len(ARMS)
    for view in VIEWS:
        for arm in ARMS:
            name = f"{arm}_{view}"
            status = dict(stage="predict", current=name, done=len(metadata["passes"]), total=total)
            print(status, flush=True)
            write(out / "status.json", status)
            rows, timing = predict(paths[arm], images, view)
            save_rows(out / f"{name}.npz", rows)
            metadata["passes"][name] = timing
            write(out / "protocol.json", metadata)
    write(out / "status.json", dict(stage="predictions_ready", done=total, total=total))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot")
    args = parser.parse_args()
    if not args.snapshot.startswith("eipm_") or Path(args.snapshot).name != args.snapshot:
        parser.error("Expected an EIPM snapshot name")
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", OMP_NUM_THREADS="2",
                      MKL_NUM_THREADS="2")
    run = ROOT / "models/runs" / args.snapshot
    out = run / "fusion"
    out.mkdir(exist_ok=False)
    try:
        collect(run, out)
    except Exception as exc:
        write(out / "status.json", dict(stage="failed", error=str(exc)))
        raise


if __name__ == "__main__":
    main()
