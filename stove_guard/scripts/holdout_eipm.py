"""One fixed E+M TTA primary and four single-model controls on frozen test."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

if __package__:
    from .fuse_eipm import ARMS, PARAMS, ROOT, VIEWS, predict, save_rows, truth, write
    from .score_eipm import fuse, iou, load
else:
    from fuse_eipm import ARMS, PARAMS, ROOT, VIEWS, predict, save_rows, truth, write
    from score_eipm import fuse, iou, load

PRIMARY = "WBF-EM-TTA"
NAMES = (PRIMARY,) + tuple(f"single-{arm}" for arm in ARMS)
PASSES = [f"{arm}_base" for arm in ARMS] + [
    f"{arm}_{view}" for view in ("flip", "large") for arm in "EM"
]


def predictions(data, name):
    if name == PRIMARY:
        streams = [data[f"{arm}_{view}"] for arm in "EM" for view in VIEWS]
        return [fuse(parts, [1] * 6, "WBF", .55) for parts in zip(*streams, strict=True)]
    return data[name[-1] + "_base"]


def ranked(boxes):
    return boxes[np.argsort(-boxes[:, 4], kind="stable")[:PARAMS["max_det"]]]


def metrics(preds, labels, threshold=None):
    """Derive the operating point on val only. AP always uses the full ranked predictions."""
    from ultralytics.utils.metrics import _match_iou, ap_per_class, smooth

    thresholds = np.linspace(.5, .95, 10, dtype=np.float32)
    hits, scores = [], []
    for pred, gt in zip(preds, labels, strict=True):
        boxes = ranked(pred)
        hits.append(_match_iou(iou(gt, boxes), thresholds))
        scores.append(boxes[:, 4])
    flags, conf = np.concatenate(hits), np.concatenate(scores)
    targets = sum(map(len, labels))
    stats = ap_per_class(flags, conf, np.zeros(len(conf)), np.zeros(targets))
    ap = stats[5][0]
    if threshold is None:
        threshold = float(stats[10][smooth(stats[9].mean(0), .1).argmax()])
    selected = conf >= threshold
    tp = int(flags[selected, 0].sum())
    fp = int(selected.sum()) - tp
    fn = targets - tp
    backgrounds = [s for s, gt in zip(scores, labels, strict=True) if not len(gt)]
    return dict(map50=float(ap[0]), map75=float(ap[5]), map50_95=float(ap.mean()),
                ap_by_iou=ap.tolist(), threshold=threshold, tp=tp, fp=fp, fn=fn,
                precision=tp / max(1, tp + fp), recall=tp / max(1, targets),
                f1=2 * tp / max(1, 2 * tp + fp + fn),
                background_images=len(backgrounds),
                background_with_fp=sum(int(np.any(s >= threshold)) for s in backgrounds))


def lock(run):
    import torch
    import ultralytics

    val = run / "fusion"
    protocol = json.loads((val / "protocol.json").read_bytes())
    recorded = {r["name"]: r for r in json.loads((val / "results.json").read_bytes())}
    if (protocol["snapshot"] != run.name or protocol["split"] != "val"
            or protocol["params"] != PARAMS or protocol["views"] != json.loads(json.dumps(VIEWS))
            or protocol["ultralytics"] != ultralytics.__version__ or protocol["torch"] != torch.__version__
            or max(recorded, key=lambda k: recorded[k]["map50_95"]) != PRIMARY):
        raise ValueError("Validation protocol changed")
    for weight in protocol["weights"].values():
        if hashlib.sha256((run / weight["path"]).read_bytes()).hexdigest() != weight["sha256"]:
            raise ValueError("Weight changed since validation")
    labels = load(val / "truth.npz")
    data = {key: load(val / f"{key}.npz") for key in PASSES}
    baseline = {}
    for name in NAMES:
        row = metrics(predictions(data, name), labels)
        if any(abs(row[m] - recorded[name][m]) > 1e-8 for m in ("map50", "map50_95")):
            raise ValueError(f"Validation replay mismatch: {name}")
        baseline[name] = row
    config = {k: protocol[k] for k in ("snapshot", "sha256", "params", "views", "weights",
                                       "ultralytics", "torch")}
    return dict(**config, primary=PRIMARY, split="test", passes=PASSES,
                fusion_iou=.55, weights_per_view=[1] * 6, val=baseline,
                threshold_rule="val smoothed F1 maximum at IoU 0.50", gpu=torch.cuda.get_device_name(0))


def image_paths(root):
    extensions = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif", ".avif",
                  ".heic", ".jp2", ".dng", ".pfm", ".mpo"}
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in extensions)


def evaluate_once(run, out):
    config = lock(run)
    write(out / "locked.json", config)
    print("Validation replay matched; choices locked.", flush=True)
    root = ROOT / "data/frozen" / run.name / "test"
    images = image_paths(root / "images")
    labels = [truth(p, root / "labels" / p.relative_to(root / "images").with_suffix(".txt"))
              for p in images]
    if not images or not sum(map(len, labels)):
        raise ValueError("Cannot compute AP without labelled targets")
    save_rows(out / "truth.npz", labels)
    write(out / "image_order.json", [p.relative_to(root).as_posix() for p in images])
    print(f"test: {len(images)} images, {sum(map(len, labels))} objects", flush=True)
    data, timings = {}, {}
    for key in PASSES:
        arm, view = key.split("_")
        status = dict(stage="predict", done=len(data), total=len(PASSES), current=key)
        write(out / "status.json", status)
        print(status, flush=True)
        rows, timing = predict(run / config["weights"][arm]["path"], images, view)
        data[key], timings[key] = rows, timing
        save_rows(out / f"{key}.npz", rows)
        write(out / "timings.json", timings)
    results = {}
    for name in NAMES:
        start = time.perf_counter()
        preds = predictions(data, name)
        elapsed = time.perf_counter() - start
        if name == PRIMARY:
            save_rows(out / "primary.npz", preds)
        results[name] = metrics(preds, labels, config["val"][name]["threshold"])
        results[name]["fusion_seconds"] = elapsed if name == PRIMARY else 0
        print(name, results[name]["map50"], results[name]["map50_95"], flush=True)
    write(out / "results.json", dict(images=len(images), targets=sum(map(len, labels)),
                                     results=results))
    write(out / "status.json", dict(stage="complete", done=len(data), total=len(PASSES)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot")
    args = parser.parse_args()
    if not args.snapshot.startswith("eipm_") or Path(args.snapshot).name != args.snapshot:
        parser.error("Expected an EIPM snapshot name")
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", OMP_NUM_THREADS="2",
                      MKL_NUM_THREADS="2")
    run = ROOT / "models/runs" / args.snapshot
    out = run / "holdout"
    out.mkdir(exist_ok=False)
    try:
        evaluate_once(run, out)
    except Exception as exc:
        write(out / "status.json", dict(stage="failed", error=str(exc)))
        raise


if __name__ == "__main__":
    main()
