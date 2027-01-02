"""Compare historical flame checkpoints against frozen validation predictions only."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

if __package__:
    from .fuse_eipm import ARMS, PARAMS, ROOT, VIEWS, predict, save_rows, truth, write
    from .holdout_eipm import PRIMARY, PASSES, metrics, predictions, ranked
    from .score_eipm import fuse, iou, load
else:
    from fuse_eipm import ARMS, PARAMS, ROOT, VIEWS, predict, save_rows, truth, write
    from holdout_eipm import PRIMARY, PASSES, metrics, predictions, ranked
    from score_eipm import fuse, iou, load

LEGACY = {
    "K": "flame_burner_0101/burner",
    "H": "flame_expand_0101/extended",
    "R18S": "r18_flame_s_42",
    "R18N": "r18_flame_n_42",
    "R19-FT": "r19_ft_640",
}


def matched_targets(preds, labels, threshold):
    """Return per-object hits and false-positive counts at IoU 0.50."""
    hits = set()
    fp = 0
    for index, (pred, gt) in enumerate(zip(preds, labels, strict=True)):
        boxes = ranked(pred)
        remaining = np.ones(len(gt), dtype=bool)
        for overlaps in iou(boxes[boxes[:, 4] >= threshold], gt):
            available = np.where(remaining, overlaps, 0.)
            if len(gt) and available.max() >= .5:
                target = int(available.argmax())
                remaining[target] = False
                hits.add((index, target))
            else:
                fp += 1
    return hits, fp


def summarize(preds, labels, reference=None):
    row = metrics(preds, labels)
    hits, fp = matched_targets(preds, labels, row["threshold"])
    if (len(hits), fp) != (row["tp"], row["fp"]):
        raise ValueError("Operating point does not match ranked IoU scoring")
    if reference is not None:
        row["extra_hits_vs_em_tta"] = len(hits - reference)
        row["lost_hits_vs_em_tta"] = len(reference - hits)
    return row, hits


def probe_additions(run, out):
    """Exploratory seventh vote. Keep the established six-view recipe intact."""
    cache = run / "fusion"
    labels = load(out / "truth.npz")
    views = [load(cache / f"{arm}_{view}.npz") for arm in "EM" for view in VIEWS]
    controls = [fuse(parts, [1] * 6) for parts in zip(*views, strict=True)]
    baseline, ref_hits = summarize(controls, labels)
    if baseline != json.loads((out / "results.json").read_bytes())[PRIMARY]:
        raise ValueError("Unexpected change in reference predictions")
    rows = {}
    for name in LEGACY:
        extra = load(out / f"{name}.npz")
        combined = [fuse(parts, [1] * 7) for parts in zip(*views, extra, strict=True)]
        rows[name] = summarize(combined, labels, ref_hits)[0]
    write(out / "additions.json", dict(split="val", reference=PRIMARY, extra_view="base",
                                      weights=[1] * 7, fusion_iou=.55, results=rows))


def compare(run, out):
    import torch
    import ultralytics

    cache = run / "fusion"
    protocol = json.loads((cache / "protocol.json").read_bytes())
    if (protocol["snapshot"] != run.name or protocol["split"] != "val"
            or protocol["params"] != PARAMS or protocol["views"] != json.loads(json.dumps(VIEWS))
            or protocol["ultralytics"] != ultralytics.__version__ or protocol["torch"] != torch.__version__):
        raise ValueError("Cached validation configuration differs from the current protocol")
    folder = ROOT / "data/frozen" / run.name / "val/images"
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in
                    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"})
    labels = [truth(p) for p in images]
    cached_labels = load(cache / "truth.npz")
    if not all(np.array_equal(a, b) for a, b in zip(labels, cached_labels, strict=True)):
        raise ValueError("Cannot pair cached predictions with these validation annotations")
    data = {k: load(cache / f"{k}.npz") for k in PASSES}
    recorded = {r["name"]: r for r in json.loads((cache / "results.json").read_bytes())}
    baseline, ref_hits = summarize(predictions(data, PRIMARY), labels)
    rows = {PRIMARY: baseline}
    for arm in ARMS:
        rows["single-" + arm] = summarize(data[arm + "_base"], labels, ref_hits)[0]
    for key, row in rows.items():
        if any(abs(row[k] - recorded[key][k]) > 1e-8 for k in ("map50", "map50_95")):
            raise ValueError(f"Baseline AP mismatch: {key}")

    meta = {k: protocol[k] for k in ("snapshot", "sha256", "split", "params", "images",
                                     "targets", "torch", "ultralytics", "weights", "views")}
    meta.update(device=torch.cuda.get_device_name(0), cached=list(rows), fresh=list(LEGACY),
                primary=PRIMARY, single_view="base", operating_point="per-model smoothed val F1 peak",
                match_iou=.50, fusion_iou=.55)
    for name, rel in LEGACY.items():
        weight = run.parent / rel / "weights/best.pt"
        meta["weights"][name] = dict(path=weight.relative_to(ROOT).as_posix(),
                                    sha256=hashlib.sha256(weight.read_bytes()).hexdigest())
    for arm in ARMS:
        meta["weights"][arm]["path"] = (run / meta["weights"][arm]["path"]).relative_to(ROOT).as_posix()
    write(out / "protocol.json", meta)
    save_rows(out / "truth.npz", labels)
    write(out / "image_order.json", [p.name for p in images])
    for name in LEGACY:
        print(f"Evaluating {name} on {len(images)} val images", flush=True)
        pred, timing = predict(ROOT / meta["weights"][name]["path"], images, "base")
        save_rows(out / f"{name}.npz", pred)
        row, _ = summarize(pred, labels, ref_hits)
        rows[name] = dict(**row, **timing)
        write(out / "results.json", rows)
        print(name, row["map50"], row["map50_95"], flush=True)
    write(out / "comparison.json", dict(protocol=meta, results=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot")
    args = parser.parse_args()
    if not args.snapshot.startswith("eipm_") or Path(args.snapshot).name != args.snapshot:
        parser.error("Expected an EIPM snapshot name")
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", OMP_NUM_THREADS="2",
                      MKL_NUM_THREADS="2")
    run = ROOT / "models/runs" / args.snapshot
    out = run / "legacy_val"
    out.mkdir(exist_ok=False)
    compare(run, out)
    probe_additions(run, out)
