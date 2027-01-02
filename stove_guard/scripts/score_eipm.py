"""Compare fixed single-model, WBF, weighted NMS and TTA recipes on EIPM val."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np

if __package__:
    from .fuse_eipm import ARMS, ROOT, VIEWS, write
else:
    from fuse_eipm import ARMS, ROOT, VIEWS, write


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return np.split(data["boxes"], data["offsets"][1:-1])


def iou(a, b):
    lo = np.maximum(a[:, None, :2], b[:, :2])
    hi = np.minimum(a[:, None, 2:4], b[:, 2:4])
    inter = np.maximum(hi - lo, 0).prod(axis=-1)
    area_a = (a[:, 2:4] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:4] - b[:, :2]).prod(axis=1)
    return inter / np.maximum(area_a[:, None] + area_b - inter, 1e-12)


def evaluate(pred, truth):
    from ultralytics.utils.metrics import _match_iou, ap_per_class

    hits, scores = [], []
    thresholds = np.linspace(.5, .95, 10, dtype=np.float32)
    for boxes, gt in zip(pred, truth, strict=True):
        boxes = boxes[np.argsort(-boxes[:, 4], kind="stable")[:300]]
        scores.append(boxes[:, 4])
        hits.append(_match_iou(iou(gt, boxes), thresholds))
    conf = np.concatenate(scores)
    result = ap_per_class(np.concatenate(hits), conf, np.zeros(len(conf)), np.zeros(sum(map(len, truth))))
    p, r, f1, ap = result[2:6]
    return dict(map50=float(ap[0, 0]), map50_95=float(ap.mean()), precision=float(p[0]),
                recall=float(r[0]), f1=float(f1[0]))


def fuse(sources, weights, method="WBF", threshold=.55):
    """One vote per source per cluster. Inputs are normalized xyxy plus confidence."""
    counts = list(map(len, sources))
    if not sum(counts):
        return np.empty((0, 5))
    ids = np.repeat(np.arange(len(sources)), counts)
    boxes = np.concatenate(sources).astype(float)
    mass = boxes[:, 4] * np.asarray(weights)[ids]
    order = np.argsort(-mass, kind="stable")
    boxes, ids, mass = boxes[order], ids[order], mass[order]
    result = np.zeros_like(boxes)
    if method == "WNMS":
        # Fixed seed clusters; score remains the top calibrated confidence.
        active = np.ones(len(boxes), dtype=bool)
        n = 0
        for j in range(len(boxes)):
            if not active[j]:
                continue
            idx = np.flatnonzero(active)
            group = idx[iou(boxes[j:j+1], boxes[idx])[0] >= threshold]
            if not len(group):
                continue
            active[group] = False
            votes = group[np.unique(ids[group], return_index=True)[1]]
            result[n, :4] = np.average(boxes[votes, :4], axis=0, weights=mass[votes])
            result[n, 4] = mass[j] / max(weights)
            n += 1
        return result[:n]
    if method != "WBF":
        raise ValueError(method)
    # Match against moving centroids. A missing vote contributes zero confidence.
    used = np.zeros((len(boxes), len(weights)), dtype=bool)
    n = 0
    for j, source in enumerate(ids):
        idx = np.flatnonzero(~used[:n, source])
        k = n
        if idx.size:
            overlaps = iou(boxes[j:j+1], result[idx])[0]
            best = int(overlaps.argmax())
            if overlaps[best] >= threshold:
                k = idx[best]
        if k == n:
            n += 1
        used[k, source] = True
        old = result[k, 4]
        result[k, :4] = (result[k, :4] * old + boxes[j, :4] * mass[j]) / (old + mass[j])
        result[k, 4] += mass[j]
    result[:n, 4] /= sum(weights)
    return result[:n]


def recipes():
    for arm in ARMS:
        yield "single", arm, ["base"], [1]
    for size in range(2, 5):
        for group in combinations(ARMS, size):
            for method in ("WBF", "WNMS"):
                yield method, "".join(group), ["base"], [1] * size
    for group in ("EM", "EMP", "EMPI"):
        yield "WBF", group, ["base"], [2] + [1] * (len(group) - 1)
    for group in (*ARMS, "EM", "EMP", "EMPI"):
        yield "WBF", group, list(VIEWS), [1] * (len(group) * len(VIEWS))


def score(out):
    protocol = json.loads((out / "protocol.json").read_bytes())
    if protocol["split"] != "val" or len(protocol["passes"]) != len(ARMS) * len(VIEWS):
        raise ValueError("Complete all validation predictions first")
    truth = load(out / "truth.npz")
    data = {key: load(out / f"{key}.npz") for key in protocol["passes"]}
    rows = []
    plan = list(recipes())
    for method, group, views, weights in plan:
        keys = [f"{arm}_{view}" for arm in group for view in views]
        name = method + "-" + group
        if len(views) > 1:
            name += "-TTA"
        if max(weights) > 1:
            name += "-E2"
        write(out / "status.json", dict(stage="score", current=name, done=len(rows), total=len(plan)))
        start = time.perf_counter()
        if method == "single":
            preds = data[keys[0]]
        else:
            preds = [fuse(parts, weights, method) for parts in zip(*(data[k] for k in keys), strict=True)]
        fusion_seconds = time.perf_counter() - start
        row = dict(name=name, method=method, models=group, views=views, weights=weights,
                   fusion_iou=.55 if method != "single" else None, fusion_seconds=fusion_seconds,
                   **evaluate(preds, truth))
        rows.append(row)
        write(out / "results.json", rows)
        print(f"{len(rows)}/{len(plan)} {name} {row['map50']:.5f} {row['map50_95']:.5f}", flush=True)
    write(out / "status.json", dict(stage="complete", done=len(rows), total=len(plan),
                                    best=max(rows, key=lambda r: r["map50_95"])["name"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot")
    args = parser.parse_args()
    if not args.snapshot.startswith("eipm_") or Path(args.snapshot).name != args.snapshot:
        parser.error("Expected an EIPM snapshot name")
    out = ROOT / "models/runs" / args.snapshot / "fusion"
    try:
        score(out)
    except Exception as exc:
        write(out / "status.json", dict(stage="score_failed", error=str(exc)))
        raise
