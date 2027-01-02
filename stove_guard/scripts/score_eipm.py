"""Compare fixed single-model, WBF, weighted NMS and TTA recipes on EIPM val."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import time
import sys

import numpy as np

if __package__:
    from .fuse_eipm import ARMS, ROOT, VIEWS, write
else:
    from fuse_eipm import ARMS, ROOT, VIEWS, write


sys.path.insert(0, str(ROOT / "src"))
from stove_guard.flame_wbf import fuse, iou


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return np.split(data["boxes"], data["offsets"][1:-1])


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
