"""Replay single-class detections against the same Ultralytics matcher and measure missed versus loose boxes."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import flame_ab as ab
else:
    import flame_ab as ab


from stove_guard.flame_views import combine, consensus, matrix


def run(rows, method):
    import torch
    from ultralytics.utils.metrics import _match_iou, ap_per_class

    thresholds = torch.linspace(.5, .95, 10).numpy()
    sources = {}
    scores, correct = [], []
    if __package__:
        from .check_flame_focus import inspect, GROUPS
    else:
        from check_flame_focus import inspect, GROUPS
    groups = json.loads(GROUPS.read_bytes())
    operating = {k: {} for k in (.30, .35, .4, .425, .45)}
    n = 0
    for row in rows:
        gt = np.asarray(row["gt"], dtype=np.float32).reshape(-1, 4)
        raw, flip = (np.asarray(row[k], dtype=np.float32).reshape(-1, 5) for k in ("raw", "flip"))
        if method in ("multi", "vote", "agreement"):
            if len(row["scales"]) not in (2, 4, 6):
                raise ValueError("Missing secondary scales")
            views = [np.asarray(r, dtype=np.float32).reshape(-1, 5) for r in row["scales"]]
            pred = (combine(raw, flip, *views) if method == "multi" else
                    consensus(raw, flip, *views, agreement=method == "agreement"))
        elif method == "paired":
            pred = combine(raw, flip)
        elif method == "raw":
            pred = raw
        else:
            raise ValueError("Unknown view mode")
        pred = pred[pred[:, 4] >= .001]
        n += len(gt)
        scores.append(pred[:, 4])
        overlap = matrix(gt, pred)
        correct.append(_match_iou(overlap, thresholds))
        active = overlap[:, pred[:, 4] >= .45]
        for conf, metrics in operating.items():
            mask = pred[:, 4] >= conf
            matched = int(correct[-1][mask, 0].sum())
            metrics[row["name"]] = dict(tp=matched, fp=int(mask.sum())-matched, fn=len(gt)-matched)
        name = row["name"].removeprefix("upstream_valid__").split("_valid_")[0]
        bins = sources.setdefault(name, Counter(targets=0, absent=0, low_score=0, loose=0, hit=0, tight=0))
        for any_iou, iou in zip(overlap.max(axis=1, initial=0), active.max(axis=1, initial=0)):
            bins["targets"] += 1
            if iou >= .75:
                bins["tight"] += 1
            elif iou >= .5:
                bins["hit"] += 1
            elif any_iou >= .5:
                bins["low_score"] += 1
            elif any_iou >= .1:
                bins["loose"] += 1
            else:
                bins["absent"] += 1
    conf = np.concatenate(scores)
    ap = ap_per_class(np.concatenate(correct), conf, np.zeros_like(conf), np.zeros(n, np.float32))[5][0]
    return dict(ap_by_iou=ap.tolist(), map50=float(ap[0]), map75=float(ap[5]), map50_95=float(ap.mean()),
                operating={str(k): dict(counts=ab.operating_point(list(v.values()), "dev", conf=k),
                                        groups=inspect(v, groups)) for k, v in operating.items()},
                best_overlap=sources)


def summarize(folder, multi=False, extended=False):
    summary = {}
    jobs = ("dim_640", "recover_640", "stove_640", "recover_960")
    for sub in (jobs[1:2] if extended else jobs[:2] if multi else jobs):
        path = folder / sub
        meta = json.loads((path / "meta.json").read_bytes())
        if meta["split_sha256"] != ab.SPLITS["dev"][3] or meta["boxes_sha256"] != ab.sha(path / "boxes.json"):
            raise ValueError("Changed records")
        rows = json.loads((path / "boxes.json").read_bytes())
        if (len({x["name"] for x in rows}), sum(bool(x["gt"]) for x in rows),
                sum(len(x["gt"]) for x in rows)) != ab.SPLITS["dev"][:3] or len(rows) != len({x["name"] for x in rows}):
            raise ValueError("Incomplete development set")
        base = run(rows, "raw")
        if abs(base["map50_95"] - meta["map50_95"]) > 1e-5:
            raise ValueError(f"AP mismatch {sub}: {base['map50_95']} vs {meta['map50_95']}")
        summary[sub] = dict(meta=meta, raw=base, paired=run(rows, "paired"))
        if extended:
            if any(len(row["scales"]) != 6 for row in rows):
                raise ValueError("Expected eight views")
            for scales in (4, 6):
                subset = [dict(row, scales=row["scales"][:scales]) for row in rows]
                metrics = run(subset, "agreement")
                summary[sub][f"views{scales+2}"] = metrics
                print(sub, scales + 2, metrics["map50_95"], flush=True)
        elif multi:
            for mode in ("multi", "vote", "agreement"):
                summary[sub][mode] = run(rows, mode)
            print(sub, summary[sub]["multi"]["map50_95"])
        print(sub, base["map50_95"], summary[sub]["paired"]["map50_95"], flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--multi", action="store_true")
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    ab.save(args.out, summarize(args.folder, args.multi, args.extended))
