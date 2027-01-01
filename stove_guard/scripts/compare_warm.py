"""Compare J against E/I, with source-wise AP recomputed from raw detections."""
import json
import numpy as np
import torch
from ultralytics.utils.metrics import ap_per_class, _match_iou

from stove_guard.flame_views import matrix, consensus, weighted_consensus
if __package__:
    from . import flame_ab as ab, compare_flame_views as pair, flame_precision as scores
else:
    import flame_ab as ab
    import compare_flame_views as pair
    import flame_precision as scores


def breakdown(rows):
    buckets = {}
    for row in rows:
        source = row["name"].removeprefix("upstream_valid__").split("_valid_")[0]
        if source not in ("kitchen_detection", "kitchen_safety", "stove_with_fire", "fyp_pot_fire"):
            raise ValueError("Unexpected dataset")
        pred = row["raw"]
        pred = pred[pred[:, 4] >= .001]
        gt = np.asarray(row["gt"], np.float32).reshape(-1, 4)
        matches = _match_iou(matrix(gt, pred), torch.linspace(.50, .95, 10).numpy())
        groups = [source, "all"]
        if source != "kitchen_detection":
            groups.append("three_sources_exploratory")
        for tag in groups:
            buckets.setdefault(tag, []).append((len(gt), matches, pred[:, 4]))
    report = {}
    for tag, items in buckets.items():
        counts, hits, scores_ = zip(*items)
        conf = np.concatenate(scores_)
        ap = ap_per_class(np.vstack(hits), conf, np.zeros_like(conf), np.zeros(sum(counts), np.float32))[5][0]
        report[tag] = dict(images=len(counts), positive=sum(x > 0 for x in counts), boxes=sum(counts),
                           map50=float(ap[0]), map75=float(ap[5]), map50_95=float(ap.mean()))
    return report


def run(burner=False):
    folder = ab.ROOT/"outputs/flame_quality_0101"
    old = ab.ROOT/"outputs/flame_precision_0101"
    a, rows = pair.read(old/"multi", "recover", "flame_focus_0101")
    b, others = pair.read(old/"pair", "medium", "flame_medium_0101")
    if burner:
        c, added = pair.read(folder/"burner_views", "burner", "flame_burner_0101")
    else:
        c, added = pair.read(folder/"extra", "warm", "flame_warm_0101")
    methods = {key: [] for key in ("EI", "J", "EJ", "JI", "EIJ", "EEIJ")}
    for x, y, z in zip(rows, others, added, strict=True):
        if not (x["gt"] == y["gt"] == z["gt"] and x["name"] == y["name"] == z["name"]):
            raise ValueError("Mismatched image or annotation")
        e, i, j = map(pair.views, (x, y, z))
        for key in methods:
            views = [view for tag in key for view in {"E": e, "I": i, "J": j}[tag]]
            merge = weighted_consensus if key in ("EI", "EJ", "JI") else consensus
            methods[key].append(dict(x, raw=merge(*views)))
    results = {}
    for key, items in methods.items():
        result = scores.run(items, "raw")
        by_source = breakdown(items)
        if not np.isclose(by_source["all"]["map50_95"], result["map50_95"]):
            raise ValueError("Incorrect AP")
        if burner:
            key = key.replace("J", "K")
        results[key] = dict(sources=by_source, point=result["operating"]["0.3"], ap=result["ap_by_iou"])
        print(key, result["map50"], result["map75"], result["map50_95"], result["operating"]["0.3"]["counts"], flush=True)
    ab.save(folder/("burner_sources.json" if burner else "sources.json"), dict(models=[a,b,c], results=results))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--burner", action="store_true", help="Replace J with K for the same set of comparisons")
    run(parser.parse_args().burner)
