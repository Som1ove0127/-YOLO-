"""Replay predeclared localization alternatives on matched, frozen development outputs."""
import json

import numpy as np

from stove_guard.flame_views import consensus, matrix
if __package__:
    from . import flame_ab as ab, compare_flame_views as pair, flame_precision as scores
else:
    import flame_ab as ab
    import compare_flame_views as pair
    import flame_precision as scores

OUT = ab.ROOT/"outputs/flame_precision_next"
OLD = ab.ROOT/"outputs/flame_precision_0101"
BASE = ab.ROOT/"outputs/flame_quality_0101"
INPUTS = {
    "E": (OLD/"multi", "recover", "flame_focus_0101"),
    "I": (OLD/"pair", "medium", "flame_medium_0101"),
    "J": (BASE/"extra", "warm", "flame_warm_0101"),
    "K": (BASE/"burner_views", "burner", "flame_burner_0101"),
    "M": (OUT/"capture", "oriented", "flame_oriented_next"),
}


def refine(proposals, views, method):
    """Estimate each boundary from agreeing boxes, not the first detection in the cluster."""
    if method not in {"median", "soft", "confidence"}:
        raise ValueError("Unknown refinement")
    result = proposals.copy()
    if not len(result):
        return result
    boxes = np.vstack(views)
    overlaps = matrix(result, boxes)
    for i, ious in enumerate(overlaps):
        keep = ious >= .5
        if not keep.any():
            continue
        coords = boxes[keep, :4]
        weights = boxes[keep, 4]
        if method == "median":
            result[i, :4] = np.median(coords, axis=0)
        elif method == "soft":
            proximity = np.exp(-np.square(1-ious[keep])/.08)
            result[i, :4] = np.average(coords, axis=0, weights=weights*proximity)
        else:
            result[i, :4] = np.average(coords, axis=0, weights=weights**2)
    return result


def compare(add_m=False):
    jobs = ["EIK", "EIJK", "EIK-median", "EIK-soft", "EIK-confidence"]
    if add_m:
        jobs = ["M", "EIM", "EIKM", "EIJKM", "EIKM-soft"]
    source = {k: pair.read(*args) for k, args in INPUTS.items() if any(k in job.split("-")[0] for job in jobs)}
    outputs = {k: [] for k in jobs}
    for sample in zip(*(x[1] for x in source.values()), strict=True):
        first = sample[0]
        if any(row["gt"] != first["gt"] or row["name"] != first["name"] for row in sample):
            raise ValueError("Different image or target")
        data = dict(zip(source, map(pair.views, sample), strict=True))
        cache = {}
        for job in jobs:
            keys, _, refinement = job.partition("-")
            views = [v for k in keys for v in data[k]]
            if keys not in cache:
                cache[keys] = consensus(*views)
            raw = cache[keys]
            if refinement:
                raw = refine(raw, views, refinement)
            outputs[job].append(dict(first, raw=raw))
    result = {}
    for job, rows in outputs.items():
        value = scores.run(rows, "raw")
        result[job] = dict(ap=value["ap_by_iou"], map50_95=value["map50_95"],
                           diagnostic_point=value["operating"]["0.3"])
        print(job, value["map50"], value["map75"], value["map50_95"], flush=True)
    if not add_m:
        reference = json.loads((ab.ROOT/"docs/evidence/flame_trials/flame_burner_0101/burner_sources.json").read_bytes())["results"]["EIK"]["sources"]["all"]
        if abs(reference["map50_95"] - result["EIK"]["map50_95"]) > 1e-6:
            raise ValueError("Could not reproduce EIK")
    ab.save(OUT/("added.json" if add_m else "fusion.json"),
            dict(inputs={k: v[0] for k,v in source.items()}, results=result))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--add-m", action="store_true")
    compare(p.parse_args().add_m)
