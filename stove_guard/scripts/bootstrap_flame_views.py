"""Paired image bootstrap of cached E+I and E+I+J flame predictions on the full development split."""
import json
import numpy as np
import torch
from ultralytics.utils.metrics import ap_per_class, _match_iou

from stove_guard.flame_views import matrix, triple_consensus, weighted_consensus
if __package__:
    from . import flame_ab as ab, compare_flame_views as pair
else:
    import flame_ab as ab
    import compare_flame_views as pair


def cache():
    base = ab.ROOT / "outputs/flame_quality_0101"
    old = ab.ROOT / "outputs/flame_precision_0101"
    sources = [pair.read(old/"multi", "recover", "flame_focus_0101"),
               pair.read(old/"pair", "medium", "flame_medium_0101"),
               pair.read(base/"extra", "warm", "flame_warm_0101")]
    meta, raw = zip(*sources)
    expected = json.loads((base/"sources.json").read_bytes())
    if list(meta) != expected["models"]:
        raise ValueError("Frozen box records differ")
    items = {"EI": [], "EEIJ": []}
    levels = torch.linspace(.50, .95, 10).numpy()
    for x, y, z in zip(*raw, strict=True):
        if not (x["gt"] == y["gt"] == z["gt"] and x["name"] == y["name"] == z["name"]):
            raise ValueError("Mismatched image or label")
        gt = np.array(x["gt"], np.float32).reshape(-1, 4)
        e, i, j = map(pair.views, (x, y, z))
        for key, output in (("EI", weighted_consensus(*e, *i)), ("EEIJ", triple_consensus(*e, *i, *j))):
            pred = output[output[:, 4] >= .001]
            items[key].append((len(gt), _match_iou(matrix(gt, pred), levels), pred[:, 4]))
    for key, rows in items.items():
        score = expected["results"][key]["sources"]["all"]["map50_95"]
        if abs(evaluate(rows, range(len(rows))) - score) > 1e-8:
            raise ValueError("Point estimate does not match saved AP")
    return base, items


def evaluate(rows, indices):
    # Matches are independent per image. Preserve each repeat as its own copy, including negatives.
    counts, hits, conf = zip(*(rows[i] for i in indices))
    confidence = np.concatenate(conf)
    ap = ap_per_class(np.vstack(hits), confidence, np.zeros_like(confidence), np.zeros(sum(counts), np.float32))[5]
    return float(ap.mean())


def quad_cache():
    if __package__:
        from . import compare_flame_precision as compare
    else:
        import compare_flame_precision as compare
    from stove_guard.flame_views import consensus

    inputs = {k: pair.read(*compare.INPUTS[k]) for k in "EIKM"}
    reports = [json.loads((compare.OUT/f"{f}.json").read_bytes()) for f in ("fusion", "added")]
    items = {}
    levels = torch.linspace(.50, .95, 10).numpy()
    for keys, report in zip(("EIK", "EIKM"), reports, strict=True):
        if any(inputs[k][0] != report["inputs"][k] for k in keys):
            raise ValueError("Different cached predictions")
        rows = []
        for sample in zip(*(inputs[k][1] for k in keys), strict=True):
            first = sample[0]
            if any(x["gt"] != first["gt"] or x["name"] != first["name"] for x in sample):
                raise ValueError("Mismatched samples")
            gt = np.asarray(first["gt"], dtype=np.float32).reshape(-1, 4)
            pred = consensus(*(v for x in sample for v in pair.views(x)))
            pred = pred[pred[:, 4] >= .001]
            rows.append((len(gt), _match_iou(matrix(gt, pred), levels), pred[:, 4]))
        if abs(evaluate(rows, range(len(rows))) - report["results"][keys]["map50_95"]) > 1e-8:
            raise ValueError("Mismatched AP")
        items[keys] = rows
    return compare.OUT, items


def run(quad=False):
    base, items = quad_cache() if quad else cache()
    first, second = items
    seed, draws = 42, 1000
    rng = np.random.default_rng(seed)
    n = ab.SPLITS["dev"][0]
    sample = np.empty((draws, 2))
    for b in range(draws):
        indices = rng.integers(0, n, size=n)
        sample[b] = [evaluate(items[key], indices) for key in (first, second)]
    delta = sample[:, 1] - sample[:, 0]
    result = dict(split=ab.SPLITS["dev"], source_sha256=({k: ab.sha(base/k) for k in ("fusion.json", "added.json")}
                  if quad else ab.sha(base/"sources.json")),
                  seed=seed, draws=draws, unit="image", metric="cached mAP50-95",
                  percentiles=[2.5, 50, 97.5],
                  quantiles={key: np.percentile(v, [2.5, 50, 97.5]).tolist()
                             for key, v in ((first, sample[:, 0]), (second, sample[:, 1]), ("delta", delta))})
    ab.save(base/"bootstrap.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--quad", action="store_true", help="Compare matched EIK and EIKM predictions")
    run(parser.parse_args().quad)
