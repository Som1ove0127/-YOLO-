"""Recompute single-class AP50 and paired percentile intervals using only stdlib."""
import csv
import json
import math
import random
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path

EV = Path(__file__).resolve().parents[2] / "docs/evidence/r19"
MODELS = ("r18s", "r19ft")
SEED = 42
REPS = 5000


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(f))[1:]


def iou(a, b):
    def area(x):
        return (x[2] - x[0]) * (x[3] - x[1])
    intersect = math.prod(max(0, min(a[i+2], b[i+2]) - max(a[i], b[i])) for i in (0, 1))
    return intersect / (area(a) + area(b) - intersect)


def rank(gt, preds, inventory):
    available = defaultdict(list)
    ordered = []
    for rows, truth in ((gt, True), (preds, False)):
        for name, value, *xy in rows:
            box = tuple(map(float, xy))
            if name not in inventory or len(box) != 4 or not (box[2] > box[0] and box[3] > box[1]):
                raise ValueError((name, box))
            if truth:
                if int(value) != 0:
                    raise ValueError("single class only")
                available[name].append(box)
            else:
                ordered.append((float(value), name, box))
    result = []
    for score, name, box in sorted(ordered, key=lambda t: -t[0]):
        choices = available[name]
        best, k = max(((iou(box, obj), k) for k, obj in enumerate(choices)), default=(0, -1))
        if best >= 0.5:
            choices.pop(k)
        result.append((score, name, int(best >= 0.5)))
    return result


def ap(ranked, n, counts):
    # Each sampled copy has its own matching. Duplicate rows stay adjacent in score order.
    hits = total = 0
    precision = []
    for _, name, hit in ranked:
        repeat = counts[name]
        if hit:
            for _ in range(repeat):
                total += 1
                hits += 1
                precision.append(hits / total)
        else:
            total += repeat
    for k in range(len(precision)-2, -1, -1):
        precision[k] = max(precision[k], precision[k+1])
    recall = [i / n for i in range(1, hits+1)]
    envelope = precision + [0]
    sampled = [envelope[bisect_left(recall, i * 0.01)] for i in range(101)]
    return sum(sampled) / 101, sum(precision) / n


def operating_point(ranked, n):
    # Reproduce the installed validator's 1,000 interpolated thresholds + 101-point F1 smoothing.
    x, p, r = [], [], []
    hits = 0
    for i, (score, _, hit) in enumerate(ranked, 1):
        hits += hit
        x.append(-score)
        p.append(hits/i)
        r.append(hits/n)

    def interp(t, values, initial):
        i = bisect_right(x, t)
        if not i:
            return initial
        if i == len(x):
            return values[-1]
        weight = (t - x[i-1]) / (x[i] - x[i-1])
        return values[i-1] + weight * (values[i] - values[i-1])

    grid = [(interp(-i/999, p, 1), interp(-i/999, r, 0)) for i in range(1000)]
    f1 = [2*a*b/(a+b+1e-16) for a,b in grid]
    padded = [f1[0]]*50 + f1 + [f1[-1]]*50
    idx = max(range(1000), key=lambda i: sum(padded[i:i+101]))
    return dict(conf=idx/999, precision=grid[idx][0], recall=grid[idx][1])


def fixed(ranked, n, threshold=0.45):
    flags = [hit for score, _, hit in ranked if score >= threshold]
    tp = sum(flags)
    return dict(tp=tp, fp=len(flags)-tp, fn=n-tp, precision=tp/len(flags) if flags else None, recall=tp/n)


def interval(values):
    values = sorted(values)
    def quantile(q):
        k = (len(values)-1)*q
        return values[int(k)] + (k-int(k))*(values[math.ceil(k)]-values[int(k)])
    return [quantile(.025), quantile(.975)]


def paired(ranks, gt, units):
    rng = random.Random(SEED)
    samples = defaultdict(list)
    keys = sorted(set(units.values()))
    for _ in range(REPS):
        draw = Counter(rng.choices(keys, k=len(keys)))
        counts = {name:draw[group] for name, group in units.items()}
        n = sum(counts[row[0]] for row in gt)
        if n == 0:
            continue
        a, b = [ap(ranks[k], n, counts)[0] for k in MODELS]
        samples["r18s"].append(a)
        samples["r19ft"].append(b)
        samples["delta"].append(b-a)
    return dict(units=len(keys), valid=len(samples["delta"]), ci95={k:interval(v) for k,v in samples.items()})


def run(split, inventory):
    ranks, report = {}, {}
    gt = None
    for model in MODELS:
        base = EV / "preds" / f"{model}_{split}"
        truth = read(base.with_suffix(".gt.csv"))
        preds = read(base.with_suffix(".pred.csv"))
        meta = json.loads(base.with_suffix(".meta.json").read_text(encoding="utf8"))
        if gt is not None and sorted(gt) != sorted(truth):
            raise ValueError("unpaired ground truth")
        gt = truth
        if [meta[k] for k in ("images","gt_boxes","pred_boxes","imgsz","batch","conf","iou_nms")] != [
                len(inventory),len(gt),len(preds),640,8,0.001,0.7]:
            raise ValueError("metadata mismatch")
        ranked = ranks[model] = rank(gt, preds, inventory)
        ap101, allpt = ap(ranked, len(gt), dict.fromkeys(inventory, 1))
        op = operating_point(ranked, len(gt))
        for key, value in (("map50", ap101), ("precision", op["precision"]), ("recall", op["recall"])):
            if round(value, 4) != meta[f"ultralytics_{key}"]:
                raise ValueError(f"{model} {split} {key} differs from archived result: {value}")
        report[model] = dict(images=len(inventory), gt=len(gt), predictions=len(preds),
                             absent_in_both=len(set(inventory)-{r[0] for r in gt+preds}),
                             reported=meta["ultralytics_map50"], ap101=ap101, all_points=allpt,
                             interpolated=op, at_045=fixed(ranked, len(gt)))
    report["delta"] = report["r19ft"]["ap101"] - report["r18s"]["ap101"]
    report["image"] = paired(ranks, gt, {name:name for name in inventory})
    report["group"] = paired(ranks, gt, inventory)
    return report


if __name__ == "__main__":
    splits = json.loads((EV / "audit_images.json").read_text(encoding="utf8"))
    result = dict(seed=SEED, draws=REPS, **{s:run(s, ids) for s,ids in splits.items()})
    print(json.dumps(result, indent=2))
