"""Offline stage-three experiments. Only pixels and detector outputs contribute to candidate ranking."""
import json
from collections import Counter

import cv2
import numpy as np

from stove_guard.flame_views import consensus, matrix
if __package__:
    from . import compare_flame_precision as previous, check_flame_focus as groups, train_flame_independent as q
else:
    import compare_flame_precision as previous
    import check_flame_focus as groups
    import train_flame_independent as q

ab = previous.ab
OUT = ab.ROOT/"outputs/flame_stage3"
TRIALS = ab.ROOT/"docs/evidence/flame_trials"
SOURCES = {**previous.INPUTS,
           "P": (ab.ROOT/"outputs/flame_stage2/capture", "overlap", "flame_overlap_stage2"),
           "Q": (OUT/"capture", "independent", "flame_independent_stage3")}


def blue_energy(frame, boxes):
    """Estimate excess blue in a detection relative to its immediate surroundings (BGR, padded)."""
    b, g, r = cv2.split(frame.astype(np.float32))
    delta = np.minimum(b-g, b-r)
    heat = np.clip((delta-12.)/48., 0., 1.) * np.clip((b-40.)/100., 0., 1.)
    integral = cv2.integral(heat)
    h, w = frame.shape[:2]

    def integrate(factor):
        mid = (boxes[:, 2:4]+boxes[:, :2])/2
        span = (boxes[:, 2:4]-boxes[:, :2])*factor/2
        x, y = np.floor(mid-span).clip([0, 0], [w, h]).astype(int).T
        u, v = np.ceil(mid+span).clip([0, 0], [w, h]).astype(int).T
        total = integral[v, u]-integral[y, u]-integral[v, x]+integral[y, x]
        return total, (u-x)*(v-y)

    inner, area = integrate(1.)
    outer, full = integrate(1.6)
    local = inner/np.maximum(area, 1)
    outside = (outer-inner)/np.maximum(full-area, 1)
    return np.clip((local-outside)/.12, 0., 1.)


def rank(candidates, views, frame):
    """Require two different checkpoints and a consistent spatial vote before increasing a score."""
    n = len(candidates)
    if not views or len(views) % 4:
        raise ValueError("Expected groups of four views")
    confidence = np.zeros((n, len(views)), np.float32)
    stability = np.zeros_like(confidence)
    for j, view in enumerate(views):
        if not len(view):
            continue
        iou = matrix(candidates, view)
        for i, overlaps in enumerate(iou):
            k = overlaps.argmax()
            if overlaps[k] >= .5:
                confidence[i, j] = view[k, 4]
                stability[i, j] = overlaps[k]
                iou[:, k] = -1
    support = (confidence.reshape(n, len(views)//4, 4).max(2) >= .10).sum(axis=1)
    mean = (confidence*stability).sum(1)/np.maximum(confidence.sum(1), 1e-7)
    base = candidates[:, 4]
    quality = np.where(support >= 2, np.clip((mean/.8)**2, .65, 1.30), .85)
    local = blue_energy(frame, candidates)
    bonus = local * ((support >= 2) & (mean >= .65)) * (1.-base) * .75
    result = {"control": candidates}
    for key, factor in (("spatial", quality), ("blue", 1.+bonus), ("both", quality*(1.+bonus))):
        item = candidates.copy()
        item[:, 4] = np.minimum(base*factor, 1.)
        result[key] = item[np.argsort(-item[:, 4], kind="stable")]
    return result


def diagnose(rows, names):
    """Only single-target weak-flame images. Re-evaluate matches at each reporting threshold."""
    weak = Counter(hit=0, low=0, loose=0, absent=0)
    totals = {}
    for threshold in (.15, .20, .25, .30):
        totals[str(threshold)] = Counter(tp=0, fp=0, fn=0, false_positive_images=0, weak_hits=0)
    from ultralytics.utils.metrics import _match_iou
    for row in rows:
        gt = np.array(row["gt"], np.float32).reshape(-1, 4)
        boxes = row["raw"]
        boxes = boxes[boxes[:, 4] >= .001]
        overlap = matrix(gt, boxes)
        if row["name"] in names:
            if len(gt) != 1:
                raise ValueError("Expected single target")
            peak = overlap.max(initial=0)
            active = overlap[:, boxes[:, 4] >= .30].max(initial=0)
            weak["hit" if active >= .5 else "low" if peak >= .5 else "loose" if peak >= .1 else "absent"] += 1
        for threshold, counts in totals.items():
            mask = boxes[:, 4] >= float(threshold)
            tp = int(_match_iou(overlap[:, mask], np.array([.5], np.float32)).sum())
            counts.update(tp=tp, fp=int(mask.sum())-tp, fn=len(gt)-tp,
                          false_positive_images=int(len(gt) == 0 and mask.any()),
                          weak_hits=tp if row["name"] in names else 0)
    if sum(weak.values()) != len(names):
        raise ValueError("Missing weak-flame image")
    return dict(weak=weak, thresholds=totals)


def evaluate(keys):
    if keys not in ("EIPM", "EIPQ", "IQ"):
        raise ValueError("Unexpected detector combination")
    q.verify()
    inputs = {k: previous.pair.read(*SOURCES[k]) for k in keys}
    jobs = {key: [] for key in ("control", "spatial", "blue", "both")}
    for sample in zip(*(item[1] for item in inputs.values()), strict=True):
        first = sample[0]
        if any((r["name"], r["gt"]) != (first["name"], first["gt"]) for r in sample):
            raise ValueError("Misaligned input")
        views = [v for r in sample for v in previous.pair.views(r)]
        pred = consensus(*views)
        # This saved validation stream contains 640x640 originals letterboxed to 672x672.
        path = groups.focus.BASE/"dev/images"/first["name"]
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if image.shape != (640, 640, 3):
            raise ValueError("Unexpected source resolution")
        padded = np.pad(image, ((16, 16), (16, 16), (0, 0)), constant_values=114)
        for name, boxes in rank(pred, views, padded).items():
            jobs[name].append(dict(name=first["name"], gt=first["gt"], raw=boxes, flip=[]))
    names = set(json.loads(groups.GROUPS.read_bytes())["weak"])
    result = {}
    for name, rows in jobs.items():
        metrics = previous.scores.run(rows, "raw")
        item = {k: metrics[k] for k in ("map50", "map75", "map50_95", "ap_by_iou")}
        item.update(diagnose(rows, names))
        result[name] = item
        print(keys, name, *[round(item[k]*100, 3) for k in ("map50","map75","map50_95")],
              item["thresholds"]["0.3"], item["weak"], flush=True)
    if keys == "EIPM":
        ref = json.loads((TRIALS/"flame_overlap_stage2/audit.json").read_bytes())
        if abs(result["control"]["map50_95"] - ref["cached_map50_95"][keys]) > 1e-7:
            raise ValueError("Reference AP mismatch")
    ab.save(OUT/f"ranking_{keys}.json", dict(inputs={k: v[0] for k, v in inputs.items()},
            dev=ab.SPLITS["dev"], groups=ab.sha(groups.GROUPS), results=result))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keys", choices=("EIPM", "EIPQ", "IQ"))
    cv2.setNumThreads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    evaluate(parser.parse_args().keys)
