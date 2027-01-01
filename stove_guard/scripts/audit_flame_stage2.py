"""Check pan-source overlap, quantify low-score misses and bootstrap K-to-P replacement."""
from collections import Counter
import json
import numpy as np
import torch
from ultralytics.utils.metrics import _match_iou

from stove_guard.flame_views import matrix, consensus
if __package__:
    from . import flame_cascade as stage, bootstrap_flame_views as boot
else:
    import flame_cascade as stage
    import bootstrap_flame_views as boot


def classify(gt, pred):
    """Separate misses by whether ANY proposal overlaps. These are not recoverable TP counts."""
    active = pred[pred[:,4] >= .3]
    hits = _match_iou(matrix(gt, active), np.array([.5, .75], np.float32)).sum(axis=0)
    low = matrix(gt,pred).max(axis=1,initial=0)
    high = matrix(gt,active).max(axis=1,initial=0)
    return Counter(tp=int(hits[0]), fp=len(active)-int(hits[0]), fn=len(gt)-int(hits[0]),
                   tp75=int(hits[1]), only_low=int(((high<.5)&(low>=.5)).sum()),
                   loose=int(((low>=.1)&(low<.5)).sum()), absent=int((low<.1).sum()),
                   conflict=int((high>=.5).sum()-hits[0]))


def audit():
    ab, out = stage.ab, stage.OUT
    ab.check(stage.focus.BASE)
    dev = {ab.sha(p) for p in ab.images(stage.focus.BASE/"dev/images")}
    pan = {ab.sha(p) for p in ab.images(ab.ROOT/"data/processed/round15_reviewed/cookware/images/train")}
    if ab.sha(ab.ROOT/stage.POT["r15"]) != stage.POT_SHA:
        raise ValueError("Unexpected cookware model")
    meta, records = stage.cached()
    proof, rows = stage.saved.pair.read(out/"capture","overlap","flame_overlap_stage2")
    meta["P"] = proof
    expected = json.loads((out/"overlap_views.json").read_bytes())
    if expected["inputs"] != meta:
        raise ValueError("Mismatched detectors")
    thresholds = torch.linspace(.50,.95,10).numpy()
    counts = {k: Counter() for k in ("EIKM", "EIPM")}
    sample = {k: [] for k in counts}
    for row in rows:
        item = records[row["name"]]
        if row["gt"] != item["gt"]:
            raise ValueError("Mismatched input")
        gt = np.asarray(row["gt"],np.float32).reshape(-1,4)
        views = item["views"]
        alt = consensus(*views[:8],*stage.saved.pair.views(row),*views[12:])
        for key, raw in (("EIKM",item["base"]), ("EIPM",alt)):
            pred = raw[raw[:,4]>=.001]
            counts[key].update(classify(gt,pred))
            sample[key].append((len(gt),_match_iou(matrix(gt,pred),thresholds),pred[:,4]))
    n = len(rows)
    values = {k:boot.evaluate(v,range(n)) for k,v in sample.items()}
    base = json.loads((out/"ablation.json").read_bytes())["results"]["baseline"]
    if (abs(values["EIKM"]-base["map50_95"])>1e-7 or
            abs(values["EIPM"]-expected["results"]["EIPM"]["map50_95"])>1e-7):
        raise ValueError("Cannot reproduce cache")
    rng = np.random.default_rng(42)
    delta = []
    for _ in range(1000):
        indices = rng.integers(0,n,size=n)
        delta.append(boot.evaluate(sample["EIPM"],indices)-boot.evaluate(sample["EIKM"],indices))
    summary = dict(dev=ab.SPLITS["dev"], models={k:v["sha256"] for k,v in meta.items()},
                   r15=dict(weight=stage.POT_SHA,unique_images=len(pan),exact_shared=len(dev&pan)),
                   counts=counts, cached_map50_95=values,
                   paired_delta=dict(seed=42, draws=1000, unit="image", direction="EIPM minus EIKM",
                                     quantiles=[2.5,50,97.5],values=np.percentile(delta,[2.5,50,97.5]).tolist()))
    ab.save(out/"audit.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    audit()
