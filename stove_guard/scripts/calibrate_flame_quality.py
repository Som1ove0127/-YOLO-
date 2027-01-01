"""Fit a lightweight quality model on E training proposals, then evaluate on untouched development images."""
import json
from pathlib import Path

import numpy as np

from stove_guard.flame_quality import features, adjust
from stove_guard.flame_views import weighted_consensus, matrix
if __package__:
    from . import flame_ab as ab, flame_focus as focus, compare_flame_views as pair, flame_precision as scores
else:
    import flame_ab as ab
    import flame_focus as focus
    import compare_flame_views as pair
    import flame_precision as scores

BASE = ab.ROOT / "outputs/flame_quality_0101"
OLD = ab.ROOT / "outputs/flame_precision_0101"


def records(train):
    manifest = json.loads(focus.RECORD.read_bytes())["splits"]["recover"] if train else ab.SPLITS["dev"]
    def read(folder, key, run):
        path = (BASE/"train" if train else OLD/folder) / (key+"_640")
        meta = json.loads((path/"meta.json").read_bytes())
        expected = json.loads((ab.ROOT/"docs/evidence/flame_trials"/run/(key+"_dev.json")).read_bytes())
        if (meta["split_sha256"] != manifest[3] or ab.sha(path/"boxes.json") != meta["boxes_sha256"]
                or meta["sha256"] != expected["sha256"] or meta["size"] != 640):
            raise ValueError("Changed input")
        return json.loads((path/"boxes.json").read_bytes())
    a = read("multi", "recover", "flame_focus_0101")
    b = read("pair", "medium", "flame_medium_0101")
    folder = focus.DATA/"recover/images" if train else focus.BASE/"dev/images"
    if len(a) != manifest[0] or {x["name"] for x in a} != {p.name for p in ab.images(folder)}:
        raise ValueError("Unexpected proposal images")
    excluded = set(json.loads((BASE/"rotations.json").read_bytes())) if train else set()
    for x, y in zip(a, b, strict=True):
        if (x["gt"], x["name"]) != (y["gt"], y["name"]):
            raise ValueError("Unaligned predictions")
        if x["name"] in excluded:
            continue
        views = pair.views(x) + pair.views(y)
        pred = weighted_consensus(*views)
        pred = pred[pred[:, 4] >= .001]
        yield x, pred, features(pred, views)


def fit():
    import torch
    from torch import nn
    from ultralytics.utils.metrics import _match_iou
    torch.set_num_threads(2)
    samples, target = [], []
    for row, pred, feats in records(True):
        gt = np.array(row["gt"], np.float32).reshape(-1, 4)
        hits = _match_iou(matrix(gt, pred), torch.linspace(.50, .95, 10).numpy())
        samples.append(feats)
        target.append(hits.mean(axis=1))
    x = np.vstack(samples)
    y = torch.tensor(np.concatenate(target), dtype=torch.float32)
    mean, std = x.mean(0), x.std(0).clip(min=.0001)
    xt = torch.tensor(((x - mean)/std).clip(-4, 4))
    models = []
    for seed in (41, 42, 43):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(xt.shape[1], 32), nn.SiLU(), nn.Dropout(.15), nn.Linear(32, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=.006)
        for _ in range(36):
            for idx in torch.randperm(len(y)).split(256):
                logit = net(xt[idx]).flatten()
                loss = nn.functional.binary_cross_entropy_with_logits(logit, y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        models.append(net.eval())
    return mean, std, models


def run(out):
    import torch
    focus.verify()
    mean, std, nets = fit()
    versions = {"original": [], "light": [], "equal": [], "strong": []}
    for row, pred, feats in records(False):
        with torch.no_grad():
            x = torch.tensor(((feats-mean)/std).clip(-4, 4))
            confidence = torch.stack([net(x).flatten().sigmoid() for net in nets]).mean(0).numpy()
        for key, amount in zip(versions, (0., .25, .5, .75), strict=True):
            versions[key].append(dict(row, raw=adjust(pred, confidence, amount)))
    results = {}
    for key, rows in versions.items():
        metrics = scores.run(rows, "raw")
        results[key] = {k: metrics[k] for k in ("map50", "map75", "map50_95", "ap_by_iou")}
        print(key, *[metrics[k] for k in ("map50", "map75", "map50_95")], flush=True)
    ab.save(out, dict(dev=ab.SPLITS["dev"], excluded_sha256=ab.sha(BASE/"rotations.json"), scores=results))


if __name__ == "__main__":
    run(BASE/"calibration.json")
