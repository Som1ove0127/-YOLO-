"""Use a rotationally trained model to check weak orientation-sensitive predictions."""
import json
import os
from pathlib import Path

import numpy as np
from stove_guard.flame_views import consensus, matrix

if __package__:
    from . import rank_flame_views as rank, audit_flame_edges as audit
else:
    import rank_flame_views as rank
    import audit_flame_edges as audit

ab = audit.ab
OUT = audit.WORK/"angles"
M = ab.ROOT/"models/runs/flame_oriented_next/oriented/weights/best.pt"


def undo(boxes, k, h, w):
    """Return torch.rot90 boxes to the input canvas, including non-square images."""
    if k == 1:
        return [w-boxes[:, 3], boxes[:, 0], w-boxes[:, 1], boxes[:, 2]]
    if k == 2:
        return [w-boxes[:, 2], h-boxes[:, 3], w-boxes[:, 0], h-boxes[:, 1]]
    if k == 3:
        return [boxes[:, 1], h-boxes[:, 2], boxes[:, 3], h-boxes[:, 0]]
    raise ValueError("Expected one to three quarter turns")


def rotations(img, model, postprocess):
    import torch
    views = []
    for k in (1, 2, 3):
        preds = postprocess(model(torch.rot90(img, k, (2, 3)).contiguous()))
        for row in preds:
            row["bboxes"] = torch.stack(undo(row["bboxes"], k, *img.shape[2:]), dim=1)
        views.append(preds)
    return views


def assist(base, extra):
    """Keep native geometry on unmatched upright targets, require two rotated votes for new proposals."""
    candidate = consensus(*extra)
    if len(candidate) == 0:
        return base.copy()
    support = np.stack([matrix(candidate, v).max(1, initial=0) >= .5 for v in extra]).sum(0)
    other = candidate[support >= 2]
    out = base.copy()
    overlap = matrix(base, other)
    for i, row in enumerate(overlap):
        if row.max(initial=0) < .5:
            continue
        j = row.argmax()
        weight = other[j, 4] / (other[j, 4]+base[i, 4]+1e-8)
        out[i, :4] += .5*weight*(other[j, :4]-out[i, :4])
        out[i, 4] = max(out[i, 4], other[j, 4]*.75)
    new = other[overlap.max(0, initial=0) < .3].copy()
    new[:, 4] *= .5
    out = np.vstack([out, new])
    return out[np.argsort(-out[:, 4], kind="stable")][:300]


def run():
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect.val import DetectionValidator
    audit.s.check()
    sources = {k: rank.previous.pair.read(*rank.SOURCES[k]) for k in "EIPM"}
    if ab.sha(M) != sources["M"][0]["sha256"]:
        raise ValueError("Changed rotation model")
    samples = {}
    OUT.mkdir(exist_ok=False)

    class Capture(DetectionValidator):
        def init_metrics(self, model):
            super().init_metrics(model)
            self.detector = model

        def update_metrics(self, preds, batch):
            super().update_metrics(preds, batch)
            extra = rotations(batch["img"], self.detector, self.postprocess)
            for path, *items in zip(batch["im_file"], *extra, strict=True):
                samples[Path(path).name] = [np.column_stack((r["bboxes"].cpu().numpy(),
                                                            r["conf"].cpu().numpy())) for r in items]

    result = YOLO(str(M)).val(validator=Capture, data=str(audit.p.focus.BASE/"dev.yaml"),
                              project=str(OUT), name="orientation", **ab.VAL)
    if len(samples) != 754 or abs(result.box.map - sources["M"][0]["map50_95"]) > 1e-6:
        raise ValueError("Different validation inputs")
    jobs = {key: [] for key in ("control", "assist", "equal")}
    for sample in zip(*(source[1] for source in sources.values()), strict=True):
        first = sample[0]
        if any((r["name"], r["gt"]) != (first["name"], first["gt"]) for r in sample):
            raise ValueError("Misaligned results")
        inputs = [v for r in sample for v in rank.previous.pair.views(r)]
        extra = samples[first["name"]]
        base = consensus(*inputs)
        for key, boxes in zip(jobs, (base, assist(base, extra), consensus(*inputs, *extra)), strict=True):
            jobs[key].append(dict(name=first["name"], gt=first["gt"], raw=boxes, flip=[]))
    report = dict(dev=ab.SPLITS["dev"], inputs={k: v[0] for k,v in sources.items()}, results={})
    names = set(json.loads(rank.groups.GROUPS.read_bytes())["weak"])
    for key, data in jobs.items():
        metrics = rank.previous.scores.run(data, "raw")
        item = {k: metrics[k] for k in ("map50", "map75", "map50_95", "ap_by_iou")}
        item.update(rank.diagnose(data, names))
        report["results"][key] = item
        print(key, item["map50"], item["map50_95"], item["thresholds"]["0.3"], flush=True)
    ref = json.loads((rank.TRIALS/"flame_overlap_stage2/audit.json").read_bytes())
    if abs(report["results"]["control"]["map50_95"] - ref["cached_map50_95"]["EIPM"]) > 1e-7:
        raise ValueError("Cache discrepancy")
    ab.save(OUT/"rotation.json", report)


if __name__ == "__main__":
    run()
