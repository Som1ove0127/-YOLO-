"""Capture local K views on frozen development batches. Ground truth never chooses a crop."""
import json
import os
from pathlib import Path

import numpy as np
from stove_guard.flame_views import consensus, matrix
from stove_guard.profiles import IMAGE_BURNER, POT
if __package__:
    from . import compare_flame_precision as saved, flame_ab as ab, flame_focus as focus
else:
    import compare_flame_precision as saved
    import flame_ab as ab
    import flame_focus as focus

OUT = ab.ROOT / "outputs/flame_stage2"
POT_SHA = "07d7feea9b5d17145d2cc70726ba13881c9db68e9ee6f29875ebda2e44773347"
SIDE = 512


def cached():
    models = {k: saved.pair.read(*saved.INPUTS[k]) for k in "EIKM"}
    items = {}
    for rows in zip(*(v[1] for v in models.values()), strict=True):
        row = rows[0]
        if any(r["name"] != row["name"] or r["gt"] != row["gt"] for r in rows):
            raise ValueError("Different images or annotations in model caches")
        views = [view for r in rows for view in saved.pair.views(r)]
        items[row["name"]] = dict(gt=row["gt"], base=consensus(*views), views=views)
    if len(items) != ab.SPLITS["dev"][0]:
        raise ValueError("Incomplete inputs")
    return {k: v[0] for k,v in models.items()}, items


def windows(proposals, pots, height, width):
    """At most three distinct flame regions plus two pot bases, with space for context."""
    limit = min(height, width)
    regions = []
    for source, candidates, cutoff, cap in (("fire", proposals, .008, 3), ("pot", pots, .28, 2)):
        count = 0
        for x, y, r, b, score in candidates:
            if score < cutoff or count >= cap:
                break
            extent = max(r-x, b-y) if source == "fire" else r-x
            if extent > .58*limit:
                continue
            side = min(limit, max(min(224, limit), min(448, round(float(extent)*2.4))))
            cx, cy = (x+r)/2, (y+b)/2 if source == "fire" else b
            dx = max(0, min(round(float(cx)-side/2), width-side))
            dy = max(0, min(round(float(cy)-side/2), height-side))
            if any(abs(dx+side/2-a-s/2) < .18*side and abs(dy+side/2-b0-s/2) < .18*side
                   for a,b0,s,_ in regions):
                continue
            regions.append((dx,dy,side,source))
            count += 1
    return regions


def unproject(rows, window, mirrored):
    """Reject cut-off boxes, then map the centered tile to padded input pixels."""
    x, y, side, _ = window
    mask = (rows[:, :2] > 3).all(1) & (rows[:, 2:4] < SIDE-3).all(1)
    boxes = rows[mask].copy()
    if mirrored:
        boxes[:, [0,2]] = SIDE - boxes[:, [2,0]]
    boxes[:, :4] *= side / SIDE
    boxes[:, :4] += [x,y,x,y]
    return boxes


def crop_views(images, candidates, pots, infer, decode):
    import torch
    from torch.nn import functional as F

    result = [[] for _ in images]
    tiles = []
    for index, (img, base, pan) in enumerate(zip(images, candidates, pots, strict=True)):
        for window in windows(base, pan, *img.shape[-2:]):
            x,y,side,_ = window
            patch = F.interpolate(img[None,:,y:y+side,x:x+side], (SIDE,SIDE), mode="bilinear", align_corners=False)
            tiles.append((index, window, patch))
    for start in range(0, len(tiles), 8):
        block = tiles[start:start+8]
        batch = torch.cat([t[2] for t in block])
        original, flipped = decode(infer(batch)), decode(infer(batch.flip(3)))
        for (idx, window, _), a, b in zip(block, original, flipped, strict=True):
            result[idx].append(dict(window=window, raw=unproject(a, window, False).tolist(),
                                    flip=unproject(b, window, True).tolist()))
    return result


def arrays(predictions):
    import torch
    return [torch.cat((r["bboxes"], r["conf"][:,None]),1).cpu().numpy() for r in predictions]


def capture():
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    import torch
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.nn.autobackend import AutoBackend

    torch.set_num_threads(2)
    ab.check(focus.BASE)
    meta, items = cached()
    ckpt, pan = ab.ROOT/IMAGE_BURNER, ab.ROOT/POT["r15"]
    if ab.sha(ckpt) != meta["K"]["sha256"] or ab.sha(pan) != POT_SHA:
        raise ValueError("Unexpected weights")
    cookware = AutoBackend(model=str(pan), device=torch.device("cuda:0"), fp16=False, verbose=False).eval()
    print("Pan classes", cookware.names, flush=True)
    if len(cookware.names) != 1:
        raise ValueError("Need single-class cookware model")
    records = {}

    class Capture(DetectionValidator):
        def init_metrics(self, model):
            super().init_metrics(model)
            self.detector = model

        def update_metrics(self, preds, batch):
            super().update_metrics(preds, batch)
            images = batch["img"]
            keys = [Path(p).name for p in batch["im_file"]]
            for key, truth in zip(keys, self._prepare_batch(batch), strict=True):
                if key in records or items[key]["gt"] != truth["bboxes"].tolist():
                    raise ValueError("Mismatched batch")
            pans = arrays(self.postprocess(cookware(images)))
            crops = crop_views(images, [items[k]["base"] for k in keys], pans, self.detector,
                               lambda raw: arrays(self.postprocess(raw)))
            for key, boxes, local in zip(keys, pans, crops, strict=True):
                records[key] = dict(pots=boxes[boxes[:,4]>=.28].tolist(), crops=local)

    OUT.mkdir(exist_ok=True, parents=True)
    box = YOLO(str(ckpt)).val(validator=Capture, data=str(focus.BASE/"dev.yaml"),
                              project=str(OUT), name="tiles", **ab.VAL).box
    if abs(box.map - meta["K"]["map50_95"]) > 1e-6 or set(records) != set(items):
        raise ValueError("Failed to reproduce K")
    ab.save(OUT/"tiles.json", records)
    ab.save(OUT/"tile_meta.json", dict(models=meta, pot=POT_SHA, split=ab.SPLITS["dev"],
            images=len(records), windows=sum(len(r["crops"]) for r in records.values()),
            sha256=ab.sha(OUT/"tiles.json")))


if __name__ == "__main__":
    capture()
