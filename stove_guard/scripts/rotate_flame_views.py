"""Additional right-angle views on the unchanged development batch, for offline comparison."""
import json
import os
from pathlib import Path

import numpy as np
from stove_guard.flame_views import consensus
if __package__:
    from . import compare_flame_precision as compare, flame_ab as ab, flame_focus as focus
else:
    import compare_flame_precision as compare
    import flame_ab as ab
    import flame_focus as focus


def restore(coords, angle, height, width):
    """Map rotated xyxy edge coordinates back to the unrotated input tensor."""
    x, y, r, b = (coords[:, i] for i in range(4))
    result = coords.clone() if hasattr(coords, "clone") else coords.copy()
    if angle == 90:
        edges = width-b, x, width-y, r
    elif angle == 180:
        edges = width-r, height-b, width-x, height-y
    elif angle == 270:
        edges = y, height-r, b, height-x
    else:
        raise ValueError("Expected 90, 180 or 270 degrees")
    for i, v in enumerate(edges):
        result[:, i] = v
    return result


def capture(key, out):
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect.val import DetectionValidator

    class Rotate(DetectionValidator):
        def init_metrics(self, model):
            super().init_metrics(model)
            self.detector = model
            self.records = []

        def update_metrics(self, preds, batch):
            super().update_metrics(preds, batch)
            tensor = batch["img"]
            rotations = []
            for angle in (90, 180, 270):
                view = self.postprocess(self.detector(tensor.rot90(angle//90, (2, 3)).contiguous()))
                for pred in view:
                    pred["bboxes"] = restore(pred["bboxes"], angle, *tensor.shape[-2:])
                rotations.append(view)
            for truth, *others in zip(self._prepare_batch(batch), *rotations, strict=True):
                views = [[box+[score] for box, score in zip(v["bboxes"].tolist(), v["conf"].tolist(), strict=True)]
                         for v in others]
                self.records.append(dict(name=Path(truth["im_file"]).name, gt=truth["bboxes"].tolist(), views=views))

        def get_stats(self):
            ab.save(out/f"{key}.json", self.records)
            return super().get_stats()

    folder, model, run = compare.INPUTS[key]
    meta, _ = compare.pair.read(folder, model, run)
    weights = ab.ROOT/"models/runs"/run/model/"weights/best.pt"
    if ab.sha(weights) != meta["sha256"]:
        raise ValueError("Checkpoint changed")
    box = YOLO(str(weights)).val(validator=Rotate, data=str(focus.BASE/"dev.yaml"),
                                   project=str(out), name=model, **ab.VAL).box
    if abs(box.map - meta["map50_95"]) > 1e-6 or ab.sha(weights) != meta["sha256"]:
        raise ValueError("Cannot reproduce baseline")
    return dict(**meta, rotated_sha256=ab.sha(out/f"{key}.json"))


def run():
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    out = compare.OUT/"rotated"
    out.mkdir(parents=True, exist_ok=False)
    ab.check(focus.BASE)
    models = {}
    data = []
    for key in "KEI":
        models[key] = capture(key, out)
        data.append(compare.pair.read(*compare.INPUTS[key])[1])
        data.append(json.loads((out/f"{key}.json").read_bytes()))
        print("Captured", key, flush=True)
    methods = {"baseline": [], "full": [], "assist": [], "K_full": []}
    for sample in zip(*data, strict=True):
        first = sample[0]
        if any(row["name"] != first["name"] or row["gt"] != first["gt"] for row in sample):
            raise ValueError("Inconsistent samples")
        k, e, i = map(compare.pair.views, sample[::2])
        kr, er, ir = [[np.asarray(x, dtype=np.float32).reshape(-1, 5) for x in row["views"]] for row in sample[1::2]]
        base = e+i+k
        for name, views in (("baseline", base), ("full", base+er+ir+kr),
                            ("assist", base+kr), ("K_full", k+kr)):
            methods[name].append(dict(first, raw=consensus(*views)))
    results = {}
    for key, rows in methods.items():
        result = compare.scores.run(rows, "raw")
        results[key] = dict(ap=result["ap_by_iou"], map50_95=result["map50_95"],
                            diagnostic_point=result["operating"]["0.3"])
        print(key, result["map50"], result["map75"], result["map50_95"], flush=True)
    ab.save(compare.OUT/"rotation.json", dict(inputs=models, results=results))


if __name__ == "__main__":
    run()
