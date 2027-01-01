"""Attribute changes using unmodified full-development batches and a separate ring stress check."""
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np

if __package__:
    from . import train_flame_edges as trial, check_stove_trials as rings
else:
    import train_flame_edges as trial
    import check_stove_trials as rings

ab = trial.ab
SOURCES = {"stove_with_fire": (35, 67), "kitchen_safety": (181, 112),
           "kitchen_detection": (385, 85), "fyp_pot_fire": (153, 110)}


def source(path):
    key = trial.s.families.source_key(Path(path).name)
    return next(k for k in SOURCES if key.startswith(k+"_"))


def describe(stats, ids):
    from ultralytics.utils.metrics import ap_per_class

    arrays = {k: np.concatenate([stats[k][i] for i in ids]) for k in ("tp", "conf", "pred_cls", "target_cls")}
    aps = ap_per_class(**arrays)[5][0]
    return dict(images=len(ids), targets=len(arrays["target_cls"]), map50=float(aps[0]),
                map75=float(aps[5]), map50_95=float(aps.mean()))


def run():
    trial.check("revised")
    compare_sources(trial.audit.WORK/"sources", trial.DATA,
                    {"overlap": trial.p.RUN, **{k: trial.RUN/k for k in trial.ARMS}})


def compare_sources(out, data, models, *, capture=None):
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    import torch
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect.val import DetectionValidator

    torch.set_num_threads(2)
    ring = rings.prepare(out/"ring")
    names = [r["sha256"] for r in json.loads(rings.MANIFEST.read_bytes())]
    if set(names) & {ab.sha(p) for p in ab.images(data/"images")}:
        raise ValueError("Ring collision")
    report = dict(dev=ab.SPLITS["dev"], val=ab.VAL, ring_sha256=ab.sha(rings.MANIFEST), models={})

    class SourceValidator(DetectionValidator):
        def init_metrics(self, model):
            super().init_metrics(model)
            self.ids = defaultdict(list)
            self.filenames = []

        def update_metrics(self, preds, batch):
            begin = self.seen
            super().update_metrics(preds, batch)
            for i, path in enumerate(batch["im_file"], begin):
                self.ids[source(path)].append(i)
                self.filenames.append(Path(path).name)

        def get_stats(self):
            if {k: len(v) for k,v in self.ids.items()} != {k: n for k,(n,_) in SOURCES.items()}:
                raise ValueError("Source assignment failed")
            grouped.update({k: describe(self.metrics.stats, v) for k, v in self.ids.items()})
            if any(grouped[k]["targets"] != n for k,(_,n) in SOURCES.items()):
                raise ValueError("Unexpected source counts")
            if capture is not None:
                capture(name, self.filenames, self.metrics.stats)
            return super().get_stats()

    for name, dest in models.items():
        weight = dest/name/"weights/best.pt"
        ref = json.loads((dest/f"{name}_dev.json").read_bytes())
        if ab.sha(weight) != ref["sha256"] or ref["split_sha256"] != ab.SPLITS["dev"][3]:
            raise ValueError("Changed evaluation inputs")
        grouped = {}
        model = YOLO(str(weight))
        box = model.val(validator=SourceValidator, data=str(trial.p.focus.BASE/"dev.yaml"),
                        project=str(out), name=name, **ab.VAL).box
        if abs(box.map-ref["map50_95"]) > 1e-6:
            raise ValueError("Failed to reproduce full AP")
        m = model.val(data=str(ring), project=str(out), name=name+"_ring", **ab.VAL)
        if (len(m.box.image_metrics), int(m.nt_per_image.sum()), int(m.nt_per_class.sum())) != (39, 15, 33):
            raise ValueError("Ring inputs changed")
        stress = dict(images=39, targets=33, map50=float(m.box.map50), map75=float(m.box.map75),
                      map50_95=float(m.box.map))
        report["models"][name] = dict(sha256=ref["sha256"], full=float(box.map), sources=grouped, ring39=stress)
        print(name, report["models"][name], flush=True)
    ab.save(out/"sources.json", report)


if __name__ == "__main__":
    run()
