"""Collect model outputs in input pixels, including an independent mirrored pass for diagnosis."""
import argparse
import json
import os
from pathlib import Path

if __package__:
    from . import flame_ab as ab, flame_focus as focus
else:
    import flame_ab as ab
    import flame_focus as focus


def collect(out, multi, extended=False, medium=False, train=False, warm=False, burner=False, oriented=False, overlap=False, independent=False):
    from stove_guard.flame_views import augmented_outputs
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect.val import DetectionValidator

    class Capture(DetectionValidator):
        def init_metrics(self, model):
            super().init_metrics(model)
            self.detector = model
            self.records = []

        def update_metrics(self, preds, batch):
            def unpack(pred):
                return [box + [score] for box, score in zip(pred["bboxes"].tolist(), pred["conf"].tolist())]
            super().update_metrics(preds, batch)
            views = augmented_outputs(batch["img"], self.detector, self.postprocess, multiscale=multi, extended=extended)
            for item in zip(preds, self._prepare_batch(batch), *views, strict=True):
                one, truth, *others = item
                self.records.append(dict(name=Path(truth["im_file"]).name, gt=truth["bboxes"].tolist(),
                                         raw=unpack(one), flip=unpack(others[0]),
                                         scales=[unpack(view) for view in others[1:]]))

        def get_stats(self):
            ab.save(self.save_dir / "boxes.json", self.records)
            return super().get_stats()

    manifest = focus.verify()["recover"]
    out.mkdir(exist_ok=False, parents=True)
    jobs = [("dim", 640), ("recover", 640), ("stove", 640), ("recover", 960)]
    selected = [("medium", 640)] if medium else jobs[1:2] if extended else jobs[:2] if multi else jobs
    if independent:
        selected = [("independent", 640)]
    if overlap:
        selected = [("overlap", 640)]
    if oriented:
        selected = [("oriented", 640)]
    if burner:
        selected = [("burner", 640)]
    if warm:
        selected = [("warm", 640)]
    if train:
        selected = [("recover", 640), ("medium", 640)]
    for key, size in selected:
        base = ab.ROOT / "models/runs/flame_ab_0101" if key == "stove" else focus.RUN
        if key == "independent":
            base = ab.ROOT / "models/runs/flame_independent_stage3"
        if key == "overlap":
            base = ab.ROOT / "models/runs/flame_overlap_stage2"
        if key == "oriented":
            base = ab.ROOT / "models/runs/flame_oriented_next"
        if key == "medium":
            base = ab.ROOT / "models/runs/flame_medium_0101"
        if key == "burner":
            base = ab.ROOT / "models/runs/flame_burner_0101"
        if key == "warm":
            base = ab.ROOT / "models/runs/flame_warm_0101"
        ckpt = base / key / "weights/best.pt"
        records = ab.ROOT / "docs/evidence/flame_trials" / base.name
        if key in ("warm", "burner", "oriented", "overlap", "independent"):
            records = base
        if size == 640:
            ref = json.loads((records / f"{key}_dev.json").read_bytes())
        else:
            ref = json.loads((records / "ap_960.json").read_bytes())["models"][key]
        if ab.sha(ckpt) != ref["sha256"]:
            raise ValueError("Unexpected checkpoint")
        config = focus.DATA / "recover.yaml" if train else focus.BASE / "dev.yaml"
        params = dict(ab.VAL, imgsz=size, split="train" if train else "val")
        result = YOLO(str(ckpt)).val(validator=Capture, data=str(config),
                                     project=str(out), name=f"{key}_{size}", **params)
        print(key, size, result.box.map, flush=True)
        if train and (len(result.box.image_metrics), int(result.nt_per_class.sum())) != (manifest[0], manifest[2]):
            raise ValueError("Unexpected calibration split")
        if not train and abs(result.box.map - ref["map50_95"]) > 1e-6:
            raise ValueError("Cannot reproduce reference AP")
        ab.save(out / f"{key}_{size}" / "meta.json", dict(sha256=ref["sha256"], size=size, model=key,
                split_sha256=manifest[3] if train else ab.SPLITS["dev"][3], map50_95=float(result.box.map),
                boxes_sha256=ab.sha(out / f"{key}_{size}" / "boxes.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--multi", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--independent", action="store_true", help="Four views of Q")
    modes.add_argument("--overlap", action="store_true", help="Four views of P")
    modes.add_argument("--oriented", action="store_true", help="Four views of M")
    modes.add_argument("--burner", action="store_true", help="Four views of K")
    modes.add_argument("--warm", action="store_true", help="Four views of J")
    modes.add_argument("--train", action="store_true", help="Collect E and I proposals on E training images only")
    modes.add_argument("--medium", action="store_true", help="Collect four views of YOLO11m")
    modes.add_argument("--extended", action="store_true", help="Collect eight views of E")
    args = parser.parse_args()
    collect(args.out.resolve(), args.multi or args.extended or args.medium or args.train or args.warm or args.burner or args.oriented or args.overlap or args.independent,
            args.extended, args.medium, args.train, args.warm, args.burner, args.oriented, args.overlap, args.independent)
