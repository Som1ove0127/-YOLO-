"""Run a four-view detector through the unmodified Ultralytics matching and AP calculation."""
import argparse
import json
import os
from pathlib import Path

from stove_guard.flame_views import triple_consensus, consensus, augmented_outputs, paired_views, secondary_model, weighted_consensus

if __package__:
    from . import flame_ab as ab, flame_focus as focus, check_stove_trials as rings, check_flame_focus as groups
else:
    import flame_ab as ab
    import flame_focus as focus
    import check_stove_trials as rings
    import check_flame_focus as groups


FOLDERS = {"recover": "flame_focus_0101", "dim": "flame_focus_0101",
           "extended": "flame_expand_0101", "medium": "flame_medium_0101",
           "burner": "flame_burner_0101", "overlap": "flame_overlap_stage2",
           "independent": "flame_independent_stage3", "screened": "flame_screened_stage3",
           "family": "flame_family_stage4"}


EXTERNAL = [35, 25, 31, "c762bb9fe7e53fd883d346b4e834b2324e5cc0fb713de755cc428cce55bf703d"]


def validate(out, keys, ring=False, external=False):
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    import torch
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect.val import DetectionValidator

    secondary = third = fourth = None
    equal = False

    class Views(DetectionValidator):
        def init_metrics(self, model):
            super().init_metrics(model)
            self.detector = model

        def update_metrics(self, preds, batch):
            def array(d):
                return torch.cat((d["bboxes"], d["conf"][:, None]), dim=1).cpu().numpy()

            other = augmented_outputs(batch["img"], self.detector, self.postprocess, multiscale=True)
            if secondary is not None:
                other.extend(paired_views(batch["img"], secondary, self.postprocess))
            if third is not None:
                other.extend(paired_views(batch["img"], third, self.postprocess))
            if fourth is not None:
                other.extend(paired_views(batch["img"], fourth, self.postprocess))
            results = []
            for view in zip(preds, *other, strict=True):
                merge = weighted_consensus if secondary is not None else consensus
                if third is not None:
                    merge = consensus if equal else triple_consensus
                combined = merge(*(array(item) for item in view))
                rows = torch.as_tensor(combined[combined[:, 4] >= .001], device=batch["img"].device)
                results.append(dict(bboxes=rows[:, :4], conf=rows[:, 4], cls=torch.zeros_like(rows[:, 4]),
                                    extra=rows[:, 5:]))
            super().update_metrics(results, batch)

    out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(2)
    if ring and external:
        raise ValueError("Select one evaluation set")
    split = "external35" if external else "ring39" if ring else "dev"
    if external:
        import yaml
        folder = ab.ROOT/"data/external_test/round15/flame"
        if focus.manifest(folder) != EXTERNAL:
            raise ValueError("Changed external evaluation split")
        config = out/"external.yaml"
        config.write_text(yaml.safe_dump(dict(path=folder.as_posix(), train="images", val="images",
                                               names=["flame"]), allow_unicode=True), encoding="utf8")
        digest = EXTERNAL[3]
        dimensions = tuple(EXTERNAL[:3])
    elif ring:
        config = rings.prepare(out / split)
        digest = ab.sha(rings.MANIFEST)
        dimensions = (39, 15, 33)
    else:
        ab.check(focus.BASE)
        config = focus.BASE / "dev.yaml"
        digest = ab.SPLITS["dev"][3]
        dimensions = ab.SPLITS["dev"][:3]
    params = dict(ab.VAL, device="cpu" if ring else 0)
    for requested in keys:
        secondary = third = fourth = None
        equal = requested in {"equal_k", "quad", "quad_p", "quad_q"}
        key = "recover" if requested in {"balanced", "triple", "equal_k", "quad", "quad_p", "quad_q"} else requested
        if requested in {"quad", "quad_p", "quad_q"}:
            fourth_path = ab.ROOT / "models/runs/flame_oriented_next/oriented/weights/best.pt"
            proof_path = ab.ROOT / "docs/evidence/flame_trials/flame_oriented_next/oriented_dev.json"
            if requested == "quad_q":
                folder_q = ab.ROOT / "models/runs" / FOLDERS["independent"]
                fourth_path = folder_q / "independent/weights/best.pt"
                proof_path = folder_q / "independent_dev.json"
            fourth_record = json.loads(proof_path.read_bytes())
            if fourth_record["sha256"] != ab.sha(fourth_path) or fourth_record["split_sha256"] != ab.SPLITS["dev"][3]:
                raise ValueError("Unexpected fourth checkpoint")
            fourth = secondary_model(fourth_path, torch.device("cpu" if ring else "cuda:0"))
        if requested in {"triple", "equal_k", "quad", "quad_p", "quad_q"}:
            arm = "burner" if equal else "warm"
            directory = ab.ROOT / "models/runs" / f"flame_{arm}_0101"
            if requested in ("quad_p", "quad_q"):
                arm = "overlap"
                directory = ab.ROOT / "models/runs" / FOLDERS[arm]
            warm = directory / arm / "weights/best.pt"
            proof = json.loads((ab.ROOT / "docs/evidence/flame_trials" / directory.name / f"{arm}_dev.json").read_bytes())
            if proof["sha256"] != ab.sha(warm) or proof["split_sha256"] != ab.SPLITS["dev"][3]:
                raise ValueError("Unexpected third checkpoint")
            third = secondary_model(warm, torch.device("cpu" if ring else "cuda:0"))
        if requested in {"balanced", "triple", "equal_k", "quad", "quad_p", "quad_q"}:
            other_run = ab.ROOT / "models/runs" / FOLDERS["medium"]
            extra = other_run / "medium/weights/best.pt"
            reference = json.loads((other_run / "medium_dev.json").read_bytes())
            if reference["sha256"] != ab.sha(extra) or reference["split_sha256"] != ab.SPLITS["dev"][3]:
                raise ValueError("Unexpected secondary detector")
            secondary = secondary_model(extra, torch.device("cpu" if ring else "cuda:0"))
        run = ab.ROOT / "models/runs" / FOLDERS[key]
        weights = run / key / "weights/best.pt"
        record = json.loads((run / f"{key}_dev.json").read_bytes())
        if record["sha256"] != ab.sha(weights) or record["split_sha256"] != ab.SPLITS["dev"][3]:
            raise ValueError("Unexpected model")
        key = requested
        model = YOLO(str(weights))
        box = model.val(validator=Views, data=str(config), project=str(out), name=key, **params).box
        if len(box.image_metrics) != dimensions[0]:
            raise ValueError("Image count mismatch")
        # Apply the display cutoff after fusion, keeping the same 0.001 per-view threshold.
        class Display(Views):
            def _prepare_pred(self, pred):
                mask = pred["conf"] >= .30
                return {k: v[mask] for k, v in pred.items()}

        measured = model.val(validator=Display, data=str(config), project=str(out), name=key+"_fixed", **params)
        items = measured.box.image_metrics
        if (len(items), int(measured.nt_per_image.sum()), int(measured.nt_per_class.sum())) != dimensions:
            raise ValueError("Image or target count mismatch")
        totals = {k: sum(int(row[k]) for row in items.values()) for k in ("tp", "fp", "fn")}
        negatives = [r for r in items.values() if r["tp"] + r["fn"] == 0]
        point = dict(conf=.30, match_iou=.50, **totals, negative_images=len(negatives),
                     false_positive_images=sum(int(r["fp"] > 0) for r in negatives))
        if ab.sha(weights) != record["sha256"] or totals["tp"] + totals["fn"] != dimensions[2]:
            raise ValueError("Model or target count changed")
        summary = dict(model=key, split=split, split_sha256=digest, sha256=record["sha256"], val=params,
                       counts=dimensions, map50=float(box.map50), map75=float(box.map75),
                       map50_95=float(box.map), ap_by_iou=box.all_ap[0].tolist(), operating_point=point)
        if secondary is not None:
            if ab.sha(extra) != reference["sha256"]:
                raise ValueError("Secondary checkpoint changed")
            summary.update(secondary_sha256=reference["sha256"], weights=[2, 1], passes=8)
        if third is not None:
            if ab.sha(warm) != proof["sha256"]:
                raise ValueError("Third checkpoint changed")
            summary.update(third_sha256=proof["sha256"], weights=[1 if equal else 2, 1, 1], passes=12)
        if fourth is not None:
            if ab.sha(fourth_path) != fourth_record["sha256"]:
                raise ValueError("Fourth checkpoint changed")
            summary.update(fourth_sha256=fourth_record["sha256"], weights=[1, 1, 1, 1], passes=16)
        if external and focus.manifest(folder) != EXTERNAL:
            raise ValueError("External data changed during evaluation")
        if split == "dev":
            summary["groups"] = groups.inspect(items, json.loads(groups.GROUPS.read_bytes()))
            summary["group_sha256"] = ab.sha(groups.GROUPS)
        ab.save(out / f"{key}_{split}.json", summary)
        print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--models", nargs="+", choices=[*FOLDERS, "balanced", "triple", "equal_k", "quad", "quad_p", "quad_q"], required=True)
    subsets = parser.add_mutually_exclusive_group()
    subsets.add_argument("--external", action="store_true", help="Use historical 35-image external check")
    subsets.add_argument("--ring", action="store_true", help="Use separate 39-image CPU stress set")
    args = parser.parse_args()
    validate(args.out.resolve(), args.models, args.ring, args.external)
