"""Audit actual training lineage by exact file hashes and optionally profile fixed-threshold errors."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path

import yaml

if __package__:
    from . import flame_ab as ab
else:
    import flame_ab as ab

ROOT = ab.ROOT
DATA = ROOT / "outputs/flame_ab_0101"
RUNS = ROOT / "models/runs"
SOURCES = ("kitchen_detection", "kitchen_safety", "stove_with_fire", "fyp_pot_fire")


def training(name):
    args = yaml.safe_load((RUNS / name / "args.yaml").read_bytes())
    data = yaml.safe_load(Path(args["data"]).read_bytes())
    return Path(data["path"]) / data["train"], Path(args["model"]).name, Path(args["model"]).parent.parent.name


def inventory(folder):
    return [ab.sha(p) for p in ab.images(folder)]


def compare(reference, trains):
    counts = Counter(reference)
    return dict(images=len(reference), distinct=len(counts),
                matches={k: sum(counts[digest] for digest in set(train)) for k, train in trains.items()})


def audit():
    r18, _, _ = training("r18_flame_s_42")
    u2, checkpoint, ancestor = training("r19_u2_640")
    if (ancestor, checkpoint) != ("r18_flame_s_42", "best.pt"):
        raise ValueError("Changed U2 parent")
    trains = {"r18s": inventory(r18), "u2_640": inventory(u2),
              "control": inventory(DATA / "control/images"), "stove": inventory(DATA / "stove/images")}
    mixed = ab.images(ROOT / "data/processed/r19/extra_eval/images")
    unseen = [p for p in mixed if p.name.startswith(("cctv_fire_", "fire_smoke_cctv_"))]
    ring = json.loads((ROOT / "docs/evidence/flame_ring_review.json").read_bytes())
    sets = dict(legacy50=inventory(DATA / "legacy/images"), dev754=inventory(DATA / "dev/images"),
                test24=inventory(ROOT / "data/processed/r19/flame_u2c/test/images"),
                external35=inventory(ROOT / "data/external_test/round15/flame/images"),
                mixed1819=[ab.sha(p) for p in mixed], unseen646=[ab.sha(p) for p in unseen],
                ring39=[r["sha256"] for r in ring])
    if list(map(len, sets.values())) != [50, 754, 24, 35, 1819, 646, 39]:
        raise ValueError("Unexpected evaluation inventory")
    return dict(train={k: dict(images=len(v), distinct=len(set(v))) for k, v in trains.items()},
                evaluation={k: compare(v, trains) for k, v in sets.items()})


def breakdown(records):
    totals = defaultdict(Counter)
    for path, row in records.items():
        name = Path(path).name.removeprefix("upstream_valid__")
        source = next((s for s in SOURCES if name.startswith(s + "_valid_")), None)
        if not source:
            raise ValueError("Unknown development image source")
        n = row["tp"] + row["fn"]
        totals[source].update(images=1, positives=int(n > 0), targets=n, tp=row["tp"], fp=row["fp"],
                              fn=row["fn"], negative_hits=int(n == 0 and row["fp"] > 0))
    return dict(sorted(totals.items()))


def profile(out):
    import torch
    import ultralytics
    from ultralytics import YOLO
    # Direct reference for the primary deployed detector. No warm second pass.
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    ab.save(out / "protocol.json", dict(ultralytics=ultralytics.__version__, torch=torch.__version__,
                                        val=ab.VAL, splits={"dev": ab.SPLITS["dev"]},
                                        start_sha256=ab.BASE_SHA))
    ab.evaluate(DATA, out, "r18s", RUNS / "r18_flame_s_42/weights/best.pt")
    results = {}
    for key, weights in [("u2_640", ab.BASE), ("stove", RUNS / "flame_ab_0101/stove/weights/best.pt")]:
        ref = json.loads((RUNS / "flame_ab_0101" / f"{key}_dev.json").read_bytes())
        if ab.sha(weights) != ref["sha256"] or ref["split_sha256"] != ab.SPLITS["dev"][3]:
            raise ValueError("Changed checkpoint or validation set")
        fixed = YOLO(str(weights)).val(data=str(DATA / "dev.yaml"), project=str(out), name=key,
                                       **dict(ab.VAL, conf=.45))
        rows = fixed.box.image_metrics
        if ab.operating_point(list(rows.values()), "dev") != ref["operating_point"]:
            raise ValueError("Profile does not reproduce original evaluation")
        results[key] = dict(sha256=ref["sha256"], sources=breakdown(rows))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--profile", action="store_true", help="Evaluate R18S and repeat U2/B fixed-point GPU validation")
    args = parser.parse_args()
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    ab.check(DATA)
    out = args.out.resolve()
    out.mkdir(exist_ok=False, parents=True)
    ab.save(out / "lineage.json", audit())
    if args.profile:
        ab.save(out / "errors.json", profile(out))
