"""Frozen development experiments. Run with the existing prepared datasets."""

import argparse
import json
import random
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

from stove_guard.dataset_integrity import phash, sha256

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
RUN = ROOT / "models/runs"
POT = DATA / "kitchen_safety_pot_v2_grouped"
BLUE = DATA / "flame_candidate_v3_reviewed"
WEIGHTS = {
    "flame_v7": RUN / "flame_v6/weights/last.pt",
    "pot_v3": RUN / "kitchen_safety_pot_v2_grouped_30ep_noamp/weights/best.pt",
}


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def prepare(name):
    out = DATA / name
    out.mkdir()
    for sub in ["images/train", "labels/train"]:
        (out / sub).mkdir(parents=True)
    rows = []

    def include(path, labels, group, repeat=1):
        digest = sha256(path)
        rows.append(
            {
                "file": path.relative_to(ROOT).as_posix(),
                "sha256": digest,
                "labels": labels,
                "group": group,
                "repeat": repeat,
            }
        )
        for i in range(repeat):
            stem = f"{len(rows):04d}_{i}"
            shutil.copyfile(path, out / "images/train" / f"{stem}.jpg")
            (out / "labels/train" / f"{stem}.txt").write_text(labels, encoding="utf8")

    if name == "flame_v7":
        base = DATA / "flame_v6"
        held = [
            x for x in read(BLUE / "manifest.json")["items"] if x["split"] != "train"
        ]
        for p in sorted((base / "images/train").glob("*.jpg")):
            include(
                p,
                (base / "labels/train" / p.with_suffix(".txt").name).read_text(),
                "inherited-v6-train",
            )
        if len(rows) != 320:
            raise ValueError("Expected 320 V6 images")
        gas = read(ROOT / "outputs/flame-review/gas_index.json")
        for i in [25, 26, 27, 28, 38, 39, 40, 61]:
            x = gas[i]
            p = ROOT / x["source_path"]
            if sha256(p) != x["sha256"] or x["group"] in {h["group"] for h in held}:
                raise ValueError(p)
            labels = []
            for t in x["targets"]:
                a, b, c, d = t["xyxy"]
                w, h = x["width"], x["height"]
                labels.append(
                    f"0 {(a + c) / (2 * w)} {(b + d) / (2 * h)} {(c - a) / w} {(d - b) / h}"
                )
            include(p, "\n".join(labels), x["group"], 8)
        min_dist = min(
            (phash(ROOT / r["file"]) ^ h["phash"]).bit_count()
            for r in rows[-8:]
            for h in held
        )
        if min_dist <= 8:
            raise ValueError(min_dist)
        val = BLUE / "images/val"
        audit = {
            "additional_training_min_phash_distance": min_dist,
            "development_only": True,
        }
    else:
        items = read(POT / "preparation_manifest.json")["items"]
        held = [x for x in items if x["split"] != "train"]
        train = [x for x in items if x["split"] == "train"]
        rng = random.Random(20261229)
        selected = rng.sample(
            [x for x in train if x["cookware_boxes"]], 380
        ) + rng.sample([x for x in train if not x["cookware_boxes"]], 220)
        for x in selected:
            p = POT / x["output_image"]
            include(
                p,
                (POT / "labels/train" / p.with_suffix(".txt").name).read_text(),
                x["group"],
            )
        if {r["group"] for r in rows} & {x["group"] for x in held} or {
            r["sha256"] for r in rows
        } & {x["source_sha256"] for x in held}:
            raise ValueError("overlap")
        audit = {"split": "inherited pot v2 recording/source groups", "seed": 20261229}
        val = POT / "images/val"
    manifest = {"initial": sha256(WEIGHTS[name]), "audit": audit, "items": rows}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    (out / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(out),
                "train": "images/train",
                "val": str(val),
                "names": ["flame" if name == "flame_v7" else "cookware"],
            }
        ),
        encoding="utf8",
    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=WEIGHTS)
    name = parser.parse_args().experiment
    if (RUN / name).exists():
        raise FileExistsError(name)
    out = prepare(name)
    flame = name == "flame_v7"
    YOLO(WEIGHTS[name]).train(
        data=str(out / "data.yaml"),
        epochs=18 if flame else 5,
        imgsz=640,
        batch=6,
        workers=0,
        device=0,
        amp=False,
        seed=42,
        optimizer="AdamW",
        lr0=0.00036 if flame else 0.00012,
        warmup_epochs=1,
        close_mosaic=2,
        freeze=0 if flame else 10,
        degrees=9,
        scale=0.42,
        hsv_h=0.012,
        hsv_v=0.35,
        mosaic=0.4,
        plots=False,
        project=str(RUN),
        name=name,
    )
