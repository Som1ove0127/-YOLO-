import json
import random
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

from stove_guard.dataset_integrity import phash, sha256

root = Path(__file__).resolve().parents[1]
base = root / "data/processed/flame_candidate_v3_reviewed"
out = root / "data/processed/flame_v4"
run = "flame_v4"


def prepare(extended=False):
    items = json.loads((base / "manifest.json").read_text(encoding="utf8"))["items"]
    held = [x["phash"] for x in items if x["split"] != "train"]
    records = []
    out.mkdir()
    for folder in ["images/train", "labels/train"]:
        (out / folder).mkdir(parents=True)

    def add(p, rows, n, phash_value):
        if min((phash_value ^ h).bit_count() for h in held) <= 8:
            raise ValueError(p)
        records.append(
            {
                "file": p.relative_to(root).as_posix(),
                "sha256": sha256(p),
                "rows": rows,
                "repeat": n,
            }
        )
        for j in range(n):
            name = f"{len(records)}_{j}"
            shutil.copyfile(p, out / "images/train" / f"{name}.jpg")
            (out / "labels/train" / f"{name}.txt").write_text(
                "\n".join(rows), encoding="utf8"
            )

    rng = random.Random(42)
    for i in rng.sample(range(2006), 74) + list(range(2006, 2041)):
        x = items[i]
        assert x["split"] == "train"
        add(
            base / "images/train" / f"{i:05d}_00.jpg",
            x["rows"],
            3 if "reviewed_gas_index" in x else 1,
            x["phash"],
        )
    names = Path(__file__).with_name("flame_v4_sources.txt").read_text().splitlines()
    negatives = []
    if extended:
        names += (
            Path(__file__).with_name("flame_v5_sources.txt").read_text().splitlines()
        )
        negatives = (
            Path(__file__).with_name("flame_v5_negatives.txt").read_text().splitlines()
        )
    for name in dict.fromkeys(names + negatives):
        p = root / "data/raw/kitchen_safety_system_v9_yolov8/train/images" / name
        rows = []
        for s in (
            (p.parent.parent / "labels" / p.with_suffix(".txt").name)
            .read_text()
            .splitlines()
        ):
            if s.startswith(("4 ", "5 ")):
                assert len(s.split()) == 5
                rows.append("0 " + s[2:])
        add(p, [] if name in negatives else rows, 2 if extended else 3, phash(p))
    (out / "manifest.json").write_text(json.dumps(records, indent=2), encoding="utf8")
    (out / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(out),
                "train": "images/train",
                "val": str(base / "images/val"),
                "names": ["flame"],
            }
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Fine-tune a development flame detector from local reviewed sources"
    )
    parser.add_argument("--extended", action="store_true")
    extended = parser.parse_args().extended
    if extended:
        run = "flame_v5"
        out = out.with_name(run)
    prepare(extended)
    init = (
        "flame_v4/weights/best.pt"
        if extended
        else "flame_candidate_v3_reviewed_10ep_noamp/weights/last.pt"
    )
    model = YOLO(root / "models/runs" / init)
    model.train(
        data=str(out / "data.yaml"),
        epochs=24 if extended else 12,
        imgsz=512,
        batch=6,
        device=0,
        workers=0,
        amp=False,
        seed=42,
        freeze=0 if extended else 10,
        optimizer="AdamW",
        lr0=0.0007 if extended else 0.001,
        warmup_epochs=1,
        close_mosaic=3,
        degrees=18,
        scale=0.65,
        hsv_h=0.02,
        hsv_v=0.55,
        mosaic=0.65,
        plots=False,
        project=str(root / "models/runs"),
        name=run,
    )
