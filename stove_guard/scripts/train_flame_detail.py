"""High-resolution fine-tune without extra mosaics or V9 composites."""

import argparse
import json
from pathlib import Path

from compare_blue import EXTRA, HASHES
from compare_composite import score
from compare_refinement import compare_flames
from train_refinement import DATA, ROOT, RUN, YOLO, read, sha256
from train_synthetic_flame import CONTROL, OUT, START

NAME = "flame_v10_detail"


def train():
    directory = DATA / CONTROL
    if (RUN / NAME).exists():
        raise FileExistsError(NAME)
    expected = {
        row["name"]: row["sha256"]
        for row in read(OUT / "manifest.json")
        if row["name"].startswith("new_")
    }
    base = DATA / "flame_v7"
    files = list((directory / "images/train").glob("*.jpg"))
    assert len(files) == 404 and len(expected) == 20
    for p in files:
        digest = (
            expected[p.stem]
            if p.stem in expected
            else sha256(base / "images/train" / p.name)
        )
        if sha256(p) != digest:
            raise ValueError(p)
    YOLO(START).train(
        data=str(directory / "data.yaml"),
        epochs=7,
        imgsz=832,
        batch=4,
        workers=0,
        device=0,
        amp=False,
        seed=42,
        optimizer="AdamW",
        lr0=0.0001,
        warmup_epochs=1,
        close_mosaic=0,
        freeze=8,
        degrees=5,
        scale=0.22,
        hsv_h=0.004,
        hsv_v=0.32,
        mosaic=0,
        plots=False,
        project=str(RUN),
        name=NAME,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.compare:
        weights = [("v7", START), ("v10", RUN / NAME / "weights/best.pt")]
        result = compare_flames(args.compare, weights, EXTRA, HASHES)
        result["832"] = compare_flames(args.compare, weights, EXTRA, HASHES, 832)[
            "models"
        ]
        for name, path in weights:
            result["models"][name]["intake_eval"] = score(path)
        (ROOT / "outputs/detail.json").write_text(
            json.dumps(result, indent=1), encoding="utf8"
        )
    else:
        train()
