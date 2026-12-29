"""Mine only the training split. A human must review the sheet before training."""

import argparse
import json
import random

import cv2
import numpy as np
import yaml
from train_refinement import POT, ROOT, RUN, WEIGHTS, YOLO, read, sha256

OUT = ROOT / "outputs/pot_focus"
BASE = WEIGHTS["pot_v3"]


def mine(items):
    model = YOLO(BASE)
    negatives = [
        x for x in items if not x["cookware_boxes"] and x["source_split"] != "train"
    ]
    random.Random(42).shuffle(negatives)
    found = []
    for i in range(0, len(negatives), 8):
        batch = negatives[i : i + 8]
        images = [cv2.imread(str(POT / x["output_image"])) for x in batch]
        for x, r in zip(
            batch,
            model.predict(images, device=0, conf=0.05, imgsz=640, verbose=False),
            strict=True,
        ):
            if len(r.boxes):
                found.append((float(r.boxes.conf.max()), x["output_image"]))
    found = sorted(found, reverse=True)[:40]
    sheet = np.zeros((8 * 120, 5 * 178, 3), np.uint8)
    for i, (score, file) in enumerate(found):
        tile = cv2.resize(cv2.imread(str(POT / file)), (178, 120))
        cv2.putText(tile, f"{i} {score:.2f}", (2, 17), 0, 0.55, (0, 255, 255), 2)
        y, x = 120 * (i // 5), 178 * (i % 5)
        sheet[y : y + 120, x : x + 178] = tile
    cv2.imwrite(str(OUT / "sheet.jpg"), sheet)
    (OUT / "mine.json").write_text(json.dumps(found, indent=2))
    print(len(found))


REVIEWED = [
    "images/train/001497.jpg",
    "images/train/004834.jpg",
    "images/train/005198.jpg",
    "images/train/005032.jpg",
    "images/train/005106.jpg",
    "images/train/005064.jpg",
    "images/train/004841.jpg",
]
NAME = "pot_v4_focus"


def fit(train, rows):
    if (RUN / NAME).exists():
        raise FileExistsError(NAME)
    held = [x for x in rows if x["split"] != "train"]
    pool = [x for x in train if x["source_split"] != "train"]
    hard = [
        x for x in pool if x["output_image"] in REVIEWED and not x["cookware_boxes"]
    ]
    if len(hard) != len(REVIEWED):
        raise ValueError("review manifest changed")
    selected = [x for x in pool if x["cookware_boxes"]] + hard * 6
    for key in ("group", "source_sha256"):
        if {x[key] for x in selected} & {x[key] for x in held}:
            raise ValueError("split overlap")
    paths = []
    for x in selected:
        p = POT / x["output_image"]
        if sha256(p) != x["source_sha256"]:
            raise ValueError(p)
        paths.append(str(p))
    (OUT / "train.txt").write_text("\n".join(paths), encoding="utf8")
    (OUT / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(OUT),
                "train": "train.txt",
                "val": str(POT / "images/val"),
                "names": ["cookware"],
            }
        ),
        encoding="utf8",
    )
    (OUT / "split.json").write_text(
        json.dumps(
            {
                "base": sha256(BASE),
                "negatives": REVIEWED,
                "entries": [x["source_sha256"] for x in selected],
            },
            indent=2,
        )
    )
    YOLO(BASE).train(
        data=str(OUT / "data.yaml"),
        epochs=5,
        batch=6,
        imgsz=640,
        device=0,
        amp=False,
        workers=0,
        seed=42,
        optimizer="AdamW",
        lr0=0.00008,
        freeze=10,
        mosaic=0,
        close_mosaic=0,
        warmup_epochs=1,
        plots=False,
        project=str(RUN),
        name=NAME,
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    rows = read(POT / "preparation_manifest.json")["items"]
    train = [x for x in rows if x["split"] == "train"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    if parser.parse_args().train:
        fit(train, rows)
    else:
        mine(train)
