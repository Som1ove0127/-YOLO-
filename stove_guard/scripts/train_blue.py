"""V8: retain warm/negative examples and oversample reviewed gas frames at varied scale."""

import json
import shutil

import yaml
from train_refinement import BLUE, DATA, RUN, read, sha256
from ultralytics import YOLO

NAME = "flame_v8_blue"
REVIEWED = {
    3,
    6,
    9,
    159,
    162,
    168,
    171,
    174,
    177,
    180,
    183,
    186,
    189,
    195,
    198,
    201,
    204,
    207,
    210,
    213,
    216,
    219,
    222,
    225,
}


def prepare():
    base = DATA / "flame_v7"
    initial = RUN / "flame_v7/weights/best.pt"
    if (
        sha256(initial)
        != "35ffed7e43c38e0d2290f339a14cb267e33e92741fca71c963dcba6dd264e159"
    ):
        raise ValueError("Unexpected starting checkpoint")
    out = DATA / NAME
    if (RUN / NAME).exists() or out.exists():
        raise FileExistsError(NAME)
    rows = read(base / "manifest.json")["items"]
    if len(rows) != 328:
        raise ValueError("Unexpected dataset")
    for key in ("images", "labels"):
        (out / key / "train").mkdir(parents=True)
    manifest = []
    for i, row in enumerate(rows):
        stem = f"{i + 1:04d}_0"
        src = base / "images/train" / (stem + ".jpg")
        if sha256(src) != row["sha256"]:
            raise ValueError(stem)
        repeat = 5 if i in REVIEWED else 6 if i >= 324 else 1
        manifest.append([row["sha256"], repeat])
        for j in range(repeat):
            for key, ext in (("images", ".jpg"), ("labels", ".txt")):
                shutil.copyfile(
                    base / key / "train" / (stem + ext),
                    out / key / "train" / f"{i:04d}_{j}{ext}",
                )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf8")
    data = out / "data.yaml"
    data.write_text(
        yaml.safe_dump(
            {
                "path": str(out),
                "train": "images/train",
                "val": str(BLUE / "images/val"),
                "names": ["flame"],
            }
        ),
        encoding="utf8",
    )
    return initial, data


if __name__ == "__main__":
    checkpoint, data = prepare()
    YOLO(checkpoint).train(
        data=str(data),
        epochs=10,
        imgsz=832,
        batch=4,
        workers=0,
        device=0,
        amp=False,
        seed=42,
        optimizer="AdamW",
        lr0=0.00018,
        warmup_epochs=1,
        close_mosaic=2,
        freeze=6,
        degrees=12,
        scale=0.65,
        hsv_h=0.008,
        hsv_v=0.4,
        mosaic=0.8,
        plots=False,
        project=str(RUN),
        name=NAME,
    )
