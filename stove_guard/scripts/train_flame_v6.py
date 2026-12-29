"""Continue V5 with hard synthetic negatives and low-light blue flame augmentation."""

import json
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

root = Path(__file__).resolve().parents[1]
base = root / "data/processed/flame_v5"
out = base.with_name("flame_v6")


def prepare():
    out.mkdir()
    for sub in ("images/train", "labels/train"):
        (out / sub).mkdir(parents=True)
    rng = np.random.default_rng(93)

    def write(name, im, labels):
        if not cv2.imwrite(str(out / f"images/train/{name}.jpg"), im):
            raise OSError(name)
        (out / f"labels/train/{name}.txt").write_text(labels, encoding="utf8")

    items = json.loads((base / "manifest.json").read_text())
    for i, item in enumerate(items):
        im = cv2.imread(str(root / item["file"]))
        labels = "\n".join(item["rows"])
        write(str(i), im, labels)
        h, w = im.shape[:2]
        if 74 <= i < 109:
            dark = np.clip(im.astype(float) * rng.uniform(0.18, 0.55), 0, 255).astype(
                "uint8"
            )
            dark[:, :, 0] = np.maximum(
                dark[:, :, 0],
                np.where(
                    im[:, :, 0].astype(int) - im[:, :, 2] > 35, im[:, :, 0] * 0.75, 0
                ),
            )
            write(f"dim{i}", dark, labels)
            write(f"angle{i}", cv2.resize(im, (w // 2, h)), labels)
        if i % 3 == 0:
            x, y = int(0.12 * w), int(0.08 * h)
            crop = cv2.GaussianBlur(cv2.resize(im[:y, :x], (640, 360)), (51, 51), 20)
            for j in range(3):
                a, b = int(rng.integers(5, 451)), int(rng.integers(5, 310))
                color = (190, 88, 24) if j != 1 else (20, 25, 220)
                cv2.rectangle(crop, (a, b), (a + 168, b + 35), color, -1)
                cv2.putText(
                    crop,
                    "KITCHEN " + str(i),
                    (a + 4, b + 25),
                    0,
                    0.68,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            write(f"sign{i}", crop, "")
    data = yaml.safe_load((base / "data.yaml").read_text(encoding="utf8"))
    data["path"] = str(out)
    (out / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf8")


if __name__ == "__main__":
    prepare()
    YOLO(root / "models/runs/flame_v5/weights/last.pt").train(
        data=str(out / "data.yaml"),
        epochs=16,
        imgsz=512,
        batch=6,
        device=0,
        workers=0,
        amp=False,
        seed=42,
        optimizer="AdamW",
        lr0=0.00045,
        warmup_epochs=1,
        close_mosaic=3,
        degrees=12,
        scale=0.5,
        hsv_h=0.01,
        hsv_v=0.42,
        mosaic=0.5,
        plots=False,
        project=str(root / "models/runs"),
        name="flame_v6",
    )
