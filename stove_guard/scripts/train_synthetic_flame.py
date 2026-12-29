"""V9 experiment. Only training images are composited. Keep V7 and all holdouts immutable."""

import argparse
import json
import shutil

import cv2
import numpy as np
import yaml
from train_refinement import BLUE, DATA, ROOT, RUN, read, sha256
from ultralytics import YOLO

NAME = "flame_v9_composite"
CONTROL = "flame_v9_real_additions"
BASE = DATA / "flame_v7"
OUT = DATA / NAME
INBOX = ROOT / "data/incoming"
START = RUN / "flame_v7/weights/best.pt"
# Coordinates on 320 x 180 reference images. Annotate only visible flames.
NEW = {
    3: [[52, 54, 234, 146]],
    4: [],
    29: [[15, 31, 131, 91], [144, 90, 286, 159]],
    32: [[87, 116, 198, 154]],
    34: [[28, 24, 282, 179]],
}
# Ellipse center, radii in 480 x 270 reference. Front arc follows near pot rim.
SITES = [
    [(131, 192, 54, 36), (145, 73, 27, 18), (317, 190, 38, 26)],
    [(201, 155, 19, 14), (208, 115, 11, 7), (268, 157, 15, 10)],
    [(164, 149, 39, 26), (180, 72, 18, 12), (287, 143, 26, 17)],
    [(186, 171, 24, 18), (200, 119, 13, 9), (274, 176, 18, 12)],
]


def inbox():
    p = INBOX / "harvest_manifest.json"
    if sha256(p) != "5524bc41eeb5af25b3e35e0853681f5d3cca0534e7e0c010a14843e807a869b1":
        raise ValueError("Unexpected intake order; re-review before training")
    return read(p)


def photo(row):
    p = (INBOX / row["file"].replace(chr(92), "/")).resolve()
    if not p.is_relative_to(INBOX.resolve()):
        raise ValueError("Invalid path")
    return p


def label(box, w, h):
    a, b, c, d = box
    return f"0 {(a + c) / (2 * w):.7f} {(b + d) / (2 * h):.7f} {(c - a) / w:.7f} {(d - b) / h:.7f}"


def render(frame, bg, site, rng):
    h, w = frame.shape[:2]
    x, y, rx, ry = SITES[bg][site]
    scale = 4
    mask = np.zeros((270 * scale, 480 * scale), np.uint8)
    if site == 0:
        center = rng.uniform(1.32, 1.82)
        extent = rng.uniform(0.32, 0.86)
        start, end = center - extent, center + extent
    else:
        start, end = 0, 2 * np.pi
    length = rng.uniform(0.10, 0.23) * rx if site == 0 else rng.uniform(0.17, 0.39) * rx
    for t in np.arange(start, end, 2 * np.pi / rng.integers(24, 39)):
        a = x + rx * np.cos(t)
        b = y + ry * np.sin(t)
        size = length * rng.uniform(0.72, 1.25)
        sign = -1
        if site == 0:
            b += size * 0.65
        tip = [a + size * 0.52 * np.cos(t), b + size * (sign * 0.63 + 0.3 * np.sin(t))]
        delta = max(0.85, rx * 0.061)
        pts = np.array([[a - delta, b], [a + delta, b], tip]) * scale
        cv2.fillConvexPoly(
            mask,
            pts.astype(np.int32),
            int(rng.integers(170, 256)),
            lineType=cv2.LINE_AA,
        )
    x0, y0, bw, bh = cv2.boundingRect(mask)
    box = [x0 / scale, y0 / scale, (x0 + bw) / scale, (y0 + bh) / scale]
    alpha = (
        cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    )
    glow = cv2.GaussianBlur(alpha, (0, 0), max(0.8, rx * 0.043))
    alpha = np.clip((alpha * 0.58 + glow * 1.9) * rng.uniform(0.62, 1.25), 0, 1)[
        :, :, None
    ]
    tint = np.array([255, rng.uniform(112, 198), rng.uniform(20, 92)])
    image = np.clip(frame * (1 - alpha * 0.73) + alpha * tint, 0, 255).astype(np.uint8)
    return image, label(box, 480, 270)


def prepare():
    if OUT.exists() or (RUN / NAME).exists():
        raise FileExistsError(NAME)
    if (
        sha256(START)
        != "35ffed7e43c38e0d2290f339a14cb267e33e92741fca71c963dcba6dd264e159"
    ):
        raise ValueError(START)
    source = inbox()
    rng = np.random.default_rng(706)
    for folder in ("images/train", "labels/train"):
        shutil.copytree(BASE / folder, OUT / folder)
    records = []

    def write(name, frame, labels, parent, kind):
        p = OUT / "images/train" / (name + ".jpg")
        if not cv2.imwrite(str(p), frame):
            raise OSError(p)
        (OUT / "labels/train" / (name + ".txt")).write_text(labels, encoding="utf8")
        records.append(
            {
                "name": name,
                "kind": kind,
                "parent": parent,
                "sha256": sha256(p),
                "labels": labels,
            }
        )

    for idx, boxes in NEW.items():
        row = source[idx]
        path = photo(row)
        if row["license"] != "cc0":
            raise ValueError(idx)
        z = cv2.imread(str(path))
        if max(z.shape[:2]) > 1280:
            z = cv2.resize(
                z,
                (1280, round(z.shape[0] * 1280 / z.shape[1])),
                interpolation=cv2.INTER_AREA,
            )
        for j in range(4):
            write(
                f"new_{idx}_{j}",
                z,
                "\n".join(label(b, 320, 180) for b in boxes),
                sha256(path),
                "real",
            )
    for bg in range(4):
        stem = f"{321 + bg:04d}_0"
        path = BASE / "images/train" / (stem + ".jpg")
        image = cv2.imread(str(path))
        old = (BASE / "labels/train" / (stem + ".txt")).read_text().strip()
        for j in range(18):
            site = 0 if j < 10 else 1 + j % 2
            z, extra = render(image, bg, site, rng)
            z = cv2.convertScaleAbs(z, alpha=rng.uniform(0.56, 1.09))
            write(f"sim_{bg}_{j}", z, old + "\n" + extra, sha256(path), "synthetic")
    (OUT / "manifest.json").write_text(json.dumps(records, indent=1), encoding="utf8")
    (OUT / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(OUT),
                "train": "images/train",
                "val": str(BLUE / "images/val"),
                "names": ["flame"],
            }
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument(
        "--control",
        action="store_true",
        help="Train with real additions only after preparation",
    )
    args = parser.parse_args()
    if not (args.train or args.control):
        prepare()
    else:
        name = CONTROL if args.control else NAME
        if (RUN / name).exists():
            raise FileExistsError(name)
        records = read(OUT / "manifest.json")
        assert len(records) == 92 and all(
            sha256(OUT / "images/train" / (x["name"] + ".jpg")) == x["sha256"]
            for x in records
        )
        train_dir = OUT
        if args.control:
            train_dir = DATA / CONTROL
            train_dir.mkdir()
            for sub in ("images/train", "labels/train"):
                shutil.copytree(
                    OUT / sub, train_dir / sub, ignore=shutil.ignore_patterns("sim_*")
                )
            config = yaml.safe_load((OUT / "data.yaml").read_text(encoding="utf8"))
            config["path"] = str(train_dir)
            (train_dir / "data.yaml").write_text(
                yaml.safe_dump(config), encoding="utf8"
            )
        YOLO(START).train(
            data=str(train_dir / "data.yaml"),
            epochs=10,
            imgsz=640,
            batch=6,
            workers=0,
            device=0,
            amp=False,
            seed=42,
            optimizer="AdamW",
            lr0=0.00012,
            warmup_epochs=1,
            close_mosaic=2,
            freeze=8,
            degrees=8,
            scale=0.38,
            hsv_h=0.006,
            hsv_v=0.25,
            mosaic=0.35,
            plots=False,
            project=str(RUN),
            name=name,
        )
