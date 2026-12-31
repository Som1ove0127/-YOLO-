"""Mine training candidates only. Never convert detector outputs to ground truth."""
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from train_round15 import BASE, MANIFEST, ROOT, sha
from stove_guard.profiles import FLAME, POT

OUT = ROOT / "outputs/round18"
REVIEW = ROOT / "outputs/round15_acceptance"
ELIGIBLE = "eef2b89fb1a7085f7cb2dd95c46fcf978fd8f83404e3e667462dda9c6a53d136"
SOURCES = "362f526853a4a67dc76ba6aec17c69f676e51cfec477ba4ba71fee713ee756c0"


def locked(path, digest):
    raw = path.read_bytes()
    if sha(raw) != digest:
        raise ValueError(path.name)
    return raw


def candidates():
    groups = json.loads(locked(REVIEW / "eligible.json", ELIGIBLE))
    reviews = csv.DictReader(locked(REVIEW / "training_review.csv", SOURCES).decode("utf-8-sig").splitlines())
    eligible = {r["uid"] for r in reviews if r["screen"] == "review" and r["declared_license"]
                and r["original_split"] in ("unknown", "train") and r["component"] == groups[r["uid"]]}
    used = json.loads(locked(BASE / "records.json", "de18bd6b292ccbb5622cfbdb3a71ffaf5a0f9be39487be684a7b3caac9158ed0"))
    seen = {groups[r["uid"]] for task in used.values() for r in task if r["uid"] in groups}
    manifest = ROOT / "outputs/round15_prep/manifest.csv"
    rows = csv.DictReader(locked(manifest, MANIFEST).decode("utf-8-sig").splitlines())
    result = {}
    for r in sorted(rows, key=lambda row: row["uid"]):
        uid = r["uid"]
        if uid not in eligible or groups[uid] in seen:
            continue
        path = ROOT / r["image"]
        if r["split"] != "train" or path.parent.name != "train" or path.stem != uid:
            raise ValueError(uid)
        seen.add(groups[uid])
        result[uid] = dict(source=r["source"], group=groups[uid], path=r["image"], sha=r["image_sha256"])
    return result


def sheet(items, dest, cols=6, w=195, h=130):
    canvas = Image.new("RGB", (cols*w, ((len(items)+cols-1)//cols)*(h+18)), "#152433")
    draw = ImageDraw.Draw(canvas)
    for idx, (uid, row) in enumerate(items):
        x, y = idx % cols*w, idx // cols*(h+18)
        with Image.open(ROOT / row["path"]) as im:
            im.thumbnail((w-2, h-1))
            canvas.paste(im, (x+(w-im.width)//2, y+18))
        draw.text((x+2, y+2), f"{uid} F{row['flame']:.2f} P{row['cookware']:.2f}")
    canvas.save(dest, quality=91)


def mine():
    from ultralytics import YOLO

    OUT.mkdir(exist_ok=True, parents=True)
    items = candidates()
    models = {"flame": YOLO(str(ROOT / FLAME["r13"])), "cookware": YOLO(str(ROOT / POT["r15"]))}
    print("Eligible new training groups", len(items), flush=True)
    rows = list(items.values())
    for start in range(0, len(rows), 12):
        batch = rows[start:start+12]
        frames = [cv2.imdecode(np.frombuffer(locked(ROOT / r["path"], r["sha"]), np.uint8), 1)
                  for r in batch]
        for task, model in models.items():
            results = model.predict(frames, device=0, imgsz=640, conf=.10, half=False,
                                    iou=.50 if task == "flame" else .35, verbose=False)
            for row, output in zip(batch, results, strict=True):
                row[task] = round(max(output.boxes.conf.tolist(), default=0.), 5)
        if start % 240 == 0:
            print("Processed", start+len(batch), flush=True)
    (OUT / "mined.json").write_text(json.dumps(items, indent=2), encoding="utf8")
    for task in models:
        ranked = sorted([(k, r) for k, r in items.items() if r[task] > 0],
                        key=lambda pair: -pair[1][task])
        print(task, len(ranked), flush=True)
        for i in range(0, min(len(ranked), 240), 48):
            sheet(ranked[i:i+48], OUT / f"{task}{i//48}.jpg")


if __name__ == "__main__":
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    mine()
