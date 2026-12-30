"""Rebuild the Commons split, then train one independent V7 fine-tune per invocation."""
import argparse
import hashlib
import json
import shutil
import time

import cv2
import numpy as np
import requests
import yaml

from train_refinement import BLUE, DATA, ROOT, RUN, YOLO, phash, read, sha256
from train_synthetic_flame import CONTROL, INBOX, START, inbox, label, photo

MANIFEST = ROOT / "docs/evidence/round12/commons.json"
CACHE = INBOX / "commons_burners_12"
SPLIT = DATA / "flame_commons_12"
OPTIONS = {
    "v12": dict(epochs=16, freeze=6, lr0=.00015, scale=.25, mosaic=0., close_mosaic=0),
    "v13": dict(epochs=20, freeze=3, lr0=.00020, scale=.48, mosaic=.35, close_mosaic=5),
}


def fetch(row, path):
    if not row["download"].startswith("https://upload.wikimedia.org/"):
        raise ValueError(row["id"])
    time.sleep(1)
    response = requests.get(row["download"], timeout=25, headers={
        "User-Agent": "StoveGuardDatasetStudy/1.0 (https://github.com/Som1ove0127/-YOLO-)"})
    response.raise_for_status()
    im = cv2.imdecode(np.frombuffer(response.content, np.uint8), 1)
    if im is None:
        raise ValueError(path)
    if max(im.shape) > 1280:
        factor = 1280 / max(im.shape)
        im = cv2.resize(im, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 96])
    if not ok:
        raise ValueError(path)
    if hashlib.sha256(jpeg.tobytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"Source or codec changed for {path}")
    with path.open("xb") as f:
        f.write(jpeg.tobytes())


def audit(rows):
    ids, digests, authors = set(), set(), {}
    for r in rows:
        i, author, split = r["id"], r["Artist"], r["split"]
        if type(i) is not int or i in ids or r["sha256"] in digests:
            raise ValueError("Duplicate image")
        if not author or authors.setdefault(author, split) != split:
            raise ValueError("Author crosses splits")
        if split not in {"train", "val", "test"} or not r["LicenseShortName"].startswith(
                ("CC BY ", "CC BY-SA ", "CC0", "Public domain")):
            raise ValueError(i)
        for a, b, c, d in r["xyxy_228x136"]:
            if not (0 <= a < c <= 228 and 0 <= b < d <= 136):
                raise ValueError("Invalid region")
        ids.add(i)
        digests.add(r["sha256"])


def manifest_digest():
    return hashlib.sha256(MANIFEST.read_text(encoding="utf8").encode("utf8")).hexdigest()


def prepare():
    rows = read(MANIFEST)
    audit(rows)
    CACHE.mkdir(parents=True, exist_ok=True)
    old = sorted((DATA / "flame_v11_context/images/train").glob("*.jpg"))
    old += sorted((BLUE / "images").glob("*/*.jpg"))
    old += [photo(x) for x in inbox()]
    if len(old) != 2898:
        raise ValueError("Check previous image sets")
    hashes = [phash(p) for p in old]
    distances = {}
    for r in rows:
        name = f"{r['id']:03}.jpg"
        path = CACHE / name
        if not path.exists():
            fetch(r, path)
        if sha256(path) != r["sha256"]:
            raise ValueError(name)
        h = phash(path)
        distances[name] = min((h ^ other).bit_count() for other in hashes)
        if distances[name] <= 8:
            raise ValueError(f"Possible near duplicate {name}")
        hashes.append(h)
    if SPLIT.exists():
        raise FileExistsError(SPLIT)
    for split in ("train", "val", "test"):
        for sub in ("images", "labels"):
            (SPLIT / sub / split).mkdir(parents=True)
    for sub in ("images", "labels"):
        for src in (DATA / CONTROL / sub / "train").glob("*.jpg" if sub == "images" else "*.txt"):
            shutil.copyfile(src, SPLIT / sub / "train" / src.name)
        for src in (BLUE / sub / "val").glob("*.jpg" if sub == "images" else "*.txt"):
            shutil.copyfile(src, SPLIT / sub / "val" / src.name)
    for r in rows:
        split = r["split"]
        boxes = r["xyxy_228x136"]
        for j in range((5 if boxes else 2) if split == "train" else 1):
            stem = f"commons_{r['id']:03}_{j}"
            shutil.copyfile(CACHE / f"{r['id']:03}.jpg", SPLIT / "images" / split / (stem + ".jpg"))
            text = "\n".join(label(box, 228, 136) for box in boxes)
            (SPLIT / "labels" / split / (stem + ".txt")).write_text(text)
    cfg = dict(path=str(SPLIT), train="images/train", val="images/val", test="images/test", names=["flame"])
    (SPLIT / "data.yaml").write_text(yaml.safe_dump(cfg), encoding="utf8")
    (SPLIT / "audit.json").write_text(json.dumps(dict(manifest=manifest_digest(),
        prior=len(old), min_distances=distances, digest=fingerprint()), indent=2))


def fingerprint():
    h = hashlib.sha256()
    for split, n in (("train", 528), ("val", 15), ("test", 17)):
        imgs = sorted((SPLIT / "images" / split).glob("*.jpg"))
        if len(imgs) != n:
            raise ValueError(split)
        for p in imgs:
            txt = SPLIT / "labels" / split / (p.stem + ".txt")
            h.update((split + p.name + sha256(p) + sha256(txt)).encode())
    return h.hexdigest()


def train(key):
    name = f"flame_{key}_commons_b4"
    if (RUN / name).exists():
        raise FileExistsError(name)
    record = read(SPLIT / "audit.json")
    if record["manifest"] != manifest_digest() or record["digest"] != fingerprint():
        raise ValueError("Split changed")
    if sha256(START) != "35ffed7e43c38e0d2290f339a14cb267e33e92741fca71c963dcba6dd264e159":
        raise ValueError(START)
    YOLO(START).train(data=str(SPLIT / "data.yaml"), imgsz=640, batch=4, channels_last=False, workers=0, device=0,
                      amp=False, seed=42, optimizer="AdamW", warmup_epochs=1, degrees=5,
                      hsv_h=.004, hsv_v=.25, plots=False, project=str(RUN), name=name,
                      patience=8, **OPTIONS[key])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", *OPTIONS])
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
    else:
        train(action)
