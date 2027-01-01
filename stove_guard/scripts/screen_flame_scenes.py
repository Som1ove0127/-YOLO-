"""Quarantine likely repeated backgrounds, without touching the submitted training or development sets."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw
import yaml

if __package__:
    from . import train_flame_independent as q
else:
    import train_flame_independent as q

ab = q.ab
BASE = ab.ROOT/"outputs/flame_stage3/intake"


def gray(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)


def thumbnail(path):
    return cv2.resize(gray(path), (24, 24), interpolation=cv2.INTER_AREA)


def normalized(images):
    flat = np.asarray(images, np.float32).reshape(len(images), -1)
    centered = flat - flat.mean(1, keepdims=True)
    return centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-6)


def shortlist(train, dev):
    """Use all eight orientations, then match keypoints against the two highest correlations."""
    reference = normalized(dev).T
    best = np.full((len(train), len(dev)), -2., np.float32)
    flips = np.zeros_like(best, dtype=bool)
    for flip in (False, True):
        stack = train[:, :, ::-1] if flip else train
        for rotations in range(4):
            value = normalized(np.rot90(stack, rotations, axes=(1, 2))) @ reference
            flips[value > best] = flip
            np.maximum(value, best, out=best)
    return best, flips


@lru_cache(maxsize=1500)
def points(path, flip):
    img = cv2.resize(gray(path), (384, 384), interpolation=cv2.INTER_AREA)
    if flip:
        img = cv2.flip(img, 1)
    keypoints, desc = cv2.ORB_create(nfeatures=450, fastThreshold=12).detectAndCompute(img, None)
    return np.array([p.pt for p in keypoints], np.float32), desc


def geometry(first, second, flipped):
    src, a = points(first, flipped)
    dst, b = points(second, False)
    if a is None or b is None or min(len(a), len(b)) < 16:
        return 0, 0.
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(a, b, k=2)
    good = [m for m, n in pairs if m.distance < .76 * n.distance]
    if len(good) < 16 or len({m.trainIdx for m in good}) < 16:
        return 0, 0.
    u = src[[m.queryIdx for m in good]]
    v = dst[[m.trainIdx for m in good]]
    transform, mask = cv2.estimateAffinePartial2D(u, v, method=cv2.RANSAC, ransacReprojThreshold=3.)
    if transform is None:
        return 0, 0.
    keep = mask.ravel().astype(bool)
    coverage = min(cv2.contourArea(cv2.convexHull(arr[keep])) for arr in (u, v)) / 384**2
    return int(keep.sum()), round(coverage, 5)


def flag(data):
    first, second, score, flipped = data
    hits, span = geometry(first, second, flipped)
    if score >= .96 or (hits >= 16 and span >= .055):
        return dict(train=first.name, dev=second.name, corr=round(score, 5), inliers=hits, span=span)


def sheet(items, out, start):
    board = Image.new("RGB", (1024, 8*140), "#151f2c")
    draw = ImageDraw.Draw(board)
    for i, item in enumerate(items):
        x, y = (i%2)*512, (i//2)*140
        for j, folder in enumerate([BASE, q.DEV]):
            path = folder/"images"/item["dev" if j else "train"]
            with Image.open(path) as img:
                board.paste(img.convert("RGB").resize((200, 120)), (x+202*j, y+15))
        draw.text((x, y), f"#{i+start}    corr {item['corr']}   matches {item['inliers']}   area {item['span']}")
    board.save(out/f"pairs_{start:03}.jpg", quality=90)


def run(out):
    cv2.setNumThreads(1)
    expected = json.loads((BASE/"intake.json").read_bytes())["candidate"]
    if q.focus.manifest(BASE) != expected:
        raise ValueError("Changed input set")
    q.verify()
    train, dev = (ab.images(d/"images") for d in (BASE, q.DEV))
    with ThreadPoolExecutor(max_workers=4) as pool:
        a, b = (np.stack(list(pool.map(thumbnail, files))) for files in (train, dev))
        corr, flip = shortlist(a, b)
        candidates = [(train[i], dev[j], float(row[j]), bool(flip[i, j]))
                      for i, row in enumerate(corr) for j in np.argsort(-row, kind="stable")[:2] if row[j] >= .40]
        print("Pairs for geometric check", len(candidates), flush=True)
        matches = [v for v in pool.map(flag, candidates) if v]
    matches.sort(key=lambda r: -r["inliers"])
    skip = {m["train"] for m in matches}
    out.mkdir(parents=True, exist_ok=False)
    ab.save(out/"pairs.json", matches)
    for start in range(0, len(matches), 16):
        sheet(matches[start:start+16], out, start)
    for folder in ("images", "labels"):
        (out/folder).mkdir()
    for path in train:
        if path.name not in skip:
            target = out/"images"/path.name
            shutil.copyfile(path, target)
            shutil.copyfile(ab.label(path), ab.label(target))
    rec = q.focus.manifest(out)
    if rec[0]+len(skip) != len(train) or q.focus.manifest(BASE) != expected:
        raise ValueError("Data changed during preparation")
    summary = dict(input=expected, dev=ab.SPLITS["dev"], method="top2 eight-way NCC >= .40; NCC >= .96 or ORB >=16 inliers and hull >= .055",
                   checked=len(candidates), pairs=len(matches), quarantined=len(skip),
                   dev_matches=len({m["dev"] for m in matches}), retained=rec,
                   held_types=Counter(k.split("__")[0] for k in skip))
    ab.save(out/"scenes.json", summary)
    (out/"train.yaml").write_text(yaml.safe_dump(dict(path=out.as_posix(), train="images",
        val=(q.DEV/"images").as_posix(), names=["flame"]), allow_unicode=True), encoding="utf8")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out.resolve())
