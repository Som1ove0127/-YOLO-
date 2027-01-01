from pathlib import Path
import json
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import cv2
import numpy as np
if __package__:
    from . import flame_ab as ab, flame_focus as focus
else:
    import flame_ab as ab
    import flame_focus as focus

DATA = ab.ROOT/"outputs/flame_quality_0101"


def codes(p):
    with Image.open(p) as im:
        gray = np.asarray(im.convert("L").resize((32,32),Image.Resampling.LANCZOS), dtype=np.float32)
    variants = [np.rot90(gray, i) for i in range(4)]
    out = []
    for image in variants + [np.fliplr(g) for g in variants]:
        d = cv2.dct(np.ascontiguousarray(image))[:8,:8]
        out.append(np.packbits(d > np.median(d)))
    return np.stack(out).view(np.uint64).reshape(-1)


def audit():
    images = ab.images(DATA/"warm/images")
    held = ab.images(focus.BASE/"dev/images")
    with ThreadPoolExecutor(4) as pool:
        a = np.stack(list(pool.map(codes, images)))
        b = np.stack(list(pool.map(codes, held)))
    ref = b.reshape(-1)
    results = {}
    for p, h in zip(images,a):
        diff = np.bitwise_count(ref ^ h[0])
        k = diff.argmin()
        if diff[k] <= 10:
            results[p.name] = [held[k//8].name, int(diff[k]), int(k%8)]
    print("matches", len(results), "new", sum(k.startswith("extra_") for k in results))
    ab.save(DATA/"rotations.json", results)


if __name__ == "__main__":
    audit()
