"""Project historical training edits for visual review. Never generate training labels from a match."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

if __package__:
    from . import train_flame_family as stage
else:
    import train_flame_family as stage

ab, q = stage.ab, stage.q
HISTORY = q.ROOT/"docs/evidence/flame_trials/flame_screened_stage3/conflicts.json"


def align(left, right):
    """Estimate a partial affine mapping, checking both keypoint and photometric agreement."""
    a, b = (np.asarray(img.convert("L")) for img in (left, right))
    sift = cv2.SIFT_create(nfeatures=750, contrastThreshold=.02)
    (src, f), (dst, g) = (sift.detectAndCompute(arr, None) for arr in (a, b))
    if f is None or g is None or min(len(f), len(g)) < 15:
        return None
    pairs = cv2.BFMatcher().knnMatch(f, g, k=2)
    good = [m for m, n in pairs if m.distance < .73*n.distance]
    if len({m.trainIdx for m in good}) < 12:
        return None
    x = np.float32([src[m.queryIdx].pt for m in good])
    y = np.float32([dst[m.trainIdx].pt for m in good])
    mat, mask = cv2.estimateAffinePartial2D(x, y, method=cv2.RANSAC, ransacReprojThreshold=3.)
    if mat is None:
        return None
    mask = mask.ravel().astype(bool)
    area = min(cv2.contourArea(cv2.convexHull(v[mask])) for v in (x, y)) / a.size
    m = cv2.warpAffine(np.ones_like(a), mat, right.size, flags=cv2.INTER_NEAREST).astype(bool)
    if mask.sum() < 12 or m.mean() < .5 or area < .025:
        return None
    warped = cv2.warpAffine(a, mat, right.size)
    corr = float(np.corrcoef(warped[m], b[m])[0, 1])
    if not np.isfinite(corr) or corr < .84:
        return None
    return dict(matrix=mat.tolist(), inliers=int(mask.sum()), coverage=round(area, 5), corr=round(corr, 5))


def project(box, transform, side=640):
    x, y, w, h = box
    points = np.array([[(x+i*w)*side, (y+j*h)*side, 1.] for i in (-.5, .5) for j in (-.5, .5)])
    mapped = points @ np.asarray(transform).T
    if not np.isfinite(mapped).all() or mapped.min() < 0 or mapped.max() > side:
        return None
    return [round(float(v), 2) for v in np.r_[mapped.min(0), mapped.max(0)]]


def panels(rows, out):
    for start in range(0, len(rows), 20):
        board = Image.new("RGB", (1216, 5*195), "#102234")
        draw = ImageDraw.Draw(board)
        for j, row in enumerate(rows[start:start+20]):
            x, y = j%4*304, j//4*195
            with Image.open(q.SCREENED/"images"/row["file"]) as img:
                im = img.convert("RGB")
            box = row["preview"]
            if box:
                l, t, r, b = box
                w = int(min(640, max(136, (r-l)*1.55, (b-t)*1.95)))
                h = int(w*.78)
                u = max(0, min(640-w, int((l+r-w)/2)))
                v = max(0, min(640-h, int((t+b-h)/2)))
                crop = im.crop((u, v, u+w, v+h))
                ImageDraw.Draw(im).rectangle(box, outline="#ff7fd0", width=4)
            else:
                crop = im
            board.paste(im.resize((118, 118)), (x, y+24))
            board.paste(crop.resize((182, 142)), (x+120, y+22))
            draw.text((x+6, y+2), f"#{row['id']}  ref {row['history']}  labels {row['labels']}  "
                      + ("check" if box else "unresolved"))
        board.save(out/f"variants_{start:03}.jpg", quality=95, subsampling=0)


def run(out):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    q.verify_screened()
    if ab.sha(stage.GROUPS) != stage.GROUPS_SHA:
        raise ValueError("Groups changed")
    edits = json.loads(HISTORY.read_bytes())["rows"]
    source = {stage.families.source_key(r["name"]): r for r in edits}
    if len(source) != len(edits):
        raise ValueError("Ambiguous historical reference")
    with stage.GROUPS.open(encoding="utf-8-sig", newline="") as f:
        data = [r for r in csv.DictReader(f) if r["conflict_family"] == "True"]
    report = []
    for i, r in enumerate(data):
        orig = source[r["source_key"]]
        left, right = q.TRAIN/"images"/orig["name"], q.ROOT/r["image"]
        if (ab.sha(left) != orig["sha256"] or ab.sha(right) != r["sha256"]
                or "conflict" not in r["hold_reason"] or right.parent != q.SCREENED/"images"):
            raise ValueError("Changed variant")
        with Image.open(left) as a, Image.open(right) as b:
            fit = align(a.convert("RGB").resize((640, 640)), b.convert("RGB").resize((640, 640)))
        projected = [project(box, fit["matrix"]) for box in orig["added"]] if fit else []
        single = projected[0] if len(projected) == 1 else None
        report.append(dict(id=i+1, file=right.name, sha256=r["sha256"], history=orig["index"],
                           labels=int(r["boxes"]), fit=fit, projected=projected, preview=single))
    if len(report) != 104 or len({r["sha256"] for r in report}) != 104:
        raise ValueError("Incomplete variant audit")
    summary = dict(files=len(report), original_keys=len({r["history"] for r in report}),
                   empty=sum(not r["labels"] for r in report), aligned=sum(bool(r["fit"]) for r in report),
                   preview=sum(bool(r["preview"]) for r in report), adopted=0,
                   groups_sha256=stage.GROUPS_SHA, histogram=Counter(r["labels"] for r in report))
    out.mkdir(exist_ok=False, parents=True)
    ab.save(out/"alignment.json", dict(summary=summary, rows=report))
    panels(report, out)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out.resolve())
