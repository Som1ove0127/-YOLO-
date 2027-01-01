"""Recheck the actual saved JPEGs from the training-only preflight, independent of the generator."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

if __package__:
    from . import gate_flame_package as gate, train_flame_family as stage
else:
    import gate_flame_package as gate
    import train_flame_family as stage

ab = stage.ab
BASE = ab.ROOT/"outputs/deepseek_stage2/family_v3/preview3"
ALLOW = stage.GROUPS.parent.parent/"handoff/preview_only.csv"
KINDS = ("blue_flame", "low_light", "perspective")


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def blue_masks(image, boxes):
    rgb = np.asarray(image)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    blue = cv2.inRange(hsv, (85, 55, 70), (140, 255, 255)) > 0
    outside = blue.copy()
    w, h = image.size
    counts = []
    for x, y, bw, bh in boxes:
        l, t = max(0, int((x-bw/2)*w)), max(0, int((y-bh/2)*h))
        r, b = min(w, int((x+bw/2)*w)), min(h, int((y+bh/2)*h))
        counts.append(int(blue[t:b, l:r].sum()))
        outside[t:b, l:r] = False
    return blue, outside, counts


def inspect(image):
    with Image.open(image) as raw:
        src = raw.convert("RGB")
    boxes = gate.canonical(ab.label(image).read_text(encoding="utf-8-sig"))
    if not boxes:
        raise ValueError("Missing targets")
    return src, boxes, blue_masks(src, boxes)


def measure(src, output, geometry):
    a, before, (blue, old, _) = src
    b, after, (_, new, counts) = output
    if a.size != b.size or len(before) != len(after):
        raise ValueError("Changed image size or target count")
    if not geometry and not np.allclose(before, after, atol=2e-5, rtol=0):
        raise ValueError("Unexpected movement")
    # A geometric transformation moves existing pixels. Count net growth only for that arm.
    delta = max(0, int(new.sum())-int(old.sum())) if geometry else int((new & ~blue).sum())
    return delta/new.size, counts


def handoff(alignment):
    root = BASE.parent
    index = records(root/"outputs_index.csv")
    mismatches = []
    for row in index:
        p = (root/row["rel_path"]).resolve()
        if not p.is_relative_to(root.resolve()):
            raise ValueError("Unexpected path")
        if not p.is_file() or p.stat().st_size != int(row["bytes"]) or ab.sha(p) != row["sha256"]:
            mismatches.append(row["rel_path"])
    source = records(stage.GROUPS)
    claims = records(root/"families/hash_check.csv")
    if (len(claims) != len(source) or {r["image"]: r["actual"] for r in claims}
            != {r["image"]: r["sha256"] for r in source}):
        raise ValueError("Changed source list")
    for row in claims:
        p = ab.ROOT/row["image"]
        if ab.sha(p) != row["actual"] or ab.sha(ab.label(p)) != row["label_sha256"]:
            raise ValueError("Source hash mismatch")
    groups = records(root/"families/groups.csv")
    sizes = Counter(r["source_key"] for r in source)
    if len(groups) != len(sizes) or {r["source_key"]: int(r["n_files"]) for r in groups} != sizes:
        raise ValueError("Family sizes mismatch")
    conflicts = records(root/"conflicts/files.csv")
    by_hash = {r["sha256"]: r for r in conflicts}
    if len(by_hash) != len(conflicts) or set(by_hash) != {r["sha256"] for r in alignment["rows"]}:
        raise ValueError("Unexpected variant set")
    # Compare candidate coordinates as supplied with the independently aligned display crops.
    offsets = []
    for row in alignment["rows"]:
        candidate = by_hash[row["sha256"]]
        if row["preview"] and candidate["cand_boxes"] == "1":
            x, y, _, _ = map(float, candidate["cand_text"].split(","))
            l, t, r, b = row["preview"]
            offsets.append(float(np.hypot(x*640-(l+r)/2, y*640-(t+b)/2)))
    return dict(indexed=len(index), mismatches=mismatches, checked_files=len(claims),
                variants=Counter(sizes.values()), clusters_gt_one=sum(int(r["content_clusters"]) > 1 for r in groups),
                multiple_sources=sum(r["same_key_multiple_sources"] == "True" for r in groups),
                box_status=Counter(r["status"] for r in records(BASE/"boxes.csv")),
                compared_centers=len(offsets), centers_over_20px=sum(x > 20 for x in offsets),
                median_center_distance=round(float(np.median(offsets)), 2))


def run(out):
    allowed = {r["index"]: r for r in records(ALLOW)}
    if len(allowed) != 12 or stage.check() != stage.SPLIT:
        raise ValueError("Changed input")
    paths = {ab.sha(p) for p in ab.images(stage.OUT/"images")}
    manifest = BASE/"manifest.csv"
    signature = ab.sha(manifest)
    plan = {(i, k) for i in allowed for k in KINDS}
    dropped = {(r["index"], r["kind"]) for r in records(BASE/"drops.csv")}
    results = []
    board = Image.new("RGB", (1000, 12*180), "#102234")
    for row in records(manifest):
        i, kind = row["index"], row["augmentation_type"]
        if (i, kind) not in plan or (i, kind) in dropped:
            raise ValueError("Unexpected output")
        plan.remove((i, kind))
        ref = allowed[i]
        src, dest = ab.ROOT/row["source_image"], ab.ROOT/row["image_path"]
        if (src != ab.ROOT/ref["image"] or dest.parent != BASE/kind/"images" or
                ab.label(dest) != ab.ROOT/row["label_path"] or ab.sha(dest) != row["output_sha256"]
                or ab.sha(src) != row["source_sha256"] or row["source_sha256"] != ref["image_sha256"]
                or ref["image_sha256"] not in paths or ab.sha(ab.label(src)) != ref["label_sha256"]):
            raise ValueError("Unexpected file or digest")
        left, right = inspect(src), inspect(dest)
        growth, counts = measure(left, right, kind == "perspective")
        if int(row["bbox_count"]) != len(counts):
            raise ValueError("Target count mismatch")
        results.append(dict(index=int(i), kind=kind, seed=int(row["random_seed"]), boxes=len(counts),
                            blue_counts=counts, new_blue=growth, label_sha256=ab.sha(ab.label(dest)),
                            hold=growth > .004 or min(counts) == 0))
        for j, (image, boxes, _) in [(0, left), (1+KINDS.index(kind), right)]:
            thumb = image.resize((246, 158))
            draw = ImageDraw.Draw(thumb)
            for x, y, w, h in boxes:
                draw.rectangle(((x-w/2)*246, (y-h/2)*158, (x+w/2)*246, (y+h/2)*158), outline="#64ff81")
            u, v = 250*j, 180*list(allowed).index(i)
            board.paste(thumb, (u, v+18))
            ImageDraw.Draw(board).text((u+3, v+2), f"#{i} "+("source" if not j else f"{kind}  {growth:.3%}"))
    if plan != dropped or ab.sha(manifest) != signature:
        raise ValueError("Missing output or changed manifest")
    summary = dict(sources=len(allowed), outputs=len(results), drops=len(dropped), manifest_sha256=signature,
                   boxes=sum(r["boxes"] for r in results), kinds=Counter(r["kind"] for r in results),
                   hold=sum(r["hold"] for r in results), adopted=0)
    alignment = json.loads((stage.OUT.parent/"alignment/alignment.json").read_bytes())
    audit = handoff(alignment)
    out.mkdir(exist_ok=False, parents=True)
    ab.save(out/"handoff.json", audit)
    ab.save(out/"alignment_summary.json", alignment["summary"])
    print(audit)
    ab.save(out/"preflight.json", dict(summary=summary, rows=results))
    board.save(out/"sources.jpg", quality=96)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out.resolve())
