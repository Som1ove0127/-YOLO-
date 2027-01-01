"""Rebuild historical additions and review repeated scenes without relabelling the current training set."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

if __package__:
    from . import gate_flame_package as gate, screen_flame_scenes as scenes
else:
    import gate_flame_package as gate
    import screen_flame_scenes as scenes

q, ab = gate.q, gate.ab
POOL = gate.BASE / "train_clean_v1"


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def reconstruct(name, original, first, second):
    if (name in first) == (name in second):
        raise ValueError("Ambiguous or missing historical review")
    if name in first:
        if original:
            raise ValueError("Expected a blank starting label")
        return "focus", q.focus.normalized(first[name])
    return "burner", [q.burner.normalized(name, second[name])]


def verify_edits():
    first = json.loads(q.focus.REVIEW.read_bytes())["add"]
    second = json.loads(q.burner.REVIEW.read_bytes())["additions"]
    data = defaultdict(dict)
    for r in records(POOL/"image_list.csv"):
        if "冲突" not in r["drop_reason"]:
            continue
        path, label = (ab.ROOT/r[k] for k in ("source_path", "source_label"))
        boxes = gate.canonical(label.read_text(encoding="utf-8-sig"))
        key = ab.sha(path)
        if r["node"] in data[key] or len(boxes) != int(r["boxes"]) or label != ab.label(path):
            raise ValueError("Invalid source or repeated node")
        data[key][r["node"]] = (path.name, boxes, ab.sha(label))
    conflicts = records(POOL/"label_conflicts.csv")
    if set(data) != {r["sha256"] for r in conflicts} or len(conflicts) != len(data):
        raise ValueError("Conflict list mismatch")
    rows = []
    for key, group in sorted(data.items()):
        if set(group) != {"burner/flat", "oriented/flat", "r20/train"} or len({r[0] for r in group.values()}) != 1:
            raise ValueError("Unexpected conflict provenance")
        name, old, old_hash = group["r20/train"]
        _, fixed, new_hash = group["burner/flat"]
        source, added = reconstruct(name, old, first, second)
        expected = sorted([*old, *added])
        if (fixed != group["oriented/flat"][1] or len(fixed) != len(expected)
                or not np.allclose(expected, fixed, atol=1.1e-6, rtol=0)
                or ab.sha(q.TRAIN/"images"/name) != key):
            raise ValueError(f"History did not reproduce {name}")
        rows.append(dict(index=len(rows)+1, name=name, sha256=key, old_label=old_hash, new_label=new_hash,
                         source=source, old=old, added=added))
    return rows


def draw(rows, out):
    for start in range(0, len(rows), 12):
        board = Image.new("RGB", (1200, 1040), "#132031")
        for i, row in enumerate(rows[start:start+12]):
            with Image.open(q.TRAIN/"images"/row["name"]) as raw:
                im = raw.convert("RGB").resize((640, 640))
            pen = ImageDraw.Draw(im)
            for boxes, color in [(row["old"], "#18ff92"), (row["added"], "#ff67ff")]:
                for x, y, w, h in boxes:
                    pen.rectangle(((x-w/2)*640-2, (y-h/2)*640-2, (x+w/2)*640+2, (y+h/2)*640+2), outline=color)
            x, y, w, h = row["added"][0]
            width = min(640, max(190, int(640*w*1.6), int(640*h*2.2)))
            height = int(width*.72)
            l = max(0, min(640-width, int(x*640-width/2)))
            t = max(0, min(640-height, int(y*640-height/2)))
            x0, y0 = i%3*400, i//3*260
            board.paste(im.resize((146, 146)), (x0, y0+34))
            board.paste(im.crop((l, t, l+width, t+height)).resize((250, 180)), (x0+147, y0+24))
            ImageDraw.Draw(board).text((x0+8, y0+3), f"#{row['index']}    {row['source']}    +{len(row['added'])}   scene={row['scene']}")
        board.save(out/f"review_{start:02}.jpg", quality=96, subsampling=0)


def preview_list(out):
    """Export only hand-selected, training-only sources for a small preflight. No image copies."""
    q.verify_screened()
    files = ab.images(q.SCREENED/"images")
    ring = {r["sha256"] for r in json.loads((ab.ROOT/"docs/evidence/flame_ring_review.json").read_bytes())}
    shared = {name: sum(ab.sha(p) in ring for p in ab.images(d/"images"))
              for name, d in (("N", q.SCREENED), ("Q", q.TRAIN))}
    if any(shared.values()):
        raise ValueError("Ring stress set overlaps training")
    pool = sorted(p for p in files if p.name.startswith(("bnr__blue", "bnr__burner", "ori__pot")))
    if len(pool) != 65:
        raise ValueError("Changed preview pool")
    picked = [25, 27, 30, 33, 35, 40, 47, 54, 60, 62, 63, 65]
    with (out/"preview_only.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "image", "label", "image_sha256", "label_sha256", "boxes"])
        for i in picked:
            p = pool[i-1]
            label = ab.label(p)
            boxes = gate.canonical(label.read_text(encoding="utf-8-sig"))
            if not boxes:
                raise ValueError("Expected visible flame")
            writer.writerow([i, p.relative_to(ab.ROOT).as_posix(), label.relative_to(ab.ROOT).as_posix(),
                             ab.sha(p), ab.sha(label), len(boxes)])
    return dict(preview_only=len(picked), ring_exact_overlap=shared)


def run(out):
    cv2.setNumThreads(1)
    train = q.verify()
    rows = verify_edits()
    files, dev = [ab.images(folder/"images") for folder in (q.TRAIN, q.DEV)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        a, b = (np.stack(list(pool.map(scenes.thumbnail, group))) for group in (files, dev))
        corr, flip = scenes.shortlist(a, b)
        pairs = [(files[i], dev[j], float(scores[j]), bool(flip[i, j]))
                 for i, scores in enumerate(corr) for j in np.argsort(-scores, kind="stable")[:2] if scores[j] >= .4]
        flagged = [m for m in pool.map(scenes.flag, pairs) if m]
    held = {m["train"] for m in flagged}
    for row in rows:
        row["scene"] = row["name"] in held
    summary = dict(train=train, dev=ab.SPLITS["dev"], train_scene_candidates=len(held),
                   conflicts=len(rows), boxes_added=sum(len(r["added"]) for r in rows),
                   empty_original=sum(not r["old"] for r in rows), sources=Counter(r["source"] for r in rows),
                   scene_candidates=sum(r["scene"] for r in rows), automatic_recovery=0)
    out.mkdir(parents=True, exist_ok=False)
    summary.update(preview_list(out))
    ab.save(out/"conflicts.json", dict(summary=summary, rows=rows))
    ab.save(out/"pairs.json", flagged)
    draw(rows, out)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out.resolve())
