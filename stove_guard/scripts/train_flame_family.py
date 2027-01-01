"""A source-capped control. Only the training side is filtered, never the evaluation splits."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import re
import shutil

import yaml

if __package__:
    from . import audit_flame_families as families
else:
    import audit_flame_families as families

q = families.q
ab = q.ab
SPLIT = [1722, 1112, 1598, "f8a5c5e04fed72ee6c4d7ae449a0ff4188e39e8669acd27cab334b5216ccd0db"]
GROUPS = q.SCREENED.parent/"next_review/groups.csv"
GROUPS_SHA = "8687aaeea5ae2149151c5c67d03e56df08804cc348fcbc03a81219278d318a3e"
OUT = q.ROOT/"outputs/flame_stage4/family"
RUN = q.ROOT/"models/runs/flame_family_stage4"
# Empty kitchen labels with weak blue arcs or obscured burner edges in the training-only preview.
REVIEW = {"kitchen_safety_"+k+"_jpg" for k in (
    "20240902_214040", "20240902_214042", "20240902_214102",
    "PXL_20240902_160933413", "PXL_20240902_160939643", "PXL_20240906_121757035")}


def clip(key):
    m = re.fullmatch(r"(kitchen_safety_PXL_\d{8}_\d+)_\d+_png", key)
    return m[1] if m else ""


def choose(group, dev_clips):
    key = group[0]["source_key"]
    if any(r["source_key"] != key for r in group):
        raise ValueError("Mixed sources")
    if any(r["hold_reason"] for r in group):
        return None, "prior_hold"
    if clip(key) and clip(key) in dev_clips:
        return None, "shared_clip"
    if key.startswith("kitchen_safety_snapshot-"):
        return None, "unresolved_snapshot"
    if key.startswith("ori__rotate_"):
        return None, "rotation"
    if key in REVIEW:
        if any(int(r["boxes"]) for r in group):
            raise ValueError("Expected blank training labels")
        return None, "visual_hold"
    if len({int(r["boxes"]) for r in group}) != 1:
        raise ValueError("Box counts disagree")
    return min(group, key=lambda r: r["sha256"]), "keep"


def prepare():
    q.verify_screened()
    if ab.sha(GROUPS) != GROUPS_SHA:
        raise ValueError("Family file changed")
    dev = families.families(q.DEV)
    dev_clips = {clip(k) for k in dev if clip(k)}
    pool = defaultdict(list)
    with GROUPS.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            p = q.ROOT/row["image"]
            key = families.source_key(p.name)
            if (p.parent != q.SCREENED/"images" or key != row["source_key"] or key in dev
                    or ab.sha(p) != row["sha256"] or families.count_boxes(p) != int(row["boxes"])):
                raise ValueError("Unexpected family member")
            pool[key].append(row)
    keep, reasons = [], Counter()
    for group in pool.values():
        row, reason = choose(group, dev_clips)
        reasons[reason] += 1
        if row:
            keep.append(row)
    if reasons != Counter(prior_hold=138, shared_clip=20, unresolved_snapshot=5, rotation=7, visual_hold=6, keep=1722):
        raise ValueError(reasons)
    (OUT/"images").mkdir(parents=True, exist_ok=False)
    (OUT/"labels").mkdir()
    for row in keep:
        source = q.ROOT/row["image"]
        dest = OUT/"images"/source.name
        shutil.copyfile(source, dest)
        shutil.copyfile(ab.label(source), ab.label(dest))
        if ab.sha(dest) != row["sha256"] or ab.sha(ab.label(dest)) != ab.sha(ab.label(source)):
            raise ValueError("Copy mismatch")
    if q.focus.manifest(q.SCREENED) != q.N_SPLIT:
        raise ValueError("Input changed during selection")
    train = q.focus.manifest(OUT)
    report = dict(input=q.N_SPLIT, groups_sha256=GROUPS_SHA, reasons=reasons, shared_clips=sorted(dev_clips),
                  visual_hold=sorted(REVIEW), selection="minimum SHA-256 per retained export name",
                  train=train, dev=ab.SPLITS["dev"], new_synthetic_images=0)
    ab.save(OUT/"selection.json", report)
    ab.save(OUT/"members.json", keep)
    (OUT/"train.yaml").write_text(yaml.safe_dump(configuration(), allow_unicode=True), encoding="utf8")
    print(report, flush=True)


def configuration():
    return dict(path=OUT.as_posix(), train="images", val=(q.DEV/"images").as_posix(), names=["flame"])


def check():
    q.verify()
    spec = json.loads((OUT/"selection.json").read_bytes())
    if (spec["groups_sha256"] != GROUPS_SHA or spec["dev"] != list(ab.SPLITS["dev"])
            or spec["train"] != q.focus.manifest(OUT) or spec["train"] != SPLIT
            or yaml.safe_load((OUT/"train.yaml").read_bytes()) != configuration()):
        raise ValueError("Family configuration or files changed")
    return spec["train"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        q.train_control(RUN, "family", OUT/"train.yaml", check)
