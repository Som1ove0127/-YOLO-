"""Use only upstream training files absent from the F ancestry and the evaluation splits."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import random
import re
import math
import os
import shutil
from functools import partial
import gc
import argparse

import yaml

if __package__:
    from . import flame_focus as focus, flame_ab as ab, audit_flame_inputs as audit
else:
    import flame_focus as focus
    import flame_ab as ab
    import audit_flame_inputs as audit

from stove_guard.dataset_integrity import phash

DATA = ab.ROOT / "outputs/flame_extra_0101"
RUN = ab.ROOT / "models/runs/flame_expand_0101"
START = focus.RUN / "dim/weights/best.pt"
SOURCES = {"iron": ("../kaggle_fire_detection_ironwolf437", 0), "general": ("ahb-av7as__kitchen-detection-ynls5__v2", 0),
           "pot": ("hkust-ya8dx__fyp-human_hand_fire_pot-online_1__v6", 0),
           "safety": ("kitchensafety__kitchen-safety-w3pai__v4", 1)}


def family(path):
    stem = re.sub("^(u2__ex_|upstream_valid__|ex_|ft_)", "", path.stem.casefold())
    stem = re.sub("^(kitchen_safety|kitchen_detection|fyp_pot_fire|stove_with_fire)_(valid_|test_)?", "", stem)
    return re.sub(r"_[a-f0-9]{8}$", "", stem.split(".rf.")[0]).rstrip(".")


def labels(path, target):
    result = []
    for line in ab.label(path).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        cls, *coords = line.split()
        if int(cls) != target:
            continue
        if len(coords) != 4:
            return None
        x, y, w, h = map(float, coords)
        if (not all(math.isfinite(q) for q in (x,y,w,h)) or min(w,h) < .006
                or min(x-w/2,y-h/2,1-x-w/2,1-y-h/2) < -1e-5):
            return None
        result.append("0 " + " ".join(coords))
    return result


def candidates(*, additional=False):
    focus.verify()
    base = ab.ROOT
    folders = [audit.training(name)[0] for name in ("r18_flame_s_42", "r19_u2_640")]
    folders += [focus.BASE / (k + "/images") for k in ("dev", "legacy", "stove")]
    folders += [base / d for d in ("data/processed/r19/extra_eval/images", "data/processed/r19/flame_u2/test/images",
                                   "data/external_test/round15/flame/images", "outputs/r20_candidate_0101/flame/images/test",
                                   "data/processed/round13_v2_1/flame/images/val")]
    roots = {k: base / "data/incoming/roboflow" / v[0] for k, v in SOURCES.items()}
    folders += [root / part / "images" for root in roots.values() for part in ("valid", "test") if (root / part / "images").exists()]
    excluded = [p for folder in folders for p in ab.images(folder)]
    reserve = json.loads((base / "docs/evidence/flame_ring_review.json").read_bytes())
    excluded += [base / "data/incoming/roboflow_gas-stove-detetction__gas-stove-safety/train/images" / r["name"]
                 for r in reserve]
    if additional:
        if ab.sha(DATA / "pool.json") != POOL:
            raise ValueError("Changed earlier candidate pool")
        excluded.extend(roots["iron"] / "train/images" / r["file"]
                        for r in json.loads((DATA / "pool.json").read_bytes()))
    seen = {r["sha256"] for r in reserve}
    blocked = {family(p) for p in excluded}
    hashes = set()
    reasons = Counter()
    pool = []
    for key, root in roots.items():
        target = SOURCES[key][1]
        if yaml.safe_load((root / "data.yaml").read_bytes())["names"][target].lower() not in ("fire", "flame"):
            raise ValueError(key)
        items = ab.images((root / "train/images").resolve())
        random.Random(42).shuffle(items)
        if key != "iron":
            continue
        for p in (items[3700:] if additional else items[:3700]):
            if family(p) in blocked:
                reasons["family"] += 1
                continue
            if not ab.label(p).is_file():
                continue
            lab = labels(p, target)
            if lab is None or (not lab and not labels(p, 1)):
                reasons["label_or_empty"] += 1
                continue
            pool.append((key, p, lab))
    print("reference",len(excluded),"pool",len(pool),reasons,flush=True)
    with ThreadPoolExecutor(4) as threads:
        for digest, value in threads.map(lambda p: (ab.sha(p), phash(p)), excluded):
            seen.add(digest)
            hashes.add(value)
    selected = []
    quota = {True: 2200, False: 100} if additional else {True: 320, False: 140}
    for key, p, rows in pool:
        if not quota[bool(rows)]:
            continue
        if family(p) in blocked:
            reasons["variant"] += 1
            continue
        h = ab.sha(p)
        value = phash(p)
        if h in seen or any((value ^ n).bit_count() <= 9 for n in hashes):
            reasons["duplicate"] += 1
            continue
        quota[bool(rows)] -= 1
        selected.append(dict(source=key, file=p.name, sha256=h, label_sha256=ab.sha(ab.label(p)), boxes=len(rows)))
        hashes.add(value)
        seen.add(h)
        blocked.add(family(p))
    print(Counter((x["source"], bool(x["boxes"])) for x in selected),reasons,flush=True)
    dest = DATA.parent / "flame_quality_0101" / "sources" if additional else DATA
    dest.mkdir(exist_ok=False, parents=True)
    ab.save(dest / "pool.json", selected)
    ab.save(dest / "screen.json", dict(excluded_images=len(excluded), reasons=reasons))

# Visual screening, indices bound to a fingerprint of the ordered candidate manifest.
POOL = "08252f3748226f6ec74f4f261feb783f680bed984f58ac316af8103c51eabfab"
KEEP_FIRE = {
    1,4,5,6,8,9,10,12,16,17,18,19,21,22,23,25,27,29,30,31,33,35,37,39,40,44,52,54,55,56,57,60,61,65,
    68,69,70,71,73,76,78,81,83,84,85,86,88,92,94,95,96,98,99,100,101,102,103,104,105,107,112,113,
    116,121,123,124,127,130,132,134,135,136,139,143,146,147,148,150,151,153,156,157,159,162,166,170,
    173,176,178,179,180,183,184,185,188,190,193,194,196,197,198,202,203,204,207,209,210,211,213,217,
    220,227,228,230,232,233,235,236,237,240,242,243,244,246,250,252,256,258,260,262,265,267,269,272,
    275,276,281,282,283,285,290,292,293,296,300,301,303,306,307,308,311,313,314,317,320,321,322,323,
    324,325,328,329,331,333,334,336,338,339,342,345
}


def prepare():
    focus.verify()
    if ab.sha(DATA / "pool.json") != POOL:
        raise ValueError("Review requires unchanged candidate order")
    selected = []
    for i, item in enumerate(json.loads((DATA / "pool.json").read_bytes())):
        if (item["boxes"] and i not in KEEP_FIRE) or i in {43, 264, 360, 364}:
            continue
        path = ab.ROOT / "data/incoming/kaggle_fire_detection_ironwolf437/train/images" / item["file"]
        if (path.parent.name != "images" or item["source"] != "iron" or ab.sha(path) != item["sha256"]
                or ab.sha(ab.label(path)) != item["label_sha256"]):
            raise ValueError("Changed input")
        rows = labels(path, 0)
        if len(rows) != item["boxes"] or (i in KEEP_FIRE) != bool(rows):
            raise ValueError(f"Check candidate {i}")
        selected.append((path, rows))
    folder = DATA / "extended"
    shutil.copytree(focus.DATA / "recover", folder, ignore=shutil.ignore_patterns("*.cache"))
    for src, rows in selected:
        dst = folder / "images" / ("iron_" + ab.sha(src)[:20] + src.suffix)
        if dst.exists():
            raise ValueError("Duplicate addition")
        shutil.copyfile(src, dst)
        ab.label(dst).write_text("".join(s + "\n" for s in rows), encoding="ascii", newline="\n")
    config = dict(focus.config("recover"), path=DATA.as_posix(), train="extended/images")
    (DATA / "extended.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf8")
    train = focus.manifest(folder)
    ab.save(DATA / "manifest.json", train)
    print("training set", train, flush=True)


def verify():
    focus.verify()
    train = focus.manifest(DATA / "extended")
    yaml_data = yaml.safe_load((DATA / "extended.yaml").read_bytes())
    held = {ab.sha(p) for p in ab.images(focus.BASE / "dev/images")}
    if (train != [1601, 1160, 1599, "33f8b3e432388c6c118a249eabd2490e317fba553448ad403cd4f6d9a092dc26"]
            or train != json.loads((DATA / "manifest.json").read_bytes())
            or ab.sha(START) != json.loads((focus.RECORD.parent / "dim_dev.json").read_bytes())["sha256"]
            or yaml_data != dict(focus.config("recover"), path=DATA.as_posix(), train="extended/images")
            or held.intersection(ab.sha(p) for p in ab.images(DATA / "extended/images"))):
        raise ValueError("Inputs changed or training overlap")
    return train


def run():
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    import torch
    import ultralytics

    train = verify()
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device")
    params = dict(focus.PARAMS, epochs=8, patience=4, freeze=5, lr0=.00008, warmup_bias_lr=.00008,
                  degrees=0., translate=.06, scale=.2)
    RUN.mkdir(parents=True, exist_ok=False)
    ab.save(RUN / "protocol.json", dict(start_sha256=ab.sha(START), torch=torch.__version__,
            ultralytics=ultralytics.__version__, train=params, val=ab.VAL,
            splits=dict(extended=train, dev=ab.SPLITS["dev"]), pool_sha256=POOL))
    model = ultralytics.YOLO(str(START))
    model.add_callback("on_train_start", partial(ab.verify_training_inputs, train_split=tuple(train)))
    model.train(data=str(DATA / "extended.yaml"), project=str(RUN), name="extended", **params)
    best = RUN / "extended/weights/best.pt"
    if model.trainer.best.resolve() != best or verify() != train:
        raise ValueError("Inputs changed")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    ab.evaluate(focus.BASE, RUN, "extended", best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("candidates", "supplement", "prepare", "run"))
    {"candidates": candidates, "supplement": partial(candidates, additional=True), "prepare": prepare, "run": run}[parser.parse_args().action]()
