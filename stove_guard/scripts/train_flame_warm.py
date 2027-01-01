"""J: improve coverage of warm visible flames with screened additions and near-duplicate filtering."""
from functools import partial
import gc
import json
import os
import shutil

import cv2
import numpy as np
import yaml

if __package__:
    from . import audit_flame_rotations as audit, flame_ab as ab, flame_focus as focus, expand_flame_train as extra
else:
    import audit_flame_rotations as audit
    import flame_ab as ab
    import flame_focus as focus
    import expand_flame_train as extra

DATA = ab.ROOT / "outputs/flame_quality_0101"
POOL = DATA / "sources/pool.json"
RUN = ab.ROOT / "models/runs/flame_warm_0101"
START = extra.RUN / "extended/weights/best.pt"
PARAMS = dict(ab.TRAIN, epochs=12, patience=5, amp=True, batch=12, workers=2,
              lr0=.00012, freeze=5, warmup_bias_lr=.00015, translate=.08, scale=.25, degrees=0.)
SOURCE = ab.ROOT / "data/incoming/kaggle_fire_detection_ironwolf437/train/images"


def visible(image, rows):
    """Require a modest fraction of warm, bright pixels in every extra fire label."""
    if len(rows) > 4:
        return False
    h, w = image.shape[:2]
    for row in rows:
        x, y, bw, bh = map(float, row.split()[1:])
        if min(bw, bh) < .03 or bw * bh > .82:
            return False
        x1, y1, x2, y2 = np.rint(np.array([x-bw/2, y-bh/2, x+bw/2, y+bh/2]) * [w, h, w, h]).astype(int)
        roi = image[y1:y2, x1:x2].astype(np.float32)
        if not roi.size:
            return False
        b, g, r = cv2.split(roi)
        hot = (r > 150) & (r > b+40) & (g > 55) & (r > g)
        if hot.mean() < .055:
            return False
    return True


def prepare():
    extra.verify()
    selected = []
    positives = negatives = 0
    for item in json.loads(POOL.read_bytes()):
        if (positives >= 900 if item["boxes"] else negatives >= 75):
            continue
        p = SOURCE / item["file"]
        if p.parent != SOURCE or ab.sha(p) != item["sha256"] or ab.sha(ab.label(p)) != item["label_sha256"]:
            raise ValueError("Changed candidate")
        rows = extra.labels(p, 0)
        if len(rows) != item["boxes"]:
            raise ValueError("Changed class mapping")
        image = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
        if image is None or not visible(image, rows):
            continue
        selected.append((p, rows, item["sha256"]))
        positives += bool(rows)
        negatives += not rows
    folder = DATA / "warm"
    shutil.copytree(extra.DATA / "extended", folder, ignore=shutil.ignore_patterns("*.cache"))
    for path, rows, sha in selected:
        dst = folder / "images" / ("extra_" + sha[:20] + path.suffix)
        if dst.exists():
            raise ValueError("Duplicate addition")
        shutil.copyfile(path, dst)
        ab.label(dst).write_text("".join(line+"\n" for line in rows), encoding="ascii", newline="\n")
    audit.audit()
    excluded = json.loads((DATA/"rotations.json").read_bytes())
    clean = DATA / "clean"
    (clean / "images").mkdir(parents=True, exist_ok=False)
    (clean / "labels").mkdir()
    for src in ab.images(folder / "images"):
        if src.name not in excluded:
            target = clean / "images" / src.name
            os.link(src, target)
            os.link(ab.label(src), ab.label(target))
    cfg = dict(focus.config("recover"), path=DATA.as_posix(), train="clean/images")
    (DATA/"warm.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf8")
    result = dict(pool_sha256=ab.sha(POOL), split=focus.manifest(clean), before_filter=focus.manifest(folder),
                  positives=positives, negatives=negatives, filtered=len(excluded),
                  filtered_extra=sum(p.startswith("extra_") for p in excluded), audit_sha256=ab.sha(DATA/"rotations.json"))
    ab.save(DATA/"filtered.json", result)
    print(result, flush=True)


def verify():
    extra.verify()
    manifest = json.loads((DATA/"filtered.json").read_bytes())
    if (manifest["split"][3] != "fce50a8ee0b3b4cf37d4459be1c873f2d56c0f0d5d898ec3cb6888853aef9255"
            or ab.sha(DATA/"rotations.json") != manifest["audit_sha256"] or ab.sha(POOL) != manifest["pool_sha256"] or focus.manifest(DATA/"clean") != manifest["split"]
            or yaml.safe_load((DATA/"warm.yaml").read_bytes()) != dict(focus.config("recover"), path=DATA.as_posix(), train="clean/images")
            or ab.sha(START) != json.loads((extra.RUN/"extended_dev.json").read_bytes())["sha256"]):
        raise ValueError("J inputs changed")
    held = {ab.sha(p) for p in ab.images(focus.BASE/"dev/images")}
    train = ab.images(DATA/"clean/images")
    hashes = {ab.sha(p) for p in train}
    if len(hashes) != len(train) or held & hashes:
        raise ValueError("Exact duplicate in J or train/dev intersection")
    return manifest


def run():
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    import torch
    import ultralytics

    manifest = verify()
    train = manifest["split"]
    RUN.mkdir(exist_ok=False, parents=True)
    ab.save(RUN / "protocol.json", dict(start_sha256=ab.sha(START), torch=torch.__version__,
            ultralytics=ultralytics.__version__, train=PARAMS, val=ab.VAL, additions=manifest,
            splits=dict(warm=train, dev=ab.SPLITS["dev"])))
    model = ultralytics.YOLO(str(START))
    model.add_callback("on_train_start", partial(ab.verify_training_inputs, train_split=tuple(train)))
    model.train(data=str(DATA/"warm.yaml"), project=str(RUN), name="warm", **PARAMS)
    best = RUN / "warm/weights/best.pt"
    if model.trainer.best.resolve() != best or verify() != manifest:
        raise ValueError("Training changed inputs")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    ab.evaluate(focus.BASE, RUN, "warm", best)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    (prepare if parser.parse_args().action == "prepare" else run)()
