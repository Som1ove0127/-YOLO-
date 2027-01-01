"""Compare adjusted training annotations and localization loss against flame_ab control."""

import argparse
from functools import partial
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil

import yaml

if __package__:
    from . import flame_ab as ab
else:
    import flame_ab as ab

INPUT = ab.ROOT / "outputs/flame_ab_0101"
OUTPUT = ab.ROOT / "outputs/flame_localize_0101"
RUN = ab.ROOT / "models/runs/flame_localize_0101"
REVIEW = ab.ROOT / "docs/evidence/flame_training_boxes.json"
ARMS = {"relabel": {}, "box_dfl": {"box": 9.0, "dfl": 2.0}}


def encode(boxes):
    """Convert image-relative xyxy on the 200 by 144 review grid to YOLO."""
    lines = []
    for left, top, right, bottom in boxes:
        if not (0 <= left < right <= 200 and 0 <= top < bottom <= 144):
            raise ValueError("Review coordinates outside source image")
        xywh = ((left + right) / 400, (top + bottom) / 288,
                (right - left) / 200, (bottom - top) / 144)
        lines.append("0 " + " ".join(f"{v:.8f}" for v in xywh))
    if not lines or len(set(lines)) != len(lines):
        raise ValueError("Empty or duplicate corrected boxes")
    return ("\n".join(lines) + "\n").encode("ascii")


def annotations():
    reviewed = json.loads(REVIEW.read_text(encoding="utf8"))
    if len(reviewed) != 90 or sum(map(len, reviewed.values())) != 122:
        raise ValueError("Unexpected review size")
    if any(Path(n).name != n or not n.startswith("u2__ex_kitchen_safety_") for n in reviewed):
        raise ValueError("Unexpected source")
    return {n: encode(b) for n, b in reviewed.items()}


def config(key):
    train = OUTPUT / "images" if key == "relabel" else INPUT / "control/images"
    return dict(path=OUTPUT.as_posix(), names=["flame"], train=train.as_posix(),
                val=(INPUT / "dev/images").as_posix())


def prepare():
    ab.check(INPUT)
    reviewed = annotations()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    for part in ("images", "labels"):
        (OUTPUT / part).mkdir()
    for image in ab.images(INPUT / "control/images"):
        dest = OUTPUT / "images" / image.name
        shutil.copyfile(image, dest)
        ab.label(dest).write_bytes(reviewed.get(image.name, ab.label(image).read_bytes()))
    for key in ARMS:
        (OUTPUT / f"{key}.yaml").write_text(yaml.safe_dump(config(key), allow_unicode=True), encoding="utf8")


def verify():
    ab.check(INPUT)
    reviewed = annotations()
    digest = hashlib.sha256()
    images = ab.images(OUTPUT / "images")
    if len(images) != ab.SPLITS["control"][0]:
        raise ValueError("Unexpected training size")
    npos = boxes = 0
    for image in sorted(images, key=lambda p: p.name):
        original = INPUT / "control/images" / image.name
        expected = reviewed.pop(image.name) if image.name in reviewed else ab.label(original).read_bytes()
        if ab.sha(image) != ab.sha(original) or ab.label(image).read_bytes() != expected:
            raise ValueError(image.name)
        n = sum(bool(s.strip()) for s in expected.splitlines())
        npos += n > 0
        boxes += n
        digest.update(f"{image.name}\t{ab.sha(image)}\t{ab.sha(ab.label(image))}\n".encode())
    if reviewed:
        raise ValueError("Missing reviewed images")
    for key in ARMS:
        if yaml.safe_load((OUTPUT / f"{key}.yaml").read_text(encoding="utf8")) != config(key):
            raise ValueError("Changed train or validation split")
    return len(images), npos, boxes, digest.hexdigest()


def train(run):
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    import torch
    import ultralytics

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device")
    corrected = verify()
    run.mkdir(parents=True, exist_ok=False)
    params = dict(ab.TRAIN, workers=0)
    ab.save(run / "protocol.json", dict(ultralytics=ultralytics.__version__, torch=torch.__version__,
            train=params, arms=ARMS, val=ab.VAL, start_sha256=ab.BASE_SHA, review_sha256=ab.sha(REVIEW),
            splits=dict(ab.SPLITS, relabel=corrected, box_dfl=ab.SPLITS["control"])))
    for key, changes in ARMS.items():
        train_split = corrected if key == "relabel" else ab.SPLITS["control"]
        model = ultralytics.YOLO(str(ab.BASE))
        model.add_callback("on_train_start", partial(ab.verify_training_inputs, train_split=train_split))
        model.train(data=str(OUTPUT / f"{key}.yaml"), project=str(run), name=key, **params, **changes)
        best = Path(model.trainer.best).resolve()
        if best != run / key / "weights/best.pt" or not best.is_file():
            raise RuntimeError(f"Unexpected checkpoint {best}")
        del model
        gc.collect()
        torch.cuda.empty_cache()
        if verify() != corrected:
            raise RuntimeError("Changed training data")
        ab.evaluate(INPUT, run, key, best, splits=("dev",))
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "check", "run"])
    parser.add_argument("--run", type=Path, default=RUN)
    opts = parser.parse_args()
    if opts.action == "run":
        train(opts.run.resolve())
    else:
        if opts.action == "prepare":
            prepare()
        print("Verified:", verify())
