"""Two training-only trials from B: recover missing labels, then add low-visibility variants."""
import argparse
from functools import partial
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil

from PIL import Image, ImageEnhance, ImageOps
import yaml

if __package__:
    from . import flame_ab as ab
else:
    import flame_ab as ab

BASE = ab.ROOT / "outputs/flame_ab_0101"
DATA = ab.ROOT / "outputs/flame_focus_data"
RUN = ab.ROOT / "models/runs/flame_focus_0101"
REVIEW = ab.ROOT / "docs/evidence/flame_focus_review.json"
WEIGHT = ab.ROOT / "models/runs/flame_ab_0101/stove/weights/best.pt"
START = "4a4eb0122460e4975b04648db379b2bcf59bf5c96a1d57d48a83fc6fc3922b30"
RECORD = ab.ROOT / "docs/evidence/flame_trials/flame_focus_0101/protocol.json"
ARMS = ("recover", "dim")
PARAMS = dict(ab.TRAIN, epochs=5, patience=5, freeze=10, lr0=.000045, warmup_bias_lr=.0001)


def normalized(boxes):
    result = []
    for x1, y1, x2, y2 in boxes:
        if not (0 <= x1 < x2 <= 300 and 0 <= y1 < y2 <= 220):
            raise ValueError("Invalid review box")
        result.append(((x1+x2)/600, (y1+y2)/440, (x2-x1)/300, (y2-y1)/220))
    if not result or len(set(result)) != len(result):
        raise ValueError("Missing or duplicate review boxes")
    return result


def write_labels(path, rows):
    ab.label(path).write_text("".join("0 " + " ".join(f"{v:.9f}" for v in box) + "\n"
                                      for box in rows), encoding="ascii", newline="\n")


def dim_variant(image, rows):
    """Keep all targets. Mirror the scene, shrink in a neutral canvas and lower contrast."""
    im = ImageOps.mirror(image.convert("RGB"))
    w, h = im.size
    nw, nh = round(w*.72), round(h*.72)
    dx, dy = (w-nw)//2, (h-nh)//2
    small = im.resize((nw, nh), Image.Resampling.LANCZOS)
    small = ImageEnhance.Contrast(small).enhance(.82)
    small = ImageEnhance.Brightness(small).enhance(.80)
    canvas = Image.new("RGB", (w, h), (114, 114, 114))
    canvas.paste(small, (dx, dy))
    return canvas, [(((1-x)*nw+dx)/w, (y*nh+dy)/h, bw*nw/w, bh*nh/h) for x, y, bw, bh in rows]


def manifest(folder):
    digest = hashlib.sha256()
    pos = total = 0
    files = ab.images(folder / "images")
    for p in sorted(files, key=lambda p: p.name):
        label = ab.label(p)
        n = sum(bool(s.strip()) for s in label.read_text(encoding="utf-8-sig").splitlines())
        pos += bool(n)
        total += n
        digest.update(f"{p.name}\t{ab.sha(p)}\t{ab.sha(label)}\n".encode())
    return [len(files), pos, total, digest.hexdigest()]


def config(arm):
    return dict(path=DATA.as_posix(), train=arm + "/images", val=(BASE / "dev/images").as_posix(), names=["flame"])


def prepare():
    ab.check(BASE)
    review = json.loads(REVIEW.read_bytes())
    edits, exclude = review["add"], set(review["exclude"])
    images = ab.images(BASE / "stove/images")
    empty = {p.name for p in images if p.name.startswith("u2__ex_kitchen_safety_")
             and not ab.label(p).read_text(encoding="utf-8-sig").strip()}
    if (review["grid"] != [300, 220] or len(edits) != 38 or len(exclude) != 99
            or exclude & edits.keys() or not (exclude | edits.keys()) <= empty):
        raise ValueError("Review must be confined to blank training labels")
    DATA.mkdir(parents=True, exist_ok=False)
    for arm in ARMS:
        for part in ("images", "labels"):
            (DATA / arm / part).mkdir(parents=True)
        (DATA / f"{arm}.yaml").write_text(yaml.safe_dump(config(arm), allow_unicode=True), encoding="utf8")
    extras = {}
    for p in images:
        if p.name in exclude:
            continue
        target = DATA / "recover/images" / p.name
        shutil.copyfile(p, target)
        if p.name in edits:
            write_labels(target, normalized(edits[p.name]))
        else:
            shutil.copyfile(ab.label(p), ab.label(target))
        dst = DATA / "dim/images" / p.name
        shutil.copyfile(target, dst)
        shutil.copyfile(ab.label(target), ab.label(dst))
        rows = [tuple(map(float, line.split()[1:])) for line in ab.label(target).read_text(
                encoding="utf-8-sig").splitlines() if line.strip()]
        if not rows or not (p.name in edits or p.name.startswith(("u2__ex_fyp_pot_fire_", "blue_orange_", "burner_"))):
            continue
        with Image.open(p) as im:
            scale = 640 / max(im.size)
            if min(min(bw*im.width, bh*im.height)*scale for _, _, bw, bh in rows) < 10:
                continue
            variant, boxes = dim_variant(im, rows)
        new = dst.with_name("dim_" + ab.sha(p)[:20] + ".jpg")
        if new.exists():
            raise ValueError("Duplicate variant")
        variant.save(new, quality=94)
        write_labels(new, boxes)
        extras[new.name] = p.name
    ab.save(DATA / "variants.json", extras)
    ab.save(DATA / "manifest.json", {arm: manifest(DATA / arm) for arm in ARMS})


def verify():
    ab.check(BASE)
    saved = json.loads((DATA / "manifest.json").read_bytes())
    protocol = json.loads(RECORD.read_bytes())
    if (ab.sha(WEIGHT) != START or ab.sha(REVIEW) != protocol["review_sha256"]
            or saved != {arm: protocol["splits"][arm] for arm in ARMS}
            or len(json.loads((DATA / "variants.json").read_bytes())) != protocol["variants"]):
        raise ValueError("Changed starting weight or recovery set")
    for arm in ARMS:
        if manifest(DATA / arm) != saved[arm] or yaml.safe_load((DATA / f"{arm}.yaml").read_bytes()) != config(arm):
            raise ValueError("Changed data or split")
    held = {ab.sha(p) for part in ("dev", "legacy") for p in ab.images(BASE / part / "images")}
    if any(ab.sha(p) in held for p in ab.images(DATA / "dim/images")):
        raise ValueError("Training and evaluation overlap")
    return saved


def run():
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    import torch
    import ultralytics

    splits = verify()
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device")
    RUN.mkdir(parents=True, exist_ok=False)
    ab.save(RUN / "protocol.json", dict(torch=torch.__version__, ultralytics=ultralytics.__version__,
            train=PARAMS, val=ab.VAL, splits=dict(splits, dev=ab.SPLITS["dev"]), start_sha256=START,
            review_sha256=ab.sha(REVIEW), variants=len(json.loads((DATA / "variants.json").read_bytes()))))
    for arm in ARMS:
        model = ultralytics.YOLO(str(WEIGHT))
        model.add_callback("on_train_start", partial(ab.verify_training_inputs, train_split=tuple(splits[arm])))
        model.train(data=str(DATA / f"{arm}.yaml"), project=str(RUN), name=arm, **PARAMS)
        best = Path(model.trainer.best).resolve()
        if best != RUN / arm / "weights/best.pt" or verify() != splits:
            raise RuntimeError("Unexpected checkpoint or data change")
        del model
        gc.collect()
        torch.cuda.empty_cache()
        ab.evaluate(BASE, RUN, arm, best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "check", "run"])
    args = parser.parse_args()
    if args.action == "run":
        run()
    else:
        if args.action == "prepare":
            prepare()
        print(verify())
