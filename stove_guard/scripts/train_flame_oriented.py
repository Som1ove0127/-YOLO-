"""M: add visually screened positives and rotate general fire examples with their labels."""
from collections import Counter
from functools import partial
import gc
import json
import os
import shutil

from PIL import Image
import yaml

if __package__:
    from . import flame_ab as ab, flame_focus as focus, train_flame_burner as burner
    from . import train_flame_transfer as transfer, screen_flame_additions as screen
else:
    import flame_ab as ab
    import flame_focus as focus
    import train_flame_burner as burner
    import train_flame_transfer as transfer
    import screen_flame_additions as screen

RUN = ab.ROOT/"models/runs/flame_oriented_next"
DATA = screen.OUT/"oriented"
POOL = screen.OUT/"pool.json"
FINGERPRINT = "b902b279dbf83f4d5ca7df273a8d48ad42d4a026a9a15d497655a669ac54e9db"
START = burner.RUN/"burner/weights/best.pt"
# Visual screening is tied to the exact ordered candidate file, never to evaluation scores.
REJECT = {0, 2, 5, 8, 11, 13, 14, 15, 16, 17, 19, 30, 31, 32, 33, 34, 36, 43, 48, 49, 51,
          52, 54, 55, 56, 60, 61, 66, 68, 69, 70, 76, 80, 84, 86, 89, 90, 91, 96, 98, 101}
PARAMS = dict(burner.PARAMS, epochs=10, patience=5, lr0=.000065, freeze=5, degrees=0.,
              scale=.20, translate=.08, box=8.5, dfl=1.65)


def rotate_box(row, clockwise):
    x, y, w, h = row
    return (1-y, x, h, w) if clockwise else (y, 1-x, h, w)


def prepare():
    transfer.verify()
    if ab.sha(POOL) != FINGERPRINT:
        raise ValueError("Candidate list changed. Review the new sheets first.")
    candidates = json.loads(POOL.read_bytes())
    if len(candidates) != 106:
        raise ValueError("Unexpected pool")
    shutil.copytree(burner.DATA/"images", DATA/"images")
    shutil.copytree(burner.DATA/"labels", DATA/"labels")
    extra = Counter()
    for i, row in enumerate(candidates):
        if i in REJECT:
            continue
        src = ab.ROOT/row["image"]
        if (src.parent.name != "images" or src.parent.parent.name != "train"
                or ab.sha(src) != row["sha256"] or ab.sha(ab.label(src)) != row["label_sha256"]):
            raise ValueError("Candidate file changed")
        dst = DATA/"images"/(row["source"]+"_"+row["sha256"][:24]+src.suffix)
        shutil.copyfile(src, dst)
        ab.label(dst).write_text("".join(l+"\n" for l in row["labels"]), encoding="ascii", newline="\n")
        extra[row["source"]] += 1
    original = focus.manifest(DATA)
    count = 0
    for p in ab.images(DATA/"images"):
        if not p.name.startswith(("general_", "u2__ex_kitchen_detection_")):
            continue
        rows = [tuple(map(float, l.split()[1:])) for l in ab.label(p).read_text(
            encoding="utf-8-sig").splitlines() if l.strip()]
        if not rows:
            continue
        with Image.open(p) as im:
            for cw, op in ((True, Image.Transpose.ROTATE_270), (False, Image.Transpose.ROTATE_90)):
                dst = DATA/"images"/(f"rotate_{int(cw)}_"+ab.sha(p)[:24]+".jpg")
                im.convert("RGB").transpose(op).save(dst, quality=94)
                focus.write_labels(dst, [rotate_box(r, cw) for r in rows])
                count += 1
    cfg = dict(focus.config("recover"), path=DATA.as_posix(), train="images")
    (DATA/"oriented.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf8")
    return dict(pool_sha256=FINGERPRINT, excluded=sorted(REJECT), additions=dict(extra),
                before_rotation=original, rotations=count, split=focus.manifest(DATA))


def verify(manifest):
    expected = json.loads((transfer.EVIDENCE/"flame_burner_0101/burner_dev.json").read_bytes())
    if (ab.sha(START) != expected["sha256"] or focus.manifest(DATA) != manifest["split"]
            or yaml.safe_load((DATA/"oriented.yaml").read_bytes()) != dict(
                focus.config("recover"), path=DATA.as_posix(), train="images")):
        raise ValueError("Training files changed")
    held = {ab.sha(p) for p in screen.references()}
    hashes = {ab.sha(p) for p in ab.images(DATA/"images")}
    if len(hashes) != manifest["split"][0] or hashes & held:
        raise ValueError("Duplicate or exact evaluation overlap")


def run():
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    import torch
    import ultralytics

    manifest = prepare()
    print(manifest, flush=True)
    verify(manifest)
    train = manifest["split"]
    RUN.mkdir(exist_ok=False, parents=True)
    ab.save(RUN/"protocol.json", dict(start_sha256=ab.sha(START), torch=torch.__version__,
            ultralytics=ultralytics.__version__, train=PARAMS, val=ab.VAL, screening=manifest,
            splits=dict(oriented=train, dev=ab.SPLITS["dev"])))
    model = ultralytics.YOLO(str(START))
    model.add_callback("on_train_start", partial(ab.verify_training_inputs, train_split=tuple(train)))
    model.train(data=str(DATA/"oriented.yaml"), project=str(RUN), name="oriented", **PARAMS)
    best = RUN/"oriented/weights/best.pt"
    if model.trainer.best.resolve() != best:
        raise ValueError("Unexpected output")
    verify(manifest)
    ab.check(focus.BASE)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    ab.evaluate(focus.BASE, RUN, "oriented", best)


if __name__ == "__main__":
    run()
