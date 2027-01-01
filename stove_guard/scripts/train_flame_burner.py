"""Train K on the screened kitchen subset with visually reviewed missing burner annotations."""
import gc
import json
import os
import shutil
from functools import partial
from pathlib import Path

import yaml

if __package__:
    from . import flame_ab as ab, flame_focus as focus, train_flame_warm as warm
else:
    import flame_ab as ab
    import flame_focus as focus
    import train_flame_warm as warm

DATA = warm.DATA / "burner"
RUN = ab.ROOT / "models/runs/flame_burner_0101"
REVIEW = ab.ROOT / "docs/evidence/flame_second_burner.json"
PARAMS = dict(warm.PARAMS, epochs=6, patience=4, freeze=10, lr0=.00006, scale=.15, translate=.05)


def normalized(name, box):
    if (Path(name).name != name or not name.startswith("u2__ex_kitchen_safety_")
            or len(box) != 4 or not all(type(x) is int for x in box)):
        raise ValueError("Unexpected training addition")
    l, t, r, b = box
    if not (0 <= l < r <= 640 and 0 <= t < b <= 640):
        raise ValueError("Box outside grid")
    return (l+r)/1280, (t+b)/1280, (r-l)/640, (b-t)/640


def prepare():
    warm.verify()
    edits = json.loads(REVIEW.read_bytes())
    pending = edits["additions"].copy()
    if edits["grid"] != 640 or len(pending) != 20:
        raise ValueError("Unexpected annotation count")
    (DATA/"images").mkdir(parents=True, exist_ok=False)
    (DATA/"labels").mkdir()
    for p in ab.images(warm.DATA/"clean/images"):
        if p.name.startswith("extra_"):
            continue
        dst = DATA/"images"/p.name
        os.link(p, dst)
        # Label files must be independent copies, including when the source is a hard link.
        shutil.copyfile(ab.label(p), ab.label(dst))
        if p.name in pending:
            new = normalized(p.name, pending.pop(p.name))
            rows = [tuple(map(float, row.split()[1:])) for row in ab.label(p).read_text(
                encoding="utf-8-sig").splitlines() if row.strip()]
            if any(abs(new[0]-x) < w/2 and abs(new[1]-y) < h/2 for x, y, w, h in rows):
                raise ValueError("Addition inside an existing box")
            focus.write_labels(dst, rows + [new])
    if pending:
        raise ValueError("Review must refer only to screened training files")
    cfg = dict(focus.config("recover"), path=DATA.as_posix(), train="images")
    (DATA/"burner.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf8")
    return focus.manifest(DATA)


def run():
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    import torch
    import ultralytics
    train = prepare()
    print(train, flush=True)
    RUN.mkdir(exist_ok=False, parents=True)
    ab.save(RUN/"protocol.json", dict(start_sha256=ab.sha(warm.START), torch=torch.__version__,
            ultralytics=ultralytics.__version__, train=PARAMS, val=ab.VAL, review_sha256=ab.sha(REVIEW),
            splits=dict(burner=train, dev=ab.SPLITS["dev"])))
    model = ultralytics.YOLO(str(warm.START))
    model.add_callback("on_train_start", partial(ab.verify_training_inputs, train_split=tuple(train)))
    model.train(data=str(DATA/"burner.yaml"), project=str(RUN), name="burner", **PARAMS)
    best = RUN/"burner/weights/best.pt"
    if model.trainer.best.resolve() != best or train != focus.manifest(DATA):
        raise ValueError("Training changed inputs")
    warm.verify()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    ab.evaluate(focus.BASE, RUN, "burner", best)


if __name__ == "__main__":
    run()
