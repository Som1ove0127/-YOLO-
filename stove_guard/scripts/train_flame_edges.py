"""Compare two continuations of P on the source-capped images with and without reviewed edits."""
import argparse
import gc
from functools import partial
import hashlib
import json
import os
import shutil

import yaml

if __package__:
    from . import audit_flame_edges as audit, check_flame_focus as groups
else:
    import audit_flame_edges as audit
    import check_flame_focus as groups

s, p, ab = audit.s, audit.p, audit.ab
RUN = ab.ROOT/"models/runs/flame_edges_stage5"
DATA = audit.WORK/"revised"
REVIEW = p.transfer.EVIDENCE/"flame_edges_stage5/edits.json"
PARAMS = dict(p.burner.PARAMS, epochs=3, patience=3, freeze=23, lr0=.00004, warmup_bias_lr=.00004,
              warmup_epochs=.5, scale=.12, translate=.04, hsv_h=0., hsv_s=.10, hsv_v=.10)
ARMS = ("original", "revised")


def review_hash():
    # Preserve the byte identity of the original LF record after a Windows Git checkout.
    return hashlib.sha256(REVIEW.read_text(encoding="utf8").encode()).hexdigest()


def convert(box):
    if len(box) != 4 or not all(type(x) is int for x in box):
        raise ValueError("Expected integer pixel edges")
    x, y, r, b = box
    if not (0 <= x < r <= 640 and 0 <= y < b <= 640):
        raise ValueError("Outside training grid")
    return ((x+r)/1280, (y+b)/1280, (r-x)/640, (b-y)/640)


def revise(old, edits):
    rows = list(old)
    touched = set()
    for change in edits:
        pos = change["index"]
        if pos is None:
            rows.append(change["xyxy"])
        elif type(pos) is int and 0 <= pos < len(old) and pos not in touched:
            rows[pos] = change["xyxy"]
            touched.add(pos)
        else:
            raise ValueError("Invalid or duplicate edit")
        convert(change["xyxy"])
    for i, a in enumerate(rows):
        if any(audit.iou(a, b) >= .70 for b in rows[:i]):
            raise ValueError("Overlapping targets")
    return [((x+r)/1280, (y+b)/1280, (r-x)/640, (b-y)/640) for x,y,r,b in rows]


def config():
    return dict(s.configuration(), path=DATA.as_posix())


def prepare():
    s.check()
    review = json.loads(REVIEW.read_bytes())
    if review["source"] != s.SPLIT or review["grid"] != 640:
        raise ValueError("Mismatched training split")
    pending = review["files"].copy()
    (DATA/"images").mkdir(parents=True, exist_ok=False)
    (DATA/"labels").mkdir()
    for src in ab.images(s.OUT/"images"):
        dst = DATA/"images"/src.name
        shutil.copyfile(src, dst)
        if src.name in pending:
            row = pending.pop(src.name)
            if row["sha256"] != ab.sha(src) or row["label_sha256"] != ab.sha(ab.label(src)):
                raise ValueError("Unexpected source")
            p.focus.write_labels(dst, revise(audit.boxes(src), row["edits"]))
        else:
            shutil.copyfile(ab.label(src), ab.label(dst))
    if pending:
        raise ValueError("Non-training file")
    (DATA/"train.yaml").write_text(yaml.safe_dump(config(), allow_unicode=True), encoding="utf8")
    split = p.focus.manifest(DATA)
    ab.save(DATA/"proof.json", dict(review_sha256=review_hash(), train=split))
    print(split)


def check(name):
    src = s.check()
    if ab.sha(audit.START) != audit.P_HASH:
        raise ValueError("Unexpected P checkpoint")
    if name == "original":
        return src
    proof = json.loads((DATA/"proof.json").read_bytes())
    if (proof["train"] != p.focus.manifest(DATA) or proof["review_sha256"] != review_hash()
            or proof["train"] != [1722, 1116, 1603, "e25c4fa27daf31b54c5422d54bf76b7e20ab3115dad61063f8e79ff3878bfff0"]
            or yaml.safe_load((DATA/"train.yaml").read_bytes()) != config()):
        raise ValueError("Revised set changed")
    original, revised = (ab.images(d/"images") for d in (s.OUT, DATA))
    for a,b in zip(original, revised, strict=True):
        if a.name != b.name or ab.sha(a) != ab.sha(b):
            raise ValueError("Images changed")
    return proof["train"]


def run(name):
    data = s.OUT if name == "original" else DATA
    continue_p(name, RUN/name, data, check, review_hash() if name=="revised" else None)


def continue_p(name, dest, data, verify, digest, *, hooks=None, loss=None):
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    import torch
    import ultralytics

    train = verify(name)
    dest.mkdir(parents=True, exist_ok=False)
    ab.save(dest/"protocol.json", dict(train=PARAMS, val=ab.VAL, start_sha256=audit.P_HASH,
            splits={name: train, "dev": ab.SPLITS["dev"]}, torch=torch.__version__,
            ultralytics=ultralytics.__version__, review_sha256=digest, **({"loss": loss} if loss else {})))
    model = ultralytics.YOLO(str(audit.START))
    if len(model.model.model) != 24:
        raise ValueError("Expected detection head at layer 23")
    model.add_callback("on_train_start", partial(ab.verify_training_inputs, train_split=tuple(train)))
    for event, callback in (hooks or {}).items():
        model.add_callback(event, callback)
    model.train(data=str(data/"train.yaml"), project=str(dest), name=name, **PARAMS)
    best = dest/name/"weights/best.pt"
    if model.trainer.best.resolve() != best or verify(name) != train or model.trainer.epoch+1 != PARAMS["epochs"]:
        raise ValueError("Incomplete or changed trial")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    ab.evaluate(p.focus.BASE, dest, name, best)


def compare():
    compare_models(audit.WORK/"focus", {"overlap": p.RUN, **{k: RUN/k for k in ARMS}})


def compare_models(out, models):
    from ultralytics import YOLO

    out.mkdir(exist_ok=False)
    val = dict(ab.VAL, conf=.45)
    report = dict(val=val, group_sha256=ab.sha(groups.GROUPS), split_sha256=ab.SPLITS["dev"][3], models={})
    items = json.loads(groups.GROUPS.read_bytes())
    for name, dest in models.items():
        checkpoint = dest/name/"weights/best.pt"
        ref = json.loads((dest/f"{name}_dev.json").read_bytes())
        if ref["sha256"] != ab.sha(checkpoint) or ref["split_sha256"] != report["split_sha256"]:
            raise ValueError("Model or split changed")
        metrics = YOLO(str(checkpoint)).val(data=str(p.focus.BASE/"dev.yaml"), project=str(out), name=name, **val)
        rows = metrics.box.image_metrics
        counts = ab.operating_point(list(rows.values()), "dev")
        if counts != ref["operating_point"] or ab.sha(checkpoint) != ref["sha256"]:
            raise ValueError("Cannot reproduce fixed-threshold results")
        report["models"][name] = dict(sha256=ref["sha256"], counts=counts, groups=groups.inspect(rows, items))
    ab.save(out/"focus.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "compare", *ARMS))
    mode = parser.parse_args().mode
    if mode == "prepare":
        prepare()
    elif mode == "compare":
        compare()
    else:
        run(mode)
