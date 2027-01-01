"""Paired short continuation from the source-capped checkpoint, using one local color change."""
import argparse
import gc
from functools import partial
import json
import os
import shutil

import cv2
import numpy as np
import yaml

if __package__:
    from . import train_flame_family as stage, gate_flame_package as gate
else:
    import train_flame_family as stage
    import gate_flame_package as gate

ab, q = stage.ab, stage.q
OUT = stage.OUT.parent/"pair"
RUN = q.ROOT/"models/runs/flame_blue_pair_stage4"
ARMS = ("unchanged", "muted")
PARAMS = dict(q.PARAMS, epochs=3, patience=3, freeze=10, lr0=.000075, warmup_epochs=.5,
              warmup_bias_lr=.0001, mosaic=0., close_mosaic=0, scale=.12, translate=.04,
              hsv_h=0., hsv_s=.10, hsv_v=.10)


def mask(frame):
    return cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), (85, 55, 70), (140, 255, 255)) > 0


def soften(frame, boxes):
    """Slightly desaturate existing blue pixels. Never invent a blue pixel outside the source mask."""
    h, w = frame.shape[:2]
    blue = mask(frame)
    active = np.zeros_like(blue)
    slices = []
    for x, y, bw, bh in boxes:
        area = np.s_[max(0, int((y-bh/2)*h)):min(h, int((y+bh/2)*h)),
                     max(0, int((x-bw/2)*w)):min(w, int((x+bw/2)*w))]
        inside = blue[area]
        if inside.sum() < 40 or inside.mean() < .08:
            continue
        active[area] |= inside
        slices.append(area)
    if not slices:
        return None
    strength = cv2.GaussianBlur(active.astype(np.float32), (7, 7), 1.5)[active, None]
    color = frame[active].astype(np.float32)
    gray = color.mean(1, keepdims=True)
    changed = frame.copy()
    changed[active] = np.rint(color + strength*(.24*(gray-color)-.07*color)).clip(0, 255).astype(np.uint8)
    after = mask(changed)
    if np.any(after & ~blue) or any(after[s].sum() < .75*blue[s].sum() for s in slices):
        return None
    if not np.array_equal(changed[~active], frame[~active]):
        raise ValueError("Changed background")
    return changed


def config():
    return dict(path=OUT.as_posix(), train="images", val=(q.DEV/"images").as_posix(), names=["flame"])


def prepare():
    stage.check()
    cv2.setNumThreads(1)
    (OUT/"images").mkdir(exist_ok=False, parents=True)
    (OUT/"labels").mkdir()
    changes = []
    for src in ab.images(stage.OUT/"images"):
        dst = OUT/"images"/src.name
        labels = gate.canonical(ab.label(src).read_text(encoding="utf-8-sig"))
        name = stage.families.source_key(src.name)
        candidate = None
        if labels and name.startswith(("kitchen_safety_", "bnr__burner_", "ori__pot_", "stove_with_fire_")):
            frame = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_COLOR)
            candidate = soften(frame, labels)
        if candidate is None:
            shutil.copyfile(src, dst)
        else:
            dst = dst.with_suffix(".png")
            ok, png = cv2.imencode(".png", candidate, [cv2.IMWRITE_PNG_COMPRESSION, 2])
            if not ok or not np.array_equal(candidate, cv2.imdecode(png, cv2.IMREAD_COLOR)):
                raise ValueError("Lossless export failed")
            png.tofile(dst)
            changes.append(dict(name=src.name, source=ab.sha(src), output=ab.sha(dst)))
        shutil.copyfile(ab.label(src), ab.label(dst))
    if not changes or check_inputs()[:3] != stage.SPLIT[:3]:
        raise ValueError("Bad intervention")
    (OUT/"train.yaml").write_text(yaml.safe_dump(config(), allow_unicode=True), encoding="utf8")
    ab.save(OUT/"changes.json", changes)
    report = dict(unchanged=stage.SPLIT, muted=q.focus.manifest(OUT), changed=len(changes),
                  changes_sha256=ab.sha(OUT/"changes.json"), train=PARAMS, dev=ab.SPLITS["dev"])
    ab.save(OUT/"plan.json", report)
    print(report, flush=True)


def check_inputs():
    a, b = (ab.images(d/"images") for d in (stage.OUT, OUT))
    for p, other in zip(a, b, strict=True):
        if p.stem != other.stem or ab.sha(ab.label(p)) != ab.sha(ab.label(other)):
            raise ValueError("Mismatched training order or labels")
    hashes = {ab.sha(p) for p in b}
    if len(hashes) != len(a) or hashes & {ab.sha(p) for p in ab.images(q.DEV/"images")}:
        raise ValueError("Duplicate or evaluation overlap")
    return q.focus.manifest(OUT)


def run(name):
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    import torch
    import ultralytics

    start = stage.RUN/"family/weights/best.pt"
    proof = json.loads((stage.RUN/"family_dev.json").read_bytes())
    plan = json.loads((OUT/"plan.json").read_bytes())
    if (ab.sha(start) != proof["sha256"] or proof["split_sha256"] != ab.SPLITS["dev"][3]
            or plan["unchanged"] != stage.check() or plan["muted"] != check_inputs()
            or plan["train"] != PARAMS or yaml.safe_load((OUT/"train.yaml").read_bytes()) != config()):
        raise ValueError("Unmatched baseline, data or schedule")
    dest = RUN/name
    dest.mkdir(parents=True, exist_ok=False)
    data = stage.OUT if name == "unchanged" else OUT
    ab.save(dest/"protocol.json", dict(train=PARAMS, val=ab.VAL, start_sha256=proof["sha256"],
            splits={name: plan[name], "dev": ab.SPLITS["dev"]}, torch=torch.__version__,
            ultralytics=ultralytics.__version__, plan_sha256=ab.sha(OUT/"plan.json")))
    model = ultralytics.YOLO(str(start))
    model.add_callback("on_train_start", partial(ab.verify_training_inputs, train_split=tuple(plan[name])))
    model.train(data=str(data/"train.yaml"), project=str(dest), name=name, **PARAMS)
    best = dest/name/"weights/best.pt"
    if (model.trainer.best.resolve() != best or ab.sha(start) != proof["sha256"]
            or q.focus.manifest(data) != plan[name] or model.trainer.epoch+1 != PARAMS["epochs"]):
        raise ValueError("Incomplete or changed paired trial")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    ab.evaluate(q.focus.BASE, dest, name, best)


def compare():
    """Check the same operating point on three overlapping diagnostic subsets."""
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    from ultralytics import YOLO

    if __package__:
        from . import check_flame_focus as groups
    else:
        import check_flame_focus as groups

    stage.check()
    out = OUT/"focus"
    out.mkdir(exist_ok=False)
    val = dict(ab.VAL, conf=.45)
    report = dict(val=val, group_sha256=ab.sha(groups.GROUPS), split_sha256=ab.SPLITS["dev"][3], models={})
    items = json.loads(groups.GROUPS.read_bytes())
    for key in ("family", *ARMS):
        dest = stage.RUN if key == "family" else RUN/key
        checkpoint = dest/key/"weights/best.pt"
        ref = json.loads((dest/f"{key}_dev.json").read_bytes())
        if ref["sha256"] != ab.sha(checkpoint) or ref["split_sha256"] != report["split_sha256"]:
            raise ValueError("Model or split changed")
        model = YOLO(str(checkpoint))
        metrics = model.val(data=str(q.focus.BASE/"dev.yaml"), project=str(out), name=key, **val)
        rows = metrics.box.image_metrics
        counts = ab.operating_point(list(rows.values()), "dev")
        if counts != ref["operating_point"] or ab.sha(checkpoint) != ref["sha256"]:
            raise ValueError("Cannot reproduce fixed-threshold results")
        report["models"][key] = dict(sha256=ref["sha256"], counts=counts, groups=groups.inspect(rows, items))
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
