"""Q and N start from COCO without loading any previous flame weights."""
import argparse
from functools import partial
import gc
import hashlib
import json
import os

import yaml

if __package__:
    from . import train_flame_burner as burner
else:
    import train_flame_burner as burner

ab, focus = burner.ab, burner.focus
ROOT = ab.ROOT
START = ROOT / "models/pretrained/yolo11s.pt"
START_HASH = "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"
RUN = ROOT / "models/runs/flame_independent_stage3"
DEV = focus.BASE / "dev"
TRAIN = burner.DATA
REFERENCE = ROOT / "docs/evidence/flame_trials/flame_burner_0101/protocol.json"
PARAMS = dict(ab.TRAIN, epochs=24, patience=8, batch=12, workers=2, amp=True,
              lr0=.00055, warmup_epochs=2, degrees=0., scale=.30, translate=.08,
              hsv_s=.25, hsv_v=.25, mosaic=.30, close_mosaic=6)


def verify():
    cfg = json.loads(REFERENCE.read_bytes())
    expected = cfg["splits"]["burner"]
    if ab.sha(START) != START_HASH or cfg["val"] != ab.VAL:
        raise ValueError("Unexpected COCO initialization or evaluation protocol")
    if yaml.safe_load((TRAIN/"burner.yaml").read_bytes()) != dict(
            path=TRAIN.as_posix(), train="images", val=(DEV/"images").as_posix(), names=["flame"]):
        raise ValueError("Changed data configuration")
    if yaml.safe_load((focus.BASE/"dev.yaml").read_bytes()) != ab.config(focus.BASE, "dev"):
        raise ValueError("Unexpected development configuration")
    train = focus.manifest(TRAIN)
    if train != expected:
        raise ValueError("Training inputs changed")
    dev = sorted(ab.images(DEV/"images"), key=lambda p: p.name.casefold())
    held = set()
    digest = hashlib.sha256()
    for p in dev:
        key = ab.sha(p)
        held.add(key)
        digest.update(f"{p.name}\t{key}\t{ab.sha(ab.label(p))}\n".encode())
    if digest.hexdigest() != ab.SPLITS["dev"][3] or cfg["splits"]["dev"] != list(ab.SPLITS["dev"]):
        raise ValueError("Frozen development set changed")
    hashes = {ab.sha(p) for p in ab.images(TRAIN/"images")}
    if len(hashes) != train[0] or hashes & held:
        raise ValueError("Training duplicate or development overlap")
    return train


SCREENED = ROOT / "outputs/flame_stage3/screened"
N_RUN = ROOT / "models/runs/flame_screened_stage3"
N_SPLIT = [2448, 1544, 2153, "af59af88217d8ae8fe37ab46c0d830cc6746c8067afb6891049a56959606dcd1"]


def verify_screened():
    verify()
    proof = json.loads((SCREENED/"scenes.json").read_bytes())
    if (proof["retained"] != N_SPLIT or proof["dev"] != list(ab.SPLITS["dev"])
            or focus.manifest(SCREENED) != N_SPLIT or
            yaml.safe_load((SCREENED/"train.yaml").read_bytes()) != dict(
                path=SCREENED.as_posix(), train="images", val=(DEV/"images").as_posix(), names=["flame"])):
        raise ValueError("Screened split or configuration changed")
    return N_SPLIT


def run(screened=False):
    if screened:
        train_control(N_RUN, "screened", SCREENED/"train.yaml", verify_screened)
    else:
        train_control(RUN, "independent", TRAIN/"burner.yaml", verify)


def train_control(directory, name, data, check):
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    import torch
    import ultralytics

    train = check()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    directory.mkdir(parents=True, exist_ok=False)
    ab.save(directory/"protocol.json", dict(start_sha256=START_HASH, torch=torch.__version__,
            ultralytics=ultralytics.__version__, train=PARAMS, val=ab.VAL,
            splits={name: train, "dev": ab.SPLITS["dev"]}))
    model = ultralytics.YOLO(str(START))
    if len(model.names) != 80:
        raise ValueError("Expected 80 COCO classes")
    model.add_callback("on_train_start", partial(ab.verify_training_inputs, train_split=tuple(train)))
    model.train(data=str(data), project=str(directory), name=name, **PARAMS)
    best = directory / name / "weights/best.pt"
    if model.trainer.best.resolve() != best or check() != train:
        raise ValueError("Changed output or inputs")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    ab.evaluate(focus.BASE, directory, name, best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screened", action="store_true")
    run(parser.parse_args().screened)
