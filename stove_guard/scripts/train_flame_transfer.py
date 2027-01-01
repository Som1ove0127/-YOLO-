"""Fine-tune YOLO11m on K's frozen split with less geometric jitter and no mosaic."""
from functools import partial
import gc
import json
import os

import yaml

if __package__:
    from . import flame_ab as ab, flame_focus as focus, train_flame_burner as burner
else:
    import flame_ab as ab
    import flame_focus as focus
    import train_flame_burner as burner

RUN = ab.ROOT / "models/runs/flame_transfer_next"
EVIDENCE = ab.ROOT / "docs/evidence/flame_trials"
START = ab.ROOT / "models/runs/flame_medium_0101/medium/weights/best.pt"
PARAMS = dict(burner.PARAMS, epochs=9, patience=5, batch=8, lr0=.00008, freeze=10,
              warmup_bias_lr=.00012, degrees=0., scale=.18, translate=.05)


def verify():
    ab.check(focus.BASE)
    train = focus.manifest(burner.DATA)
    reference = json.loads((EVIDENCE / "flame_burner_0101/protocol.json").read_bytes())
    source = json.loads((EVIDENCE / "flame_medium_0101/medium_dev.json").read_bytes())
    if (source["sha256"] != ab.sha(START) or train != reference["splits"]["burner"]
            or reference["splits"]["dev"] != list(ab.SPLITS["dev"])
            or yaml.safe_load((burner.DATA/"burner.yaml").read_bytes()) != dict(
                focus.config("recover"), path=burner.DATA.as_posix(), train="images")):
        raise ValueError("Changed checkpoint, protocol or K data")
    held = {ab.sha(p) for p in ab.images(focus.BASE/"dev/images")}
    hashes = {ab.sha(p) for p in ab.images(burner.DATA/"images")}
    if hashes & held or len(hashes) != train[0]:
        raise ValueError("Unexpected duplicate or split overlap")
    return train


def run():
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    import torch
    import ultralytics

    train = verify()
    RUN.mkdir(exist_ok=False, parents=True)
    ab.save(RUN/"protocol.json", dict(start_sha256=ab.sha(START), torch=torch.__version__,
            ultralytics=ultralytics.__version__, train=PARAMS, val=ab.VAL,
            splits=dict(transfer=train, dev=ab.SPLITS["dev"])))
    model = ultralytics.YOLO(str(START))
    model.add_callback("on_train_start", partial(ab.verify_training_inputs, train_split=tuple(train)))
    model.train(data=str(burner.DATA/"burner.yaml"), project=str(RUN), name="transfer", **PARAMS)
    best = RUN/"transfer/weights/best.pt"
    if model.trainer.best.resolve() != best or verify() != train:
        raise ValueError("Training inputs changed")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    ab.evaluate(focus.BASE, RUN, "transfer", best)


if __name__ == "__main__":
    run()
