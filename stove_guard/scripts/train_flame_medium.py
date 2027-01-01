"""Train a separate YOLO11m baseline using the same H split, without inheriting the R18/U2 chain."""
from functools import partial
import gc
import os

if __package__:
    from . import flame_ab as ab, expand_flame_train as extra
else:
    import flame_ab as ab
    import expand_flame_train as extra

WEIGHTS = ab.ROOT / "models/pretrained/yolo11m.pt"
EXPECTED = "d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95"
RUN = ab.ROOT / "models/runs/flame_medium_0101"
PARAMS = dict(ab.TRAIN, epochs=26, patience=7, lr0=.00035, warmup_epochs=2, warmup_bias_lr=.001,
              amp=True, batch=6, workers=2, scale=.28, translate=.1, hsv_s=.25, hsv_v=.25,
              mosaic=.45, close_mosaic=6)


def run():
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    import torch
    import ultralytics

    if ab.sha(WEIGHTS) != EXPECTED or not torch.cuda.is_available():
        raise ValueError("Expected official YOLO11m and CUDA")
    train = extra.verify()
    RUN.mkdir(parents=True, exist_ok=False)
    ab.save(RUN / "protocol.json", dict(start_sha256=EXPECTED, torch=torch.__version__,
            ultralytics=ultralytics.__version__, train=PARAMS, val=ab.VAL,
            splits=dict(medium=train, dev=ab.SPLITS["dev"])))
    model = ultralytics.YOLO(str(WEIGHTS))
    model.add_callback("on_train_start", partial(ab.verify_training_inputs, train_split=tuple(train)))
    model.train(data=str(extra.DATA / "extended.yaml"), project=str(RUN), name="medium", **PARAMS)
    best = RUN / "medium/weights/best.pt"
    if model.trainer.best.resolve() != best or extra.verify() != train or ab.sha(WEIGHTS) != EXPECTED:
        raise ValueError("Inputs changed")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    ab.evaluate(extra.focus.BASE, RUN, "medium", best)


if __name__ == "__main__":
    run()
