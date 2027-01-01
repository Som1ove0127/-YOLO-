"""G: refine F on unmodified E images at native validation geometry, without colour or affine jitter."""
from functools import partial
import gc
import json
import os

if __package__:
    from . import flame_ab as ab, flame_focus as focus
else:
    import flame_ab as ab
    import flame_focus as focus

RUN = ab.ROOT / "models/runs/flame_precision_0101"
START = focus.RUN / "dim/weights/best.pt"
PARAMS = dict(focus.PARAMS, lr0=.00003, rect=True, hsv_h=0., hsv_s=0., hsv_v=0., degrees=0.,
              translate=0., scale=0., fliplr=.5, flipud=0., warmup_bias_lr=.00003)


def run():
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    import torch
    import ultralytics

    train = focus.verify()["recover"]
    expected = json.loads((focus.RECORD.parent / "dim_dev.json").read_bytes())["sha256"]
    if ab.sha(START) != expected or not torch.cuda.is_available():
        raise RuntimeError("Missing CUDA or changed F checkpoint")
    RUN.mkdir(parents=True, exist_ok=False)
    ab.save(RUN / "protocol.json", dict(start_sha256=expected, torch=torch.__version__,
            ultralytics=ultralytics.__version__, train=PARAMS, val=ab.VAL,
            splits=dict(rectangle=train, dev=ab.SPLITS["dev"])))
    model = ultralytics.YOLO(str(START))
    model.add_callback("on_train_start", partial(ab.verify_training_inputs, train_split=tuple(train)))
    model.train(data=str(focus.DATA / "recover.yaml"), project=str(RUN), name="rectangle", **PARAMS)
    best = RUN / "rectangle/weights/best.pt"
    if (model.trainer.best.resolve() != best or focus.verify()["recover"] != train
            or ab.sha(START) != expected):
        raise ValueError("Training inputs or weights changed")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    ab.evaluate(focus.BASE, RUN, "rectangle", best)


if __name__ == "__main__":
    run()
