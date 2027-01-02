"""Controlled P pilot. Change only the foreground overlap term of the K training recipe."""
from functools import partial
import gc
import json
import os

if __package__:
    from . import train_flame_transfer as transfer, train_flame_burner as burner
else:
    import train_flame_transfer as transfer
    import train_flame_burner as burner

ab, focus = burner.ab, burner.focus
RUN = ab.ROOT/"models/runs/flame_overlap_stage2"


def overlap_score(ciou, iou):
    """Keep the CIoU penalties. Replace IoU by the mean of IoU and IoU cubed."""
    return ciou + .5 * (iou**3 - iou)


def install(trainer, *, train_split):
    ab.verify_training_inputs(trainer, train_split=train_split)
    install_overlap_loss(trainer)


def install_overlap_loss(trainer):
    from ultralytics.utils.loss import BboxLoss
    from ultralytics.utils.metrics import bbox_iou

    class OverlapLoss(BboxLoss):
        calls = 0

        def _iou_and_dist(self, pred, target, anchors):
            ciou, distances = super()._iou_and_dist(pred, target, anchors)
            self.calls += 1
            return overlap_score(ciou, bbox_iou(pred, target, xywh=False)), distances

    criterion = trainer.model.init_criterion()
    if type(criterion.bbox_loss) is not BboxLoss:
        raise TypeError("Unsupported training loss")
    box = OverlapLoss(criterion.bbox_loss.dfl_loss.reg_max).to(trainer.device)
    criterion.bbox_loss = box
    trainer.model.criterion = criterion
    trainer.overlap_probe = box


def check_loss(trainer):
    box = trainer.overlap_probe
    if box.calls <= 0 or trainer.model.criterion.bbox_loss is not box:
        raise RuntimeError("Custom loss inactive")
    with (RUN/"calls.csv").open("a", encoding="ascii", newline="") as f:
        f.write(f"{trainer.epoch+1},{box.calls}\n")
    box.calls = 0


def run():
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    import torch
    import ultralytics

    train = transfer.verify()
    cfg = json.loads((transfer.EVIDENCE/"flame_burner_0101/protocol.json").read_bytes())
    start = burner.warm.START
    if (cfg["train"] != burner.PARAMS or cfg["start_sha256"] != ab.sha(start)
            or cfg["val"] != ab.VAL or cfg["ultralytics"] != ultralytics.__version__
            or cfg["torch"] != torch.__version__):
        raise ValueError("Different K training control")
    RUN.mkdir(parents=True, exist_ok=False)
    ab.save(RUN/"protocol.json", dict(cfg, loss="1-CIoU+0.5*(IoU-IoU^3); unchanged DFL",
            splits=dict(overlap=train, dev=ab.SPLITS["dev"])))
    (RUN/"calls.csv").write_text("epoch,batches_with_foreground\n", encoding="ascii")
    model = ultralytics.YOLO(str(start))
    model.add_callback("on_train_start", partial(install, train_split=tuple(train)))
    model.add_callback("on_train_epoch_end", check_loss)
    model.train(data=str(burner.DATA/"burner.yaml"), project=str(RUN), name="overlap", **burner.PARAMS)
    best = RUN/"overlap/weights/best.pt"
    if model.trainer.best.resolve() != best or transfer.verify() != train or ab.sha(start) != cfg["start_sha256"]:
        raise ValueError("Training inputs changed")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    ab.evaluate(focus.BASE, RUN, "overlap", best)


if __name__ == "__main__":
    run()
