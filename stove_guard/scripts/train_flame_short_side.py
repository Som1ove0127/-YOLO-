"""Emphasize narrow flame boxes, preserving the total regression weight per batch."""
import json

if __package__:
    from . import train_flame_edges as base, check_flame_edges as sources
else:
    import train_flame_edges as base
    import check_flame_edges as sources

RUN = base.ab.ROOT/"models/runs/flame_short_side_stage6"
OUT = base.audit.WORK.parent/"flame_stage6/short_side"
LOSS = "CIoU and DFL weights *= 1+clip(1-short_side_px/64,0,1), normalized per batch"


def regression_weights(target, stride, scores):
    side = (target[..., 2:]-target[..., :2]).amin(dim=-1, keepdim=True)*stride
    gain = 1+(1-side/64).clamp(0, 1)
    scaled = scores*gain
    return scaled*(scores.sum()/scaled.sum().clamp_min(1e-12)), side


def install(trainer):
    from ultralytics.utils.loss import BboxLoss

    class ShortSideLoss(BboxLoss):
        calls = 0
        small = 0
        positives = 0

        def forward(self, dist, pred, anchors, target, scores, denom, mask, size, stride):
            weighted, side = regression_weights(target, stride, scores)
            if weighted.shape != scores.shape:
                raise ValueError("Unexpected anchor shape")
            self.calls += 1
            self.small += ((side.squeeze(-1) < 64) & mask).sum()
            self.positives += mask.sum()
            return super().forward(dist, pred, anchors, target, weighted, denom, mask, size, stride)

    criterion = trainer.model.init_criterion()
    if type(criterion.bbox_loss) is not BboxLoss:
        raise ValueError("Unsupported loss class")
    trainer.probe = ShortSideLoss(criterion.bbox_loss.dfl_loss.reg_max).to(trainer.device)
    criterion.bbox_loss = trainer.probe
    trainer.model.criterion = criterion
    (RUN/"calls.csv").write_text("epoch,batches,short_anchors,positive_anchors\n", encoding="ascii")


def record(trainer):
    box = trainer.probe
    if trainer.model.criterion.bbox_loss is not box or not 0 < int(box.small) < int(box.positives):
        raise ValueError("Inactive weighting")
    with (RUN/"calls.csv").open("a", encoding="ascii") as stream:
        stream.write(f"{trainer.epoch+1},{box.calls},{int(box.small)},{int(box.positives)}\n")
    box.calls = box.small = box.positives = 0


def run():
    base.continue_p("narrow", RUN, base.s.OUT, lambda _: base.check("original"), None,
                    hooks={"on_train_start": install, "on_train_epoch_end": record}, loss=LOSS)
    control = json.loads((base.RUN/"original/protocol.json").read_bytes())
    expected = dict(control, loss=LOSS, splits={"narrow": base.s.SPLIT, "dev": list(base.ab.SPLITS["dev"])})
    if expected != json.loads((RUN/"protocol.json").read_bytes()):
        raise ValueError("Changed control parameters")
    models = {"original": base.RUN/"original", "narrow": RUN}
    OUT.mkdir(exist_ok=False)
    base.compare_models(OUT/"focus", models)
    sources.compare_sources(OUT/"sources", base.s.OUT, models)


if __name__ == "__main__":
    run()
