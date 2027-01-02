"""Train a complementary open-flame branch on a verified subset of S. Fixed last epoch."""
import shutil
from functools import partial

import yaml

if __package__:
    from . import audit_flame_edges as audit
else:
    import audit_flame_edges as audit

ab, s = audit.ab, audit.s
OUT = ab.ROOT/"outputs/flame_stage7"
DATA = OUT/"open"
RUN = ab.ROOT/"models/runs/flame_open_stage7"
PARAMS = dict(audit.p.burner.PARAMS, epochs=8, patience=8, freeze=10, lr0=.00016,
              warmup_bias_lr=.00016, scale=.30, translate=.10, val=False)


def open_scene(name):
    return name.startswith("bnr__iron_") or s.families.source_key(name).startswith("kitchen_detection_")


def config():
    return dict(s.configuration(), path=DATA.as_posix())


def check(prepare=False):
    s.check()
    if ab.sha(audit.START) != audit.P_HASH:
        raise ValueError("Changed P")
    paths = [p for p in ab.images(s.OUT/"images") if open_scene(p.name)]
    if prepare:
        (DATA/"images").mkdir(parents=True,exist_ok=False)
        (DATA/"labels").mkdir()
        for p in paths:
            dst = DATA/"images"/p.name
            shutil.copyfile(p,dst)
            shutil.copyfile(ab.label(p),ab.label(dst))
        (DATA/"train.yaml").write_text(yaml.safe_dump(config(),allow_unicode=True),encoding="utf8")
    if yaml.safe_load((DATA/"train.yaml").read_bytes()) != config():
        raise ValueError("Changed open-flame configuration")
    for a,b in zip(paths,ab.images(DATA/"images"),strict=True):
        if a.name!=b.name or ab.sha(a)!=ab.sha(b) or ab.sha(ab.label(a))!=ab.sha(ab.label(b)):
            raise ValueError("Changed open-flame subset")
    split = audit.p.focus.manifest(DATA)
    if split[:2] != [773,344]:
        raise ValueError(split)
    return split


def train():
    import torch
    import ultralytics
    split = check(True)
    RUN.mkdir(parents=True,exist_ok=False)
    config_record = dict(start_sha256=audit.P_HASH, parent=s.SPLIT, train=PARAMS,
                         open=split,dev=ab.SPLITS["dev"],val=ab.VAL,torch=torch.__version__,
                         ultralytics=ultralytics.__version__,checkpoint="last")
    ab.save(RUN/"protocol.json",config_record)
    model = ultralytics.YOLO(str(audit.START))
    model.add_callback("on_train_start",partial(ab.verify_training_inputs,train_split=tuple(split)))
    model.train(data=str(DATA/"train.yaml"), project=str(RUN),name="open",**PARAMS)
    path = RUN/"open/weights/last.pt"
    if model.trainer.epoch+1 != PARAMS["epochs"] or model.trainer.last.resolve()!=path or check()!=split:
        raise ValueError("Incomplete trial")
    ab.save(RUN/"completed.json",dict(**config_record,sha256=ab.sha(path)))


if __name__=="__main__":
    train()
