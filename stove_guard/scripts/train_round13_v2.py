"""Train development candidates only. Validation selects the arm, never the test set."""
import argparse
import gc
import json
import os
import shutil

from build_round13_v2 import DEST, ROOT, check_separation, check_v9, read_selection, sha, verify_tree
from stove_guard.profiles import FLAME, POT

RUN = ROOT/'models/runs'
LOCK = '3ce8ba46da3297a51064cf158f1120e700a4db55d242e194826c79d2c5f59182'
START = {'flame': (FLAME['v7'], '35ffed7e43c38e0d2290f339a14cb267e33e92741fca71c963dcba6dd264e159'),
         'cookware': (POT['v2'], 'fa2ef6c5448608b3be9c055ec2ccea22d174e5e2df33dc2fd12f036616ba727e')}
OPTIONS = {
    'stable': dict(freeze=10, lr0=.00012, scale=.22, mosaic=0., close_mosaic=0),
    'scale': dict(freeze=5, lr0=.0002, scale=.42, mosaic=.25, close_mosaic=6),
}


def verify():
    read_selection()
    raw = (DEST/'lock.json').read_bytes()
    if sha(raw) != LOCK:
        raise ValueError('development set changed')
    rows = json.loads(raw)
    verify_tree(DEST, rows)
    check_separation(rows)
    check_v9(rows)
    for f, digest in START.values():
        if sha((ROOT/f).read_bytes()) != digest:
            raise ValueError(f)
    return rows


def run_name(task, arm):
    return f'r13v21_{task}_{arm}'


def train(task, arm):
    import torch
    from ultralytics import YOLO
    name = run_name(task, arm)
    if (RUN/name).exists():
        raise FileExistsError(name)
    if shutil.disk_usage(RUN).free < 11 * 1024**3:
        raise OSError('Check free space')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    print('TRAIN', name, flush=True)
    model = YOLO(str(ROOT/START[task][0]))
    model.train(data=str(DEST/task/'data.yaml'), project=str(RUN), name=name, epochs=24,
                patience=9, imgsz=640, batch=4, workers=0, device=0, cache=False,
                optimizer='AdamW', warmup_epochs=1, seed=42, deterministic=True,
                amp=False, channels_last=False, degrees=4, hsv_h=.004, hsv_s=.32,
                hsv_v=.25, plots=False, verbose=False, **OPTIONS[arm])
    if not (RUN/name/'weights/best.pt').is_file():
        raise ValueError(name)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print('FINISHED', name, flush=True)


if __name__ == '__main__':
    os.environ['YOLO_OFFLINE'] = 'true'
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=START)
    parser.add_argument('--arm', choices=OPTIONS)
    args = parser.parse_args()
    for task in ([args.task] if args.task else START):
        for arm in ([args.arm] if args.arm else OPTIONS):
            verify()
            train(task, arm)
