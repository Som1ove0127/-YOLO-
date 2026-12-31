"""Train paired COCO baselines and a low-rate R13 control, one run per process."""
import argparse
import csv
import json
import os
import shutil

import yaml

from build_round18 import TARGET, audit, config
from mine_round18 import OUT, ROOT
from train_round16 import OPTIONS, RUN, SOURCE, check, sha

LOCK = 'adbe9a10930238821a4e48288e81274a5ab0e9ed65e5ff80056683933b5dd04a'
START = {'n': '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1',
         's': '85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5'}
SEEDS = (42, 73)


def settings(arm):
    return dict(OPTIONS, epochs=80, patience=18, batch=8, lr0=.00012 if arm == 'r13' else .0008,
                mosaic=.15, close_mosaic=6)


def name(arm, seed):
    if arm not in (*START, 'r13') or seed not in SEEDS:
        raise ValueError((arm, seed))
    return f'r18_flame_{arm}_{seed}'


def train(arm, seed):
    import torch
    from ultralytics import YOLO

    trial = name(arm, seed)
    folder = RUN / trial
    if folder.exists():
        raise FileExistsError(trial)
    if not torch.cuda.is_available() or shutil.disk_usage(ROOT).free < 8 * 1024**3:
        raise RuntimeError('Check disk and CUDA')
    source = SOURCE if arm == 'r13' else ROOT / f'models/pretrained/yolo11{arm}.pt'
    parent = sha(source.read_bytes())
    if parent != (check('real')[1] if arm == 'r13' else START[arm]):
        raise ValueError('Unexpected starting weights')
    cfg = TARGET / 'data.yaml'
    if yaml.safe_load(cfg.read_bytes()) != config() or audit(TARGET)['dataset'] != LOCK:
        raise ValueError('Training inputs changed')
    torch.cuda.reset_peak_memory_stats()
    YOLO(str(source)).train(data=str(cfg), project=str(RUN), name=trial, seed=seed, **settings(arm))
    if audit(TARGET)['dataset'] != LOCK:
        raise ValueError('Training images changed')
    with (folder / 'results.csv').open(encoding='utf-8-sig') as f:
        epochs = list(csv.DictReader(f))
    meta = dict(arm=arm, seed=seed, settings=settings(arm), dataset=LOCK, parent=parent,
                epochs=len(epochs), seconds=float(epochs[-1]['time']),
                best=sha((folder / 'weights/best.pt').read_bytes()),
                peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20))
    (OUT / (trial + '.json')).write_text(json.dumps(meta, indent=2), encoding='utf8')
    print('FINISHED', trial, len(epochs), flush=True)


if __name__ == '__main__':
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=[*START, 'r13'])
    parser.add_argument('seed', type=int, choices=SEEDS)
    cli = parser.parse_args()
    train(cli.arm, cli.seed)
