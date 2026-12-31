"""Paired exposure versus flame-transfer trials on fixed, reviewed training files."""
import argparse
import csv
import json
import os
import shutil

import yaml

from synthesize_round16 import DATA, DEST, ROOT, OUT, ARMS as FIRST_ARMS, sha, fingerprint, screening
from train_round13_v2 import RUN, verify
from stove_guard.profiles import FLAME

LOCK = '2ab686d6fb85c207aa195492df58ef5c3220f15401a9f10018f1bf00a8c7a148'
SOURCE = ROOT / FLAME['r13']
SEEDS = (42, 73)
ARMS = FIRST_ARMS + ('pot',)
POT_LOCK = '8de73ae4bf2b670d2a10eef83a71896f77eefa094290340a0120251c6a4fd980'
OPTIONS = dict(epochs=50, patience=10, batch=12, freeze=8, lr0=.00013, imgsz=640,
               device=0, workers=0, amp=False, cache=False, optimizer='AdamW',
               warmup_epochs=2, cos_lr=True, mosaic=.10, close_mosaic=4, degrees=4, scale=.32,
               hsv_h=.002, hsv_s=.25, hsv_v=.20, deterministic=True, channels_last=False,
               plots=False, verbose=False)


def name(arm, seed):
    if arm not in ARMS or seed not in SEEDS:
        raise ValueError((arm, seed))
    return f'r16b_flame_{arm}_{seed}'


def check(arm):
    verify()
    raw = (DATA / 'manifest.json').read_bytes()
    if sha(raw) != LOCK:
        raise ValueError('Different inputs. Review all sheets before a new experiment.')
    meta = json.loads(raw)
    folder = DATA / arm
    expected = dict(path=str(folder), train='images/train', names=['flame'],
                    val=str(DEST / 'flame/images/val'))
    if yaml.safe_load((folder / 'data.yaml').read_bytes()) != expected:
        raise ValueError(arm)
    digest = fingerprint(folder)
    if digest != (POT_LOCK if arm == 'pot' else meta['hashes'][arm]):
        raise ValueError('Dataset changed')
    start = sha(SOURCE.read_bytes())
    if start != json.loads((ROOT / 'docs/evidence/round14/ap.json').read_bytes())['flame_r13']['sha256']:
        raise ValueError('Parent changed')
    return digest, start


def train(arm, seed):
    import torch
    from ultralytics import YOLO

    trial = name(arm, seed)
    folder = RUN / trial
    if folder.exists():
        raise FileExistsError(trial)
    digest, start = check(arm)
    screening(arms=[arm])
    if not torch.cuda.is_available() or shutil.disk_usage(ROOT).free < 8.3 * 1024**3:
        raise RuntimeError('Check disk and CUDA')
    torch.cuda.reset_peak_memory_stats()
    model = YOLO(str(SOURCE))
    model.train(data=str(DATA / arm / 'data.yaml'), project=str(RUN), name=trial,
                seed=seed, **OPTIONS)
    if check(arm) != (digest, start):
        raise ValueError('Input drift')
    with (folder / 'results.csv').open(encoding='utf-8-sig') as f:
        epochs = list(csv.DictReader(f))
    meta = dict(arm=arm, seed=seed, settings=OPTIONS, dataset=digest, manifest=LOCK, parent=start,
                epochs=len(epochs), seconds=float(epochs[-1]['time']),
                best=sha((folder / 'weights/best.pt').read_bytes()),
                peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20))
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / (trial + '.json')).write_text(json.dumps(meta, indent=2), encoding='utf8')
    print('FINISHED', trial, len(epochs), flush=True)


if __name__ == '__main__':
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=ARMS)
    parser.add_argument('seed', type=int, choices=SEEDS)
    cli = parser.parse_args()
    train(cli.arm, cli.seed)
