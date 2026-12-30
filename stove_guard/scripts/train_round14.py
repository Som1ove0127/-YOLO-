"""Replay a disjoint subset of prior training data. Never write into earlier datasets."""
import argparse
import gc
import json
import os
import random
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from audit_round13 import PREP, path_at, target_rows
from build_round13_v2 import check_v9
from screen_round13 import nearest
from train_round13_v2 import DEST, LOCK, ROOT, RUN, START, sha, verify

EXPECTED = '4b0ec13360b023aec8cffa2c8ddc9d21937729ca6a8156de12005fd51d463f20'
DATA = DEST.parent / 'round14'
OUT = ROOT / 'outputs/round14'
POT = 'kitchen_safety_pot_v2_grouped'
SOURCES = {'flame': 'flame_v7', 'cookware': POT}
SETTINGS = {
    'flame': dict(imgsz=832, batch=8, freeze=5, lr0=.00022, mosaic=.15, scale=.33),
    'cookware': dict(imgsz=640, batch=12, freeze=5, lr0=.00018, mosaic=.25, scale=.38),
}


def name(task):
    return 'r14_mix_' + task


def replay(task, old, reviewed):
    held = [x for x in old if x['orig_split'] != 'train']
    held.extend(x for x in reviewed if x['split'] != 'train')
    pool = [x for x in old if x['source'] == SOURCES[task] and x['orig_split'] == 'train']
    exclude = nearest(pool, held)
    used = {r['image_sha'] for r in reviewed} | {r['sha256'] for r in old if r['orig_split'] != 'train'}
    if task == 'cookware':
        manifest = DEST.parent / POT / 'preparation_manifest.json'
        items = json.loads(manifest.read_text(encoding='utf8'))['items']
        forbidden = {x['group'] for x in items if x['split'] != 'train'}
        allowed = {Path(x['output_image']).name: x['source_sha256'] for x in items
                   if x['split'] == x['source_split'] == 'train' and x['group'] not in forbidden}
    picked = []
    for r in sorted(pool, key=lambda x: x['uid']):
        if r['uid'] in exclude or r['sha256'] in used:
            continue
        if task == 'cookware' and allowed.get(r['name']) != r['sha256']:
            continue
        used.add(r['sha256'])
        picked.append(r)
    if task == 'cookware':
        rng = random.Random(42)
        picked = (rng.sample([x for x in picked if x['n_boxes']], 240)
                  + rng.sample([x for x in picked if not x['n_boxes']], 96))
    if not picked:
        raise ValueError('No suitable replay images')
    return picked


def prepare():
    reviewed = verify()
    with (PREP / 'inventory.jsonl').open(encoding='utf8') as stream:
        old = [r for r in map(json.loads, stream) if r['kind'] == 'old']
    if DATA.exists():
        raise FileExistsError(DATA)
    with TemporaryDirectory(dir=DEST.parent) as folder:
        stage = Path(folder) / 'stage'
        manifest = dict(lock=LOCK, tasks={})
        for task in SETTINGS:
            base = stage / task
            for sub in ('images/train', 'labels/train'):
                (base / sub).mkdir(parents=True)
            train = [x for x in reviewed if x['task'] == task and x['split'] == 'train']
            additions = replay(task, old, reviewed)
            distance = check_v9([dict(image_sha=x['sha256'], phash=x['phash']) for x in additions])
            records = []
            for r in train + additions:
                if 'image_sha' in r:
                    im = DEST / task / 'images/train' / r['image']
                    lab = DEST / task / 'labels/train' / r['label']
                    digest = r['image_sha']
                else:
                    im, lab = (path_at(ROOT, r[k]) for k in ('rel', 'label_rel'))
                    digest = r['sha256']
                boxes = target_rows(lab)
                expected = r['boxes'] if 'image_sha' in r else r['n_boxes']
                if sha(im.read_bytes()) != digest or len(boxes) != expected:
                    raise ValueError(im)
                uid = r['uid']
                file = uid + im.suffix.lower()
                shutil.copyfile(im, base / 'images/train' / file)
                shutil.copyfile(lab, base / 'labels/train' / (uid + '.txt'))
                records.append(dict(uid=uid, image=file, image_sha=digest, label_sha=sha(lab.read_bytes()),
                                    boxes=len(boxes), replay='image_sha' not in r))
            cfg = dict(path=str(DATA / task), train='images/train', names=[task],
                       val=str(DEST / task / 'images/val'))
            (base / 'data.yaml').write_text(yaml.safe_dump(cfg), encoding='utf8')
            summary = dict(original=len(train), replay=len(additions), total=len(records),
                           boxes=sum(x['boxes'] for x in records), negatives=sum(not x['boxes'] for x in records),
                           min_v9_replay_phash=distance)
            print(task, summary, flush=True)
            manifest['tasks'][task] = dict(summary=summary, records=records)
        (stage / 'manifest.json').write_bytes(json.dumps(manifest, sort_keys=True).encode())
        stage.rename(DATA)


def check(task):
    verify()
    raw = (DATA / 'manifest.json').read_bytes()
    manifest = json.loads(raw)
    if sha(raw) != EXPECTED or manifest['lock'] != LOCK:
        raise ValueError('Unexpected R13 lock')
    base = DATA / task
    cfg = yaml.safe_load((base / 'data.yaml').read_text(encoding='utf8'))
    if cfg != dict(path=str(base), train='images/train', names=[task], val=str(DEST / task / 'images/val')):
        raise ValueError(cfg)
    rows = manifest['tasks'][task]['records']
    if len({r['image_sha'] for r in rows}) != len(rows):
        raise ValueError('duplicate training image')
    for kind, key in [('images', 'image'), ('labels', 'label')]:
        sub = base / kind / 'train'
        expected = {r['image'] if kind == 'images' else r['uid'] + '.txt': r[key + '_sha'] for r in rows}
        if {p.name: sha(p.read_bytes()) for p in sub.iterdir()} != expected:
            raise ValueError(sub)
    return sha(raw)


def train(task):
    import torch
    from ultralytics import YOLO

    digest = check(task)
    if (RUN / name(task)).exists():
        raise FileExistsError(name(task))
    if not torch.cuda.is_available() or shutil.disk_usage(ROOT).free < 5 * 1024**3:
        raise RuntimeError('Check CUDA and available disk space')
    torch.cuda.reset_peak_memory_stats()
    model = YOLO(str(ROOT / START[task][0]))
    print('START', task, digest, flush=True)
    model.train(data=str(DATA / task / 'data.yaml'), project=str(RUN), name=name(task),
                epochs=40, patience=10, seed=42, device=0, workers=0, amp=False, cache=False,
                optimizer='AdamW', warmup_epochs=2, cos_lr=True, close_mosaic=5, degrees=5,
                hsv_h=.004, hsv_s=.3, hsv_v=.3, deterministic=True, channels_last=False,
                plots=False, verbose=False, **SETTINGS[task])
    best = RUN / name(task) / 'weights/best.pt'
    meta = dict(manifest=digest, task=task, start=START[task][1], best=sha(best.read_bytes()),
                peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20), settings=SETTINGS[task])
    (OUT / (task + '_train.json')).write_text(json.dumps(meta, indent=2), encoding='utf8')
    print('DONE', meta, flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == '__main__':
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'both', *SETTINGS])
    action = parser.parse_args().action
    OUT.mkdir(exist_ok=True, parents=True)
    if action == 'prepare':
        prepare()
    else:
        for task in SETTINGS if action == 'both' else [action]:
            train(task)
