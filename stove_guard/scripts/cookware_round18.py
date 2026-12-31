"""Rehearse R15 cookware with reviewed train-only hard negatives and missed pans."""
import argparse
import csv
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from build_round18 import sources
from mine_round18 import OUT, ROOT, locked
from synthesize_round16 import (DEST, fingerprint, nearest_hashes, phash, read, review,
                                save_sample, sha256, target_rows)
from train_round14 import POT as LEGACY
from train_round15 import BASE, MANIFEST, RUN, sha, verify_inputs
from stove_guard.profiles import POT

TARGET = ROOT / 'data/processed/round18/cookware'
# Existing non-pseudo annotations inspected on a contact sheet.
POS = [5039, 5074, 5149, 5515, 5577, 5766, 5769, 6272, 6279, 6308, 6312,
       6407, 6409, 6427, 6433, 6476, 6595, 6601, 6654, 6690]
NEG = [5303, 5387, 5092, 6202, 2567, 1866, 453, 2173, 1414, 2226, 2080, 809, 1471,
       6209, 5562, 1959, 2212, 1823, 2519, 2031, 1696, 2562, 1307, 1630, 1803, 2369,
       2042, 1688, 6515, 1887, 1559, 1065, 6113, 2418, 2549, 1854]
CHALLENGE = [1874, 2032, 2432, 1953, 2230, 2395, 2014, 2313, 2282, 2329]
TRIAL = 'r18_cookware_42'
LOCK = '45b776e7bc0473d79328bb7e61bac69c54e71b913000ba7998187064d24d0fdf'
OPTIONS = dict(epochs=32, patience=10, batch=10, freeze=10, lr0=.00010, imgsz=640,
               seed=42, device=0, workers=0, amp=False, cache=False, optimizer='AdamW',
               warmup_epochs=1, cos_lr=True, mosaic=0., close_mosaic=0, degrees=4, scale=.25,
               hsv_h=.002, hsv_s=.20, hsv_v=.20, deterministic=True, channels_last=False,
               plots=False, verbose=False)


def config():
    return dict(path=str(TARGET), train='images/train', names=['cookware'],
                val=str(DEST / 'cookware/images/val'))


def build():
    verify_inputs('cookware')
    if TARGET.exists():
        raise FileExistsError(TARGET)
    selected = sources([*POS, *NEG, *CHALLENGE])
    raw = locked(ROOT / 'outputs/round15_prep/manifest.csv', MANIFEST)
    rows = {r['uid']: r for r in csv.DictReader(raw.decode('utf-8-sig').splitlines())
            if r['task'] == 'cookware' and r['split'] == 'train' and r['pseudo'] == '0'}
    with TemporaryDirectory(dir=TARGET.parent) as tmp:
        folder = Path(tmp)
        for kind in ['images', 'labels']:
            shutil.copytree(BASE / 'cookware' / kind / 'train', folder / kind / 'train')
        names = []
        for n in [*POS, *NEG]:
            uid = f'R{n:06}'
            names.append(uid)
            boxes = []
            if n in POS:
                row = rows[uid]
                path = ROOT / row['label']
                locked(path, row['label_sha256'])
                boxes = target_rows(path)
                if not boxes or row['image_sha256'] != selected[uid]['sha']:
                    raise ValueError(uid)
            save_sample(folder, uid, read(ROOT / selected[uid]['path']), boxes)
        review(folder, names, OUT / 'review_pot.jpg', cols=7, w=172, h=117)
        images = sorted((folder / 'images/train').glob('*.jpg'))
        labels = sorted((folder / 'labels/train').glob('*.txt'))
        counts = [len(target_rows(p)) for p in labels]
        hashes = list(map(phash, images))
        if (len(set(map(sha256, images))) != 564 + len(POS) + len(NEG)
                or [p.stem for p in images] != [p.stem for p in labels]):
            raise ValueError('Unexpected training files')
        scores = {}
        for tag, base, split, count in [
            ('validation', DEST / 'cookware', 'val', 29), ('test', DEST / 'cookware', 'test', 31),
            ('old_val', DEST.parent / LEGACY, 'val', 1162),
            ('prior', DEST.parent / LEGACY, 'test', 1232),
            ('challenge', None, None, len(CHALLENGE)),
        ]:
            held = (list((base / 'images' / split).glob('*.*')) if base else
                    [ROOT / selected[f'R{n:06}']['path'] for n in CHALLENGE])
            dist, ids = nearest_hashes(hashes, list(map(phash, held)))
            if len(held) != count or min(dist) <= 8:
                i = dist.index(min(dist))
                raise ValueError((tag, len(held), images[i].name, held[ids[i]].name, min(dist)))
            scores[tag] = min(dist)
        data = dict(images=len(images), positives=sum(bool(c) for c in counts), boxes=sum(counts),
                    min_phash=scores, dataset=fingerprint(folder))
        print(data)
        (folder / 'data.yaml').write_text(yaml.safe_dump(config()), encoding='utf8')
        (folder / 'sources.json').write_text(json.dumps(selected, indent=2), encoding='utf8')
        (OUT / 'pot_data.json').write_text(json.dumps(data, indent=2), encoding='utf8')
        shutil.copytree(folder, TARGET)


def train():
    import torch
    from ultralytics import YOLO

    source = ROOT / POT['r15']
    parent = sha(source.read_bytes())
    expected = json.loads((ROOT / 'docs/evidence/round15/comparison.json').read_bytes())
    if parent != expected['cookware']['best'] or fingerprint(TARGET) != LOCK:
        raise ValueError('Input drift')
    cfg = TARGET / 'data.yaml'
    if yaml.safe_load(cfg.read_bytes()) != config() or (RUN / TRIAL).exists():
        raise ValueError('Check config and trial directory')
    if not torch.cuda.is_available() or shutil.disk_usage(ROOT).free < 8 * 1024**3:
        raise RuntimeError('Check CUDA and disk')
    torch.cuda.reset_peak_memory_stats()
    YOLO(str(source)).train(data=str(cfg), project=str(RUN), name=TRIAL, **OPTIONS)
    with (RUN / TRIAL / 'results.csv').open(encoding='utf-8-sig') as f:
        epochs = list(csv.DictReader(f))
    if fingerprint(TARGET) != LOCK:
        raise ValueError('Dataset drift')
    meta = dict(settings=OPTIONS, dataset=LOCK, parent=parent, epochs=len(epochs),
                seconds=float(epochs[-1]['time']), best=sha((RUN / TRIAL / 'weights/best.pt').read_bytes()),
                peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20))
    (OUT / (TRIAL+'.json')).write_text(json.dumps(meta, indent=2), encoding='utf8')
    print('FINISHED', TRIAL, len(epochs), flush=True)


if __name__ == '__main__':
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['build', 'train'])
    (build if parser.parse_args().action == 'build' else train)()
