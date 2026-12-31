"""Prepare isolated, visually reviewed additions and fine-tune development weights."""
import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from audit_round15 import OUT, audit, read_csv, read_lines
from build_round13_v2 import check_v9
from train_round14 import DATA, DEST, ROOT, RUN, check, sha, target_rows
from stove_guard.profiles import FLAME, POT

MANIFEST = 'ff479b73449910536dafd6dc1d4579cf349c65a9e0e8401f845072251f3cfe2f'
BASE = DATA.parent / 'round15_reviewed'
PARENTS = {'flame': ('flame_r13', FLAME['r13']), 'cookware': ('cookware_r14', POT['r14'])}
# Visible flame only. Normalized xyxy. No fire labels inherited from model votes.
FIRE = {
    49: [(.38, .905, .50, .958)], 833: [(.328, .522, .473, .622)],
    112: [(.24, .43, .70, .65)], 263: [(.07, .11, .95, .87)],
    618: [(.196, .50, .49, .78), (.46, .35, .68, .50)],
    619: [(.28, .32, .67, .62)], 752: [(.32, .235, .72, .75)],
    766: [(.245, .33, .84, .77)], 986: [(.526, .845, .65, .91)],
    272: [(.729, .783, .79, .827)], 5726: [(.11, .50, .91, .89)],
    5760: [(.266, .699, .51, .827)], 5823: [(.44, .53, .88, .681)],
}
NO_FIRE = [267, 733, 735, 777, 802, 803, 900, 940, 956, 171, 221]
PANS = [58, 60, 62, 163, 175, 176, 208, 212, 214, 216, 217, 219, 222, 231, 236, 241, 244, 246, 252, 253, 272, 273,
        282, 283, 284, 300, 301, 302, 311, 312, 313, 319, 337, 372, 476, 565, 598, 602, 625, 643, 663, 667, 686, 711, 982, 5726, 5760, 5823,
        6282, 6310, 6350, 6400, 6441, 6499, 6505, 6530, 6578, 6645, 6696, 6700, 6742, 6766]
NO_PAN = [197, 267, 618, 619, 733, 735, 777, 802, 803, 833, 900, 940, 956, 766, 141, 266,
          680, 816, 830, 831, 841, 860, 863, 913, 926, 941, 972, 999, 1007]


def labels(task, number, row):
    if task == 'flame':
        return ''.join(f'0 {(l+r)/2:.6f} {(t+b)/2:.6f} {r-l:.6f} {b-t:.6f}\n'
                       for l, t, r, b in FIRE.get(number, []))
    if number in NO_PAN:
        return ''
    if not row or int(row['boxes']) < 1:
        raise ValueError(number)
    return (ROOT / row['label']).read_text(encoding='utf-8-sig')


def replay(task, inv, rows):
    hist = {r['sha256']: r['phash'] for r in read_lines('history.jsonl')}
    held = {r['uid'] for r in rows if r['split'] != 'train'}
    protected = np.array([i['phash'] for u, i in inv.items() if i['decode_ok'] and
                          (u in held or i['split_hint'] in ('val', 'test'))], dtype=np.uint64)
    for rec in json.loads((DATA / 'manifest.json').read_bytes())['tasks'][task]['records']:
        if task == 'flame' and rec['replay'] and not rec['boxes']:
            continue
        if np.min(np.bitwise_count(np.uint64(hist[rec['image_sha']]) ^ protected)) > 8:
            yield rec


def prepare():
    if BASE.exists():
        raise FileExistsError(BASE)
    summary, eligible, _ = audit()
    if summary['manifest'] != MANIFEST:
        raise ValueError('Review manifest changed')
    rows = read_csv('manifest.csv')
    all_rows = {r['uid']: r for r in rows}
    index = {(r['uid'], r['task']): r for r in rows}
    inv = {r['uid']: r for r in read_lines('inventory.jsonl')}
    sources = {r['source']: r for r in read_csv('dataset_sources.csv')}
    media = {r['sha256']: r for r in read_lines('harvest_manifest.jsonl')}
    result = {}
    with TemporaryDirectory(dir=BASE.parent) as tmp:
        stage = Path(tmp) / 'ready'
        for task, numbers in [('flame', list(FIRE) + NO_FIRE), ('cookware', PANS + NO_PAN)]:
            check(task)
            items = []
            folder = stage / task
            images, labs = folder / 'images/train', folder / 'labels/train'
            images.mkdir(parents=True)
            labs.mkdir(parents=True)
            for rec in replay(task, inv, rows):
                for sub, name in [('images', rec['image']), ('labels', rec['uid'] + '.txt')]:
                    shutil.copyfile(DATA / task / sub / 'train' / name, folder / sub / 'train' / name)
                items.append(dict(rec, origin='r14'))
            used = set()
            for number in numbers:
                uid = f'R{number:06}'
                x = all_rows[uid]
                group = eligible[uid]
                if group in used or x['split'] != 'train':
                    raise ValueError(uid)
                used.add(group)
                row = index.get((uid, task))
                source = media.get(x['image_sha256'], sources[x['source']])
                if not source['license']:
                    raise ValueError(uid)
                im = images / (ROOT / x['image']).name
                lab = labs / (uid + '.txt')
                shutil.copyfile(ROOT / x['image'], im)
                lab.write_text(labels(task, number, row), encoding='utf8', newline='\n')
                items.append(dict(uid=uid, group=group, origin=x['source'], license=source['license'],
                                  page=source.get('page'), artist=source.get('artist'), image=im.name,
                                  image_sha=x['image_sha256'], phash=inv[uid]['phash'],
                                  original_boxes=int(row['boxes']) if row else None,
                                  pseudo=bool(int(row['pseudo'])) if row else None,
                                  boxes=len(target_rows(lab)), label_sha=sha(lab.read_bytes())))
            check_v9([r for r in items if r['origin'] != 'r14'])
            cfg = dict(path=str(BASE / task), train='images/train', names=[task],
                       val=str(DEST / task / 'images/val'))
            (folder / 'data.yaml').write_text(yaml.safe_dump(cfg), encoding='utf8')
            result[task] = items
            print(task, len(items), 'additions', len(used), flush=True)
        (stage / 'records.json').write_bytes(json.dumps(result, sort_keys=True).encode())
        stage.rename(BASE)
    print('lock', sha((BASE / 'records.json').read_bytes()), flush=True)


def verify_inputs(task):
    check(task)
    raw = (BASE / 'records.json').read_bytes()
    if sha(raw) != 'de18bd6b292ccbb5622cfbdb3a71ffaf5a0f9be39487be684a7b3caac9158ed0':
        raise ValueError('View the prepared data and pin the reviewed records digest')
    records = json.loads(raw)[task]
    base = BASE / task
    cfg = dict(path=str(base), train='images/train', names=[task], val=str(DEST / task / 'images/val'))
    if yaml.safe_load((base / 'data.yaml').read_bytes()) != cfg:
        raise ValueError('Unexpected validation data')
    for kind, key in [('images', 'image'), ('labels', 'label')]:
        expected = {r['image'] if kind == 'images' else r['uid'] + '.txt': r[key + '_sha'] for r in records}
        actual = {p.name: sha(p.read_bytes()) for p in (base / kind / 'train').iterdir()}
        if len(expected) != len(records) or actual != expected:
            raise ValueError(kind)
    return sha(raw)


def train(task):
    import torch
    from ultralytics import YOLO

    digest = verify_inputs(task)
    key, path = PARENTS[task]
    parent = ROOT / path
    expected = json.loads((ROOT / 'docs/evidence/round14/ap.json').read_bytes())[key]['sha256']
    if sha(parent.read_bytes()) != expected:
        raise ValueError(key)
    name = 'r15_review_' + task
    if (RUN / name).exists():
        raise FileExistsError(name)
    if not torch.cuda.is_available() or shutil.disk_usage(ROOT).free < 8.2 * 1024**3:
        raise RuntimeError('Check GPU and disk space')
    settings = dict(epochs=24, patience=8, batch=10, freeze=10, lr0=.00010, imgsz=640,
                    seed=42, device=0, workers=0, amp=False, cache=False, optimizer='AdamW',
                    warmup_epochs=1, cos_lr=True, mosaic=0., close_mosaic=0, degrees=4, scale=.25,
                    hsv_h=.002, hsv_s=.20, hsv_v=.20, deterministic=True, channels_last=False,
                    plots=False, verbose=False)
    model = YOLO(str(parent))
    model.train(data=str(BASE / task / 'data.yaml'), project=str(RUN), name=name, **settings)
    best = RUN / name / 'weights/best.pt'
    if verify_inputs(task) != digest:
        raise ValueError('Data drift')
    meta = dict(task=task, dataset=digest, start=expected, settings=settings, best=sha(best.read_bytes()),
                peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20))
    (OUT / (task + '_train.json')).write_text(json.dumps(meta, indent=2), encoding='utf8')


if __name__ == '__main__':
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', *PARENTS])
    action = parser.parse_args().action
    OUT.mkdir(exist_ok=True, parents=True)
    if action == 'prepare':
        prepare()
    else:
        train(action)
