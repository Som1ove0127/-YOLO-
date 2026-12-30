"""Build the small reviewed R13 development split from pinned local artifacts."""
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import yaml

from audit_round13 import BASE, OUT, PREP, ROOT, SPLITS, TASKS, path_at, read_csv, target_rows
from screen_round13 import components, nearest

DEST = BASE.parent / 'round13_v2_1'
EVIDENCE = ROOT / 'docs/evidence/round13_v2'
SELECTION = EVIDENCE / 'selection.csv'
SELECTION_SHA = 'c611c05d73d726ae9348c840dbc77d3736b875dfc4c41a9e57ab10c5aa7a7171'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_selection():
    data = SELECTION.read_bytes().replace(b'\r\n', b'\n')
    if sha(data) != SELECTION_SHA:
        raise ValueError('Review list changed')
    return list(csv.DictReader(data.decode().splitlines()))


def reviewed_label(value):
    if value == 'empty':
        return b''
    w, h, x1, y1, x2, y2 = map(int, value.split())
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError(value)
    return (f'0 {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} '
            f'{(x2-x1)/w:.8f} {(y2-y1)/h:.8f}\n').encode()


def protect(split, original, v1, origins, historic=False):
    if v1 and v1 != {split}:
        raise ValueError('v1 split changed')
    if original == 'test' and split != 'test':
        raise ValueError('original test')
    if split == 'train' and (original not in ('train', 'none') or
                             origins.intersection({'val', 'test'})):
        raise ValueError('linked to a holdout')
    if historic and split != 'train':
        raise ValueError('legacy data in new evaluation')


def verify_tree(base, manifest):
    for task in TASKS:
        for split in SPLITS:
            part = [x for x in manifest if x['task'] == task and x['split'] == split]
            if not part or not any(r['boxes'] for r in part) or not any(not r['boxes'] for r in part):
                raise ValueError((task, split, 'missing positives or negatives'))
            for kind, col in [('images','image'), ('labels','label')]:
                folder = base/task/kind/split
                if set(folder.iterdir()) != {folder/x[col] for x in part}:
                    raise ValueError(folder)
                for row in part:
                    item = folder/row[col]
                    if sha(item.read_bytes()) != row[col+'_sha']:
                        raise ValueError(item)
                    if kind == 'labels' and len(target_rows(item)) != row['boxes']:
                        raise ValueError(item)
        cfg = yaml.safe_load((base/task/'data.yaml').read_text(encoding='utf8'))
        if cfg != config(task):
            raise ValueError('dataset configuration changed')


def config(task):
    return dict(path=str(DEST/task), names={0:task}, nc=1, **{s:f'images/{s}' for s in SPLITS})


def check_separation(rows):
    partitions = {}
    for r in rows:
        for col in ('uid','image_sha','pixels','group'):
            key = col, r[col]
            if partitions.setdefault(key, r['split']) != r['split']:
                raise ValueError(('cross partition', key))
    for task in TASKS:
        values = [r['pixels'] for r in rows if r['task']==task]
        if len(values) != len(set(values)):
            raise ValueError('repeated pixels')
    distances = [(x['phash'] ^ y['phash']).bit_count() for i,x in enumerate(rows)
                 for y in rows[:i] if x['split'] != y['split']]
    if min(distances) <= 8:
        raise ValueError('unresolved cross-split pHash')
    return min(distances)


def check_loader(base, rows):
    os.environ['YOLO_OFFLINE'] = 'true'
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    from ultralytics.data.dataset import YOLODataset
    from torch.utils.data import DataLoader, Subset

    counts = {}
    for t in TASKS:
        for s in SPLITS:
            folder = base/t/'images'/s
            ds = YOLODataset(img_path=str(folder), data={**config(t),'path':str(base/t)},
                             imgsz=640, augment=False, cache=False, batch_size=4, task='detect')
            expected = {r['uid']: r['boxes'] for r in rows if r['task']==t and r['split']==s}
            if {Path(r['im_file']).stem:len(r['cls']) for r in ds.labels} != expected:
                raise ValueError((t,s))
            indexes = [i for pos in (True,False) for i in
                       [j for j,r in enumerate(ds.labels) if bool(len(r['cls'])) == pos][:2]]
            batch = next(iter(DataLoader(Subset(ds,indexes), batch_size=4, collate_fn=ds.collate_fn)))
            if tuple(batch['img'].shape) != (4,3,640,640) or len(batch['cls']) < 2:
                raise ValueError('batch mismatch')
            counts[f'{t}/{s}'] = dict(images=len(ds), boxes=sum(expected.values()),
                negative=sum(v==0 for v in expected.values()), batch_shape=list(batch['img'].shape),
                sources=dict(Counter(x['source'] for x in rows if x['task']==t and x['split']==s)))
    return counts


def check_v9(rows):
    """Verify all previous development photos, even those missing from the inventory."""
    from PIL import Image, ImageOps

    intake = ROOT / 'data/incoming'
    records = json.loads((intake / 'harvest_manifest.json').read_text(encoding='utf8'))
    development = json.loads((ROOT / 'docs/evidence/composite_comparison.json').read_text(encoding='utf8'))
    references = []
    for entry in development['intake']:
        if entry['role'] != 'check':
            continue
        path = path_at(intake, records[entry['id']]['file'].replace(chr(92), '/'))
        if sha(path.read_bytes()) != entry['sha256']:
            raise ValueError('V9 reference changed')
        with Image.open(path) as im:
            gray = ImageOps.exif_transpose(im).convert('L').resize((32, 32), Image.Resampling.LANCZOS)
            low = cv2.dct(np.asarray(gray, dtype=np.float32))[:8, :8]
            fingerprint = int.from_bytes(np.packbits(low > np.median(low)).tobytes(), 'big')
        references.append((entry['sha256'], fingerprint))
    hashes = {digest for digest, _ in references}
    if len(hashes) != 18 or any(r['image_sha'] in hashes for r in rows):
        raise ValueError('V9 check list or exact overlap')
    distance = min((r['phash'] ^ h).bit_count() for r in rows for _, h in references)
    if distance <= 8:
        raise ValueError('V9 photo similarity')
    return distance


def build(stage):
    selected = read_selection()
    with (PREP/'inventory.jsonl').open(encoding='utf8') as f:
        inv = {r['uid']: r for r in map(json.loads, f)}
    groups = components(inv, {r['uid']:r['group_id'] for r in read_csv('groups.csv')})
    origin = defaultdict(set)
    for u,r in inv.items():
        origin[groups[u]].add(r['orig_split'])
    parts, v1 = defaultdict(set), {}
    with (OUT/'verified.jsonl').open(encoding='utf8') as f:
        for r in map(json.loads, f):
            parts[groups[r['uid']]].add(r['split'])
            v1[r['task'],r['uid']] = r
    old = [r for r in inv.values() if r['kind'] != 'new']
    new = [inv[r['uid']] for r in selected if inv[r['uid']]['kind']=='new']
    if nearest(new, old) or nearest([inv[r['uid']] for r in selected],
                                   [x for x in old if x['orig_split']!='train']):
        raise ValueError('historical similarity')
    for t in TASKS:
        for s in SPLITS:
            for kind in ('images','labels'):
                (stage/t/kind/s).mkdir(parents=True)
        (stage/t/'data.yaml').write_text(yaml.safe_dump(config(t)),encoding='utf8')
    rows = []
    for sel in selected:
        t, u, s = sel['task'], sel['uid'], sel['split']
        r = inv[u]
        g = groups[u]
        try:
            # Previously unexported TA originals are a separate, test-only camera series.
            prior = parts[g]
            if 'ta-final' in r['source'] and ('flame', u) not in v1 and s == 'test':
                prior = set()
            protect(s, r['orig_split'], prior, origin[g], r['kind']!='new')
        except ValueError as exc:
            raise ValueError((u, g, str(exc))) from exc
        if 'airguardian' in r['source']:
            raise ValueError(u)
        if 'ta-final' in r['source']:
            if s != 'test' or r['orig_split']!='test':
                raise ValueError('ta-final is a held-out series')
            g = 'ta-final-single-series'
        path = path_at(ROOT, r['rel'])
        raw = path.read_bytes()
        image_sha = sha(raw)
        img = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if img is None or img.shape[:2] != (r['height'],r['width']):
            raise ValueError(path)
        if sel['label'] == 'review':
            content = reviewed_label(sel['reference_xyxy'])
            upstream = b''
        else:
            lab = (path_at(BASE, v1[t,u]['new_label']) if sel['label']=='v1'
                   else path_at(ROOT, r['label_rel']))
            content = upstream = lab.read_bytes()
        if image_sha != r['sha256'] or sha(bytes.fromhex(image_sha)+upstream) != sel['signature']:
            raise ValueError(('data changed',u))
        file = stage/t/'images'/s/(u+path.suffix.lower())
        label = stage/t/'labels'/s/(u+'.txt')
        file.write_bytes(raw)
        label.write_bytes(content)
        boxes = target_rows(label)
        if not boxes and (sel['blue_eval']=='1' or
                (t=='flame' and 'gas-stove-safety' in r['source'] and any(x['cls']==1 for x in r['boxes']))):
            raise ValueError(('unsafe empty label',u))
        rows.append(dict(task=t, split=s, uid=u, source=r['source'], original=r['orig_split'],
                         group=g, image=file.name, label=label.name, boxes=len(boxes),
                         image_sha=image_sha, label_sha=sha(content), pixels=sha(img),
                         phash=r['phash'], blue_eval=bool(int(sel['blue_eval']))))
    dist = check_separation(rows)
    v9_distance = check_v9(rows)
    counts = check_loader(stage, rows)
    verify_tree(stage, rows)
    manifest = (json.dumps(rows, sort_keys=True, indent=1)+'\n').encode()
    (stage/'lock.json').write_bytes(manifest)
    summary = dict(scope='reviewed development experiment', selection=SELECTION_SHA,
                   lock_sha=sha(manifest), minimum_cross_phash=dist,
                   historical_references=len(old), v9_check_hashes=18, minimum_v9_phash=v9_distance,
                   unique_uids=len({r['uid'] for r in rows}),
                   new_uids=len({r['uid'] for r in new}), counts=counts)
    (stage/'audit.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    if DEST.exists():
        raise FileExistsError(DEST)
    if shutil.disk_usage(DEST.parent).free < 11 * 1024**3:
        raise OSError('Insufficient space')
    with TemporaryDirectory(dir=DEST.parent) as scratch:
        stage = Path(scratch)/'stage'
        build(stage)
        stage.rename(DEST)
