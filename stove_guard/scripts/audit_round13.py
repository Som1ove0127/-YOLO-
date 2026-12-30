"""Independent round 13 audit. Read original images and exported labels without writing to either."""
import csv
import hashlib
import json
import math
import platform
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / 'outputs/round13_prep'
BASE = ROOT / 'data/processed/round13_v1'
OUT = ROOT / 'outputs/round13_acceptance'
SPLITS = ('train', 'val', 'test')
TASKS = ('flame', 'cookware')


def read_csv(name):
    with (PREP / name).open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def path_at(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(name)
    if os.name == 'nt' and len(str(path)) >= 240:
        return Path('\\\\?\\' + str(path))
    return path


def family(name):
    return Path(name).stem.casefold().split('.rf.', 1)[0]


def target_rows(path):
    boxes = []
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        cat, *coords = line.split()
        x, y, w, h = map(float, coords)
        if cat != '0' or not all(map(math.isfinite, (x, y, w, h))) or min(w, h) <= 0:
            raise ValueError(path)
        if min(x-w/2, y-h/2, 1-x-w/2, 1-y-h/2) < -1.1e-6:
            raise ValueError(path)
        boxes.append((x, y, w, h))
    return boxes


def inspect(r):
    p = path_at(BASE, r['new_path'])
    lab = path_at(BASE, r['new_label'])
    src = path_at(ROOT / 'data/incoming', Path(r['orig_path']).relative_to('data/incoming'))
    if (p.parent != BASE / r['task'] / 'images' / r['split'] or
            lab.parent != BASE / r['task'] / 'labels' / r['split'] or
            p.stem != r['uid'] or lab.stem != r['uid']):
        raise ValueError(p)
    raw = p.read_bytes()
    buf = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if buf is None or buf.shape[:2] != (int(r['height']), int(r['width'])):
        raise ValueError(p)
    digest = hashlib.sha256(raw).hexdigest()
    linked = p.samefile(src)
    if digest != r['orig_sha256'] or (not linked and digest != hashlib.sha256(src.read_bytes()).hexdigest()):
        raise ValueError(src)
    boxes = target_rows(lab)
    if len(boxes) != int(r['n_boxes']):
        raise ValueError(lab)
    rgb = hashlib.sha256(buf).hexdigest()
    r['pixel'] = rgb
    r['label_sha256'] = hashlib.sha256(lab.read_bytes()).hexdigest()
    r['linked'] = linked
    r['duplicate_boxes'] = len(boxes) - len(set(boxes))
    r['orig_classes'] = []
    if r['orig_label']:
        original = path_at(ROOT / 'data/incoming', Path(r['orig_label']).relative_to('data/incoming'))
        r['orig_label_sha256'] = hashlib.sha256(original.read_bytes()).hexdigest()
        r['orig_classes'] = [int(float(line.split()[0])) for line in original.read_text(
            encoding='utf-8-sig').splitlines() if line.strip()]
    r['original'] = {'valid': 'val'}.get(src.parent.parent.name, src.parent.parent.name)
    if r['original'] != r['orig_split']:
        raise ValueError(src)
    return r


def crossings(rows, key):
    table = defaultdict(set)
    for r in rows:
        table[key(r)].add(r['split'])
    return {k for k, v in table.items() if len(v) > 1}


def summarize(records):
    return dict(rows=len(records), unique_uids=len({r['uid'] for r in records}),
                unique_sha=len({r['orig_sha256'] for r in records}),
                boxes=sum(int(r['n_boxes']) for r in records),
                negative=sum(r['n_boxes']=='0' for r in records),
                original_test=sum(r['original']=='test' for r in records),
                original_val=sum(r['original']=='val' for r in records))


def recover_lock_groups(lock, rows):
    """Reconstruct the original splitter's family merge, including non-exported eligible UIDs."""
    index = {r['uid']: r for r in read_csv('groups.csv')}
    banned = set((PREP/'quarantine_groups.txt').read_text(encoding='utf8').splitlines())
    parent = {}
    stale = set()

    def find(key):
        parent.setdefault(key, key)
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for r in read_csv('image_task_status.csv'):
        u = r['uid']
        item = index[u]
        group = item['group_id']
        if group != r['group_id']:
            stale.add((u, r['task']))
        if (r['tier'] not in lock['tiers'] or r['status'] not in ('positive','negative')
                or u in banned or group in banned):
            continue
        a, b = find(group), find('fam:' + item['source'] + ':' + item['family'])
        parent[max(a,b)] = min(a,b)
    for r in rows:
        r['audit_group'] = index[r['uid']]['group_id']
        r['lock_group'] = find(r['audit_group'])
        if lock['group_split'][r['lock_group']] != r['split']:
            raise ValueError(('locked partition mismatch', r['uid']))
    return stale


def main():
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    rows = list(read_csv('manifest.csv'))
    lock = json.loads((PREP/'split_lock.json').read_text(encoding='utf8'))
    expected = Counter((t,s,u) for s in SPLITS for t in TASKS for u in lock['picked'][s][t])
    if Counter((r['task'], r['split'], r['uid']) for r in rows) != expected:
        raise ValueError('Export differs from lock')
    for t in TASKS:
        cfg = yaml.safe_load((BASE/t/'data.yaml').read_text(encoding='utf8'))
        if Path(cfg['path']) != BASE/t or cfg['names'] != {0:t}:
            raise ValueError(t)
        for s in SPLITS:
            for kind, col in [('images','new_path'),('labels','new_label')]:
                files = set((BASE/t/kind/s).iterdir())
                if files != {BASE/r[col] for r in rows if r['task']==t and r['split']==s}:
                    raise ValueError((kind,t,s))
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(inspect, rows))
    print('Decoded and verified', len(rows), flush=True)
    stale = recover_lock_groups(lock, rows)
    mapping = defaultdict(set)
    for m in read_csv('class_map.csv'):
        if m['mapped_task'] in TASKS:
            mapping[m['source'], m['mapped_task']].add(int(m['class_id']))
    for r in rows:
        expected_count = sum(c in mapping[r['source'],r['task']] for c in r['orig_classes'])
        if expected_count != int(r['n_boxes']):
            raise ValueError(('source class count', r['uid']))
    quarantine = {r['uid'] for r in read_csv('quarantine.csv')}
    black = {r['uid'] for r in read_csv('review/black_box_list.csv')}
    old_seen = {r['uid_new'] for r in read_csv('old_train_whitelist.csv')}
    old_held = {r['uid_new'] for r in read_csv('old_valtest_hits.csv')}
    seen, held = set(), set()
    catalog = {}
    with (PREP/'inventory.jsonl').open(encoding='utf8') as f:
        for line in f:
            item = json.loads(line)
            if item['kind'] == 'old':
                (seen if item['orig_split']=='train' else held).add(item['sha256'])
            catalog[item['uid']] = item['phash']
    keys = lambda r: (r['source'],family(r['orig_path']))
    cross = crossings(rows,keys)
    report = dict(python=platform.python_version(), manifest_sha256=hashlib.sha256(
        (PREP/'manifest.csv').read_bytes()).hexdigest(), exported=summarize(rows),
        hard_links=sum(r['linked'] for r in rows), empty_group_ids=sum(not r['group_id'] for r in rows),
        stale_status_rows=sum((r['uid'],r['task']) in stale for r in rows),
        recovered_lock_groups=len({r['lock_group'] for r in rows}),
        source_count_matches=len(rows),
        duplicate_boxes=sum(r['duplicate_boxes'] for r in rows),
        split={t:{s:summarize([r for r in rows if r['task']==t and r['split']==s])
                  for s in SPLITS} for t in TASKS},
        cross_family_by_source=dict(Counter(k[0] for k in cross)),
        cross_family_touch_train=len(cross & {keys(r) for r in rows if r['split']=='train'}),
        across={k:len(crossings(rows,fn)) for k,fn in [
            ('sha',lambda r:r['orig_sha256']),('pixels',lambda r:r['pixel']),
            ('group',lambda r:r['audit_group']), ('lock_group',lambda r:r['lock_group']),('uid',lambda r:r['uid'])]},
        overlaps_old_held=sum(r['uid'] in old_held for r in rows),
        exact_old_held=sum(r['orig_sha256'] in held for r in rows),
        exact_old_train_in_eval=sum(r['split']!='train' and r['orig_sha256'] in seen for r in rows),
        old_train_candidates_in_eval=sum(r['split']!='train' and r['uid'] in old_seen for r in rows),
        quarantine_exported=sorted({r['uid'] for r in rows if r['uid'] in quarantine}),
        dark_uids=sorted(black), tasks={})
    for task in TASKS:
        rr = [r for r in rows if r['task']==task]
        report['tasks'][task]={}
        for source in sorted({r['source'] for r in rr}):
            items = [r for r in rr if r['source']==source]
            bysplit = {s:summarize([r for r in items if r['split']==s]) for s in SPLITS}
            report['tasks'][task][source]=dict(splits=bysplit,
                eval_families=len({keys(r) for r in items if r['split']!='train'}),
                source_classes=dict(Counter(c for r in items for c in r['orig_classes'])),
                ta_blue={s:sum(r['orig_classes'].count(0) for r in items if r['split']==s)
                         for s in SPLITS} if 'ta-final' in source else None)
    gas = [r for r in rows if 'gas-stove-safety' in r['source'] and r['n_boxes']=='0']
    report['on_as_negative']=[r['uid'] for r in gas if 1 in r['orig_classes']]
    report['orig_test_backflow_uids']=len({r['uid'] for r in rows if r['original']=='test' and r['split']=='train'})
    for r in rows:
        r.update(family=keys(r)[1], cross_family=keys(r) in cross,
                 quarantine=r['uid'] in quarantine, dark=r['uid'] in black, phash=catalog[r['uid']],
                 old_candidate=r['uid'] in old_seen or r['uid'] in old_held)
    (OUT/'verified.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
    (OUT/'audit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print({k:v for k,v in report.items() if k not in ('tasks','split','dark_uids')},flush=True)


if __name__ == '__main__':
    main()
