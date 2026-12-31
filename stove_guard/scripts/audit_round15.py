"""Audit the delivered tree, then quarantine whole families in memory before visual review."""
import csv
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from audit_round13 import path_at, target_rows
from train_round13_v2 import DEST, ROOT, sha, verify

PREP = ROOT / 'outputs/round15_prep'
OUT = ROOT / 'outputs/round15_acceptance'
BASE = DEST.parent / 'round15_v1'
SEALED = ROOT / 'data/external_test/round15'


def read_csv(name):
    with (PREP / name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def read_lines(name):
    with (PREP / name).open(encoding='utf8') as f:
        return list(map(json.loads, f))


def inspect(pair):
    row, item = pair
    uid, task, split = (row[k] for k in ('uid', 'task', 'split'))
    base, sub = (SEALED, '') if split == 'external' else (BASE, split)
    image, label = (ROOT / row[k] for k in ('image', 'label'))
    if (task not in ('flame', 'cookware') or split not in ('train', 'val', 'test', 'external')
            or not re.fullmatch(r'R\d{6}', uid) or image.stem != uid
            or image.parent != base / task / 'images' / sub
            or label != base / task / 'labels' / sub / (uid + '.txt')):
        raise ValueError(row)
    data = image.read_bytes()
    source = path_at(ROOT / 'data/incoming/round15', item['rel'])
    if (sha(data) != row['image_sha256'] or item['sha256'] != row['image_sha256']
            or sha(label.read_bytes()) != row['label_sha256'] or item['source'] != row['source']
            or (not source.samefile(image) and sha(source.read_bytes()) != sha(data))
            or len(target_rows(label)) != int(row['boxes'])):
        raise ValueError(uid)
    pixels = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), 1)
    if pixels is None or pixels.shape[:2] != (item['height'], item['width']):
        return None
    return str(pixels.shape) + sha(pixels.tobytes())


def clusters(inv, groups, pixels, history, splits):
    parent = {u: u for u in inv}

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        x, y = sorted((root(a), root(b)))
        parent[y] = x

    seen = {}
    for u, i in inv.items():
        family = Path(i['rel']).stem.lower().split('.rf.')[0]
        for key in [('raw', i['sha256']), ('family', i['source'], family),
                    ('group', groups.get(u)), ('decoded', pixels.get(u))]:
            if key[-1] is not None:
                union(u, seen.setdefault(key, u))
    uids = [u for u, r in inv.items() if r['decode_ok']]
    hashes = np.array([inv[u]['phash'] for u in uids], dtype=np.uint64)
    old = np.array([h for h in history.values() if h is not None], dtype=np.uint64)
    near_old, cross = set(), []
    for start in range(0, len(uids), 64):
        block = hashes[start:start+64, None]
        distances = np.bitwise_count(block ^ hashes)
        for a, b in zip(*np.where(distances <= 8)):
            if start + a >= b:
                continue
            u, v = uids[start+a], uids[b]
            union(u, v)
            if u in splits and v in splits and splits[u] != splits[v]:
                cross.append([u, v, int(distances[a, b])])
        if old.size:
            near_old.update(uids[start+j] for j in np.where(np.min(np.bitwise_count(block ^ old), axis=1) <= 8)[0])
    forbidden = {root(u) for u, i in inv.items()
                 if i['split_hint'] not in ('train', 'unknown') or not i['decode_ok']
                 or (u in pixels and pixels[u] is None) or splits.get(u, 'train') != 'train'
                 or i['sha256'] in history or u in near_old}
    return {u: root(u) for u in splits if splits[u] == 'train' and root(u) not in forbidden}, cross, near_old


def group_members(groups):
    members = defaultdict(list)
    for u, group in groups.items():
        members[group].append(u)
    return members


def audit():
    reviewed = verify()
    history = {x['sha256']: x['phash'] for x in read_lines('history.jsonl')}
    history.update({x['image_sha']: x['phash'] for x in reviewed})
    inv = {x['uid']: x for x in read_lines('inventory.jsonl')}
    rows = read_csv('manifest.csv')
    paths = {ROOT / r[k] for r in rows for k in ('image', 'label')}
    actual = {p for base in (BASE, SEALED) for task in ('flame', 'cookware')
              for kind in ('images', 'labels') for p in (base / task / kind).rglob('*')
              if p.is_file() and p.suffix != '.cache'}
    if paths != actual or len(paths) != len(rows)*2:
        raise ValueError(list(paths ^ actual)[:3])
    groups, splits, counts, moves, pixels = {}, {}, Counter(), defaultdict(list), {}
    with ThreadPoolExecutor(4) as executor:
        for r, digest in zip(rows, executor.map(inspect, [(r, inv[r['uid']]) for r in rows])):
            u, s = r['uid'], r['split']
            if (groups.setdefault(u, r['group']) != r['group'] or splits.setdefault(u, s) != s
                    or pixels.setdefault(u, digest) != digest or (s != 'train' and int(r['pseudo']))):
                raise ValueError(u)
            orig = inv[u]['split_hint']
            if (orig, s) in [('test', 'train'), ('val', 'train'), ('test', 'val')]:
                moves[orig + '_to_' + s].append(u)
            counts['/'.join([r['task'], s, 'pseudo' if int(r['pseudo']) else 'source',
                             'pos' if int(r['boxes']) else 'neg'])] += 1
    candidates, cross, near = clusters(inv, groups, pixels, history, splits)
    overlap = Counter('/'.join(sorted((splits[u], splits[v]))) for u, v, _ in cross)
    sources = {s: {r['source'] for r in rows if r['split'] == s} for s in ('train', 'external')}
    if any(len({splits[u] for u in members}) != 1 for members in group_members(groups).values()):
        raise ValueError('Original group split conflict')
    summary = dict(cross_pairs_by_split=overlap, shared_external_sources=sorted(set.intersection(*sources.values())),
                   rows=len(rows), uids=len(splits), pixels=len(set(pixels.values()) - {None}),
                   decode_issues=[u for u, v in pixels.items() if v is None],
                   manifest=sha((PREP / 'manifest.csv').read_bytes()), counts=counts,
                   source_moves={k: dict(records=len(v), uids=len(set(v))) for k, v in moves.items()},
                   old_exact=sum(inv[u]['sha256'] in history for u in splits),
                   old_near_uids=len(near.intersection(splits)), cross_phash_pairs=len(cross),
                   missing_license=sum(not r['license'] for r in rows), eligible=len(candidates),
                   eligible_clusters=len(set(candidates.values())))
    return summary, candidates, cross


def handoff(eligible):
    """Keep image-level provenance and task-specific pseudo scores local."""
    inv = {i['uid']: i for i in read_lines('inventory.jsonl')}
    samples = {s['uid']: s for s in read_lines('samples_split.jsonl')}
    sources = {s['source']: s for s in read_csv('dataset_sources.csv')}
    harvest = {s['sha256']: s for s in read_lines('harvest_manifest.jsonl')}
    with (OUT / 'training_review.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['uid', 'task', 'source', 'original_split', 'screen', 'component',
                         'boxes', 'pseudo', 'box_scores', 'best_conf', 'declared_license'])
        for r in read_csv('manifest.csv'):
            if r['split'] != 'train':
                continue
            uid, task = r['uid'], r['task']
            info = samples[uid]['tasks'][task]
            source = harvest.get(r['image_sha256'], sources[r['source']])
            writer.writerow([uid, task, r['source'], inv[uid]['split_hint'],
                             'review' if uid in eligible else 'exclude', eligible.get(uid, ''),
                             r['boxes'], r['pseudo'], json.dumps(info.get('pseudo_conf', [])),
                             info.get('best_conf', ''), source.get('license', '')])


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True, parents=True)
    for name, data in zip(('audit', 'eligible', 'cross'), audit()):
        (OUT / (name + '.json')).write_text(json.dumps(data, indent=2, sort_keys=True), encoding='utf8')
        if name == 'eligible':
            handoff(data)
        if name == 'audit':
            print(data)
