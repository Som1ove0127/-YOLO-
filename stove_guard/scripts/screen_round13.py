"""Produce a non-destructive review queue for round13_v1. Never release data for training."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict

import numpy as np

from audit_round13 import OUT, PREP, SPLITS, TASKS, family, read_csv


def components(items, groups):
    """Retain prior links, and join source families and exact copies through unexported members too."""
    parent = {}
    anchors = {}

    def find(u):
        while u != parent[u]:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    for uid, r in items.items():
        parent[uid] = uid
        if not groups[uid] or not r['sha256']:
            raise ValueError(uid)
        for key in [('group', groups[uid]), ('sha', r['sha256']),
                    ('family', r['source'], family(r['name']))]:
            a, b = find(uid), find(anchors.setdefault(key, uid))
            parent[max(a, b)] = min(a, b)
    return {u: find(u) for u in parent}


def series(r):
    # Broad review hints only. A common date alone does not establish camera identity.
    s = r['source']
    prefixes = {
        'ta-final-uwlvb': ('vers-dark-', 'vers-light-', '20260224_'),
        'stove-fire-detection': ('20230701_',),
        'kitchen-safety-w3pai': ('pxl_20240902_', '20240902_', 'snapshot-'),
        'fyp-human_hand_fire_pot-online_1': ('custom_',),
        'stove-with-fire': ('img_',),
    }
    for suffix, candidates in prefixes.items():
        if s.endswith('__' + suffix):
            for prefix in candidates:
                if r['family'].startswith(prefix):
                    return s, prefix
    return None


def nearest(records, references):
    """Report only a nearest candidate within eight bits, never infer identity from distance."""
    if not references:
        return {}
    ref = np.array([r['phash'] for r in references], dtype=np.uint64)
    hits = {}
    for i in range(0, len(records), 64):
        block = records[i:i+64]
        query = np.array([r['phash'] for r in block], dtype=np.uint64)
        dist = np.bitwise_count(query[:, None] ^ ref[None, :])
        for r, line in zip(block, dist):
            j = int(line.argmin())
            if line[j] <= 8:
                hits[r['uid']] = f"{references[j]['uid']}:{line[j]}"
    return hits


def protected(r, origins, partitions):
    flags = []
    if r['split'] == 'train':
        if r['original'] == 'test':
            flags.append('original_test')
        if 'test' in origins:
            flags.append('test_link')
        if 'val' in origins:
            flags.append('val_link')
    if len(partitions) > 1:
        flags.append('split_link')
    return flags


def source_flags(r):
    s = r['source']
    flags = []
    if 'airguardian' in s:
        flags.append('license_and_flame_semantics')
    if 'gas-stove-safety' in s:
        flags.append('state_only')
        if 1 in r['orig_classes'] and r['n_boxes'] == '0':
            flags.append('on_as_negative')
    if 'stove-with-fire' in s:
        flags.append('whole_stove_box_review')
    if 'w3pai' in s:
        flags.append('gray_auxiliary')
    if r['dark']:
        flags.append('dark')
    if r['quarantine']:
        flags.append('listed_for_quarantine')
    return flags


def conflicts(rows):
    pixels = defaultdict(list)
    for r in rows:
        pixels[r['task'], r['pixel']].append(r)
    return {k: v for k, v in pixels.items() if len({r['label_sha256'] for r in v}) > 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-release', action='store_true',
                        help='Exit 2 if this review has no approved training release.')
    args = parser.parse_args()
    rows = [json.loads(x) for x in (OUT/'verified.jsonl').read_text(encoding='utf8').splitlines()]
    audit = json.loads((OUT/'audit.json').read_text(encoding='utf8'))
    manifest = list(read_csv('manifest.csv'))
    if (audit['manifest_sha256'] != hashlib.sha256((PREP/'manifest.csv').read_bytes()).hexdigest()
            or manifest != [{k: r[k] for k in manifest[0]} for r in rows]):
        raise ValueError('Refresh the file audit before screening')
    items = {}
    with (PREP/'inventory.jsonl').open(encoding='utf8') as f:
        for line in f:
            rec = json.loads(line)
            items[rec['uid']] = {k:rec[k] for k in
                ('uid','kind','source','name','sha256','orig_split','phash')}
    group = components(items, {r['uid']:r['group_id'] for r in read_csv('groups.csv')})
    origins, partitions, sessions = defaultdict(set), defaultdict(set), defaultdict(set)
    for u, rec in items.items():
        origins[group[u]].add(rec['orig_split'])
    for r in rows:
        u = r['uid']
        if items[u]['sha256'] != r['orig_sha256'] or family(items[u]['name']) != r['family']:
            raise ValueError(u)
        partitions[group[u]].add(r['split'])
        if series(r):
            sessions[series(r)].add(r['split'])
    unique = list({r['uid']:r for r in rows}.values())
    previous = [r for r in items.values() if r['kind'] in ('old','raw')]
    old_eval = nearest(unique, [r for r in previous if r['orig_split'] != 'train'])
    old_train = nearest(unique, [r for r in previous if r['orig_split'] == 'train'])
    cross = {}
    for s in SPLITS:
        cross.update(nearest([r for r in unique if r['split'] == s],
                             [r for r in unique if r['split'] != s]))
    mismatches = conflicts(rows)
    report = dict(dataset='round13_v1', release='blocked', approved=0,
                  manifest_sha256=audit['manifest_sha256'], inventory_count=len(items),
                  historical_references=len(previous), conflicts={}, queues={},
                  mixed_partitions=sum(len(v)>1 for v in partitions.values()))
    for task in TASKS:
        sets = [v for (t,_),v in mismatches.items() if t == task]
        report['conflicts'][task] = dict(groups=len(sets), rows=sum(map(len, sets)),
            differing_counts=sum(len({x['n_boxes'] for x in v}) > 1 for v in sets),
            opposite_labels_by_split=dict(Counter(v[0]['split'] for v in sets
                if any(x['n_boxes']=='0' for x in v) and any(x['n_boxes']!='0' for x in v))))
    decisions = []
    used = set()
    for r in sorted(rows, key=lambda x:(x['task'], x['uid'])):
        u, t, s = r['uid'], r['task'], r['split']
        g = group[u]
        reasons = source_flags(r) + protected(r, origins[g], partitions[g])
        if r['cross_family']:
            reasons.append('cross_family')
        if len(sessions.get(series(r), set())) > 1:
            reasons.append('series_review')
        key = t, r['pixel']
        if key in mismatches:
            reasons.append('different_labels')
        elif key in used:
            reasons.append('repeat_copy')
        used.add(key)
        for flag, pairs in [('historic_eval', old_eval), ('historic_train', old_train),
                            ('other_split', cross)]:
            if u in pairs:
                reasons.append(flag + '_candidate')
        if r['old_candidate'] and s != 'train':
            reasons.append('prior_overlap_review')
        queue = 'hold' if reasons else ('review_train' if s == 'train' else 'review_eval')
        decisions.append(dict(uid=u, task=t, source=r['source'], orig_split=r['original'],
            v1_split=s, prep_group=r['audit_group'], v1_group=r['lock_group'],
            review_group=g, pixel=r['pixel'], orig_label_sha256=r.get('orig_label_sha256', ''),
            label_sha256=r['label_sha256'], boxes=r['n_boxes'], queue=queue,
            reasons='|'.join(reasons), historic_eval=old_eval.get(u, ''),
            historic_train=old_train.get(u, ''), other_split=cross.get(u, '')))
    with (OUT/'decisions.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(decisions[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(decisions)
    for task in TASKS:
        dd = [r for r in decisions if r['task'] == task]
        report['queues'][task] = dict(counts=dict(Counter(r['queue'] for r in dd)),
            flags=dict(Counter(flag for r in dd for flag in r['reasons'].split('|') if flag)),
            review_sources=dict(Counter(r['source'] for r in dd if r['queue']=='review_train')))
    report['decisions_sha256'] = hashlib.sha256((OUT/'decisions.csv').read_bytes()).hexdigest()
    (OUT/'screen.json').write_text(json.dumps(report, indent=2)+'\n',encoding='utf8')
    print(json.dumps(report, indent=2))
    if args.require_release and report['release'] != 'approved':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
