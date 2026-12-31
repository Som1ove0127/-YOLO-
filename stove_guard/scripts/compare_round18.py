"""Freeze the validation decision before scoring the two development holdouts."""
import argparse
import os
import tempfile
from pathlib import Path

import compare_round16 as metrics
from build_round18 import CHALLENGE, TARGET, audit, read, sources
from compare_round14 import load, write
from train_round18 import LOCK, OUT, ROOT, RUN, SEEDS, SOURCE, START, name, settings, sha
from train_round13_v2 import verify
from stove_guard.profiles import POT

REF = 'r13'
VAL = ('validation', 'old_val')


def eligible(record, baseline):
    return all(record[key]['recall'] >= baseline[key]['recall']
               and record[key]['empty_with_fp'] <= baseline[key]['empty_with_fp']
               and record[key]['f1'] >= baseline[key]['f1']
               for key in VAL)


def rank(record):
    a, b = (record[key]['f1'] for key in VAL)
    return 2*a*b/max(a+b, 1e-6), min(a, b), record['validation']['map50']


def select(records):
    ref = records[REF]
    return max((k for k in records if eligible(records[k], ref)), key=lambda k: rank(records[k]))


def read_trial(key):
    if key == REF:
        info = dict(best=load(ROOT / 'docs/evidence/round16/comparison.json')['trials'][REF]['best'])
        path = SOURCE
    else:
        info = load(OUT / (key+'.json'))
        arm, seed = info['arm'], info['seed']
        if (name(arm, seed) != key or info['dataset'] != LOCK or info['settings'] != settings(arm)
                or info['parent'] != START.get(arm, sha(SOURCE.read_bytes()))):
            raise ValueError(key)
        path = RUN / key / 'weights/best.pt'
    if sha(path.read_bytes()) != info['best']:
        raise ValueError(key)
    return path, info


def score(key, path, record, rows, splits):
    for tag, base, split, expected in splits:
        values, blue = metrics.score(tag, base, split, expected, key, path, rows)
        record[tag] = values
        if blue:
            record['blue'] = blue


def validate(keys):
    rows = verify()
    for key in keys:
        path, info = read_trial(key)
        score(key, path, info, rows, metrics.SPLITS[:2])
        write(OUT / (key+'_val.json'), info)


def challenge(path):
    from ultralytics import YOLO
    model = YOLO(str(path))
    totals = []
    for row in sources(CHALLENGE).values():
        pred = model.predict(read(ROOT / row['path']), conf=.45, iou=.50, device=0,
                             imgsz=640, half=False, verbose=False)[0]
        totals.append(len(pred.boxes))
    return dict(images=len(totals), fp=sum(totals), images_with_fp=sum(bool(n) for n in totals))


def compare(keys):
    from compare_blue import EXTRA, HASHES
    from compare_composite import score as photo_score
    from compare_refinement import compare_flames

    rows = verify()
    data = audit(TARGET)
    if data['dataset'] != LOCK:
        raise ValueError('Different training cohort')
    records, paths = {}, {}
    for key in [REF, *keys]:
        path, info = read_trial(key)
        record = load(OUT / (key+'_val.json'))
        if info != {k: v for k, v in record.items() if k not in VAL}:
            raise ValueError(key)
        paths[key], records[key] = path, record
    selected = select(records)
    report = dict(data=data, trials=records, selected=selected, ap=metrics.AP, conf=.45, nms=.50)
    write(OUT / 'decision.json', report)
    print('FROZEN', selected, flush=True)
    for key, path in paths.items():
        score(key, path, records[key], rows, metrics.SPLITS[2:])
        records[key]['challenge'] = challenge(path)
        write(OUT / 'partial.json', report)
    clips = compare_flames(Path(tempfile.gettempdir()) / 'sg-videos', list(paths.items()), EXTRA, HASHES)
    for key, path in paths.items():
        record = records[key]
        record['video'] = clips['models'][key]['counts']
        photos = photo_score(path)
        night = photos['night_negative_boxes']
        record['photos'] = photos['counts']
        record['night'] = dict(images=len(night), images_with_fp=sum(v > 0 for v in night))
        detector = metrics.run_detector(rows, path, .45, ROOT / POT['r15'], .35)
        if any(record['test'][k] != v for k, v in detector['flame'].items()):
            raise ValueError('Detector disagreement')
        record['detector_frames'] = detector['frames']
    write(OUT / 'comparison.json', report)
    print('FINISHED', selected)


if __name__ == '__main__':
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    metrics.OUT = OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['val', 'compare'])
    parser.add_argument('keys', nargs='+', choices=[REF] + [
        name(a, s) for a in (*START, REF) for s in SEEDS])
    args = parser.parse_args()
    if len(set(args.keys)) != len(args.keys) or (args.action == 'compare' and REF in args.keys):
        parser.error('Pass distinct trials. The comparison adds the baseline automatically.')
    (validate if args.action == 'val' else compare)(args.keys)
