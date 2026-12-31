"""Exploratory blue-flame rescue after the single-model review. Never replace a primary hit."""
import argparse
import os

import cv2
import numpy as np

import check_round17_frames as nist
from build_round18 import CHALLENGE, SPLITS, read, sources
from synthesize_round16 import target_rows
from compare_round14 import counts, load, write, verify
from compare_round15 import blue_cases
from compare_round18 import REF, OUT, ROOT, read_trial
from stove_guard.detector import _YoloBackend
from stove_guard.detection_evaluation import iou

CONF = .45


def visible_blue(frame, coords):
    l, t, r, b = map(int, coords)
    patch = frame[max(0, t):b, max(0, l):r]
    if not patch.size:
        return False
    mask = cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV), (90, 70, 55), (135, 255, 255))
    return np.count_nonzero(mask) >= .10 * mask.size


def rescue(frame, primary, helper, confirm=None):
    hits = primary.predict(frame, CONF)
    if hits:
        return hits, False
    extra = [p for p in helper.predict(frame, CONF) if p[1] >= CONF and visible_blue(frame, p[2])]
    if extra and confirm is not None:
        matches = confirm.predict(frame, CONF)
        extra = [hit for hit in extra if any(other[1] >= CONF and iou(hit[2], other[2]) >= .5
                                            for other in matches)]
    return extra, True


def sample(frame, models):
    hits, queried = rescue(frame, *models)
    h, w = frame.shape[:2]
    boxes = [dict(confidence=conf, xyxy=[x/w, y/h, r/w, b/h]) for _, conf, (x, y, r, b) in hits]
    return boxes, queried


def main(agreement):
    rows = verify()
    primary, helper = REF, load(OUT / 'decision.json')['selected']
    if primary == helper:
        raise ValueError('No new validation candidate')
    keys = [primary, helper]
    if agreement:
        if helper != 'r18_flame_n_42':
            raise ValueError('Expected the frozen YOLO11n run')
        keys.append('r18_flame_s_42')
    models = [_YoloBackend(str(read_trial(key)[0]), 640, '0', iou=.5) for key in keys]
    result = dict(primary=primary, helper=helper, threshold=CONF, min_blue=.10,
                  confirmation=keys[2] if agreement else None)
    for tag, base, split, expected in SPLITS:
        cases = []
        queries = 0
        for path in sorted((base / 'images' / split).glob('*.*')):
            ps, queried = sample(read(path), models)
            queries += queried
            truth = target_rows(base / 'labels' / split / (path.stem+'.txt'))
            cases.append((ps, [dict(xyxy=[x-w/2, y-h/2, x+w/2, y+h/2]) for x,y,w,h in truth]))
        if len(cases) != expected:
            raise ValueError(tag)
        result[tag] = dict(counts(cases, CONF), queries=queries)
        if tag == 'test':
            result['blue'] = blue_cases(rows, cases)
            del result['blue']['misses']  # No weak proposals below CONF were collected.
    for tag, files in [('night', load(ROOT / 'docs/evidence/night_negatives.json')),
                       ('challenge', [r['path'] for r in sources(CHALLENGE).values()])]:
        fps = [len(sample(read(ROOT / path), models)[0]) for path in files]
        result[tag] = dict(images=len(files), images_with_fp=sum(bool(n) for n in fps))
    if nist.sha256(nist.VIDEO) != nist.DIGEST:
        raise ValueError('Unexpected video')
    counts_by_clip = {k: [0, 0] for k in nist.STARTS}
    l, t, r, b = nist.ROI
    for tag, _, frame in nist.sample():
        boxes, _ = sample(frame, models)
        counts_by_clip[tag][0] += int(any(l <= (x+right)/2 <= r and t <= (y+bottom)/2 <= b
                                          for x, y, right, bottom in [p['xyxy'] for p in boxes]))
        counts_by_clip[tag][1] += 1
    result['nist'] = counts_by_clip
    write(OUT / ('consensus.json' if agreement else 'fusion.json'), result)
    print(result)


if __name__ == '__main__':
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agreement', action='store_true')
    main(parser.parse_args().agreement)
