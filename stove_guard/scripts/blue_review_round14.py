"""Explore a blue-pixel check on low-confidence detector boxes. Offline diagnosis only."""
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np

from audit_round13 import target_rows
from compare_round14 import DEST, ROOT, OUT, load, write, paths
from compare_round13_v2 import match_boxes, summarize


def fraction(frame, box):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    patch = frame[max(0, int(y1*h)):min(h, int(y2*h)), max(0, int(x1*w)):min(w, int(x2*w))]
    if not patch.size:
        return 0.
    mask = cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV), (90, 70, 55), (135, 255, 255))
    return float(np.count_nonzero(mask) / mask.size)


def boxes(model, frame):
    result = model.predict(frame, imgsz=640, conf=.15, device=0, iou=.7, verbose=False)[0]
    return [dict(xyxy=b, confidence=c, fraction=fraction(frame, b))
            for b, c in zip(result.boxes.xyxyn.tolist(), result.boxes.conf.tolist(), strict=True)]


def retain(pred, low, ratio):
    return [p for p in pred if p['confidence'] >= .45 or
            (p['confidence'] >= low and p['fraction'] >= ratio)]


def image(path):
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)


def infer(model, base, split):
    rows = []
    for path in sorted((base / 'images' / split).glob('*.*')):
        truth = [dict(xyxy=[x-w/2, y-h/2, x+w/2, y+h/2])
                 for x, y, w, h in target_rows(base / 'labels' / split / (path.stem + '.txt'))]
        rows.append((path.stem, boxes(model, image(path)), truth))
    return rows


def metrics(rows, params):
    return summarize([match_boxes(retain(pred, **params), truth) for _, pred, truth in rows])


def diagnostics(model, params):
    from compare_blue import EXTRA, HASHES
    from compare_composite import BOXES, inbox, photo
    from compare_refinement import REGIONS, sha256

    videos = Path(tempfile.gettempdir()) / 'sg-videos'
    reference = load(ROOT / 'docs/evidence/local_video_review.json')['inference']
    hits = {}
    for name, frames in {**REGIONS, **EXTRA}.items():
        path = videos / (name + '.mp4')
        if sha256(path) != (HASHES.get(name) or reference[name + '_recognition']['video_sha256']):
            raise ValueError(name)
        cap = cv2.VideoCapture(str(path))
        try:
            for sec, label, roi in frames:
                cap.set(1, round(sec * cap.get(5)))
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(name)
                kept = retain(boxes(model, frame), **params)
                hit = any(roi[0] <= 192*(x+r) <= roi[2] and roi[1] <= 108*(y+b) <= roi[3]
                          for x, y, r, b in (p['xyxy'] for p in kept)) if roi else bool(kept)
                total = hits.setdefault(label, [0, 0])
                total[0] += int(hit)
                total[1] += 1
        finally:
            cap.release()
    items = inbox()
    photos = [(i, boxes(model, image(photo(items[i]))),
               [dict(xyxy=[box[0]/240, box[1]/135, box[2]/240, box[3]/135])] if box else [])
              for i, box in BOXES.items()]
    night = load(ROOT / 'docs/evidence/night_negatives.json')
    return dict(video=hits, photos=metrics(photos, params), night_images=len(night),
                night_fp=sum(bool(retain(boxes(model, image(ROOT / p)), **params)) for p in night))


def run():
    from ultralytics import YOLO

    model = YOLO(str(paths('flame')['r13']))
    legacy = DEST.parent / 'flame_commons_12'
    new, prior = [infer(model, base, 'val') for base in (DEST / 'flame', legacy)]
    grid = []
    for low in (.45, .30, .20, .15):
        for ratio in (.10, .05, .02):
            params = dict(low=low, ratio=ratio)
            grid.append(dict(params=params, new=metrics(new, params), prior=metrics(prior, params)))
    base = grid[0]
    allowed = [r for r in grid if all(r[k]['empty_with_fp'] <= base[k]['empty_with_fp']
               and r[k]['f1'] >= base[k]['f1'] for k in ('new', 'prior'))]
    choice = max(allowed, key=lambda r: (r['new']['f1'] + r['prior']['f1'], r['params']['low'],
                                         r['params']['ratio']))
    write(OUT / 'review_selection.json', dict(grid=grid, choice=choice))
    info = {r['uid']: r for r in load(DEST / 'lock.json') if r['task'] == 'flame'}
    new, prior = [infer(model, base, 'test') for base in (DEST / 'flame', legacy)]
    p = choice['params']
    result = dict(new=metrics(new, p), prior=metrics(prior, p),
                  blue=metrics([r for r in new if info[r[0]]['blue_eval']], p),
                  ta=metrics([r for r in new if info[r[0]]['group']=='ta-final-single-series'], p),
                  **diagnostics(model, p))
    write(OUT / 'review_test.json', result)
    print(choice, result)


if __name__ == '__main__':
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    run()
