"""Check frozen candidates through the real detector, without editing runtime settings."""
import json
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np

from compare_round13_v2 import (
    CONF, DEST, OUTPUT, ROOT, RUN, START, match_boxes, run_name, sha, summarize,
    target_rows, verify,
)
from stove_guard.detector import DetectorConfig, StoveDetector


def resolve(task, variant):
    if variant == 'baseline':
        return ROOT / START[task][0], CONF[task]
    report = json.loads((OUTPUT / (task + '_balance.json')).read_text(encoding='utf8'))
    choice = report['fixed_threshold' if variant == 'default_threshold' else 'selected']
    alpha = choice['alpha']
    if alpha == 0:
        path = ROOT / START[task][0]
    elif alpha == 1:
        arm = json.loads((OUTPUT / (task + '.json')).read_text(encoding='utf8'))['selected']
        path = RUN / run_name(task, arm) / 'weights/best.pt'
    else:
        path = RUN / run_name(task, 'balance') / f'blend{int(100*alpha)}.pt'
    if sha(path.read_bytes()) != report[variant]['sha256']:
        raise ValueError(path)
    return path, choice['conf']


def run(variant, rows):
    flame, fc = resolve('flame', variant)
    pot, pc = resolve('cookware', variant)
    return run_detector(rows, flame, fc, pot, pc)


def run_detector(rows, flame, fc, pot, pc, size=640, pot_size=640):
    coco = ROOT / 'models/pretrained/yolo11n.pt'
    detector = StoveDetector(DetectorConfig(
        weights=str(flame), cookware_weights=str(pot), coco_model=str(coco),
        device='0', flame_conf=fc, cookware_conf=pc, use_flame_heuristic=False,
        imgsz=size, cookware_imgsz=pot_size,
    ))
    detector.load()
    status = detector.status()
    if (status['mode'] != 'custom' or status['error'] or status['cookware_error']
            or not status['person_backend_loaded'] or not status['cookware_backend_loaded']):
        raise RuntimeError(status)
    results = {}
    scores = {task: [] for task in START}
    for r in rows:
        if r['split'] != 'test':
            continue
        task, uid = r['task'], r['uid']
        if uid not in results:
            raw = (DEST / task / 'images/test' / r['image']).read_bytes()
            frame = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)
            det = detector.detect(frame, float(len(results)))
            if not det.valid or det.pot_present is None:
                raise RuntimeError((uid, det.error))
            results[uid] = det
        det = results[uid]
        truth = [dict(xyxy=[x-w/2, y-h/2, x+w/2, y+h/2])
                 for x, y, w, h in target_rows(DEST / task / 'labels/test' / r['label'])]
        width, height = det.frame_width, det.frame_height
        classes = {'cookware'} if task == 'cookware' else {'flame', 'gas-stove-flame', 'flame-under-pot'}
        boxes = [dict(xyxy=[b.x1/width, b.y1/height, b.x2/width, b.y2/height],
                      confidence=b.confidence) for b in det.boxes if b.label.casefold() in classes]
        scores[task].append(match_boxes(boxes, truth))
    return dict(frames=len(results), person_frames=sum(d.person_present for d in results.values()),
                flame_conf=fc, cookware_conf=pc, flame_sha=sha(flame.read_bytes()),
                cookware_sha=sha(pot.read_bytes()), coco_sha=sha(coco.read_bytes()),
                **{task: summarize(group) for task, group in scores.items()})


def main():
    from compare_blue import EXTRA, HASHES
    from compare_composite import score
    from compare_refinement import compare_flames

    rows = verify()
    report = {}
    for name in ('baseline', 'default_threshold', 'calibrated'):
        report[name] = run(name, rows)
        print(name, report[name], flush=True)
    flame, fc = resolve('flame', 'calibrated')
    clips = compare_flames(Path(tempfile.gettempdir()) / 'sg-videos', [('calibrated', flame)],
                           EXTRA, HASHES, conf=fc)
    photos = score(flame, threshold=fc)
    report['calibrated'].update(video=clips['models']['calibrated']['counts'],
                                photos=photos['counts'],
                                night_fp=sum(n > 0 for n in photos['night_negative_boxes']),
                                night_images=len(photos['night_negative_boxes']))
    (OUTPUT / 'detector.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    os.environ['YOLO_OFFLINE'] = 'true'
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    main()
