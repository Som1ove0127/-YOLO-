"""Measure the deployed two-stage detector at its operating point. No combined AP."""
import os
from pathlib import Path
import tempfile

import cv2

import check_round17_frames as nist
from build_round18 import SPLITS, CHALLENGE, read, sources
from compare_blue import EXTRA, HASHES
from compare_refinement import REGIONS
from compare_round14 import load, write, counts
from compare_round18 import ROOT, OUT, read_trial
from synthesize_round16 import target_rows
from stove_guard.dataset_integrity import sha256
from stove_guard.detector import DetectorConfig, StoveDetector
from stove_guard.profiles import r18s_input_size


def recorded_frames():
    metadata = load(ROOT / 'docs/evidence/local_video_review.json')['inference']
    for name, samples in {**REGIONS, **EXTRA}.items():
        path = Path(tempfile.gettempdir()) / 'sg-videos' / (name + '.mp4')
        if sha256(path) != (HASHES.get(name) or metadata[name+'_recognition']['video_sha256']):
            raise ValueError(name)
        cap = cv2.VideoCapture(str(path))
        try:
            for sec, label, rect in samples:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, round(sec * cap.get(cv2.CAP_PROP_FPS))):
                    raise RuntimeError(name)
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(name)
                yield label, frame, [v / d for v, d in zip(rect, (384, 216, 384, 216))]
        finally:
            cap.release()
    if sha256(nist.VIDEO) != nist.DIGEST:
        raise ValueError('Different NIST video')
    for label, _, frame in nist.sample():
        yield label, frame, nist.ROI


def main():
    primary, _ = read_trial('r18_flame_s_42')
    warm, _ = read_trial('r13')
    result = dict(primary=sha256(primary), warm=sha256(warm), conf=.45, base=640, hd=960)
    detectors = {}

    def infer(frame):
        h, w = frame.shape[:2]
        size = r18s_input_size(w, 640)
        if size not in detectors:
            config = DetectorConfig(weights=str(primary), warm_weights=str(warm),
                                    coco_model=str(ROOT / 'models/pretrained/yolo11n.pt'),
                                    device='0', flame_conf=.45, flame_imgsz=size, use_flame_heuristic=False)
            detectors[size] = StoveDetector(config)
        detector = detectors[size]
        prediction = detector.detect(frame, 0)
        if not prediction.valid or detector.status()['flame_input_size'] != size:
            raise RuntimeError(prediction.error or 'Input size mismatch')
        return [dict(confidence=b.confidence, xyxy=[b.x1/w,b.y1/h,b.x2/w,b.y2/h])
                for b in prediction.boxes if b.label.casefold() == 'flame']

    for tag, base, split, expected in SPLITS:
        cases = []
        for path in sorted((base / 'images' / split).glob('*.*')):
            targets = target_rows(base / 'labels' / split / (path.stem+'.txt'))
            truth = [dict(xyxy=[x-w/2,y-h/2,x+w/2,y+h/2]) for x,y,w,h in targets]
            cases.append((infer(read(path)), truth))
        if len(cases) != expected:
            raise ValueError(tag)
        result[tag] = counts(cases, .45)
    for tag, files in [('night', load(ROOT / 'docs/evidence/night_negatives.json')),
                       ('challenge', [r['path'] for r in sources(CHALLENGE).values()])]:
        result[tag] = dict(images=len(files), images_with_fp=sum(bool(infer(read(ROOT/p))) for p in files))
    result['video'] = {}
    for label, frame, rect in recorded_frames():
        boxes = infer(frame)
        hit = bool(boxes)
        if rect:
            l, t, r, b = rect
            hit = any(l <= (x+u)/2 <= r and t <= (y+v)/2 <= b
                      for x,y,u,v in [p['xyxy'] for p in boxes])
        row = result['video'].setdefault(label, [0, 0])
        row[0] += int(hit)
        row[1] += 1
    result['sizes'] = {size: {k: d.status()[k] for k in ('frames','warm_calls','warm_hits')}
                       for size,d in detectors.items()}
    write(OUT / 'warm.json', result)
    print(result)


if __name__ == '__main__':
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    main()
