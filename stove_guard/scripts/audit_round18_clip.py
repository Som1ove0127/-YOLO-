"""Screen local training images and compare bare flame models on every frame of one known clip."""
import argparse
import io
from itertools import groupby
import json
import os
from pathlib import Path

import cv2

from stove_guard.dataset_integrity import nearest_hashes, phash, sha256
from stove_guard.detector import Box, StoveDetector, Zone, _YoloBackend
from stove_guard.profiles import FLAME

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'docs/evidence/round18'
TRAIN = ('flame_candidate_v3_reviewed', 'flame_v4', 'flame_v5', 'flame_v6', 'flame_v7',
         'flame_v9_composite', 'round13_v2_1/flame', 'round18/flame')


def frames(path):
    cap = cv2.VideoCapture(str(path))
    try:
        expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or expected <= 0:
            raise ValueError('Cannot read clip')
        for _ in range(expected):
            ok, frame = cap.read()
            if not ok:
                raise ValueError('Truncated clip')
            yield frame
        if cap.read()[0]:
            raise ValueError('Unexpected extra frame')
    finally:
        cap.release()


def screen(video):
    # Lossless in-memory BMP lets PIL use the same luminance conversion as the training files.
    hashes = [phash(io.BytesIO(cv2.imencode('.bmp', f)[1])) for f in frames(video)]
    counts = {}
    for name in TRAIN:
        folder = ROOT / 'data/processed' / name / 'images/train'
        paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix != '.cache')
        if not paths:
            raise ValueError(name)
        distances, _ = nearest_hashes([phash(p) for p in paths], hashes)
        counts[name] = dict(images=len(paths), min_distance=min(distances),
                            within_8=sum(d <= 8 for d in distances))
        print(name, counts[name], flush=True)
    return len(hashes), counts


def score(video, backend, detector):
    ids = {i for i, name in backend.class_names.items() if name.casefold() == 'flame'}
    if not ids:
        raise ValueError(backend.class_names)
    inside, anywhere = [], 0
    for frame in frames(video):
        height, width = frame.shape[:2]
        boxes = [Box(*coords) for cls, _, coords in backend.predict(frame, .45) if cls in ids]
        anywhere += bool(boxes)
        inside.append(any(detector._flame_in_stove_zone(b, width, height) for b in boxes))
    gap = max((sum(1 for _ in run) for hit, run in groupby(inside) if not hit), default=0)
    return dict(frames=len(inside), any_flame=anywhere, in_zone=sum(inside), longest_gap_frames=gap)


def main(video):
    reference = json.loads((EVIDENCE / 'replay_r13_r15.json').read_bytes())
    if sha256(video) != reference['video_sha256']:
        raise ValueError('Different clip')
    trials = json.loads((EVIDENCE / 'comparison.json').read_bytes())['trials']
    detector = StoveDetector(stove_zone=Zone.from_dict(reference['stove']))
    count, images = screen(video)
    report = dict(video_sha256=reference['video_sha256'], stove=reference['stove'], frames=count,
                  train_screen=images, conf=.45, imgsz=640, iou=.50, trials={})
    for key, record in trials.items():
        path = ROOT / (FLAME['r13'] if key == 'r13' else f'models/runs/{key}/weights/best.pt')
        if sha256(path) != record['best']:
            raise ValueError(key)
        result = score(video, _YoloBackend(str(path), 640, '0', iou=.50), detector)
        if result['frames'] != count:
            raise ValueError('Frame count mismatch')
        report['trials'][key] = dict(best=record['best'], **result)
        print(key, result, flush=True)
    out = ROOT / 'outputs/round18/clip_audit.json'
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    main(parser.parse_args().video)
