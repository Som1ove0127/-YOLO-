"""Probe alternate input sizes without learning from the local clip."""
import argparse
import os
from pathlib import Path
import tempfile

from audit_round18_clip import EVIDENCE, score
import check_round17_frames as nist
from build_round18 import SPLITS, CHALLENGE, read, sources
from compare_round14 import load, write, counts, predict
from compare_round16 import AP
from compare_round18 import OUT, read_trial
from stove_guard.detector import StoveDetector, Zone, _YoloBackend
from stove_guard.dataset_integrity import sha256


def run(video, key, size):
    from compare_blue import EXTRA, HASHES
    from compare_composite import score as photo_score
    from compare_refinement import compare_flames
    from ultralytics import YOLO

    ref = load(EVIDENCE / 'replay_r13_r15.json')
    if sha256(video) != ref['video_sha256'] or sha256(nist.VIDEO) != nist.DIGEST:
        raise ValueError('Clip changed')
    weights, info = read_trial(key)
    result = dict(key=key, best=info['best'], size=size, conf=.45,
                  video_sha256=ref['video_sha256'], nist_sha256=nist.DIGEST)
    ap = dict(weights_sha256=info['best'], params=dict(AP, imgsz=size), metrics={})
    model = YOLO(str(weights))
    for tag, base, split, expected in SPLITS:
        cases = predict(model, 'flame', base, split, 1, size=size, nms=.50)
        if len(cases) != expected:
            raise ValueError(tag)
        result[tag] = counts(cases, .45)
        metrics = YOLO(str(weights)).val(data=str(base / 'data.yaml'), split=split, device=0,
                                         workers=0, project=str(OUT / 'ap'), name=f'{key}_{tag}_{size}',
                                         plots=False, verbose=False, **ap['params'])
        targets = int(metrics.nt_per_class.sum())
        if targets != sum(len(t) for _, t in cases):
            raise ValueError('Inconsistent annotation count')
        ap['metrics'][tag] = dict(images=expected, targets=targets, map50=round(float(metrics.box.map50), 6),
                                  map50_95=round(float(metrics.box.map), 6))
        print(tag, result[tag], flush=True)
    write(OUT / f'{key}_ap{size}.json', ap)
    photos = photo_score(weights, size=size)
    result['photos'] = photos['counts']
    result['night_fp_images'] = sum(n > 0 for n in photos['night_negative_boxes'])
    backend = _YoloBackend(str(weights), size, '0', iou=.50)
    result['challenge_fp_images'] = sum(bool(backend.predict(read(nist.ROOT / row['path']), .45))
                                        for row in sources(CHALLENGE).values())
    result['video'] = compare_flames(Path(tempfile.gettempdir()) / 'sg-videos',
                                     [(key, weights)], EXTRA, HASHES, size=size)['models'][key]['counts']
    result['nist'] = {tag: 0 for tag in nist.STARTS}
    l, t, r, b = nist.ROI
    for tag, _, frame in nist.sample():
        h, w = frame.shape[:2]
        hits = backend.predict(frame, .45)
        result['nist'][tag] += any(l <= (x+u)/(2*w) <= r and t <= (y+v)/(2*h) <= b
                                   for _, _, (x,y,u,v) in hits)
    result['clip'] = score(video, backend, StoveDetector(stove_zone=Zone.from_dict(ref['stove'])))
    write(OUT / f'scale_{key}_{size}.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('keys', nargs='+')
    parser.add_argument('--size', type=int, default=960)
    args = parser.parse_args()
    for key in args.keys:
        run(args.video, key, args.size)
