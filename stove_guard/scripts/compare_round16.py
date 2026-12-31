"""Compare every frozen arm against R13 on the same images and reviewed video frames."""
import os
from pathlib import Path
from statistics import mean
import tempfile

from compare_round14 import load, write, predict, counts
from compare_round15 import blue_cases
from check_round13_v2 import run_detector
from train_round16 import (ARMS, RUN, ROOT, OUT, SOURCE, OPTIONS, SEEDS,
                           name, check, sha, verify)
from synthesize_round16 import SPLITS, screening
from stove_guard.profiles import POT

AP = dict(imgsz=640, conf=.001, iou=.7, batch=4, half=False)


def summarize(records):
    result = {}
    for arm in ARMS:
        series = [records[name(arm, seed)] for seed in SEEDS]
        result[arm] = {
            tag: {k: round(mean(item[tag][k] for item in series), 6)
                  for k in ['precision', 'recall', 'f1', 'map50', 'map50_95', 'fp', 'fn']}
            for tag, *_ in SPLITS}
        result[arm]['blue_mean_tp'] = mean(item['blue']['tp'] for item in series)
    return result


def score(tag, base, split, expected, key, weights, rows):
    from ultralytics import YOLO
    metrics = YOLO(str(weights)).val(data=str(base / 'data.yaml'), split=split, device=0, workers=0,
                                    project=str(OUT / 'ap'), name=key+'_'+tag, plots=False,
                                    verbose=False, **AP)
    cases = predict(YOLO(str(weights)), 'flame', base, split, 1, nms=.50)
    if len(cases) != expected or int(metrics.nt_per_class.sum()) != sum(len(t) for _, t in cases):
        raise ValueError((key, tag))
    values = dict(counts(cases, .45), map50=round(float(metrics.box.map50), 6),
                  map50_95=round(float(metrics.box.map), 6))
    print(key, tag, values, flush=True)
    return values, blue_cases(rows, cases) if tag == 'test' else None


def main():
    from compare_blue import EXTRA, HASHES
    from compare_refinement import compare_flames

    rows = verify()
    weights = {'r13': SOURCE}
    records = {'r13': {'best': sha(SOURCE.read_bytes())}}
    for arm in ARMS:
        digest, parent = check(arm)
        for seed in SEEDS:
            key = name(arm, seed)
            weights[key] = RUN / key / 'weights/best.pt'
            item = load(OUT / (key + '.json'))
            if (item['best'] != sha(weights[key].read_bytes()) or item['dataset'] != digest
                    or item['parent'] != parent or item['settings'] != OPTIONS
                    or item['seed'] != seed or item['arm'] != arm):
                raise ValueError(key)
            records[key] = {k: v for k, v in item.items() if k != 'settings'}
    report = dict(screening=screening(arms=ARMS), trials=records, settings=OPTIONS,
                  ap=AP, conf=.45, nms=.50, seeds=list(SEEDS))
    for tag, base, split, expected in SPLITS:
        for key, path in weights.items():
            values, blue = score(tag, base, split, expected, key, path, rows)
            records[key][tag] = values
            if blue:
                records[key]['blue'] = blue
        write(OUT / 'partial.json', report)
    report['means'] = summarize(records)
    clips = compare_flames(Path(tempfile.gettempdir()) / 'sg-videos', list(weights.items()), EXTRA, HASHES)
    for key, path in weights.items():
        record = records[key]
        record['video'] = clips['models'][key]['counts']
        if key == 'r13':
            continue
        run = run_detector(rows, path, .45, ROOT / POT['v2'], .35)
        if any(record['test'][k] != v for k, v in run['flame'].items()):
            raise ValueError('Detector disagreement')
        record['detector_frames'] = run['frames']
    write(OUT / 'comparison.json', report)
    print('PAIRED MEANS', report['means'])


if __name__ == '__main__':
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    main()
