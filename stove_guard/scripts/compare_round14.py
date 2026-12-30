"""Compare R14, R13 and the deployment baseline. Freeze the choice before scoring test splits."""
import argparse
import json
import os
from pathlib import Path
import tempfile

from balance_round13_v2 import counts, interpolate, predict
from check_round13_v2 import resolve, run_detector
from compare_round13_v2 import CONF, NMS
from train_round14 import DEST, OUT, POT, ROOT, RUN, START, check, name, sha, verify


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def write(path, result):
    path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf8')


def select(grid, task):
    base = next(r for r in grid if r['key'] == 'base' and r['size'] == 640 and r['conf'] == CONF[task])

    def eligible(r):
        return (r['prior']['f1'] >= base['prior']['f1'] - .01
                and r['prior']['recall'] >= base['prior']['recall'] - .01
                and r['new']['recall'] >= base['new']['recall']
                and all(r[k]['empty_with_fp'] <= base[k]['empty_with_fp'] for k in ('new', 'prior')))

    def rank(r):
        a, b = r['new']['f1'], r['prior']['f1']
        return (2*a*b/max(.000001, a+b), min(a, b), -r['size'], -abs(r['conf']-CONF[task]))

    return max(filter(eligible, grid), key=rank)


def paths(task, create=False):
    meta = load(OUT / (task + '_train.json'))
    if check(task) != meta['manifest'] or meta['start'] != START[task][1]:
        raise ValueError('Unexpected inputs')
    base = ROOT / START[task][0]
    best = RUN / name(task) / 'weights/best.pt'
    if sha(best.read_bytes()) != meta['best']:
        raise ValueError(best)
    weights = {'base': base, 'mix': best, 'r13': resolve(task, 'default_threshold')[0]}
    for alpha in (.25, .5, .75):
        key = f'mix{int(alpha*100)}'
        weights[key] = RUN / name(task) / (key + '.pt')
        if create:
            interpolate(base, best, alpha, weights[key])
    return weights


def predict_sets(model, task, split, size):
    legacy = DEST.parent / ('flame_commons_12' if task == 'flame' else POT)
    new = predict(model, task, DEST / task, split, 1, size)
    prior = predict(model, task, legacy, split, 4, size)
    expected = {'flame': {'val': (24, 15), 'test': (34, 17)},
                'cookware': {'val': (29, 1162), 'test': (31, 1232)}}
    if (len(new), len(prior)) != expected[task][split]:
        raise ValueError('Unexpected partition size')
    return new, prior


def validation(task):
    from ultralytics import YOLO

    weights = paths(task, create=True)
    grid = []
    for key, path in weights.items():
        model = YOLO(str(path))
        for size in ((640, 832, 960) if task == 'flame' else (640,)):
            new, prior = predict_sets(model, task, 'val', size)
            for value in range(20, 61, 5):
                conf = value / 100
                grid.append(dict(key=key, size=size, conf=conf, new=counts(new, conf),
                                 prior=counts(prior, conf)))
        print('validation complete', task, key, flush=True)
    choice = select(grid, task)
    write(OUT / (task + '_selection.json'), dict(task=task, nms=NMS[task], choice=choice,
          hashes={k: sha(p.read_bytes()) for k, p in weights.items()}, grid=grid))
    print('chosen', task, choice, flush=True)


def flame_details(cases, conf, model_path, size):
    from compare_blue import EXTRA, HASHES
    from compare_composite import score
    from compare_refinement import compare_flames

    flags = {r['uid']: r for r in verify() if r['task'] == 'flame' and r['split'] == 'test'}
    rows = [flags[f.stem] for f in sorted((DEST / 'flame/images/test').glob('*.*'))]
    video = compare_flames(Path(tempfile.gettempdir()) / 'sg-videos', [('candidate', model_path)],
                           EXTRA, HASHES, size=size, conf=conf)
    photos = score(model_path, threshold=conf, size=size)
    result = dict(video=video['models']['candidate']['counts'], photos=photos['counts'],
                  night_fp=sum(x > 0 for x in photos['night_negative_boxes']),
                  night_images=len(photos['night_negative_boxes']))
    for key, predicate in [('blue', lambda r: r['blue_eval']),
                            ('ta', lambda r: r['group'] == 'ta-final-single-series')]:
        result[key] = counts([c for row, c in zip(rows, cases, strict=True) if predicate(row)], conf)
    return result


def evaluate(task):
    from ultralytics import YOLO

    choice = load(OUT / (task + '_selection.json'))
    weights = paths(task)
    if choice['hashes'] != {k: sha(p.read_bytes()) for k, p in weights.items()}:
        raise ValueError('Weight drift')
    candidate = choice['choice']
    if candidate != select(choice['grid'], task):
        raise ValueError('Selection drift')
    report = {}
    for label, key, size, conf in [
        ('baseline', 'base', 640, CONF[task]), ('pure', 'mix', 640, CONF[task]),
        ('selected', candidate['key'], candidate['size'], candidate['conf']),
    ]:
        model = YOLO(str(weights[key]))
        new, prior = predict_sets(model, task, 'test', size)
        item = dict(key=key, size=size, conf=conf, sha256=choice['hashes'][key],
                    new=counts(new, conf), prior=counts(prior, conf))
        if task == 'flame':
            item.update(flame_details(new, conf, weights[key], size))
        else:
            hd = predict(model, task, DEST / task, 'test', 1, 960)
            item['hd_new'] = counts(hd, conf)
        report[label] = item
        print(task, label, item['new'], item['prior'], flush=True)
    write(OUT / (task + '_test.json'), report)


def blue_experiment():
    """Additional training after mix evaluation. Keep previous comparisons frozen."""
    from train_round14_blue import NAME
    from ultralytics import YOLO

    weights = paths('flame')
    meta = load(OUT / 'blue_train.json')
    blue = RUN / NAME / 'weights/best.pt'
    if sha(blue.read_bytes()) != meta['best'] or meta['manifest'] != check('flame'):
        raise ValueError('Blue weights or training data changed')
    weights['blue'] = blue
    prior_experiment = load(OUT / 'flame_selection.json')
    grid = [r for r in prior_experiment['grid'] if r['key'] in ('base', 'r13') and r['size'] == 640]
    for key in ('base', 'r13'):
        if sha(weights[key].read_bytes()) != prior_experiment['hashes'][key]:
            raise ValueError(key)
    for key, anchor in [('blue50', 'base'), ('blue_r13', 'r13')]:
        weights[key] = RUN / NAME / (key + '.pt')
        interpolate(weights[anchor], blue, .5, weights[key])
    for key in ('blue', 'blue50', 'blue_r13'):
        model = YOLO(str(weights[key]))
        new, prior = predict_sets(model, 'flame', 'val', 640)
        for value in range(20, 61, 5):
            conf = value / 100
            grid.append(dict(key=key, conf=conf, size=640, new=counts(new, conf), prior=counts(prior, conf)))
    chosen = select(grid, 'flame')
    print('blue selection', chosen, flush=True)
    write(OUT / 'blue_selection.json', dict(choice=chosen, grid=grid,
          hashes={k: sha(weights[k].read_bytes()) for k in {r['key'] for r in grid}}))
    report = {}
    for label, key, conf in [('pure', 'blue', .45), ('selected', chosen['key'], chosen['conf'])]:
        new, prior = predict_sets(YOLO(str(weights[key])), 'flame', 'test', 640)
        item = dict(key=key, conf=conf, size=640, sha256=sha(weights[key].read_bytes()),
                    new=counts(new, conf), prior=counts(prior, conf))
        item.update(flame_details(new, conf, weights[key], 640))
        report[label] = item
        print('blue', label, item, flush=True)
    write(OUT / 'blue_test.json', report)


def detector():
    options = {}
    for task in START:
        row = load(OUT / (task + '_test.json'))['selected']
        file = paths(task)[row['key']]
        if sha(file.read_bytes()) != row['sha256']:
            raise ValueError(file)
        options[task] = (file, row['conf'], row['size'], row['new'])
    flame, fc, size, ft = options['flame']
    pot, pc, pot_size, pt = options['cookware']
    result = run_detector(verify(), flame, fc, pot, pc, size, pot_size)
    result.update(imgsz=size, cookware_imgsz=pot_size)
    if result['flame'] != ft or result['cookware'] != pt:
        raise ValueError(('Detector result mismatch', result))
    write(OUT / 'detector.json', result)
    print('detector', result, flush=True)


if __name__ == '__main__':
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['both', 'blue', 'detector', *START])
    args = parser.parse_args()
    if args.action == 'both':
        for t in START:
            validation(t)
        for t in START:
            evaluate(t)
        detector()
    elif args.action == 'blue':
        blue_experiment()
    elif args.action == 'detector':
        detector()
    else:
        validation(args.action)
        evaluate(args.action)
