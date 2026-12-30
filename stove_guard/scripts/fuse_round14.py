"""Validate two-detector confirmation and diagnose missed boxes. No live settings changes."""
import os

from compare_round14 import OUT, START, CONF, DEST, RUN, load, write, paths, predict_sets, sha
from compare_round13_v2 import match_boxes, summarize
from stove_guard.detection_evaluation import iou


def combine(first, second, threshold, strong, extra, agree):
    """Keep confident primary boxes. Rescue weak boxes using an overlapping second prediction."""
    keep = []
    for p in first:
        if p['confidence'] < threshold:
            continue
        if p['confidence'] >= strong or any(iou(p['xyxy'], q['xyxy']) >= .3 for q in second):
            keep.append(p)
    for q in sorted(second, key=lambda x: -x['confidence']):
        if any(iou(q['xyxy'], p['xyxy']) >= .3 for p in keep):
            continue
        if q['confidence'] >= extra or (q['confidence'] >= agree and
                any(iou(q['xyxy'], p['xyxy']) >= .3 for p in first)):
            keep.append(q)
    return keep


def evaluate_pair(pair, params):
    scores = []
    for (ps, truth), (qs, ref) in zip(*pair, strict=True):
        if truth != ref:
            raise ValueError('Unaligned labels')
        keep = combine(ps, qs, **params)
        scores.append(match_boxes(keep, truth))
    return summarize(scores)


def diagnose(rows, threshold):
    result = dict(localization=0, below_threshold=0, no_match_at_015=0, duplicate_or_competing=0)
    for ps, truth in rows:
        keep = [p for p in ps if p['confidence'] >= threshold]
        for index in match_boxes(keep, truth)['missed_target_indices']:
            box = truth[index]['xyxy']
            best = max((iou(p['xyxy'], box) for p in keep), default=0)
            if best >= .5:
                result['duplicate_or_competing'] += 1
            elif any(iou(p['xyxy'], box) >= .5 for p in ps):
                result['below_threshold'] += 1
            elif best >= .1:
                result['localization'] += 1
            else:
                result['no_match_at_015'] += 1
    return result


def choose(grid):
    ref = grid[0]
    def valid(r):
        return (r['prior']['recall'] >= ref['prior']['recall'] - .01
                and r['prior']['f1'] >= ref['prior']['f1'] - .01
                and r['new']['recall'] >= ref['new']['recall']
                and all(r[k]['empty_with_fp'] <= ref[k]['empty_with_fp'] for k in ('new', 'prior')))

    def quality(r):
        a, b = r['new']['f1'], r['prior']['f1']
        return 2*a*b/max(.000001, a+b), b, a

    return max(filter(valid, grid), key=quality)


def trial(task):
    from ultralytics import YOLO

    weights = paths(task)
    primary = weights['base' if task == 'cookware' else 'r13']
    helper = weights['mix'] if task == 'cookware' else RUN / 'r14_blue/weights/best.pt'
    if task == 'flame' and sha(helper.read_bytes()) != load(OUT / 'blue_train.json')['best']:
        raise ValueError(helper)
    models = [YOLO(str(p)) for p in (primary, helper)]
    def gather(split):
        first, second = [predict_sets(m, task, split, 640) for m in models]
        return list(zip(first, second, strict=True))

    validation = gather('val')
    threshold = CONF[task]
    params = [dict(threshold=threshold, strong=threshold, extra=2., agree=2.)]
    params.extend(dict(threshold=threshold, strong=strong, extra=extra, agree=agree)
                  for strong in [threshold, threshold + .05, threshold + .1]
                  for extra in [.55, .65, .75, .85, 2.] for agree in [.35, .45, .55])
    grid = [dict(params=p, new=evaluate_pair(validation[0], p), prior=evaluate_pair(validation[1], p))
            for p in params]
    selected = choose(grid)
    report = dict(primary=sha(primary.read_bytes()), helper=sha(helper.read_bytes()), choice=selected, grid=grid)
    write(OUT / (task + '_fusion_selection.json'), report)
    print(task, selected, flush=True)
    new, prior = gather('test')
    result = dict(new=evaluate_pair(new, selected['params']), prior=evaluate_pair(prior, selected['params']),
                  diagnostic_primary=diagnose(new[0], threshold), diagnostic_helper=diagnose(new[1], threshold))
    if task == 'flame':
        lookup = {r['uid']: r for r in load(DEST / 'lock.json') if r['task'] == task and r['split'] == 'test'}
        order = [lookup[f.stem] for f in sorted((DEST / task / 'images/test').glob('*.*'))]
        for key, predicate in [('blue', lambda r: r['blue_eval']),
                               ('ta', lambda r: r['group'] == 'ta-final-single-series')]:
            subset = [[case for row, case in zip(order, arm, strict=True) if predicate(row)] for arm in new]
            result[key] = evaluate_pair(subset, selected['params'])
    write(OUT / (task + '_fusion_test.json'), result)
    print(task, result, flush=True)


if __name__ == '__main__':
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    for t in START:
        trial(t)
