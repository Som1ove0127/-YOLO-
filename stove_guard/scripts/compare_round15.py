"""Evaluate frozen R15 candidates on development splits only. Never read the R15 holdouts."""
import csv
import os

from balance_round13_v2 import counts, predict
from fuse_round14 import diagnose
from check_round13_v2 import run_detector
from compare_round14 import CONF, POT, load, write, verify
from train_round15 import BASE, DEST, OUT, PARENTS, ROOT, RUN, sha, verify_inputs
from stove_guard.profiles import FLAME


def blue_cases(rows, cases):
    blue = {r['uid'] for r in rows if r['split'] == 'test' and r['task'] == 'flame' and r['blue_eval']}
    files = sorted((DEST / 'flame/images/test').glob('*.*'))
    subset = [case for f, case in zip(files, cases, strict=True) if f.stem in blue]
    return dict(counts(subset, CONF['flame']), misses=diagnose(subset, CONF['flame']))


def evaluate(task, rows):
    from ultralytics import YOLO
    meta = load(OUT / (task + '_train.json'))
    folder = RUN / ('r15_review_' + task)
    best = folder / 'weights/best.pt'
    if sha(best.read_bytes()) != meta['best'] or verify_inputs(task) != meta['dataset']:
        raise ValueError(task)
    with (folder / 'results.csv').open(encoding='utf-8-sig') as f:
        epochs = list(csv.DictReader(f))
    items = load(BASE / 'records.json')[task]
    additions = [i for i in items if i['origin'] != 'r14']
    result = dict(meta, epochs=len(epochs), seconds=float(epochs[-1]['time']),
                  parent=PARENTS[task][0], train_images=len(items), train_boxes=sum(r['boxes'] for r in items),
                  additions=len(additions), positives=sum(r['boxes'] > 0 for r in additions),
                  conf=CONF[task], nms=.5 if task == 'flame' else .35)
    legacy = DEST.parent / ('flame_commons_12' if task == 'flame' else POT)
    result['ap_settings'] = dict(imgsz=640, batch=4, conf=.001, iou=.7, half=False)
    for key, base, split, expected in [
        ('validation', DEST / task, 'val', 24 if task == 'flame' else 29),
        ('test', DEST / task, 'test', 34 if task == 'flame' else 31),
        ('prior', legacy, 'test', 17 if task == 'flame' else 1232),
    ]:
        metrics = YOLO(str(best)).val(data=str(base / 'data.yaml'), split=split, device=0, workers=0,
                                     project=str(OUT / 'ap'), name=task + '_' + key,
                                     verbose=False, plots=False, **result['ap_settings'])
        cases = predict(YOLO(str(best)), task, base, split, 1, nms=result['nms'])
        if (len(cases) != expected or len(metrics.names) != 1
                or int(metrics.nt_per_class.sum()) != sum(len(y) for _, y in cases)):
            raise ValueError(key)
        values = counts(cases, result['conf'])
        result[key] = dict(values, map50=round(float(metrics.box.map50), 6),
                           map50_95=round(float(metrics.box.map), 6))
        result[key]['misses'] = diagnose(cases, result['conf'])
        if sum(result[key]['misses'].values()) != values['fn']:
            raise ValueError('Unaccounted missed targets')
        print(task, key, result[key], flush=True)
        if task == 'flame' and key == 'test':
            result['blue'] = {'r15': blue_cases(rows, cases)}
            for k in ['v7', 'r13', 'r14']:
                model_path = ROOT / FLAME[k]
                reference = load(ROOT / 'docs/evidence/round14/profiles.json')['flame_' + k]
                if sha(model_path.read_bytes()) != reference['sha256']:
                    raise ValueError(k)
                old = predict(YOLO(str(model_path)), task, base, split, 1, nms=result['nms'])
                if counts(old, result['conf']) != reference['new']:
                    raise ValueError('Baseline drift')
                result['blue'][k] = blue_cases(rows, old)
    write(OUT / (task + '_metrics.json'), result)
    return best, result


def main():
    rows = verify()
    f, flame = evaluate('flame', rows)
    p, pot = evaluate('cookware', rows)
    detector = run_detector(rows, f, CONF['flame'], p, CONF['cookware'])
    for t, record in [('flame', flame), ('cookware', pot)]:
        if any(record['test'][k] != v for k, v in detector[t].items()):
            raise ValueError(t)
    write(OUT / 'comparison.json', dict(flame=flame, cookware=pot, detector=detector))


if __name__ == '__main__':
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    main()
