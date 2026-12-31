"""Exploratory calibration of R18 cookware on validation splits, holding R15 fixed."""
import os

from compare_cookware18 import (DEST, LEGACY, OUT, RUN, TRIAL, counts, eligible,
                                load, predict, sha, verify, write)


def select(grid, ref):
    def quality(row):
        a, b = row['validation']['f1'], row['old_val']['f1']
        return 2*a*b/max(a+b, 1e-6), -abs(row['conf']-.35)
    return max((row for row in grid if eligible(row, ref)), key=quality, default=None)


def main():
    from ultralytics import YOLO
    verify()
    weights = RUN / TRIAL / 'weights/best.pt'
    records = load(OUT / 'pot_comparison.json')['trials']
    if sha(weights.read_bytes()) != records[TRIAL]['best']:
        raise ValueError('Weights changed')
    model = YOLO(str(weights))
    current, prior = DEST / 'cookware', DEST.parent / LEGACY
    new = predict(model, 'cookware', current, 'val', 1, nms=.35)
    old = predict(model, 'cookware', prior, 'val', 4, nms=.35)
    grid = [dict(conf=c, validation=counts(new,c), old_val=counts(old,c))
            for c in (.20, .25, .30, .35, .40, .45, .50)]
    for tag in ('validation', 'old_val'):
        if any(records[TRIAL][tag][k] != v for k,v in grid[3][tag].items()):
            raise ValueError('Validation mismatch')
    chosen = select(grid, records['r15'])
    report = dict(grid=grid, selected=chosen)
    write(OUT / 'pot_thresholds.json', report)
    print('Chosen on validation', chosen, flush=True)
    if chosen:
        for tag, base in [('test', current), ('prior', prior)]:
            values = records[TRIAL][tag]
            if chosen['conf'] != .35:
                cases = predict(model, 'cookware', base, 'test', 1, nms=.35)
                if any(values[k] != v for k,v in counts(cases,.35).items()):
                    raise ValueError('Different fixed threshold results')
                values = counts(cases, chosen['conf'])
            report[tag] = values
        write(OUT / 'pot_thresholds.json', report)
        print('Results', report['test'], report['prior'])


if __name__ == '__main__':
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    main()
