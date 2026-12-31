"""Development-only sensitivity analysis. No holdout inference or runtime changes."""
import os

from compare_round14 import counts, load, predict, write
from synthesize_round16 import SPLITS
from train_round16 import ARMS, SEEDS, OUT, RUN, SOURCE, name, sha


def eligible(ref, results):
    """Both seeds must retain detections without extra false boxes or false positive images."""
    for result in results:
        for tag in ('validation', 'old_val'):
            actual, limit = result[tag], ref[tag]
            if (actual['tp'] < limit['tp'] or actual['fp'] > limit['fp']
                    or actual['empty_with_fp'] > limit['empty_with_fp']):
                return False
    return True


def main():
    from ultralytics import YOLO

    data = load(OUT / 'comparison.json')
    cases = {}
    for key, report in data['trials'].items():
        path = SOURCE if key == 'r13' else RUN / key / 'weights/best.pt'
        if sha(path.read_bytes()) != report['best']:
            raise ValueError(key)
        model = YOLO(str(path))
        cases[key] = {}
        for tag, base, split, expected in SPLITS:
            if split != 'val':
                continue
            rows = predict(model, 'flame', base, split, 1, nms=.50)
            if len(rows) != expected or any(report[tag][k] != v for k, v in counts(rows, .45).items()):
                raise ValueError((tag, key))
            cases[key][tag] = rows
    grid = {}
    for i in range(15, 66, 5):
        grid[f'{i/100:.2f}'] = {
            key: {tag: counts(rows, i/100) for tag, rows in subsets.items()}
            for key, subsets in cases.items()}
    ref = grid['0.45']['r13']
    accepted = {arm: [t for t, scores in grid.items()
                      if eligible(ref, [scores[name(arm, s)] for s in SEEDS])]
                for arm in ARMS}
    write(OUT / 'thresholds.json', dict(grid=grid, accepted=accepted))
    print('VALIDATION ONLY', accepted)


if __name__ == '__main__':
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    main()
