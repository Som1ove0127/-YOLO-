"""Verify the three opt-in local weights through the project detector, with single-image inference."""
import os

from balance_round13_v2 import counts, predict
from check_round13_v2 import run_detector
from compare_round14 import OUT, ROOT, DEST, CONF, POT, load, write, sha, verify
from stove_guard.detection_evaluation import match_boxes
from stove_guard.profiles import FLAME, POT as COOKWARE


def main():
    from ultralytics import YOLO

    rows = verify()
    result = {}
    for fk, pk in [('v7', 'v2'), ('r13', 'r14'), ('r14', 'r14')]:
        flame, pot = ROOT / FLAME[fk], ROOT / COOKWARE[pk]
        run = run_detector(rows, flame, .45, pot, .35)
        for task, key, file, record, label in [
            ('flame', fk, flame, 'blue' if fk == 'r14' else 'flame',
             {'v7': 'baseline', 'r13': 'selected', 'r14': 'pure'}[fk]),
            ('cookware', pk, pot, 'cookware', 'baseline' if pk == 'v2' else 'pure'),
        ]:
            expected = load(OUT / (record + '_test.json'))[label]
            if expected['sha256'] != sha(file.read_bytes()):
                raise ValueError((task, key))
            if task + '_' + key not in result:
                model = YOLO(str(file))
                legacy = DEST.parent / ('flame_commons_12' if task == 'flame' else POT)
                nms = .5 if task == 'flame' else .35
                old = predict(model, task, legacy, 'test', 1, nms=nms)
                new = predict(model, task, DEST / task, 'test', 1, nms=nms)
                offline = predict(model, task, DEST / task, 'test', 1)
                if counts(new, CONF[task]) != run[task] or counts(offline, CONF[task]) != expected['new']:
                    raise ValueError((task, key, counts(new, CONF[task]), run[task]))
                def hits(pair):
                    predictions, truth = pair
                    return match_boxes([x for x in predictions if x['confidence'] >= CONF[task]], truth)
                differences = [f.stem for f, a, b in zip(sorted((DEST/task/'images/test').glob('*.*')),
                               new, offline, strict=True) if hits(a) != hits(b)]
                if len(old) != expected['prior']['images']:
                    raise ValueError(legacy)
                result[task + '_' + key] = dict(sha256=expected['sha256'], new=run[task],
                                               conf=CONF[task], prior_single=counts(old, CONF[task]),
                                               nms=nms, nms_changes=differences)
        print(fk, pk, run['frames'], flush=True)
    write(OUT / 'profiles.json', result)


if __name__ == '__main__':
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    main()
