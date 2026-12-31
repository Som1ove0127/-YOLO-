"""Pair R15 and R18 at the same operating point. No changes to application settings."""
import os

from cookware_round18 import (CHALLENGE, DEST, LEGACY, LOCK, OPTIONS, OUT, POT, ROOT, RUN,
                              TARGET, TRIAL, fingerprint, read, sha, sources)
from compare_round14 import load, write, predict, counts, verify
from compare_round16 import AP
from check_round13_v2 import run_detector
from stove_guard.profiles import FLAME


def eligible(record, ref):
    return all(record[tag]['recall'] >= ref[tag]['recall']
               and record[tag]['f1'] >= ref[tag]['f1']
               and record[tag]['empty_with_fp'] <= ref[tag]['empty_with_fp']
               for tag in ('validation', 'old_val'))


def main():
    from ultralytics import YOLO

    rows = verify()
    paths = {'r15': ROOT / POT['r15'], TRIAL: RUN / TRIAL / 'weights/best.pt'}
    trial = load(OUT / (TRIAL + '.json'))
    data = load(OUT / 'pot_data.json')
    if (trial['dataset'] != LOCK or data['dataset'] != LOCK or fingerprint(TARGET) != LOCK
            or trial['settings'] != OPTIONS or trial['best'] != sha(paths[TRIAL].read_bytes())
            or trial['parent'] != sha(paths['r15'].read_bytes())):
        raise ValueError('Unexpected weights or data')
    records = {'r15': dict(best=trial['parent']), TRIAL: trial}
    result = dict(data=data, trials=records, ap=AP, conf=.35, nms=.35)
    for tag, split, base, n in [('validation', 'val', DEST / 'cookware', 29),
                                ('old_val', 'val', DEST.parent / LEGACY, 1162),
                                ('test', 'test', DEST / 'cookware', 31),
                                ('prior', 'test', DEST.parent / LEGACY, 1232)]:
        for key, path in paths.items():
            batch = 4 if tag == 'old_val' else 1
            cases = predict(YOLO(str(path)), 'cookware', base, split, batch, nms=.35)
            if len(cases) != n:
                raise ValueError(tag)
            values = dict(counts(cases, .35), batch=batch)
            if tag != 'old_val':
                ap = YOLO(str(path)).val(data=str(base / 'data.yaml'), split=split, device=0,
                                         workers=0, project=str(OUT / 'ap'), name=key+'_'+tag,
                                         plots=False, verbose=False, **AP)
                if int(ap.nt_per_class.sum()) != sum(len(t) for _, t in cases):
                    raise ValueError('AP labels changed')
                values.update(map50=round(float(ap.box.map50), 6), map50_95=round(float(ap.box.map), 6))
            records[key][tag] = values
            print(key, tag, values, flush=True)
        if tag == 'old_val':
            result['selected'] = TRIAL if eligible(trial, records['r15']) else 'r15'
            write(OUT / 'pot_decision.json', result)
        write(OUT / 'pot_partial.json', result)
    frames = [read(ROOT / r['path']) for r in sources(CHALLENGE).values()]
    for key, path in paths.items():
        model = YOLO(str(path))
        fps = [len(model.predict(im, device=0, imgsz=640, half=False, conf=.35, iou=.35,
                                 verbose=False)[0].boxes) for im in frames]
        records[key]['challenge'] = dict(images=len(fps), fp=sum(fps), images_with_fp=sum(bool(v) for v in fps))
        detector = run_detector(rows, ROOT / FLAME['r13'], .45, path, .35)
        if any(records[key]['test'][k] != v for k, v in detector['cookware'].items()):
            raise ValueError('Detector disagreement')
        records[key]['detector_frames'] = detector['frames']
    write(OUT / 'pot_comparison.json', result)
    print('FINISHED', result['selected'])


if __name__ == '__main__':
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    main()
