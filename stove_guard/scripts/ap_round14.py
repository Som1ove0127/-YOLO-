"""YOLO one-class AP at fixed inference size, separated by task and source."""
import os

from compare_round14 import DEST, OUT, POT, ROOT, RUN, load, sha, verify, write
from stove_guard.profiles import FLAME, POT as COOKWARE


def main():
    from ultralytics import YOLO

    verify()
    results = {}
    for key, path, expected in [
        ('flame_v7', ROOT / FLAME['v7'], 'flame_test.baseline'),
        ('flame_r13', ROOT / FLAME['r13'], 'flame_test.selected'),
        ('flame_r14', ROOT / FLAME['r14'], 'blue_test.pure'),
        ('flame_mix', RUN / 'r14_mix_flame/weights/best.pt', 'flame_test.pure'),
        ('flame_blue_r13', RUN / 'r14_blue/blue_r13.pt', 'blue_test.selected'),
        ('cookware_v2', ROOT / COOKWARE['v2'], 'cookware_test.baseline'),
        ('cookware_r14', ROOT / COOKWARE['r14'], 'cookware_test.pure'),
    ]:
        file, variant = expected.split('.')
        digest = sha(path.read_bytes())
        evidence = load(OUT / (file + '.json'))[variant]
        if digest != evidence['sha256']:
            raise ValueError(key)
        task = key.split('_')[0]
        prior = DEST.parent / ('flame_commons_12' if task == 'flame' else POT)
        values = dict(sha256=digest, imgsz=640, nms=.7, conf=.001, batch=4)
        for tag, dataset, split in [('validation', DEST / task, 'val'),
                                    ('test', DEST / task, 'test'), ('prior', prior, 'test')]:
            model = YOLO(str(path))
            metrics = model.val(data=str(dataset / 'data.yaml'), split=split, imgsz=640,
                                device=0, batch=4, workers=0, half=False, plots=False, verbose=False,
                                conf=.001, iou=.7, project=str(OUT / 'ap'), name=key + '_' + tag)
            images = len(list((dataset / 'images' / split).glob('*.*')))
            if images != (evidence['prior' if tag == 'prior' else 'new']['images']
                          if tag != 'validation' else 24 if task == 'flame' else 29):
                raise ValueError(dataset)
            values[tag] = dict(images=images, map50=round(float(metrics.box.map50), 6),
                               map50_95=round(float(metrics.box.map), 6))
            print('AP_RESULT', key, tag, values[tag], flush=True)
        results[key] = values
        write(OUT / 'ap.json', results)


if __name__ == '__main__':
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    main()
