"""Emphasize reviewed blue burner examples while retaining hard negatives and warm flame."""
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import yaml

from train_round14 import DATA, DEST, OUT, ROOT, RUN, START, check, sha

NAME = 'r14_blue'
BLUE = frozenset("""
N035904 N036852 N036860 N036889 N036890 N036895 N036926 N036932 N036962 N036979
N036981 N036994 N036995 N037030 N037055 O002704 O002709 O002718 O002719 O002724
O002729 O002734 O002739 O002744 O002749 O002754 O002759 O002766 O002779 O002791
O002812 O002823 O002832 O002836 O002840 O004661 O004669 O004677 O004685 O004693
O004701 O004709 O004717
""".split())


def augment(im, gamma, scale):
    """Full frame only. Normalized annotations are invariant under axis scaling."""
    h, w = im.shape[:2]
    lut = np.rint(255 * (np.arange(256, dtype=np.float32) / 255) ** gamma).astype('uint8')
    return cv2.resize(cv2.LUT(im, lut), (w, max(1, round(h * scale))),
                      interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)


def build(stage):
    rows = json.loads((DATA / 'manifest.json').read_bytes())['tasks']['flame']['records']
    if not BLUE <= {r['uid'] for r in rows if r['boxes']}:
        raise ValueError('Unexpected parent list')
    for sub in ('images/train', 'labels/train'):
        (stage / sub).mkdir(parents=True)
    items = []
    for row in rows:
        uid = row['uid']
        # Exclude V7 replay negatives (mostly generated signs). Keep all R13 negatives.
        if row['replay'] and not row['boxes']:
            continue
        image = DATA / 'flame/images/train' / row['image']
        label = DATA / 'flame/labels/train' / (uid + '.txt')
        variants = [(1., 1.)]
        if uid in BLUE:
            variants.extend([(1.48, .72), (.70, 1.25)])
        for i, (gamma, scale) in enumerate(variants):
            stem = f'{uid}_{i}'
            output = stage / 'images/train' / (stem + image.suffix.lower())
            if i:
                im = cv2.imdecode(np.frombuffer(image.read_bytes(), np.uint8), 1)
                ok, data = cv2.imencode(output.suffix, augment(im, gamma, scale))
                if not ok:
                    raise ValueError(uid)
                output.write_bytes(data.tobytes())
            else:
                shutil.copyfile(image, output)
            shutil.copyfile(label, stage / 'labels/train' / (stem + '.txt'))
            items.append(dict(parent=uid, gamma=gamma, scale=scale, image_sha=sha(output.read_bytes()),
                              boxes=row['boxes'], label_sha=row['label_sha']))
    config = dict(path=str(DATA / NAME), train='images/train', names=['flame'],
                  val=str(DEST / 'flame/images/val'))
    (stage / 'data.yaml').write_text(yaml.safe_dump(config), encoding='utf8')
    (stage / 'records.json').write_bytes(json.dumps(items, sort_keys=True).encode())
    return dict(parents=len({r['parent'] for r in items}), focus=len(BLUE), inputs=len(items),
                negatives=sum(not r['boxes'] for r in items), boxes=sum(r['boxes'] for r in items))


def train():
    from ultralytics import YOLO
    import torch

    digest = check('flame')
    if (DATA / NAME).exists() or (RUN / NAME).exists():
        raise FileExistsError(NAME)
    with TemporaryDirectory(dir=DATA) as scratch:
        stage = Path(scratch) / 'stage'
        summary = build(stage)
        stage.rename(DATA / NAME)
    print(summary, flush=True)
    torch.cuda.reset_peak_memory_stats()
    settings = dict(imgsz=640, batch=10, freeze=8, lr0=.00019, scale=.3, mosaic=.12)
    model = YOLO(str(ROOT / START['flame'][0]))
    model.train(data=str(DATA / NAME / 'data.yaml'), project=str(RUN), name=NAME,
                epochs=36, patience=10, seed=42, device=0, workers=0, amp=False, cache=False,
                optimizer='AdamW', warmup_epochs=2, cos_lr=True, close_mosaic=4, degrees=4,
                hsv_h=.002, hsv_s=.22, hsv_v=.20, deterministic=True, channels_last=False,
                plots=False, verbose=False, **settings)
    meta = dict(summary=summary, manifest=digest, start=START['flame'][1], settings=settings,
                records=sha((DATA / NAME / 'records.json').read_bytes()),
                best=sha((RUN / NAME / 'weights/best.pt').read_bytes()),
                peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20))
    (OUT / 'blue_train.json').write_text(json.dumps(meta, indent=2), encoding='utf8')


if __name__ == '__main__':
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    train()
