"""Paired, group-aware error breakdown on the already viewed development images."""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageOps

import check_round17_frames as nist
from build_round18 import DEST
from compare_round14 import counts, load, predict, verify, write
from compare_round18 import OUT, REF, read_trial
from stove_guard.detection_evaluation import match_boxes


def paired(first, second):
    """Keep the same ground truth order, count changes per object, not net change only."""
    records = []
    for (ps, truth), (qs, target) in zip(first, second, strict=True):
        if truth != target:
            raise ValueError('Targets changed')
        a, b = [match_boxes([p for p in boxes if p['confidence'] >= .45], truth)
                for boxes in [ps, qs]]
        old, new = [set(x['matched_target_indices']) for x in (a, b)]
        records.append(dict(recovered=len(new-old), lost=len(old-new), still_missed=len(truth)-len(old|new),
                            same_hits=len(old & new), fp_before=a['fp'], fp_after=b['fp']))
    return records


def interval(groups, changes):
    if len(groups) != len(changes) or not groups:
        raise ValueError('Missing group IDs')
    stats = {}
    for g, r in zip(groups, changes, strict=True):
        row = stats.setdefault(g, [0, 0])
        row[0] += r['recovered'] - r['lost']
        row[1] += sum(r[k] for k in ('recovered', 'lost', 'same_hits', 'still_missed'))
    arr = np.array(list(stats.values()))
    index = np.random.default_rng(42).integers(0, len(arr), (10000, len(arr)))
    totals = arr[index].sum(axis=1)
    totals = totals[totals[:, 1] > 0]
    limits = (np.quantile(totals[:, 0] / totals[:, 1], [.025, .975]).round(6).tolist()
              if len(totals) else None)
    return dict(groups=len(arr), valid_draws=len(totals), recall_delta_p025_p975=limits)


def render(files, rows, first, second, changes, key):
    sheet = Image.new('RGB', (900, 8*200), '#111a22')
    draw = ImageDraw.Draw(sheet)
    indices = []
    for field in ('recovered', 'lost', 'still_missed', 'fp_after'):
        indices.extend(i for i, r in enumerate(changes) if r[field] and i not in indices)
    for k, i in enumerate(indices[:8]):
        with Image.open(files[i]) as image:
            im = ImageOps.contain(image.convert('RGB'), (298, 172))
        for col, (name, boxes) in enumerate([('Label', first[i][1]), ('R13', first[i][0]), (key, second[i][0])]):
            y = k*200
            x = col*300
            draw.text((x+3, y+2), f'{name} / {rows[i]["uid"]}', fill='white')
            x += (300-im.width)//2
            sheet.paste(im, (x, y+20))
            for box in boxes:
                if box.get('confidence', 1) < .45:
                    continue
                l, t, r, b = box['xyxy']
                draw.rectangle((x+l*im.width, y+20+t*im.height, x+r*im.width, y+20+b*im.height),
                               outline='#21f4af' if col == 0 else '#ff3737', width=2)
    sheet.save(OUT / ('inspect_'+key+'.jpg'), quality=95)


def main():
    from ultralytics import YOLO

    report = load(OUT / 'comparison.json')
    base = DEST / 'flame'
    files = sorted((base / 'images/test').glob('*.*'))
    lookup = {r['uid']: r for r in verify() if r['task'] == 'flame' and r['split'] == 'test'}
    rows = [lookup[p.stem] for p in files]
    ta = 'ta-final-single-series'
    if nist.sha256(nist.VIDEO) != nist.DIGEST:
        raise ValueError('NIST clip changed')
    video = dict(digest=nist.DIGEST, area=nist.ROI, start=nist.STARTS, trials={})
    out = {}
    for key in sorted(report['trials'], key=lambda k: k != REF):
        info = report['trials'][key]
        path, meta = read_trial(key)
        cases = predict(YOLO(str(path)), 'flame', base, 'test', 1, nms=.50)
        if meta['best'] != info['best'] or any(info['test'][k] != v for k, v in counts(cases, .45).items()):
            raise ValueError('Inputs or predictions changed')
        if key == REF:
            reference = cases
        video['trials'][key] = nist.check(key, weights=path)
        deltas = paired(reference, cases)
        out[key] = {}
        for tag, condition in [('all', lambda r: True), ('ta', lambda r: r['group'] == ta),
                               ('other', lambda r: r['group'] != ta),
                               ('other_blue', lambda r: r['group'] != ta and r['blue_eval'])]:
            ids = [i for i, row in enumerate(rows) if condition(row)]
            changes = [deltas[i] for i in ids]
            item = counts([cases[i] for i in ids], .45)
            item.update({k: sum(r[k] for r in changes) for k in changes[0]})
            if tag != 'ta':
                item.update(interval([rows[i]['group'] for i in ids], changes))
            out[key][tag] = item
        if key != REF:
            render(files, rows, reference, cases, deltas, key)
        print(key, out[key]['all'], flush=True)
    write(OUT / 'paired.json', out)
    write(OUT / 'nist.json', video)


if __name__ == '__main__':
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    main()
