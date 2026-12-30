"""Exploratory interpolation of aligned single-class weights. Select only from validation sets."""
import json
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np

from compare_round13_v2 import (OUTPUT, NMS, CONF, DEST, ROOT, START, RUN, run_name, sha,
                               target_rows, verify, summarize, match_boxes)


def interpolate(start, tuned, alpha, path):
    import torch
    from ultralytics import YOLO
    a, b = YOLO(str(start)), YOLO(str(tuned))
    left, right = a.model.state_dict(), b.model.state_dict()
    if a.names != b.names or left.keys() != right.keys() or not 0 < alpha < 1:
        raise ValueError('incompatible weights')
    with torch.no_grad():
        for key, value in left.items():
            if value.shape != right[key].shape:
                raise ValueError(key)
            if value.is_floating_point():
                value.lerp_(right[key], alpha)
    a.model.load_state_dict(left, strict=True)
    a.save(str(path))


def predict(model, task, base, split, batch, size=640, nms=None):
    files = sorted((base/'images'/split).glob('*.*'))
    rows = []
    for i in range(0,len(files),batch):
        fs = files[i:i+batch]
        ims = [cv2.imdecode(np.frombuffer(f.read_bytes(),np.uint8),1) for f in fs]
        results = model.predict(ims, conf=.15, iou=NMS[task] if nms is None else nms, imgsz=size, device=0,
                                verbose=False, half=False)
        for f,pred in zip(fs,results,strict=True):
            boxes = [dict(xyxy=b,confidence=c) for b,c in zip(
                pred.boxes.xyxyn.tolist(),pred.boxes.conf.tolist(),strict=True)]
            raw = target_rows(base/'labels'/split/(f.stem+'.txt'))
            truth = [dict(xyxy=[x-w/2,y-h/2,x+w/2,y+h/2]) for x,y,w,h in raw]
            rows.append((boxes,truth))
    if not rows:
        raise ValueError(base)
    return rows


def counts(rows, threshold):
    return summarize([match_boxes([p for p in ps if p['confidence']>=threshold],truth)
                      for ps,truth in rows])


def choose(grid, default):
    baseline = next(x for x in grid if x['alpha']==0 and x['conf']==default)
    def score(r):
        a, b = r['new']['f1'], r['prior']['f1']
        return 2*a*b/max(.000001,a+b), min(a,b), -abs(default-r['conf'])
    return max((x for x in grid if x['prior']['f1'] >= baseline['prior']['f1']-.02
                and x['new']['empty_with_fp'] <= baseline['new']['empty_with_fp']
                and x['prior']['empty_with_fp'] <= baseline['prior']['empty_with_fp']), key=score)


def run(task):
    from ultralytics import YOLO
    from compare_blue import EXTRA, HASHES
    from compare_refinement import compare_flames
    from compare_composite import score as photo_score

    verify()
    previous = json.loads((OUTPUT/(task+'.json')).read_text())
    arm = previous['selected']
    start = ROOT/START[task][0]
    tuned = RUN/run_name(task,arm)/'weights/best.pt'
    if sha(tuned.read_bytes()) != previous['validation'][arm]['sha256']:
        raise ValueError(tuned)
    exp = RUN/run_name(task,'balance')
    exp.mkdir()
    legacy = DEST.parent/('flame_commons_12' if task=='flame' else 'kitchen_safety_pot_v2_grouped')
    paths = {0:start, 1:tuned}
    grid = []
    for alpha in (0,.25,.50,.75,1):
        if alpha not in paths:
            paths[alpha] = exp/f'blend{int(100*alpha)}.pt'
            interpolate(start,tuned,alpha,paths[alpha])
        model = YOLO(str(paths[alpha]))
        new = predict(model, task, DEST/task, 'val', 1)
        prior = predict(model, task, legacy, 'val', 4)
        if len(prior) != (15 if task=='flame' else 1162):
            raise ValueError(legacy)
        for threshold in range(20,56,5):
            grid.append(dict(alpha=alpha, conf=threshold/100, new=counts(new,threshold/100),
                             prior=counts(prior,threshold/100)))
        print(task, alpha, 'validation finished', flush=True)
    selected = choose(grid, CONF[task])
    fixed = choose([x for x in grid if x['conf']==CONF[task]], CONF[task])
    record = dict(task=task, base=START[task][1], tuned=sha(tuned.read_bytes()), grid=grid,
                  selected=selected, fixed_threshold=fixed)
    (exp/'choice.json').write_text(json.dumps(record),encoding='utf8')
    print('SELECTED',task,selected,flush=True)
    for key, pick in [('calibrated',selected),('default_threshold',fixed)]:
        path, conf = paths[pick['alpha']], pick['conf']
        model = YOLO(str(path))
        cases = predict(model,task,DEST/task,'test',1)
        old = predict(model,task,legacy,'test',4)
        record[key] = dict(sha256=sha(path.read_bytes()), new=counts(cases,conf), prior=counts(old,conf))
        if task == 'flame':
            flags = {r['uid']:r for r in verify() if r['task']==task and r['split']=='test'}
            order = [flags[f.stem] for f in sorted((DEST/task/'images/test').glob('*.*'))]
            for sub, check in [('blue',lambda r:r['blue_eval']),
                               ('ta',lambda r:r['group']=='ta-final-single-series')]:
                record[key][sub]=counts([x for r,x in zip(order,cases,strict=True) if check(r)],conf)
            if conf == CONF[task]:
                clip = compare_flames(Path(tempfile.gettempdir())/'sg-videos',[(key,path)],EXTRA,HASHES)
                record[key]['video'] = clip['models'][key]['counts']
                photos = photo_score(path)
                record[key]['photos'] = photos['counts']
                record[key]['night_fp'] = sum(v>0 for v in photos['night_negative_boxes'])
    (OUTPUT/(task+'_balance.json')).write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')


if __name__ == '__main__':
    os.environ['YOLO_OFFLINE'] = 'true'
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    for task in START:
        run(task)
