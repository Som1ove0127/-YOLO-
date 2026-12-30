"""Choose on validation only, then compare untouched candidate and baseline once per task."""
import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np

from audit_round13 import target_rows
from train_round13_v2 import DEST, ROOT, RUN, LOCK, OPTIONS, START, sha, verify, run_name
from stove_guard.detection_evaluation import match_boxes

OUTPUT = ROOT / 'outputs/round13_v2_1'
CONF = {'flame': .45, 'cookware': .35}
NMS = {'flame': .7, 'cookware': .35}


def summarize(rows):
    tp, fp, fn = (sum(x[k] for x in rows) for k in ('tp','fp','fn'))
    return dict(images=len(rows), tp=tp, fp=fp, fn=fn,
                empty=sum(x['tp']+x['fn']==0 for x in rows),
                empty_with_fp=sum(x['tp']+x['fn']==0 and x['fp']>0 for x in rows),
                precision=round(tp/max(1,tp+fp),6), recall=round(tp/max(1,tp+fn),6),
                f1=round(2*tp/max(1,2*tp+fp+fn),6))


def score(model, task, base, split, details, batch=1):
    images = sorted(f for f in (base/'images'/split).iterdir() if f.is_file())
    scored = []
    for i in range(0,len(images),batch):
        files = images[i:i+batch]
        frames = [cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),1) for p in files]
        results = model.predict(frames, conf=CONF[task], iou=NMS[task], imgsz=640,
                                device=0, verbose=False, half=False)
        for file, pred in zip(files,results,strict=True):
            raw = target_rows(base/'labels'/split/(file.stem+'.txt'))
            truth = [dict(xyxy=[x-w/2,y-h/2,x+w/2,y+h/2]) for x,y,w,h in raw]
            boxes = [dict(xyxy=b,confidence=c) for b,c in zip(
                pred.boxes.xyxyn.tolist(),pred.boxes.conf.tolist(),strict=True)]
            match = match_boxes(boxes,truth,.5)
            meta = details.get(file.stem,{})
            scored.append(dict(uid=file.stem, blue=meta.get('blue_eval',False),
                               series=meta.get('group')=='ta-final-single-series',
                               **{k:match[k] for k in ('tp','fp','fn')}))
    if not scored:
        raise ValueError(base)
    return scored


def evaluate(weights, task, split, meta, tag):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    scored = score(model,task,DEST/task,split,meta)
    result = dict(sha256=sha(weights.read_bytes()), fixed=summarize(scored), rows=scored)
    if task == 'flame':
        result.update(blue=summarize([x for x in scored if x['blue']]),
                      blue_outside_ta=summarize([x for x in scored if x['blue'] and not x['series']]),
                      outside_ta=summarize([x for x in scored if not x['series']]),
                      ta=summarize([x for x in scored if x['series']]))
    if split == 'test':
        legacy = 'flame_commons_12' if task=='flame' else 'kitchen_safety_pot_v2_grouped'
        old = score(model, task, DEST.parent/legacy, 'test', {}, batch=4)
        if len(old) != (17 if task=='flame' else 1232):
            raise ValueError('unexpected prior split')
        result['prior_test'] = summarize(old)
    metrics = model.val(data=str(DEST/task/'data.yaml'), split=split, imgsz=640, batch=4,
                        workers=0, device=0, half=False, plots=False, verbose=False,
                        conf=.001, iou=.7, project=str(OUTPUT/'ap'), name=task+'_'+tag+'_'+split)
    result.update(map50=round(float(metrics.box.map50),6), map50_95=round(float(metrics.box.map),6))
    print(task, tag, split, result['fixed'], result['map50'], flush=True)
    return result


def winner(validation):
    return max(OPTIONS, key=lambda arm: (validation[arm]['fixed']['f1'],
                                        validation[arm]['map50_95']))


def experiment(task, video_dir):
    manifest = verify()
    meta = {r['uid']:r for r in manifest if r['task']==task}
    paths = {'baseline':ROOT/START[task][0]}
    report = dict(task=task, lock=LOCK, conf=CONF[task], nms=NMS[task], validation={}, test={})
    for arm in OPTIONS:
        run = RUN/run_name(task,arm)
        paths[arm] = run/'weights/best.pt'
        with (run/'results.csv').open(encoding='utf8') as f:
            log = list(csv.DictReader(f))
        report[arm] = dict(epochs=len(log), seconds=float(log[-1]['time']))
    path = OUTPUT/(task+'.json')
    if path.exists():
        raise FileExistsError(path)
    for name, weights in paths.items():
        report['validation'][name] = evaluate(weights,task,'val',meta,name)
    selected = report['selected'] = winner(report['validation'])
    (OUTPUT/(task+'_selection.json')).write_text(json.dumps(report,indent=2), encoding='utf8')
    for name in ('baseline',selected):
        report['test'][name] = evaluate(paths[name],task,'test',meta,name)
    if task == 'flame':
        from compare_blue import EXTRA, HASHES
        from compare_composite import score as photos
        from compare_refinement import compare_flames
        pairs = [(key,paths[key]) for key in ('baseline',selected)]
        videos = compare_flames(video_dir, pairs, EXTRA, HASHES)
        for key, weights in pairs:
            cases = photos(weights)
            report['test'][key].update(video=videos['models'][key]['counts'],
                previous_photos=cases['counts'], night_fp=sum(n>0 for n in cases['night_negative_boxes']),
                night_images=len(cases['night_negative_boxes']))
        (OUTPUT/'video.json').write_text(json.dumps(videos),encoding='utf8')
    verify()
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    os.environ['YOLO_OFFLINE']='true'
    os.environ['YOLO_AUTOINSTALL']='false'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=START)
    parser.add_argument('--videos',type=Path,default=Path(tempfile.gettempdir())/'sg-videos')
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    experiment(args.task,args.videos)
