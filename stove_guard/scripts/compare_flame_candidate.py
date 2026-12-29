"""Compare fixed baseline and candidate on the same tiny reviewed diagnostic.

This is neither blind evaluation nor an independent kitchen generalization test.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from ultralytics import YOLO

from stove_guard.dataset_integrity import sha256
from stove_guard.detection_evaluation import match_boxes


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    root=Path(__file__).resolve().parents[1]
    data=root/'data/processed/flame_candidate_v3_reviewed'
    models={
        'baseline':root/'models/runs/gc_kitchen_v6_baseline_10ep_noamp/weights/best.pt',
        'candidate':root/'models/runs/flame_candidate_v3_reviewed_10ep_noamp/weights/last.pt'}
    report=dict(settings=dict(confidence=.45,nms_iou=.7,match_iou=.5,imgsz=640),
                interpretation='Same reviewed 12-image development diagnostic, with 7 correlated positive images from one recording plus 5 negatives. Not blind, not mAP, not actual kitchen false-alarm rate.',models={})
    manifest=json.loads((data/'manifest.json').read_text(encoding='utf-8'))
    for name,weights in models.items():
        model=YOLO(str(weights));totals=Counter();records=[]
        for path in sorted((data/'images/test').glob('*.jpg')):
            result=model.predict(str(path),conf=.45,iou=.7,imgsz=640,device='0',classes=[0],verbose=False)[0]
            predictions=[dict(xyxy=b.xyxy[0].tolist(),confidence=float(b.conf.item())) for b in result.boxes]
            H,W=result.orig_shape;targets=[]
            for line in (data/'labels/test'/(path.stem+'.txt')).read_text().splitlines():
                if not line.strip(): continue
                _,x,y,w,h=map(float,line.split());targets.append(dict(xyxy=[(x-w/2)*W,(y-h/2)*H,(x+w/2)*W,(y+h/2)*H]))
            matched=match_boxes(predictions,targets)
            totals.update({k:matched[k] for k in ('tp','fp','fn')})
            item=manifest['items'][int(path.stem.split('_')[0])]
            records.append(dict(image=path.name,source_path=item['source_path'],predictions=predictions,**matched))
        report['models'][name]=dict(weights=str(weights.relative_to(root)),weights_sha256=sha256(weights),
                                    objects=dict(totals),images=len(records),results=records,
                                    precision=totals['tp']/max(1,totals['tp']+totals['fp']),
                                    recall=totals['tp']/max(1,totals['tp']+totals['fn']))
    out=root/'outputs/flame-review/candidate_comparison.json'
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({name:{k:v for k,v in value.items() if k!='results'} for name,value in report['models'].items()},ensure_ascii=False,indent=2))


if __name__=='__main__': main()
