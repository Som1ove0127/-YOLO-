"""Train a fixed-epoch development candidate with source-isolated blue flames.

The tiny reviewed validation/test sets are correlated diagnostics, not final
generalization benchmarks. No application settings or default weights change.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import yaml
from ultralytics import YOLO

from stove_guard.dataset_integrity import nearest_hashes, phash, sha256
from stove_guard.dataset_prepare_kitchen_safety import _io_path
from stove_guard.detection_evaluation import match_boxes


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    root=Path(__file__).resolve().parents[1]
    out=root/'data/processed/flame_candidate_v3_reviewed'
    if out.exists(): raise FileExistsError('Candidate dataset already exists. Preserve it and choose an explicit new version before rerunning.')
    review=root/'outputs/flame-review'
    gc=json.loads((review/'audit.json').read_text(encoding='utf-8'))['items']
    gas=json.loads((review/'gas_index.json').read_text(encoding='utf-8'))
    cases=json.loads((review/'external_cases_index.json').read_text(encoding='utf-8'))
    # These lists were visually reviewed before this candidate was trained.
    train_gas=list(range(25))+list(range(44,53))+[35]
    val_gas=[41,42,43,62]
    test_gas=[29,30,31,32,56,57,58]
    selected=[];seen=set()
    for item in gc:
        path=root/item['path']
        match=re.match(r'DSC_(\d+)',path.stem,re.I)
        family='DSC_'+match[1] if match else item['family']
        if family in seen: continue
        seen.add(family)
        label=path.parent.parent/'labels'/(path.stem+'.txt')
        rows=['0 '+' '.join(row.split()[1:]) for row in label.read_text().splitlines() if row.strip() and row.split()[0] in ('1','2')]
        selected.append(dict(source_path=item['path'],sha256=item['sha256'],phash=item['phash'],split='train',
                             group='gc-unresolved-entire-collection',rows=rows,repeat=1))
    for split,indices in [('train',train_gas),('val',val_gas),('test',test_gas)]:
        for idx in indices:
            item=gas[idx]; W,H=item['width'],item['height']; rows=[]
            for target in item['targets']:
                if target['source_class']!='gas': continue
                x1,y1,x2,y2=target['xyxy'];rows.append(f'0 {(x1+x2)/2/W} {(y1+y2)/2/H} {(x2-x1)/W} {(y2-y1)/H}')
            selected.append(dict(source_path=item['source_path'],sha256=item['sha256'],phash=item['phash'],split=split,
                                 group=item['group'],rows=rows,repeat=8 if split=='train' else 1,reviewed_gas_index=idx))
    for idx in [13,14,15,18,2]:
        item=cases[idx];path=root/item['source_path']
        selected.append(dict(source_path=item['source_path'],sha256=sha256(path),phash=phash(path),split='test',
                             group='reviewed-negative:'+str(idx),rows=[],repeat=1,reviewed_case_index=idx))
    # Hold out ALL blue-flame sequences of a recording date, never split frames.
    owners={}
    for item in selected:
        previous=owners.setdefault(item['group'],item['split'])
        if previous!=item['split']: raise ValueError('capture group crosses split')
    screening=[]
    for a,b in [('train','val'),('train','test'),('val','test')]:
        ref=[i for i in selected if i['split']==a];query=[i for i in selected if i['split']==b]
        ds,ns=nearest_hashes([i['phash'] for i in query],[i['phash'] for i in ref])
        exact={i['sha256'] for i in ref}
        crossing=[q['source_path'] for q,d in zip(query,ds) if d<=8 or q['sha256'] in exact]
        if crossing: raise ValueError(f'Cross-split similarity candidates {a}/{b}: {crossing}')
        screening.append(dict(reference=a,query=b,min_distance=min(ds),candidates_le8=0,exact_duplicates=0))
    # Freeze every input, mapping and repeated training example before fitting.
    for split in ('train','val','test'):
        (out/'images'/split).mkdir(parents=True);(out/'labels'/split).mkdir(parents=True)
    counts=Counter()
    for index,item in enumerate(selected):
        for repeat in range(item['repeat']):
            filename=f'{index:05d}_{repeat:02d}'
            destination=out/'images'/item['split']/(filename+'.jpg')
            source=root/item['source_path']
            with open(_io_path(source),'rb') as f: payload=f.read()
            if hashlib.sha256(payload).hexdigest()!=item['sha256']: raise ValueError('Source changed')
            destination.write_bytes(payload)
            (out/'labels'/item['split']/(filename+'.txt')).write_text('\n'.join(item['rows'])+'\n',encoding='utf-8')
            counts[item['split']]+=1
    data=dict(path=str(out),train='images/train',val='images/val',test='images/test',names=['flame'])
    (out/'data.yaml').write_text(yaml.safe_dump(data,sort_keys=False),encoding='utf-8')
    manifest=dict(created_at=datetime.now(timezone.utc).isoformat(),purpose='development candidate only',
                  mapping='gc classes 1+2 -> flame; reviewed v9 gas -> flame. Reflection/unlit boxes do not become flame.',
                  selection='gc all splits collapsed to development training, one representative per DSC number/source family. Reviewed v9 gas recording groups isolated. Train v9 positives repeated 8x only within train.',
                  caveat='validation only 4 images from one night sequence; test 7 positives from one overhead sequence plus 5 reviewed negatives. Previously seen diagnostics, not a blind benchmark.',
                  class_caveat='One-class model. Separate reflection/no-flame predictions are unavailable. Other dataset classes omitted.',
                  counts=dict(counts),unique_sources=dict(Counter(i['split'] for i in selected)),
                  screening=screening,items=selected)
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print('FROZEN',dict(counts),'screen',screening,flush=True)
    # Fresh COCO initialization, fixed ten epochs, no early selection by test.
    model=YOLO(str(root/'models/pretrained/yolo11n.pt'))
    model.train(data=str(out/'data.yaml'),epochs=10,imgsz=640,batch=4,device='0',workers=0,seed=42,
                deterministic=True,amp=False,patience=20,cache=False,project=str(root/'models/runs'),
                name='flame_candidate_v3_reviewed_10ep_noamp',exist_ok=False,plots=True,val=True)
    weights=Path(model.trainer.last)
    candidate=YOLO(str(weights));results=[];totals=Counter()
    for path in sorted((out/'images/test').glob('*.jpg')):
        result=candidate.predict(str(path),conf=.45,iou=.7,imgsz=640,device='0',verbose=False)[0]
        predictions=[dict(xyxy=b.xyxy[0].tolist(),confidence=float(b.conf.item())) for b in result.boxes]
        H,W=result.orig_shape;targets=[]
        for line in (out/'labels/test'/(path.stem+'.txt')).read_text().splitlines():
            if not line.strip(): continue
            _,x,y,w,h=map(float,line.split());targets.append(dict(xyxy=[(x-w/2)*W,(y-h/2)*H,(x+w/2)*W,(y+h/2)*H]))
        match=match_boxes(predictions,targets);totals.update({k:match[k] for k in ('tp','fp','fn')})
        results.append(dict(image=path.name,predictions=predictions,**match))
    report=dict(created_at=datetime.now(timezone.utc).isoformat(),weights=str(weights.relative_to(root)),weights_sha256=sha256(weights),
                dataset_manifest_sha256=sha256(out/'manifest.json'),training='Fresh COCO initialization, fixed 10 epochs, evaluate last.pt, no test-based checkpoint selection',
                settings=dict(confidence=.45,nms_iou=.7,match_iou=.5,imgsz=640),test_images=len(results),
                object_counts=dict(totals),results=results,app_default_changed=False,
                limitation=manifest['caveat'],state='development_candidate_not_finally_validated')
    (weights.parent.parent/'reviewed_test.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    candidate.export(format='onnx',imgsz=640,dynamic=False,simplify=False)
    print(json.dumps({k:v for k,v in report.items() if k!='results'},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__': main()
