"""Freeze an external-source candidate set BEFORE model inference and evaluate.

Every eligible raw-export v9 valid/test image is considered, never cherry-picked by
model output. fire + gas is an explicit transfer mapping, not a new gold label.
"""
from collections import Counter
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

from stove_guard.dataset_integrity import nearest_hashes, phash, sha256, source_family
from stove_guard.dataset_prepare_kitchen_safety import _io_path, _parse_source_row, _to_yolo_box, _source_group
from stove_guard.detection_evaluation import match_boxes


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    root=Path(__file__).resolve().parents[1]
    out=root/'outputs/flame-review'; out.mkdir(exist_ok=True,parents=True)
    baseline=root/'models/runs/gc_kitchen_v6_baseline_10ep_noamp/weights/best.pt'
    source=root/'data/raw/kitchen_safety_system_v9_yolov8'
    audit=json.loads((out/'audit.json').read_text(encoding='utf-8'))
    reference=audit['items']
    hashes={i['sha256'] for i in reference}; families={i['family'] for i in reference}
    candidates=[]
    for split in ('valid','test'):
        for image in sorted((source/split/'images').glob('*.jpg')):
            label=image.parent.parent/'labels'/(image.stem+'.txt')
            with open(_io_path(label),encoding='utf-8') as f:
                rows=[_parse_source_row(row,label) for row in f if row.strip()]
            with Image.open(_io_path(image)) as im: width,height=im.size
            targets=[]
            all_classes=[]
            for cid,values,shape in rows:
                all_classes.append(cid)
                if cid in (4,5):
                    x,y,w,h=_to_yolo_box(values,shape)
                    targets.append(dict(source_class='fire' if cid==4 else 'gas',
                                        xyxy=[(x-w/2)*width,(y-h/2)*height,(x+w/2)*width,(y+h/2)*height]))
            # Source names, hashes, and decoded content are screened independently.
            with open(_io_path(image),'rb') as f:
                import hashlib
                digest=hashlib.sha256(f.read()).hexdigest()
            # Long paths are supported by opening through the extended path form.
            p=phash(Path(_io_path(image)))
            candidates.append(dict(source_path=str(image.relative_to(root)),source_split=split,
                                   sha256=digest,phash=p,family=source_family(image.stem),
                                   group=_source_group(image.stem),width=width,height=height,
                                   targets=targets,source_classes=sorted(set(all_classes))))
    ds,ns=nearest_hashes([i['phash'] for i in candidates],[i['phash'] for i in reference])
    seen=set(); included=[]; excluded=[]
    for item,d,n in zip(candidates,ds,ns):
        item['nearest_gc_phash_distance']=d
        item['nearest_gc_image']=reference[n]['path']
        key=item['family']
        reason=''
        if item['sha256'] in hashes: reason='exact_overlap_gc'
        elif key in families: reason='source_family_overlap_gc'
        elif d<=8: reason='near_overlap_gc_phash_le8'
        elif key in seen: reason='same_family_external'
        elif item['sha256'] in seen: reason='same_bytes_external'
        if reason:
            item['excluded_reason']=reason;excluded.append(item)
        else:
            seen.add(key);seen.add(item['sha256']);included.append(item)
    policy=dict(created_at=datetime.now(timezone.utc).isoformat(),source='Kitchen Safety System v9',
                source_url='https://universe.roboflow.com/diploma-2023/kitchen-safety-system/dataset/9',
                license='CC BY 4.0 per provided export',weights_sha256=sha256(baseline),
                mapping={'fire':'flame','gas':'flame'},confidence=.45,nms_iou=.7,match_iou=.5,imgsz=640,
                selection='All raw v9 valid/test jpgs, deduplicated by source family and exact bytes, excluding gc pHash distance <=8. Frozen before inference.',
                candidates=len(candidates),included=len(included),exclusions=dict(Counter(i['excluded_reason'] for i in excluded)),
                items=included,excluded=excluded)
    (out/'external_frozen_manifest.json').write_text(json.dumps(policy,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'gas_index.json').write_text(json.dumps([i for i in included if 5 in i['source_classes']],ensure_ascii=False,indent=2),encoding='utf-8')
    print('frozen external candidates',len(candidates),'included',len(included),'excluded',policy['exclusions'],flush=True)
    model=YOLO(str(baseline)); totals=Counter(); image_counts=Counter(); gt_counts=Counter(); hit_counts=Counter(); results=[]
    for k,item in enumerate(included):
        with open(_io_path(root/item['source_path']),'rb') as f:
            frame=cv2.imdecode(np.frombuffer(f.read(),dtype=np.uint8),cv2.IMREAD_COLOR)
        result=model.predict(frame,conf=.45,iou=.7,imgsz=640,device='0',classes=[0],verbose=False)[0]
        predictions=[dict(xyxy=b.xyxy[0].tolist(),confidence=float(b.conf.item())) for b in result.boxes]
        match=match_boxes(predictions,item['targets'])
        totals.update({key:match[key] for key in ('tp','fp','fn')})
        gt_counts.update(t['source_class'] for t in item['targets'])
        hit_counts.update(item['targets'][i]['source_class'] for i in match['matched_target_indices'])
        actual=bool(item['targets']);predicted=bool(predictions)
        image_counts['positive_images' if actual else 'negative_images']+=1
        image_counts['tp_images' if actual and predicted else 'fn_images' if actual else 'fp_images' if predicted else 'tn_images']+=1
        results.append(dict(source_path=item['source_path'],predictions=predictions,**match))
        if (k+1)%100==0: print('evaluated',k+1,dict(totals),flush=True)
    report=dict(created_at=datetime.now(timezone.utc).isoformat(),weights=str(baseline.relative_to(root)),
                weights_sha256=sha256(baseline),manifest_sha256=sha256(out/'external_frozen_manifest.json'),
                settings={k:policy[k] for k in ('mapping','confidence','nms_iou','match_iou','imgsz')},
                images=len(results),object_counts=dict(totals),image_counts=dict(image_counts),
                precision=totals['tp']/max(1,totals['tp']+totals['fp']),recall=totals['tp']/max(1,totals['tp']+totals['fn']),
                source_class_counts=dict(gt_counts),source_class_hits=dict(hit_counts),
                interpretation='Cross-source fixed-threshold diagnostic using transferred source labels. Not mAP, not a home-kitchen dry-burn or real false-alarm-rate test.',
                limitations=['Annotation semantics fire/gas differ from gc visible burner flame. Source annotation completeness is not independently verified.',
                             'Source video sequences remain correlated. Source-family and pHash screening cannot prove complete independence.',
                             'COCO initialization provenance may overlap unknown web images. Only separation from local gc fine-tuning was screened.',
                             'The cookware model was trained on v9. This external set is ONLY external to the flame fine-tuning, not to all three backends.',
                             'Export splits also contain composite images without component provenance. Their source-family names cannot establish independence of components.'],
                results=results)
    (out/'cross_source_metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='results'},ensure_ascii=False,indent=2),flush=True)
    # Preselect representative cases for human review. Selection follows evaluation.
    failures=[r for r in results if r['fn'] or r['fp']]
    successes=[r for r in results if r['tp'] and not r['fp'] and not r['fn']]
    negative=[r for r in results if not r['tp'] and not r['fn'] and not r['fp']]
    groups=[('failure',failures),('matched',successes),('negative',negative)]
    selection=[]
    for kind,rows in groups:
        for row in rows[::max(1,len(rows)//12)][:12]: selection.append((kind,row))
    sheet=Image.new('RGB',(1000,((len(selection)+3)//4)*210),'white');draw=ImageDraw.Draw(sheet)
    index=[]
    lookup={i['source_path']:i for i in included}
    for k,(kind,row) in enumerate(selection):
        im=Image.open(_io_path(root/row['source_path'])).convert('RGB');d=ImageDraw.Draw(im)
        for t in lookup[row['source_path']]['targets']: d.rectangle(t['xyxy'],outline='lime',width=2)
        for p in row['predictions']: d.rectangle(p['xyxy'],outline='red',width=2)
        im.thumbnail((246,175));x,y=(k%4)*250,(k//4)*210;sheet.paste(im,(x,y))
        draw.text((x,y+177),f'{k:02d} {kind} TP{row["tp"]} FP{row["fp"]} FN{row["fn"]}',fill='black')
        index.append(dict(index=k,kind=kind,**row))
    sheet.save(out/'external_cases.jpg')
    (out/'external_cases_index.json').write_text(json.dumps(index,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__': main()
