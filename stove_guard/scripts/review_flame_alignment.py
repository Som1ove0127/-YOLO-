"""Training-side visible-flame annotation agreement. Never alter source labels."""
import argparse
import json
import random
from PIL import Image,ImageDraw
import numpy as np
from stove_guard.flame_views import matrix

if __package__:
    from . import train_flame_family as s
else:
    import train_flame_family as s

ab = s.ab
ROOT = ab.ROOT/"outputs/flame_stage7"
RECORD = ab.ROOT/"docs/evidence/flame_trials/flame_quality_stage7/blind_boxes.json"


def select():
    s.check()
    rng = random.Random(42)
    files = ab.images(s.OUT/"images")
    result = []
    for group,n in (("kitchen_safety_",16),("fyp_pot_fire_",8)):
        pool = [p for p in files if s.families.source_key(p.name).startswith(group)
                and ab.label(p).read_text(encoding="utf-8-sig").strip()]
        result += rng.sample(pool,n)
    rng.shuffle(result)
    return result


def sheets():
    files = select()
    for page in range(2):
        panel = Image.new("RGB",(1440,1080))
        for j in range(12):
            i = page*12+j
            im = Image.open(files[i]).convert("RGB").resize((360,360))
            draw = ImageDraw.Draw(im)
            for pos in range(40,360,40):
                for x,y in ((pos,0),(pos,349),(0,pos),(340,pos)):
                    draw.text((x,y),str(pos),fill="white",stroke_width=1,stroke_fill="black")
            draw.text((1,1),str(i),fill="yellow",stroke_width=2,stroke_fill="black")
            panel.paste(im,(j%4*360,j//4*360))
        panel.save(ROOT/f"unmarked{page}.jpg", quality=96,subsampling=0)


def match(left,right):
    from scipy.optimize import linear_sum_assignment
    ious = matrix(np.asarray(left,float).reshape(-1,4),np.asarray(right,float).reshape(-1,4))
    i,j = linear_sum_assignment(-ious)
    return ious[i,j].tolist()


def compare():
    snapshot = json.loads(RECORD.read_bytes())
    files = select()
    rows = []
    for i,(p,reading) in enumerate(zip(files,snapshot["xyxy"],strict=True)):
        old = []
        for line in ab.label(p).read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                cls,x,y,w,h = map(float,line.split())
                old.append([360*v for v in (x-w/2,y-h/2,x+w/2,y+h/2)])
        scores = match(old,reading)
        rows.append(dict(index=i,image_sha256=ab.sha(p),label_sha256=ab.sha(ab.label(p)),
                         source=s.families.source_key(p.name).split("_")[0],uncertain=i in snapshot["uncertain"],
                         original=len(old),review=len(reading),ious=scores))
    groups = {}
    for key in ("all","kitchen","fyp","clear"):
        sample = [r for r in rows if key=="all" or r["source"]==key or key=="clear" and not r["uncertain"]]
        ious = [z for row in sample for z in row["ious"]]
        groups[key] = dict(images=len(sample),original=sum(r["original"] for r in sample),
                           review=sum(r["review"] for r in sample),
                           same_count=sum(r["original"]==r["review"] for r in sample),
                           pairs=len(ious),median=float(np.median(ious)),
                           at50=sum(v>=.50 for v in ious),at75=sum(v>=.75 for v in ious))
    ab.save(ROOT/"alignment.json",dict(train=s.SPLIT,groups=groups,rows=rows))
    print(groups)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare",action="store_true")
    compare() if parser.parse_args().compare else sheets()
