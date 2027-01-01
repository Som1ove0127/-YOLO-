"""Rank training images for visual annotation review. Predictions never become training labels."""
import json
import os

from PIL import Image, ImageDraw

if __package__:
    from . import train_flame_family as s, train_flame_overlap as p
else:
    import train_flame_family as s
    import train_flame_overlap as p

ab = s.ab
WORK = ab.ROOT/"outputs/flame_stage5"
START = p.RUN/"overlap/weights/best.pt"
P_HASH = "dc193701a9c3773cb36aaf8b0cfcbf2d33f8e0f37356d2d6af7249d8de171e48"


def boxes(src):
    items = []
    for row in ab.label(src).read_text(encoding="utf-8-sig").splitlines():
        if row.strip():
            cls, x, y, w, h = map(float, row.split())
            if cls != 0:
                raise ValueError("Unknown class")
            items.append([(x-w/2)*640, (y-h/2)*640, (x+w/2)*640, (y+h/2)*640])
    return items


def iou(a, b):
    x, y, r, t = a
    u, v, w, z = b
    inter = max(0, min(r, w)-max(x, u))*max(0, min(t, z)-max(y, v))
    return inter/((r-x)*(t-y)+(w-u)*(z-v)-inter)


def panels(out, rows):
    for i in range(0, len(rows), 30):
        sheet = Image.new("RGB", (1250, 6*213), "#121920")
        for k, row in enumerate(rows[i:i+30]):
            x, y = k%5*250, k//5*213
            with Image.open(s.OUT/"images"/row["file"]) as img:
                small = img.convert("RGB").resize((248, 193))
            for box in row["gt"]:
                ImageDraw.Draw(small).rectangle([v*(193 if j%2 else 248)/640 for j,v in enumerate(box)],
                                                outline="#47ff55")
            sheet.paste(small, (x, y+18))
            ImageDraw.Draw(sheet).text((x, y+2), f"#{i+k}   gt {len(row['gt'])}   {row['score']:.2f}")
        sheet.save(out/f"review{i}.jpg", quality=95, subsampling=0)


def audit():
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    from ultralytics import YOLO
    if s.check() != s.SPLIT or ab.sha(START) != P_HASH:
        raise ValueError("Changed checkpoint or source")
    out = WORK/"review"
    out.mkdir(exist_ok=False, parents=True)
    model = YOLO(str(START))
    items = []
    for r in model.predict(str(s.OUT/"images"), device=0, imgsz=640, rect=False, batch=12,
                           conf=.12, iou=.7, stream=True, verbose=False, save=False):
        src = s.OUT/"images"/os.path.basename(r.path)
        gt = boxes(src)
        pred = [[*(v*640 for v in box), sc] for box,sc in zip(r.boxes.xyxyn.tolist(), r.boxes.conf.tolist())]
        missing = max((sc*(1-max((iou(a, b) for a in gt), default=0)) for *b, sc in pred), default=0)
        loose = max((1-max((iou(a, b) for *b, _ in pred), default=0) for a in gt), default=0)
        items.append(dict(file=src.name, sha256=ab.sha(src), gt=gt, pred=pred, score=missing, loose=loose))
    if len({r["sha256"] for r in items}) != s.SPLIT[0]:
        raise ValueError("Incomplete review")
    items.sort(key=lambda r: (-r["score"], r["file"]))
    ab.save(out/"train.json", items)
    panels(out, items[:120])
    print("Reviewed inputs", len(items), "flags > .35", sum(r["score"]>.35 for r in items))


if __name__ == "__main__":
    audit()
