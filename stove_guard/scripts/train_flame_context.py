"""Train V11 on real burner crops and downscaled pot scenes. Keep checks out of training."""
import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import yaml

from compare_blue import EXTRA, HASHES
from compare_composite import score
from compare_refinement import compare_flames
from train_refinement import BLUE, DATA, ROOT, RUN, YOLO, read, sha256
from train_synthetic_flame import BASE, CONTROL, OUT, START, label

NAME = "flame_v11_context"


def prepare():
    directory = DATA / NAME
    source = DATA / CONTROL
    if directory.exists() or (RUN / NAME).exists():
        raise FileExistsError(NAME)
    if sha256(START) != "35ffed7e43c38e0d2290f339a14cb267e33e92741fca71c963dcba6dd264e159":
        raise ValueError(START)
    expected = {r["name"]: r for r in read(OUT / "manifest.json") if r["kind"] == "real"}
    files = sorted((source / "images/train").glob("*.jpg"))
    if len(files) != 404 or len(expected) != 20:
        raise ValueError("Unexpected V9 train split")
    for file in files:
        row = expected.get(file.stem)
        digest = row["sha256"] if row else sha256(BASE / "images/train" / file.name)
        labels = row["labels"] if row else (BASE / "labels/train" / (file.stem + ".txt")).read_text()
        if sha256(file) != digest or (source / "labels/train" / (file.stem + ".txt")).read_text() != labels:
            raise ValueError(file)
    for sub in ("images/train", "labels/train"):
        shutil.copytree(source / sub, directory / sub)
    manifest = []
    # One copy per original, excluding the darkened repeats. No validation/video crops.
    stems = [f"{i:04d}_0" for i in [*range(156, 223), *range(325, 329)]] + ["new_32_0"]
    for stem in stems:
        path = source / "images/train" / (stem + ".jpg")
        im = cv2.imread(str(path))
        h, w = im.shape[:2]
        boxes = []
        for line in (source / "labels/train" / (stem + ".txt")).read_text().splitlines():
            _, x, y, a, b = map(float, line.split())
            boxes.append([(x-a/2)*w, (y-b/2)*h, (x+a/2)*w, (y+b/2)*h])
        if not boxes:
            continue
        # Anchor on the thinnest flame. Keep other visible labels, clip at crop edges.
        x1,y1,x2,y2 = min(boxes, key=lambda b:b[3]-b[1])
        for j, scale in enumerate([0.52, 1.65]):
            cw, ch = round(w*scale), round(h*scale)
            left = int(np.clip((x1+x2)/2-cw/2, min(0,w-cw), max(0,w-cw)))
            top = int(np.clip((y1+y2)/2-ch/2, min(0,h-ch), max(0,h-ch)))
            if scale > 1:
                crop = cv2.copyMakeBorder(im, -top, ch-h+top, -left, cw-w+left,
                                          cv2.BORDER_CONSTANT, value=(114,114,114))
            else:
                crop = im[top:top+ch,left:left+cw]
            labels = []
            for a,b,c,d in boxes:
                box = [max(0,a-left),max(0,b-top),min(cw,c-left),min(ch,d-top)]
                if box[2]-box[0] >= 2 and box[3]-box[1] >= 2:
                    labels.append(label(box,cw,ch))
            target = directory / "images/train" / f"focus_{stem}_{j}.jpg"
            if not labels or not cv2.imwrite(str(target),crop):
                raise ValueError(target)
            (directory / "labels/train" / (target.stem+".txt")).write_text("\n".join(labels))
            manifest.append(dict(file=target.name, parent=path.name, sha256=sha256(path),
                                 bounds=[left, top, cw, ch], labels=labels))
    (directory / "manifest.json").write_text(json.dumps(manifest,indent=2))
    config = dict(path=str(directory), train="images/train", val=str(BLUE/"images/val"), names=["flame"])
    (directory / "data.yaml").write_text(yaml.safe_dump(config),encoding="utf8")
    return directory


def compare(folder):
    weights = [("v7", START), ("v11", RUN / NAME / "weights/best.pt")]
    result = compare_flames(folder, weights, EXTRA, HASHES)
    for name,path in weights:
        result["models"][name]["intake_eval"] = score(path)
    result["extra_video_sha256"] = HASHES
    result["derived_train"] = len(read(DATA / NAME / "manifest.json"))
    (ROOT / "outputs/context.json").write_text(json.dumps(result,indent=2),encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare",type=Path)
    args = parser.parse_args()
    if args.compare:
        compare(args.compare)
    else:
        directory = prepare()
        YOLO(START).train(data=str(directory/"data.yaml"),epochs=8,imgsz=640,batch=4,
                          workers=0,device=0,amp=False,seed=42,optimizer="AdamW",lr0=0.00015,
                          warmup_epochs=1,close_mosaic=0,freeze=6,degrees=4,scale=0.18,
                          hsv_h=0.004,hsv_v=0.25,mosaic=0,plots=False,project=str(RUN),name=NAME)
