"""Compare cookware NMS and scale on grouped validation data before looking at test."""
import argparse
from pathlib import Path
import json

import cv2
from ultralytics import YOLO
from stove_guard.detection_evaluation import match_boxes, iou
from stove_guard.dataset_integrity import sha256
from stove_guard.profiles import POT

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/processed/kitchen_safety_pot_v2_grouped"
OUT = ROOT / "outputs/round12"


def metrics(tp, fp, fn):
    return dict(tp=tp, fp=fp, fn=fn, precision=round(tp / max(tp+fp, 1), 5),
                recall=round(tp / max(tp+fn, 1), 5), f1=round(2*tp / max(2*tp+fp+fn, 1), 5))


def count(rows, conf, overlap):
    tp = fp = fn = 0
    for truth, detections in rows:
        kept = []
        for box in sorted(detections, key=lambda b: -b[4]):
            if box[4] >= conf and not any(iou(box, b["xyxy"]) > overlap for b in kept):
                kept.append(dict(xyxy=box[:4], confidence=box[4]))
        result = match_boxes(kept, truth)
        tp += result["tp"]
        fp += result["fp"]
        fn += result["fn"]
    return metrics(tp, fp, fn)


def infer(net, split, size, conf=.18, nms=.7):
    files = sorted((BASE/"images"/split).glob("*.jpg"))
    assert len(files) == {"val":1162, "test":1232}[split]
    rows = []
    for i in range(0, len(files), 8):
        batch = files[i:i+8]
        results = net.predict([cv2.imread(str(f)) for f in batch], conf=conf, iou=nms,
                              device=0, imgsz=size, verbose=False)
        for f, result in zip(batch, results, strict=True):
            truth = []
            for line in (BASE/"labels"/split/(f.stem+".txt")).read_text().strip().splitlines():
                _, x, y, a, b = map(float, line.split())
                truth.append({"xyxy":[x-a/2, y-b/2, x+a/2, y+b/2]})
            preds = [b+[c] for b,c in zip(result.boxes.xyxyn.tolist(),result.boxes.conf.tolist(),strict=True)]
            rows.append((truth, preds))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["v2", "v5"], default="v2")
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    weights = ROOT / (POT["v2"] if args.model == "v2" else "models/runs/pot_v5_clean/weights/best.pt")
    model = YOLO(weights)
    assert list(model.names.values()) == ["cookware"]
    results = {"weights":sha256(weights), "val":[], "test":[]}
    for size in (640, 800, 960):
        rows = infer(model, "val", size)
        for conf in (.2,.25,.3,.32,.35,.38,.4,.45,.5):
            for overlap in (.35,.45,.5,.55,.7):
                results["val"].append(dict(size=size, conf=conf, nms=overlap, **count(rows,conf,overlap)))
        print(size, max(results["val"],key=lambda t:t["f1"]), flush=True)
    baseline = next(t for t in results["val"] if (t["size"],t["conf"],t["nms"])==(640,.35,.5))
    # Prefer equal or lower false positives and no more than 1 point recall loss vs deployed V2.
    eligible = [t for t in results["val"] if t["fp"] <= 193 and t["recall"] >= .842]
    best = max(eligible, key=lambda t:(t["f1"],-t["size"]), default=baseline)
    results.update(selected=best, eligible=len(eligible))
    path = OUT / ("pot_"+args.model+".json")
    path.write_text(json.dumps(results,indent=2))
    results["native_val"] = []
    for choice in (baseline,best):
        if results["test"] and choice == baseline:
            continue
        params = {k: choice[k] for k in ("size", "conf", "nms")}
        direct = infer(model, "val", **params)
        results["native_val"].append(dict(**params, **count(direct, 0, 1)))
        rows = infer(model, "test", **params)
        results["test"].append(dict(size=choice["size"],conf=choice["conf"],nms=choice["nms"],
                                    **count(rows,0,1)))
    path.write_text(json.dumps(results,indent=2))
    print("selected",best,"test",results["test"])


if __name__ == "__main__":
    main()
