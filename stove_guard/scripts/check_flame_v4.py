"""Compare flame weights on development diagnostics, with original video frames."""

import json
from pathlib import Path

import cv2
from ultralytics import YOLO

from stove_guard.dataset_integrity import sha256
from stove_guard.detection_evaluation import match_boxes

root = Path(__file__).resolve().parents[1]
base = root / "data/processed/flame_candidate_v3_reviewed"
review = json.loads(
    (root / "docs/evidence/local_video_review.json").read_text(encoding="utf8")
)
out = root / "outputs/flame_upgrade"
out.mkdir(exist_ok=True)


def cases(folder):
    for split in ("test", "val"):
        for p in sorted((base / "images" / split).glob("*.jpg")):
            image = cv2.imread(str(p))
            h, w = image.shape[:2]
            targets = []
            for line in (
                (base / "labels" / split / p.with_suffix(".txt").name)
                .read_text()
                .splitlines()
            ):
                if line.strip():
                    _, x, y, a, b = map(float, line.split())
                    targets.append(
                        {
                            "xyxy": [
                                (x - a / 2) * w,
                                (y - b / 2) * h,
                                (x + a / 2) * w,
                                (y + b / 2) * h,
                            ]
                        }
                    )
            yield split, p.name, image, targets
    for p in sorted((root / "outputs/defense_demo_pack/inputs").glob("*.jpg")):
        yield "demo", p.name, cv2.imread(str(p)), None
    for key, r in review["inference"].items():
        name = key.removesuffix("_recognition")
        video = next(folder.glob(name + ".*"))
        if sha256(video) != r["video_sha256"]:
            raise ValueError(video)
        cap = cv2.VideoCapture(str(video))
        try:
            for sample in r["samples"]:
                cap.set(1, sample["frame"])
                ok, image = cap.read()
                if not ok:
                    raise ValueError(sample)
                yield name, str(sample["seconds"]), image, None
            intervals = {"quiz_48s": (15, 50), "monitor_47s": (44, 161)}
            if name in intervals:
                for sec in range(*intervals[name]):
                    cap.set(
                        cv2.CAP_PROP_POS_FRAMES, round(sec * cap.get(cv2.CAP_PROP_FPS))
                    )
                    ok, image = cap.read()
                    if not ok:
                        raise ValueError(sec)
                    yield name + "_1fps", str(sec), image, None
        finally:
            cap.release()


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    weights = {
        "old": "gc_kitchen_v6_baseline_10ep_noamp",
        "v4": "flame_v4",
        "v5": "flame_v5",
    }
    paths = {
        k: root / "models/runs" / v / "weights/best.pt" for k, v in weights.items()
    }
    paths["v5_last"] = paths["v5"].with_name("last.pt")
    paths["v6"] = root / "models/runs/flame_v6/weights/best.pt"
    paths["v6_last"] = paths["v6"].with_name("last.pt")
    models = {k: YOLO(p) for k, p in paths.items()}
    report = {
        "nms_iou": 0.7,
        "weights": {k: sha256(v) for k, v in paths.items()},
        "imgsz": 640,
        "conf": 0.45,
        "iou": 0.5,
        "caveat": "Development only. Videos have no ground truth. Val used in training selection.",
        "rows": [],
    }
    for group, name, image, targets in cases(args.folder):
        row = {"group": group, "name": name, "targets": targets}
        for key, model in models.items():
            r = model.predict(
                image,
                classes=[0],
                iou=0.7,
                conf=0.45,
                imgsz=640,
                device=0,
                verbose=False,
            )[0]
            boxes = [
                {"xyxy": b.xyxy[0].tolist(), "confidence": float(b.conf.item())}
                for b in r.boxes
            ]
            row[key] = {"boxes": boxes}
            if targets is not None:
                row[key].update(match_boxes(boxes, targets))
            if boxes:
                cv2.imwrite(str(out / f"{group}_{name}_{key}.jpg"), r.plot())
        report["rows"].append(row)
    (out / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    for g in sorted({x["group"] for x in report["rows"]}):
        rows = [x for x in report["rows"] if x["group"] == g]
        for k in models:
            if k in ("old", "v5_last", "v6", "v6_last"):
                print(
                    g,
                    k,
                    [r["name"] for r in rows if r[k]["boxes"]],
                    {m: sum(r[k].get(m, 0) for r in rows) for m in ("tp", "fp", "fn")},
                )


if __name__ == "__main__":
    main()
