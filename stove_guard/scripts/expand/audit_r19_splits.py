"""Read-only audit of local R19 datasets. Only counts and evaluation IDs leave data/."""
import csv
import hashlib
import json
from collections import Counter
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
R19 = DATA / "r19"
OUT = ROOT / "docs/evidence/r19"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@cache
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def label_path(p):
    if p.parent.name == "images":
        return p.parent.parent / "labels" / (p.stem + ".txt")
    return p.parents[2] / "labels" / p.parent.name / (p.stem + ".txt")


def inspect(folder):
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not paths:
        raise ValueError(folder)
    labels = [label_path(p) for p in paths]
    counts = [len(p.read_text(encoding="utf8").strip().splitlines()) for p in labels]
    hashes = {sha(p) for p in paths}
    return paths, hashes, dict(images=len(paths), unique=len(hashes), boxes=sum(counts), empty=counts.count(0))


def check_gt(paths, split):
    boxes = []
    for p in paths:
        with Image.open(p) as img:
            w, h = img.size
        for line in label_path(p).read_text().splitlines():
            c, x, y, a, b = map(float, line.split())
            boxes.append((p.name, c, round((x-a/2)*w, 2), round((y-b/2)*h, 2),
                          round((x+a/2)*w, 2), round((y+b/2)*h, 2)))
    for model in ("r18s", "r19ft"):
        rows = read_csv(OUT / "preds" / f"{model}_{split}.gt.csv")
        exported = [(r["image"], *(float(r[k]) for k in ("cls","x1","y1","x2","y2"))) for r in rows]
        if sorted(boxes) != sorted(exported):
            raise ValueError(f"gt mismatch: {model} {split}")


@cache
def jpeg95(p):
    image = cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), 1)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError(p)
    return hashlib.sha256(buf).hexdigest()


def traced(path, record):
    expected = record.get("image_sha") or record["image_sha256"]
    if sha(path) == expected:
        return True
    source = (ROOT / record["image"] if "image_sha256" in record else
              DATA / "round13_v2_1" / record["task"] / "images" / record["split"] / record["image"])
    return source.is_file() and sha(source) == expected and jpeg95(source) == sha(path)


def main():
    old = json.loads((DATA / "round13_v2_1/lock.json").read_text(encoding="utf8"))
    new = read_csv(ROOT / "outputs/round15_prep/manifest.csv")
    audit, inventory = {}, {}
    for task in ("flame", "cookware"):
        folders = dict(parent=DATA / "round18" / task / "images/train",
                       parent_val=DATA / "round13_v2_1" / task / "images/val",
                       train=R19 / f"{task}_v2/train/images", val=R19 / f"{task}_v2/val/images",
                       test=DATA / "round13_v2_1" / task / "images/test",
                       external=ROOT / "data/external_test/round15" / task / "images")
        if task == "flame":
            folders["ft"] = R19 / "flame_v3/train/images"
        sets = {key: inspect(folder) for key, folder in folders.items()}
        details = audit[task] = {"counts": {k:v[2] for k,v in sets.items()}}
        details["shared_sha256"] = {f"{a}/{b}": len(sets[a][1] & sets[b][1])
                                    for a in ("parent","parent_val","train","val","ft") if a in sets
                                    for b in ("val","test","external") if a != b}
        details["shared_sha256"]["test/external"] = len(sets["test"][1] & sets["external"][1])
        metadata = json.loads((DATA / "round18" / task / "sources.json").read_text(encoding="utf8"))
        details["parent_missing_source"] = sum(not metadata.get(p.stem, {}).get("source") for p in sets["parent"][0])
        catalogue = {r["uid"]: r for r in old + new if r["task"] == task}
        for split in ("test", "external"):
            paths = sets[split][0]
            records = [catalogue[p.stem] for p in paths]
            if any(sha(p) != (r.get("image_sha") or r["image_sha256"]) for p,r in zip(paths, records)):
                raise ValueError(f"manifest hash mismatch: {task} {split}")
            details[split] = dict(sources=Counter(r["source"] for r in records),
                                  groups=len({r["group"] for r in records}))
            if task == "flame":
                check_gt(paths, split)
                inventory[split] = {p.name:str(r["group"]) for p,r in zip(paths, records)}
            for subset in ("parent", "train", "ft"):
                if subset not in sets:
                    continue
                verified = [catalogue[p.stem] for p in sets[subset][0] if p.stem in catalogue
                            and traced(p, catalogue[p.stem])]
                shared = Counter(r["source"] for r in verified if r["source"] in details[split]["sources"])
                details[split][f"traced_{subset}"] = len(verified)
                details[split][f"known_shared_sources_{subset}"] = shared
                groups = {(r["source"], r["group"]) for r in verified}
                details[split][f"shared_known_groups_{subset}"] = len(groups & {(r["source"], r["group"]) for r in records})
        if task == "flame":
            for version in ("flame_v2","flame_v3"):
                check_gt(inspect(R19 / version / "test/images")[0], "test")
                if inspect(R19 / version / "test/images")[1] != sets["test"][1]:
                    raise ValueError(f"{version} test mismatch")
            details["ft_video_frames"] = Counter(p.stem.split("_")[0] for p in sets["ft"][0] if "_" in p.stem)
        cv = R19 / "cv"
        if task == "cookware":
            cv /= "round18_cookware"
        folds = []
        records = json.loads((OUT / f"cv_{task}_640.json").read_text(encoding="utf8"))["per_fold"]
        for record in records:
            sub = cv / f"fold{record['fold']}/images"
            _, tr, train = inspect(sub / "train")
            _, va, val = inspect(sub / "val")
            folds.append(dict(fold=record["fold"], reported=[record["train_images"],record["val_images"]],
                              actual=[train["images"],val["images"]], shared_sha256=len(tr & va),
                              reported_boxes=record["val_boxes"], actual_boxes=val["boxes"]))
        details["folds"] = folds
    for name, obj in (("audit_splits", audit), ("audit_images", inventory)):
        (OUT / f"{name}.json").write_text(json.dumps(obj, indent=2, ensure_ascii=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
