"""Rebuild the frozen stove-flame ablation, or train and evaluate on development splits only."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "models/runs/r19_u2_640/weights/best.pt"
BASE_SHA = "ca9edd1ef4a50c6333700c6498a22c5d841580e96bcfe0941e95d5a7fb838371"
SOURCE = ROOT / "outputs/r20_candidate_0101/flame"
SELECTION = ROOT / "docs/evidence/flame_ab_selection.json"
# SHA-256 over ordered filename, full image SHA-256 and full annotation SHA-256.
SPLITS = {
    "control": (1421, 892, 1229, "1da4efd449c94486e30a2915792cadb2282c961331801f24d2e76df74b2860f4"),
    "stove": (1481, 952, 1321, "7a0e21726d1aef18032533d6ec4c4e195b6d2088083f4f13208a8320cc7e6841"),
    "dev": (754, 273, 374, "b8f297c3e9f1fc7f787620195f383fc2aef7b55abeaa6a8d0caaab454ea7e4bf"),
    "legacy": (50, 33, 48, "ddd4482ce7558b8153c9d356c3d64f036a6b5049afdb9f260560d4daf2bbca49"),
}
TRAIN = dict(imgsz=640, epochs=12, patience=12, batch=8, workers=0, device=0,
             amp=False, cache=False, seed=42, deterministic=True, optimizer="AdamW",
             lr0=.0001, warmup_epochs=1, warmup_bias_lr=.001, cos_lr=True,
             mosaic=0., close_mosaic=0, degrees=2, scale=.15, translate=.05,
             hsv_h=.002, hsv_s=.15, hsv_v=.15, plots=False, verbose=False)
VAL = dict(split="val", imgsz=640, batch=4, rect=True, half=False, device=0,
           conf=.001, iou=.7, workers=0, plots=False, verbose=False)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def label(image):
    parts = list(image.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def images(folder):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})


def config(folder, key):
    return dict(path=folder.as_posix(), names=["flame"],
                train=f"{key}/images" if key in ("control", "stove") else "control/images",
                val="legacy/images" if key == "legacy" else "dev/images")


def prepare(folder):
    spec = json.loads(SELECTION.read_text(encoding="utf8"))
    wanted = set(spec["control"])
    base = [p for p in images(SOURCE / "images/train") if sha(p)[:16] in wanted]
    if len(base) != len(wanted):
        raise ValueError("Unexpected source inventory or ambiguous digest prefix")
    folder.mkdir(parents=True, exist_ok=False)
    for key, files in (("control", base), ("stove", base), ("dev", images(SOURCE / "images/val")),
                       ("legacy", images(ROOT / "data/processed/r19/flame_u2/val/images"))):
        for child in ("images", "labels"):
            (folder / key / child).mkdir(parents=True)
        for src in files:
            target = folder / key / "images" / src.name
            shutil.copyfile(src, target)
            shutil.copyfile(label(src), label(target))
        (folder / f"{key}.yaml").write_text(
            yaml.safe_dump(config(folder, key), allow_unicode=True), encoding="utf8")
    for name, rel in spec["additional"].items():
        src = (ROOT / rel).resolve()
        if (not src.is_relative_to(ROOT / "data/incoming") or src.parts[-3:-1] != ("train", "images")
                or Path(name).name != name):
            raise ValueError(rel)
        target = folder / "stove/images" / name
        lines = []
        for line in label(src).read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                cls, x, y, w, h = line.split()
                if cls not in ("0", "1"):
                    raise ValueError(src)
                lines.append(f"0 {x} {y} {w} {h}")
        shutil.copyfile(src, target)
        label(target).write_text("\n".join(lines) + "\n", encoding="utf8", newline="\r\n")


def check(folder):
    if sha(BASE) != BASE_SHA:
        raise ValueError("Starting checkpoint changed")
    seen = {}
    for key, expected in SPLITS.items():
        if yaml.safe_load((folder / f"{key}.yaml").read_text(encoding="utf8")) != config(folder, key):
            raise ValueError(f"Unexpected {key} configuration")
        paths = images(folder / key / "images")
        digest = hashlib.sha256()
        npos = boxes = 0
        seen[key] = set()
        sort_key = (lambda p: p.name.casefold()) if key in ("dev", "legacy") else (lambda p: p.name)
        for image in sorted(paths, key=sort_key):
            h, lab = sha(image), label(image)
            seen[key].add(h)
            digest.update(f"{image.name}\t{h}\t{sha(lab)}\n".encode())
            n = sum(bool(s.strip()) for s in lab.read_text(encoding="utf-8-sig").splitlines())
            npos += n > 0
            boxes += n
        actual = len(paths), npos, boxes, digest.hexdigest()
        if actual != expected:
            raise ValueError(f"Changed split {key}: {actual}")
        print("PASS", key, *actual, flush=True)
    if not seen["control"] < seen["stove"] or len(seen["stove"] - seen["control"]) != 60:
        raise ValueError("Invalid extra training images")
    if seen["stove"] & (seen["dev"] | seen["legacy"]):
        raise ValueError("Training/validation image overlap")


def save(path, row):
    with path.open("x", encoding="utf8") as f:
        json.dump(row, f, indent=2, allow_nan=False)


def operating_point(rows, split):
    """At confidence 0.45, count IoU-0.50 matches separately from the AP sweep."""
    images_n, positives, boxes, _ = SPLITS[split]
    totals = {k: sum(int(m[k]) for m in rows) for k in ("tp", "fp", "fn")}
    negatives = [m for m in rows if m["tp"] + m["fn"] == 0]
    if (len(rows) != images_n or len(negatives) != images_n - positives
            or totals["tp"] + totals["fn"] != boxes):
        raise ValueError("Unexpected image or target counts at fixed confidence")
    return dict(conf=.45, match_iou=.50, **totals, negative_images=len(negatives),
                false_positive_images=sum(int(m["fp"] > 0) for m in negatives))


def evaluate(folder, run, name, weight, *, splits=("dev",)):
    from ultralytics import YOLO

    digest = sha(weight)
    for key in splits:
        tag = f"{name}_{key}"
        metrics = YOLO(str(weight)).val(
            data=str(folder / f"{key}.yaml"), project=str(run), name=tag, **VAL)
        box = metrics.box
        counts = len(box.image_metrics), int(metrics.nt_per_image.sum()), int(metrics.nt_per_class.sum())
        if counts != SPLITS[key][:3] or sha(weight) != digest:
            raise ValueError(f"Unexpected evaluation inputs for {tag}")
        row = dict(model=name, sha256=digest, split=key, counts=counts, split_sha256=SPLITS[key][3],
                   map50=float(box.map50), map75=float(box.map75), map50_95=float(box.map),
                   precision=float(box.mp), recall=float(box.mr),
                   ap_by_iou=[float(x) for x in box.all_ap[0]])
        fixed = YOLO(str(weight)).val(
            data=str(folder / f"{key}.yaml"), project=str(run), name=tag + "_fixed",
            **dict(VAL, conf=.45))
        row["operating_point"] = operating_point(list(fixed.box.image_metrics.values()), key)
        save(run / f"{tag}.json", row)
        print(tag, row, flush=True)


def verify_training_inputs(trainer, *, train_split=None):
    expected = train_split if train_split is not None else SPLITS[trainer.args.name]
    for key, loader, fingerprint in [(trainer.args.name, trainer.train_loader, expected),
                                     ("dev", trainer.test_loader, SPLITS["dev"])]:
        ds = loader.dataset
        boxes = [len(r["cls"]) for r in ds.labels]
        if (len(ds), sum(bool(n) for n in boxes), sum(boxes)) != fingerprint[:3]:
            raise ValueError(f"Loader changed {key} counts")


def execute(folder, run, include_960):
    import gc

    import torch
    import ultralytics

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    run.mkdir(parents=True, exist_ok=False)
    save(run / "protocol.json", dict(ultralytics=ultralytics.__version__, torch=torch.__version__,
                                     train=TRAIN, val=VAL, splits=SPLITS, start_sha256=BASE_SHA))
    evaluate(folder, run, "u2_640", BASE)
    if include_960:
        evaluate(folder, run, "u2_960", ROOT / "models/runs/r19_u2_960/weights/best.pt")
    for key in ("control", "stove"):
        check(folder)
        gc.collect()
        torch.cuda.empty_cache()
        model = ultralytics.YOLO(str(BASE))
        model.add_callback("on_train_start", verify_training_inputs)
        model.train(data=str(folder / f"{key}.yaml"), project=str(run), name=key, **TRAIN)
        best = Path(model.trainer.best).resolve()
        if best != run / key / "weights/best.pt" or not best.is_file():
            raise RuntimeError(f"Unexpected checkpoint {best}")
        del model
        gc.collect()
        torch.cuda.empty_cache()
        evaluate(folder, run, key, best)
    check(folder)
    print("Completed both arms. Validation only.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "check", "run"])
    parser.add_argument("--folder", type=Path, default=ROOT / "outputs/flame_ab_0101")
    parser.add_argument("--run", type=Path, default=ROOT / "models/runs/flame_ab_0101")
    parser.add_argument("--include-960", action="store_true", help="Only after the separate U2-960 run finishes")
    args = parser.parse_args()
    folder = args.folder.resolve()
    if args.action == "prepare":
        prepare(folder)
    check(folder)
    if args.action == "run":
        os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true")
        execute(folder, args.run.resolve(), args.include_960)


if __name__ == "__main__":
    main()
