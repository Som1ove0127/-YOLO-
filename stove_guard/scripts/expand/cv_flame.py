"""5 折交叉验证火焰检测（YOLO11n），给出 mAP50 的均值与标准差。

用途：单个 34 图 / 25 框的留出集只能给出一个数，无法说明波动。
在 249 张已标注数据上做 5 折（按"是否含目标"分层），每折独立训练、
用该折的验证子集评测，得到 5 个 mAP50，报告 mean ± std。

产物：
  data/processed/r19/cv/fold{1..5}/        每折的 train/val 硬链接与 data.yaml
  data/processed/r19/cv/runs/              ultralytics 训练目录
  docs/evidence/r19/cv_flame.json          5 折逐项指标 + 汇总

用法：
  python scripts/expand/cv_flame.py [--folds 5] [--epochs 80] [--imgsz 640]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[2]          # stove_guard/
SRC_DEFAULT = ROOT / "data/processed/round18/flame"
OUT = ROOT / "data/processed/r19/cv"
WEIGHTS = ROOT / "models/pretrained/yolo11n.pt"
EVIDENCE = ROOT / "docs/evidence/r19"


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_folds(src: Path, folds: int, names: list[str], seed: int = 42) -> list[dict]:
    images = sorted((src / "images/train").glob("*.jpg"))
    if not images:
        raise SystemExit(f"no images under {src / 'images/train'}")
    pos, neg = [], []
    for img in images:
        lbl = src / "labels/train" / (img.stem + ".txt")
        text = lbl.read_text(encoding="utf-8").strip() if lbl.is_file() else ""
        (pos if text else neg).append(img)

    rng = random.Random(seed)
    rng.shuffle(pos)
    rng.shuffle(neg)
    chunks = []
    for items in (pos, neg):
        size = len(items) // folds
        rest = len(items) - size * folds
        start = 0
        for i in range(folds):
            extra = 1 if i < rest else 0
            chunks.append((i, items[start:start + size + extra]))
            start += size + extra
    per_fold: dict[int, list[Path]] = {}
    for idx, part in chunks:
        per_fold.setdefault(idx, []).extend(part)

    specs = []
    for i in range(folds):
        val_imgs = sorted(per_fold.get(i, []))
        val_set = {p.name for p in val_imgs}
        train_imgs = [p for p in images if p.name not in val_set]
        fold_dir = OUT / f"{src.parent.name}_{src.name}" / f"fold{i + 1}"
        for split, files in (("train", train_imgs), ("val", val_imgs)):
            for img in files:
                link_or_copy(img, fold_dir / "images" / split / img.name)
                lbl = src / "labels/train" / (img.stem + ".txt")
                if lbl.is_file():
                    link_or_copy(lbl, fold_dir / "labels" / split / lbl.name)
        yaml_path = fold_dir / "data.yaml"
        header = ("path: %s\ntrain: images/train\nval: images/val\nnames:\n"
                  % str(fold_dir).replace("\\", "/"))
        yaml_path.write_text(header + "".join("- %s\n" % n for n in names),
                             encoding="utf-8")
        specs.append({
            "fold": i + 1,
            "yaml": yaml_path,
            "train": len(train_imgs),
            "val": len(val_imgs),
        })
    print(f"[folds] {folds} folds from {len(images)} images "
          f"({len(pos)} positive / {len(neg)} empty)")
    return specs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--src", default=str(SRC_DEFAULT),
                    help="数据集目录（需含 images/train 与 labels/train）")
    ap.add_argument("--names", default="flame", help="类别名，逗号分隔")
    ap.add_argument("--weights", default=str(WEIGHTS), help="初始化权重")
    args = ap.parse_args()

    from ultralytics import YOLO

    src = Path(args.src)
    names = [n.strip() for n in args.names.split(",") if n.strip()]
    specs = build_folds(src, args.folds, names, args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for spec in specs:
        name = f"cv_fold{spec['fold']}_{args.imgsz}"
        print(f"\n=== fold {spec['fold']}/{args.folds}: "
              f"train={spec['train']} val={spec['val']} ===", flush=True)
        model = YOLO(args.weights)
        model.train(
            data=str(spec["yaml"]),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            project=str(OUT / "runs"),
            name=name,
            exist_ok=True,
            seed=args.seed,
            deterministic=True,
            patience=30,
            plots=False,
            verbose=False,
            val=True,
        )
        metrics = model.val(
            data=str(spec["yaml"]), split="val", imgsz=args.imgsz,
            device=args.device, batch=args.batch, plots=False, verbose=False,
        )
        val_boxes = 0
        for lbl in (spec["yaml"].parent / "labels/val").glob("*.txt"):
            val_boxes += len(lbl.read_text(encoding="utf-8").split())
        val_boxes //= 5 if val_boxes else 1   # 5 fields per box line

        record = {
            "fold": spec["fold"],
            "train_images": spec["train"],
            "val_images": spec["val"],
            "val_boxes": val_boxes,
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "weights": str(Path(model.trainer.save_dir) / "weights/best.pt"),
        }
        results.append(record)
        print(f"[fold {spec['fold']}] mAP50={record['map50']:.4f} "
              f"P={record['precision']:.3f} R={record['recall']:.3f}", flush=True)

    maps = [r["map50"] for r in results]
    summary = {
        "folds": args.folds,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "weights": args.weights,
        "map50_mean": mean(maps),
        "map50_std": stdev(maps) if len(maps) > 1 else 0.0,
        "map50_min": min(maps),
        "map50_max": max(maps),
        "per_fold": results,
    }
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    out = EVIDENCE / ("cv_%s_%d.json" % (src.name, args.imgsz))
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[summary] mAP50 = {summary['map50_mean']:.4f} ± {summary['map50_std']:.4f} "
          f"(min {summary['map50_min']:.4f} / max {summary['map50_max']:.4f})")
    print(f"[written] {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
