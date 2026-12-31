"""用 round18 定稿的训练配方在扩样本数据集上重训（可比性优先）。

配方与 scripts/train_round18.py 的 OPTIONS 完全一致：
  freeze=8, AdamW, warmup 2, cos_lr, mosaic .15, close_mosaic 6, degrees 4, scale .32,
  hsv(.002/.25/.20), deterministic, amp=False, workers=0
只改 imgsz / epochs / lr0 / 数据集与起始权重，便于回答"扩样本本身有没有用"。

用法：
  python scripts/expand/train_recipe.py flame --weights models/pretrained/yolo11s.pt \
      --data data/processed/r19/flame_v2/data.yaml --name r19_s_640_fz8 --epochs 120
  python scripts/expand/train_recipe.py cookware --weights models/pretrained/yolo11n.pt \
      --data data/processed/r19/cookware_v2/data.yaml --name r19_pot_640 --epochs 120
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "docs/evidence/r19"

OPTIONS = dict(patience=40, batch=8, freeze=8, lr0=.0008, imgsz=640, device=0, workers=0,
               amp=False, cache=False, optimizer="AdamW", warmup_epochs=2, cos_lr=True,
               mosaic=.15, close_mosaic=6, degrees=4, scale=.32, hsv_h=.002, hsv_s=.25,
               hsv_v=.20, deterministic=True, channels_last=False, plots=False, verbose=False)


def evaluate(weights: Path, data_yaml: Path, split: str, imgsz: int, device: str) -> dict:
    from ultralytics import YOLO

    r = YOLO(str(weights)).val(data=str(data_yaml), split=split, imgsz=imgsz, device=device,
                              batch=8, plots=False, verbose=False)
    return {"map50": round(float(r.box.map50), 4), "map50_95": round(float(r.box.map), 4),
            "precision": round(float(r.box.mp), 4), "recall": round(float(r.box.mr), 4)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["flame", "cookware"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--freeze", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--lr0", type=float, default=.0008)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from ultralytics import YOLO

    data_yaml = Path(args.data) if Path(args.data).is_absolute() else ROOT / args.data
    weights = Path(args.weights) if Path(args.weights).is_absolute() else ROOT / args.weights
    if not data_yaml.is_file():
        raise SystemExit("数据集不存在：%s" % data_yaml)
    if not weights.is_file():
        raise SystemExit("起始权重不存在：%s" % weights)

    cfg = dict(OPTIONS, imgsz=args.imgsz, epochs=args.epochs, freeze=args.freeze,
               lr0=args.lr0, seed=args.seed, batch=args.batch, workers=args.workers)
    runs = ROOT / "models/runs"
    YOLO(str(weights)).train(data=str(data_yaml), project=str(runs), name=args.name, **cfg)
    best = runs / args.name / "weights/best.pt"
    print("[weights] %s" % best, flush=True)

    out = {"name": args.name, "task": args.task, "weights": str(best), "settings": cfg,
           "data": str(data_yaml), "splits": {}}
    targets = [("val", data_yaml, "val"), ("test", data_yaml, "test")]
    ext = data_yaml.parent / "external.yaml"
    if ext.is_file():
        targets.append(("external", ext, "test"))
    for tag, yml, split in targets:
        try:
            out["splits"][tag] = evaluate(best, yml, split, args.imgsz, "0")
            print("%-9s mAP50=%.4f P=%.3f R=%.3f" % (tag, out["splits"][tag]["map50"],
                                                     out["splits"][tag]["precision"],
                                                     out["splits"][tag]["recall"]), flush=True)
        except Exception as exc:  # 分割不存在时跳过
            print("skip %s: %s" % (tag, str(exc)[:120]), flush=True)
    EV.mkdir(parents=True, exist_ok=True)
    (EV / ("train_%s.json" % args.name)).write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[saved] %s" % (EV / ("train_%s.json" % args.name)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
