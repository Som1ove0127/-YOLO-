"""在扩样本数据集上训练火焰检测模型，并在外部留出集上评测。

数据集默认 data/processed/r19/flame_v2（由 scripts/expand/merge_r19.py 生成）：
  train = round18 火焰（去掉 val）+ r19 人工校对帧
  val   = round18 里抽出的验证子集
  test  = data/processed/round13_v2_1/flame 的 test 分割（34 张，与 round18 口径一致）
  跨域留出集见同目录 external.yaml（data/external_test/round15/flame，35 张），单独评测

用法：
  python scripts/expand/train_flame.py --imgsz 640 --name r19_s_640
  python scripts/expand/train_flame.py --imgsz 960 --name r19_s_960 --epochs 120
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/evidence/r19"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/processed/r19/flame_v2/data.yaml"))
    ap.add_argument("--weights", default=str(ROOT / "models/pretrained/yolo11s.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default="r19")
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from ultralytics import YOLO

    data_yaml = Path(args.data)
    if not data_yaml.is_file():
        raise SystemExit("数据集不存在：%s（先跑 merge_r19.py --apply）" % data_yaml)

    runs = ROOT / "models/runs"
    model = YOLO(args.weights)
    model.train(
        data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, workers=args.workers, project=str(runs), name=args.name,
        exist_ok=True, seed=args.seed, deterministic=True, patience=40,
        plots=False, verbose=False, val=True,
    )
    best = runs / args.name / "weights/best.pt"
    print("[weights] %s" % best, flush=True)

    out: dict = {"weights": str(best), "imgsz": args.imgsz, "epochs": args.epochs, "splits": {}}
    ds_root = data_yaml.parent
    for split in ("val", "test"):
        img_dir = ds_root / split / "images"
        lbl_dir = ds_root / split / "labels"
        imgs = sorted(img_dir.glob("*.jpg")) if img_dir.is_dir() else []
        boxes = 0
        for img in imgs:
            lbl = lbl_dir / (img.stem + ".txt")
            if lbl.is_file():
                boxes += len([l for l in lbl.read_text(encoding="utf-8").splitlines() if l.strip()])
        m = model.val(data=str(data_yaml), split=split, imgsz=args.imgsz,
                      device=args.device, batch=args.batch, plots=False, verbose=False)
        out["splits"][split] = {
            "images": len(imgs),
            "boxes": boxes,
            "map50": float(m.box.map50),
            "map50_95": float(m.box.map),
            "precision": float(m.box.mp),
            "recall": float(m.box.mr),
        }
        print("[%s] images=%d boxes=%d mAP50=%.4f P=%.3f R=%.3f" % (
            split, len(imgs), boxes,
            out["splits"][split]["map50"],
            out["splits"][split]["precision"], out["splits"][split]["recall"]), flush=True)

    EVIDENCE.mkdir(parents=True, exist_ok=True)
    p = EVIDENCE / ("train_%s_%d.json" % (args.name, args.imgsz))
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[written] %s" % p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
