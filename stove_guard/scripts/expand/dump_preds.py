"""鎶婇獙璇佺绾匡紙model.val锛夌湡瀹炶緭鍑虹殑妫€娴嬬粨鏋滀笌鐪熷€煎鍑烘垚 CSV锛屼緵绗笁鏂圭嫭绔嬪绠?AP銆?
涓轰粈涔堣璧?val 鑰屼笉鏄?predict锛歶ltralytics 鐨?val 鎸夋壒娆″仛鏈€灏忕煩褰?letterbox锛坮ect锛夛紝
predict 鍥哄畾鏂瑰浘 letterbox锛屽悓涓€鏉冮噸涓よ€呯殑妫€娴嬫浼氭湁宸紓锛堝疄娴?mAP50 0.79 vs 0.62锛夈€?瑕佽绗笁鏂?澶嶇畻鍑烘潵鐨勬暟"鍜岃鏂囬噷鍐欑殑鏁颁竴鑷达紝蹇呴』瀵煎嚭楠岃瘉绠＄嚎鏈韩鐨勮緭鍑恒€?
鐢ㄦ硶锛?    python scripts/expand/dump_preds.py --weights models/runs/r18_flame_s_42/weights/best.pt \
        --data data/processed/r19/flame_v2/data.yaml --split test --name r18s_test

杈撳嚭锛坉ocs/evidence/r19/preds/锛夛細
    <name>.pred.csv   image,conf,x1,y1,x2,y2      # 鍍忕礌鍧愭爣锛屽乏涓?鍙充笅
    <name>.gt.csv     image,cls,x1,y1,x2,y2
    <name>.meta.json  鏉冮噸銆佹暟鎹€乮mgsz銆乧onf銆乮ou銆佸浘鍍忔暟銆佹鏁般€乽ltralytics 鎶ュ憡鐨?mAP50

鐒跺悗鍐嶈窇锛?    python scripts/expand/verify_ap.py --preds .../r18s_test.pred.csv --gt .../r18s_test.gt.csv
涓ゆ潯鍛戒护鐨?mAP50 搴斿綋涓€鑷达紙宸紓鍙潵鑷?CSV 鐨勫潗鏍囪垗鍏ワ級銆?"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/evidence/r19/preds"


def load_split(data_yaml: Path, split: str) -> tuple[Path, list[Path]]:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    base = Path(cfg.get("path") or data_yaml.parent)
    if not base.is_absolute():
        base = (data_yaml.parent / base).resolve()
    rel = cfg.get(split)
    if isinstance(rel, list):
        rel = rel[0]
    img_dir = (base / rel).resolve() if not Path(rel).is_absolute() else Path(rel)
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    return img_dir, images


def gt_rows(img_dir: Path, images: list[Path]) -> list[list]:
    from PIL import Image

    rows: list[list] = []
    for img in images:
        lbl = img_dir.parent / "labels" / (img.stem + ".txt")
        if not lbl.is_file():
            continue
        with Image.open(img) as im:
            w, h = im.size
        for line in lbl.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cls, cx, cy, bw, bh = parts[:5]
            cx, cy, bw, bh = (float(v) for v in (cx, cy, bw, bh))
            rows.append([img.name, int(cls),
                         round((cx - bw / 2) * w, 2), round((cy - bh / 2) * h, 2),
                         round((cx + bw / 2) * w, 2), round((cy + bh / 2) * h, 2)])
    return rows


def pred_rows(img_dir: Path, labels_dir: Path) -> list[list]:
    from PIL import Image

    rows: list[list] = []
    for txt in sorted(labels_dir.glob("*.txt")):
        img = img_dir / (txt.stem + ".jpg")
        if not img.is_file():
            img = next(img_dir.glob(txt.stem + ".*"), None)
        if img is None:
            continue
        with Image.open(img) as im:
            w, h = im.size
        for line in txt.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 6:  # cls cx cy w h conf
                continue
            _, cx, cy, bw, bh, conf = parts[:6]
            cx, cy, bw, bh, conf = (float(v) for v in (cx, cy, bw, bh, conf))
            rows.append([img.name, round(conf, 5),
                         round((cx - bw / 2) * w, 2), round((cy - bh / 2) * h, 2),
                         round((cx + bw / 2) * w, 2), round((cy + bh / 2) * h, 2)])
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--name", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=8, help="val 的 rect 分组随 batch 变化，mAP50 约抖动 ±0.5pp，需与论文口径一致")
    args = ap.parse_args()

    from ultralytics import YOLO

    img_dir, images = load_split(Path(args.data), args.split)
    print("images: %d  (%s)" % (len(images), img_dir), flush=True)

    model = YOLO(args.weights)
    res = model.val(data=args.data, split=args.split, imgsz=args.imgsz, conf=args.conf,
                    iou=args.iou, device=args.device, batch=args.batch, workers=0, plots=False,
                    save_txt=True, save_conf=True, project=str(ROOT / "runs/xcheck"),
                    name=args.name, exist_ok=True, verbose=False)
    labels_dir = Path(res.save_dir) / "labels"
    print("ultralytics mAP50: %.4f   P %.4f   R %.4f"
          % (res.box.map50, res.box.mp, res.box.mr), flush=True)

    preds = pred_rows(img_dir, labels_dir)
    gt = gt_rows(img_dir, images)

    OUT.mkdir(parents=True, exist_ok=True)
    for suffix, header, rows in (("pred", ["image", "conf", "x1", "y1", "x2", "y2"], preds),
                                 ("gt", ["image", "cls", "x1", "y1", "x2", "y2"], gt)):
        with (OUT / ("%s.%s.csv" % (args.name, suffix))).open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

    meta = {
        "weights": args.weights,
        "data": args.data,
        "split": args.split,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou_nms": args.iou,
        "batch": args.batch,
        "images": len(images),
        "gt_boxes": len(gt),
        "pred_boxes": len(preds),
        "ultralytics_map50": round(float(res.box.map50), 4),
        "ultralytics_map50_95": round(float(res.box.map), 4),
        "ultralytics_precision": round(float(res.box.mp), 4),
        "ultralytics_recall": round(float(res.box.mr), 4),
    }
    (OUT / ("%s.meta.json" % args.name)).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


