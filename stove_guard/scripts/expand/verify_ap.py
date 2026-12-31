"""不依赖 ultralytics / pycocotools，仅用 numpy 从 CSV 独立复算 mAP50。

用途：让第三方（人或另一个模型）拿 dump_preds.py 导出的两份 CSV，
用几十行、可逐行审计的代码重算一遍，与论文报告的数值对账。

    python scripts/expand/verify_ap.py --preds docs/evidence/r19/preds/r18s_test.pred.csv \
        --gt docs/evidence/r19/preds/r18s_test.gt.csv

匹配规则（与 COCO 一致的最小实现）：
  1. 同一张图内按 conf 降序依次取检测框；
  2. 与尚未匹配的真值框计算 IoU，取 IoU 最大的那个；
  3. IoU >= 阈值且该真值未被占用 → TP，否则 FP；
  4. 全部检测按 conf 全局降序累积，得到 precision/recall 曲线；
  5. AP = 插值 PR 曲线下面积（同时给出 101 点插值与全点积分两种，便于说明实现差异）。
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_csv(path: Path, cols: list[str]) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [{k: row[k] for k in cols} for row in csv.DictReader(f)]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def average_precision(tp: np.ndarray, fp: np.ndarray, n_gt: int) -> tuple[float, float]:
    """返回 (101 点插值 AP, 全点积分 AP)。tp/fp 已按 conf 降序排好。"""
    if n_gt == 0:
        return 0.0, 0.0
    ctp = np.cumsum(tp)
    cfp = np.cumsum(fp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    # 精度包络：从右向左取最大值，保证单调不增
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    # 全点积分
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap_all = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    # 101 点插值
    points = np.linspace(0, 1, 101)
    ap_101 = float(np.mean(np.interp(points, mrec, mpre)))
    return ap_101, ap_all


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--f1-sweep", action="store_true", help="额外打印最优 F1 处的 P/R")
    args = ap.parse_args()

    preds = read_csv(Path(args.preds), ["image", "conf", "x1", "y1", "x2", "y2"])
    gts = read_csv(Path(args.gt), ["image", "cls", "x1", "y1", "x2", "y2"])

    gt_by_img: dict[str, list[np.ndarray]] = defaultdict(list)
    for g in gts:
        gt_by_img[g["image"]].append(np.array([float(g[k]) for k in ("x1", "y1", "x2", "y2")]))

    pred_by_img: dict[str, list[tuple[float, np.ndarray]]] = defaultdict(list)
    for p in preds:
        pred_by_img[p["image"]].append(
            (float(p["conf"]), np.array([float(p[k]) for k in ("x1", "y1", "x2", "y2")])))
    for v in pred_by_img.values():
        v.sort(key=lambda t: -t[0])

    n_gt = sum(len(v) for v in gt_by_img.values())
    # 全局按 conf 降序安排 TP/FP，同时保证同图贪心匹配的因果性
    order = sorted(((img, i) for img, lst in pred_by_img.items() for i in range(len(lst))),
                   key=lambda t: -pred_by_img[t[0]][t[1]][0])
    used: dict[str, set[int]] = defaultdict(set)
    tp, fp, confs = [], [], []
    for img, i in order:
        conf, box = pred_by_img[img][i]
        confs.append(conf)
        best_iou, best_j = 0.0, -1
        for j, g in enumerate(gt_by_img.get(img, [])):
            if j in used[img]:
                continue
            v = iou(box, g)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_j >= 0 and best_iou >= args.iou:
            used[img].add(best_j)
            tp.append(1)
            fp.append(0)
        else:
            tp.append(0)
            fp.append(1)

    tp_a, fp_a = np.array(tp, dtype=float), np.array(fp, dtype=float)
    ap_101, ap_all = average_precision(tp_a, fp_a, n_gt)
    ctp, cfp = np.cumsum(tp_a), np.cumsum(fp_a)
    prec = ctp / np.maximum(ctp + cfp, 1e-12)
    rec = ctp / max(n_gt, 1)
    print("images        : %d" % len(set(list(gt_by_img) + list(pred_by_img))))
    print("gt boxes      : %d" % n_gt)
    print("pred boxes    : %d" % len(preds))
    print("IoU threshold : %.2f" % args.iou)
    print("mAP50 (101pt) : %.4f" % ap_101)
    print("mAP50 (allpt) : %.4f" % ap_all)
    print("max recall    : %.4f" % rec.max())
    if args.f1_sweep:
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
        k = int(np.argmax(f1))
        print("best F1       : %.4f  @ conf %.3f  (P %.4f / R %.4f)" % (f1[k], confs[k], prec[k], rec[k]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
