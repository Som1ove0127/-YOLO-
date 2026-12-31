"""同口径对比：把一个或多个权重在同一批测试集上评测，输出 JSON + Markdown 表。

用法：
  python scripts/expand/compare_r19.py flame
  python scripts/expand/compare_r19.py cookware
  python scripts/expand/compare_r19.py flame --weights a.pt b.pt --tag my_run

flame 组：test = flame_v2 域内测试集（34 张），external = 跨域留出集（35 张）
cookware 组：test = external_test/round15/cookware（162 张），val = cookware_v2 验证集
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "docs/evidence/r19"

FLAME_DEFAULT = [
    ("R18S", ROOT / "models/runs/r18_flame_s_42/weights/best.pt"),
    ("R18N", ROOT / "models/runs/r18_flame_n_42/weights/best.pt"),
    ("R13", ROOT / "models/runs/r13v21_flame_balance/blend50.pt"),
    ("R18S+ft", ROOT / "models/runs/r19_ft_640/weights/best.pt"),   # 域内微调
]
POT_DEFAULT = [
    ("R15", ROOT / "models/runs/r15_review_cookware/weights/best.pt"),
    ("R18pot", ROOT / "models/runs/r18_cookware_42/weights/best.pt"),
    ("R18pot+ft", ROOT / "models/runs/r19_pot_ft/weights/best.pt"),  # 域内微调
]


def evaluate(weights: Path, data_yaml: Path, split: str, imgsz: int, device: str,
             batch: int) -> dict:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    r = model.val(data=str(data_yaml), split=split, imgsz=imgsz, device=device,
                  batch=batch, plots=False, verbose=False)
    return {
        "map50": round(float(r.box.map50), 4),
        "map50_95": round(float(r.box.map), 4),
        "precision": round(float(r.box.mp), 4),
        "recall": round(float(r.box.mr), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["flame", "cookware"])
    ap.add_argument("--weights", nargs="*", default=None,
                    help="额外要评的权重；只给路径时标签取文件名")
    ap.add_argument("--imgsz", type=int, default=0)
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    if args.task == "flame":
        targets = [("test", ROOT / "data/processed/r19/flame_v2/data.yaml", "test"),
                   ("external", ROOT / "data/processed/r19/flame_v2/external.yaml", "test")]
        entries = list(FLAME_DEFAULT)
        imgsz = args.imgsz or 640
        # 本轮扩样本训出来的火焰权重（ultralytics 同名目录会加 -2 后缀）
        for run in sorted((ROOT / "models/runs").glob("r19_s*")):
            w = run / "weights/best.pt"
            # r19_s_v3_640(-2) 是 data.yaml 写错时误训的重复实验，权重与 fz8 逐位相同，跳过
            if w.is_file() and "_v3_640" not in run.name:
                entries.append((run.name, w))
    else:
        targets = [("test", ROOT / "data/processed/r19/cookware_v2/data.yaml", "test"),
                   ("val", ROOT / "data/processed/r19/cookware_v2/data.yaml", "val")]
        entries = list(POT_DEFAULT)
        imgsz = args.imgsz or 640
        # ultralytics 遇到同名目录会加 -2/-3 后缀，取名字最长（最新）的那个
        runs = [p for p in (ROOT / "models/runs").glob("r19_pot_640*")
                if (p / "weights/best.pt").is_file()]
        if runs:
            newest = max(runs, key=lambda p: len(p.name))
            entries.append((newest.name, newest / "weights/best.pt"))

    for w in args.weights or []:
        p = Path(w)
        entries.append((p.parent.parent.name, p))

    results: dict = {"imgsz": imgsz, "task": args.task, "models": {}}
    for label, path in entries:
        if not path.is_file():
            print("skip %s (missing %s)" % (label, path), flush=True)
            continue
        rec = {}
        for tag, yml, split in targets:
            rec[tag] = evaluate(path, yml, split, imgsz, args.device, args.batch)
            print("%-12s %-9s mAP50=%.4f P=%.3f R=%.3f" % (
                label, tag, rec[tag]["map50"], rec[tag]["precision"], rec[tag]["recall"]),
                flush=True)
        rec["weights"] = str(path)
        results["models"][label] = rec

    tag = args.tag or args.task
    out = EV / ("compare_%s.json" % tag)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    cols = [t[0] for t in targets]
    lines = ["| 模型 | " + " | ".join("mAP50 (%s)" % c for c in cols) +
             " | " + " | ".join("P/R (%s)" % c for c in cols) + " |",
             "| --- | " + " | ".join("---" for _ in cols) + " | " +
             " | ".join("---" for _ in cols) + " |"]
    for label, rec in results["models"].items():
        lines.append("| %s | %s | %s |" % (
            label,
            " | ".join("%.4f" % rec[c]["map50"] for c in cols),
            " | ".join("%.3f / %.3f" % (rec[c]["precision"], rec[c]["recall"]) for c in cols)))
    table = "\n".join(lines)
    (EV / ("compare_%s.md" % tag)).write_text(table + "\n", encoding="utf-8")
    print("\n" + table)
    print("\n[saved] %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
