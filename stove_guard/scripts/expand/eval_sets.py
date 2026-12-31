"""Evaluate the shipped weights on the full labelled external test sets.

The round18 report only used a 31-image slice of the 162 labelled cookware
images and the 34 labelled flame images.  This script runs the shipped weights
over everything that is labelled, so the numbers in the thesis can quote the
whole set instead of a hand-picked slice.

Usage:
    python scripts/expand/eval_sets.py                  # flame + cookware, all weights
    python scripts/expand/eval_sets.py --set cookware
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEST = ROOT / "data" / "external_test" / "round15"
RUNS = ROOT / "models" / "runs"
OUT = ROOT / "docs" / "evidence" / "r19"

WEIGHTS = {
    "flame": {
        "r18s": RUNS / "r18_flame_s_42/weights/best.pt",
        "r18n": RUNS / "r18_flame_n_42/weights/best.pt",
        "r13": RUNS / "r13v21_flame_balance/blend50.pt",
    },
    "cookware": {
        "r15": RUNS / "r15_review_cookware/weights/best.pt",
        "r18": RUNS / "r18_cookware_42/weights/best.pt",
    },
}
NAMES = {"flame": ["flame"], "cookware": ["cookware"]}


def make_yaml(kind: str) -> Path:
    base = TEST / kind
    yml = OUT / ("%s_%s.yaml" % (kind, len(list((base / "images").glob("*")))))
    yml.parent.mkdir(parents=True, exist_ok=True)
    yml.write_text(
        "path: %s\ntrain: images\nval: images\nnc: 1\nnames: %s\n" % (base.as_posix(), NAMES[kind]),
        encoding="utf-8",
    )
    return yml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="both", choices=["both", "flame", "cookware"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001, help="COCO 标准口径为 0.001，勿用 0.25（会截断 PR 曲线压低 AP）")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    from ultralytics import YOLO

    kinds = ["flame", "cookware"] if args.set == "both" else [args.set]
    results = {}
    for kind in kinds:
        yml = make_yaml(kind)
        n_img = len(list((TEST / kind / "images").glob("*.jpg")))
        results[kind] = {"images": n_img, "yaml": str(yml), "models": {}}
        for name, w in WEIGHTS[kind].items():
            if not w.is_file():
                print("skip", kind, name, "(missing)", w)
                continue
            model = YOLO(str(w))
            m = model.val(data=str(yml), split="val", imgsz=args.imgsz, conf=args.conf,
                          device=args.device, verbose=False, plots=False)
            row = {
                "map50": round(float(m.box.map50), 4),
                "map50_95": round(float(m.box.map), 4),
                "precision": round(float(m.box.mp), 4),
                "recall": round(float(m.box.mr), 4),
            }
            # box counts straight from the label files (labels are the ground truth)
            lbl = TEST / kind / "labels"
            row["boxes"] = sum(1 for f in lbl.glob("*.txt") for line in f.read_text().splitlines() if line.strip())
            results[kind]["models"][name] = row
            print("%-9s %-6s images=%d boxes=%d mAP50=%.4f P=%.4f R=%.4f" % (
                kind, name, n_img, row["boxes"], row["map50"], row["precision"], row["recall"]), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "eval_full_sets.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)
    for kind, r in results.items():
        print(kind, json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()

