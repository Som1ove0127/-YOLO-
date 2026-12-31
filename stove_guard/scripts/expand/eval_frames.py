"""在 r19 抽帧上测模型的"看得见/看不见"情况（无标注，只统计检出率）。

用途：9 段蓝焰短片抽出的帧里，模型一个火焰框都不给 —— 用这个脚本把
"蓝焰敏感性 = 0" 变成可复现的数字，写进论文的局限性一节。

用法：
  python scripts/expand/eval_frames.py --model models/runs/r18_flame_s_42/weights/best.pt --select blue
  python scripts/expand/eval_frames.py --model ... --select all --conf 0.1
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/processed/r19/raw"
MANIFEST = RAW / "manifest.jsonl"
EVIDENCE = ROOT / "docs/evidence/r19"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--select", default="blue", choices=["blue", "flame", "all"])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    recs = []
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            video = rec.get("video", "")
            if args.select == "blue" and "blue_flame" not in video:
                continue
            if args.select == "flame" and rec.get("flame", 0) <= 0:
                continue
            recs.append(rec)
    if not recs:
        raise SystemExit("no frames selected")

    from ultralytics import YOLO

    model = YOLO(args.model)
    names = model.names
    per_video = Counter()
    per_video_hit = Counter()
    boxes_total = Counter()
    chunk = 16
    for i in range(0, len(recs), chunk):
        part = recs[i:i + chunk]
        results = model.predict(
            [str(RAW / "images" / (r["key"] + ".jpg")) for r in part],
            conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False,
        )
        for rec, res in zip(part, results):
            v = Path(rec["video"]).stem
            per_video[v] += 1
            cnt = Counter(names[int(c)] for c in res.boxes.cls.tolist())
            if cnt.get("flame", 0) > 0:
                per_video_hit[v] += 1
            boxes_total.update(cnt)
        print("  %d/%d" % (min(i + chunk, len(recs)), len(recs)), flush=True)

    print("\nmodel=%s conf=%.2f select=%s frames=%d" % (args.model, args.conf, args.select, len(recs)))
    print("%-52s %5s %5s %5s" % ("video", "frames", "hit", "boxes"))
    for v, n in per_video.most_common():
        print("%-52s %5d %5d %5d" % (v[:52], n, per_video_hit[v], boxes_total.get("flame", 0)))
    hit = sum(per_video_hit.values())
    print("\nflame 检出帧: %d/%d (%.1f%%)；flame 框总数 %d；类别计数 %s" % (
        hit, len(recs), 100.0 * hit / len(recs), boxes_total.get("flame", 0), dict(boxes_total)))

    EVIDENCE.mkdir(parents=True, exist_ok=True)
    tag = args.tag or Path(args.model).parent.parent.name
    out = EVIDENCE / ("frames_%s_%s.json" % (args.select, tag))
    out.write_text(json.dumps({
        "model": args.model, "conf": args.conf, "select": args.select, "imgsz": args.imgsz,
        "frames": len(recs), "flame_frames": hit,
        "flame_boxes": boxes_total.get("flame", 0),
        "class_counts": dict(boxes_total),
        "per_video": {v: {"frames": per_video[v], "flame_frames": per_video_hit[v]}
                      for v in per_video},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[written] %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
