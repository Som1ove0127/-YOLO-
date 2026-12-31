"""Split the reviewed harvest into a YOLO dataset by *source video* (no leakage).

Video -> split assignment lives in VIDEO_SPLIT below; every frame of a video
goes to exactly one split, so a test frame can never share a scene with a
training frame.  Frames the reviewer has not touched are ignored.

Also writes two auxiliary sets used by the report:
  * train_plus: expanded train split  + the original round18 training images
  * test_legacy: the untouched 34-image external_test/round15 flame set

Usage:
    python scripts/expand/split.py            # report counts only
    python scripts/expand/split.py --apply    # materialise data/processed/r19/dataset
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R19 = ROOT / "data" / "processed" / "r19"
RAW = R19 / "raw"
STATE = R19 / "review_state.json"
OUT = R19 / "dataset"

VIDEO_SPLIT = {
    "kaggle_kitchen_video_restaurants/restaurant_1.mp4": "train",
    "videos/测试视频_D级_厨房意外监控盘点_8分01秒_BV1W24y1P7ir.mp4": "test",
    "videos/测试视频_C级_家庭厨房_失明爷爷做饭全过程_5分30秒_BV12A411t7br.mp4": "train",
    "videos/测试视频_C级_固定机位炒菜_无人物出镜_4分25秒_BV18Q4y1e75A.mp4": "val",
}
BLUE_SPLIT = ["train", "train", "train", "train", "train", "val", "val", "test", "test"]


def video_of(rec: dict) -> str:
    return rec["video"]


def resolve_video(rel: str, blue_index: dict[str, int]) -> str:
    if rel in VIDEO_SPLIT:
        return VIDEO_SPLIT[rel]
    name = rel.rsplit("/", 1)[-1]
    if rel.startswith("hf_smartdeer_blue_flame/"):
        i = blue_index.setdefault(name, len(blue_index))
        return BLUE_SPLIT[i % len(BLUE_SPLIT)]
    return "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--min-conf", type=float, default=0.0)
    args = ap.parse_args()

    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.is_file() else {"reviewed": {}}
    reviewed = state.get("reviewed", {})
    recs = [json.loads(line) for line in (RAW / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    blue_index: dict[str, int] = {}
    per_split = defaultdict(lambda: {"images": 0, "boxes": 0, "empty": 0, "videos": Counter()})
    plan = []
    for rec in recs:
        if rec["key"] not in reviewed:
            continue
        split = resolve_video(rec["video"], blue_index)
        label = RAW / "labels" / (rec["key"] + ".txt")
        boxes = [ln for ln in label.read_text(encoding="utf-8").splitlines() if ln.strip()] if label.is_file() else []
        if sum(1 for b in boxes if b.startswith("0 ")) == 0:
            pass
        plan.append((rec, split, boxes))
        s = per_split[split]
        s["images"] += 1
        s["boxes"] += len(boxes)
        if not boxes:
            s["empty"] += 1
        s["videos"][rec["video"]] += 1

    print("reviewed frames: %d / %d" % (len(plan), len(recs)))
    for split in ("train", "val", "test"):
        s = per_split[split]
        print("%-6s images=%4d boxes=%4d empty=%3d videos=%s" % (
            split, s["images"], s["boxes"], s["empty"],
            ", ".join("%s(%d)" % (k.rsplit("/", 1)[-1][:24], v) for k, v in s["videos"].items())))

    if not args.apply:
        print("\n(干跑：加 --apply 才会真正复制文件)")
        return

    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val", "test"):
        (OUT / split / "images").mkdir(parents=True)
        (OUT / split / "labels").mkdir(parents=True)
    for rec, split, _ in plan:
        src_img = RAW / "images" / (rec["key"] + ".jpg")
        src_lab = RAW / "labels" / (rec["key"] + ".txt")
        shutil.copy2(src_img, OUT / split / "images" / src_img.name)
        if src_lab.is_file():
            shutil.copy2(src_lab, OUT / split / "labels" / src_lab.name)
        else:
            (OUT / split / "labels" / (rec["key"] + ".txt")).write_text("", encoding="utf-8")

    for split in ("train", "val", "test"):
        (OUT / (split + ".txt")).write_text(
            "\n".join(str(p) for p in sorted((OUT / split / "images").glob("*.jpg"))) + "\n",
            encoding="utf-8")

    data_yaml = OUT / "data.yaml"
    data_yaml.write_text(
        "path: %s\ntrain: train/images\nval: val/images\ntest: test/images\nnc: 1\nnames: ['flame']\n"
        % OUT.as_posix(), encoding="utf-8")
    print("wrote", data_yaml)


if __name__ == "__main__":
    main()
