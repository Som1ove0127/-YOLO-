"""合并 round18 锅具数据 + r19 人工校对帧里的锅具框，构建扩样本锅具数据集（r19/cookware_v2）。

切分原则：
  val    = round18/cookware 里按 source 分组抽出 ~20%（同源场景整组进 val，避免近重复泄漏）
  train  = round18 剩余 + r19 中所有含锅具框的帧（class 1 → 0）
  test   = 跨域留出集 data/external_test/round15/cookware（162 张，单独写 external.yaml）

用法：
  python scripts/expand/merge_cookware.py            # 干跑
  python scripts/expand/merge_cookware.py --apply    # 写出
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/processed/round18/cookware"
EXTRA = ROOT / "data/processed/r19/raw"
STATE = ROOT / "data/processed/r19/review_state.json"
EXTERNAL = ROOT / "data/external_test/round15/cookware"
OUT = ROOT / "data/processed/r19/cookware_v2"

VAL_RATIO = 0.2
SEED = 42
POT_CLASS = 1  # r19 标注里 1=锅具；合并后统一写成 0


def lines(p: Path) -> list[str]:
    return [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.is_file() else []


def pot_lines(p: Path) -> list[str]:
    return [l for l in lines(p) if l.split()[0] == str(POT_CLASS)]


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--val-ratio", type=float, default=VAL_RATIO)
    args = ap.parse_args()

    meta = json.loads((BASE / "sources.json").read_text(encoding="utf-8")) \
        if (BASE / "sources.json").is_file() else {}
    stems = sorted(p.stem for p in (BASE / "images/train").glob("*.jpg"))
    if not stems:
        raise SystemExit("round18/cookware/images/train 为空")

    # 按 source 分组抽 val：同源（同视频/同批次）整组进同一侧；
    # sources.json 未登记的图各自成组（都是独立照片，无相邻帧泄漏问题）
    by_source: dict[str, list[str]] = defaultdict(list)
    for s in stems:
        src = (meta.get(s) or {}).get("source")
        by_source[src or ("img:" + s)].append(s)
    rng = random.Random(SEED)
    groups = sorted(by_source)
    rng.shuffle(groups)
    target = int(len(stems) * args.val_ratio)
    val_stems: list[str] = []
    for g in groups:
        if len(val_stems) >= target:
            break
        val_stems.extend(by_source[g])
    val_stems = sorted(val_stems)
    train_stems = [s for s in stems if s not in set(val_stems)]

    # r19 里含锅具框的帧
    reviewed = list(json.loads(STATE.read_text(encoding="utf-8-sig")).get("reviewed", {})) \
        if STATE.is_file() else []
    extra = []
    for key in sorted(reviewed):
        if (EXTRA / "images" / (key + ".jpg")).is_file() and pot_lines(EXTRA / "labels" / (key + ".txt")):
            extra.append(key)

    print("round18 锅具: %d 图 → val %d（%d 组）/ train %d" % (
        len(stems), len(val_stems), len([g for g in groups if set(by_source[g]) & set(val_stems)]),
        len(train_stems)))
    print("r19 含锅具: %d 帧（%d 框）" % (len(extra), sum(len(pot_lines(EXTRA / "labels" / (k + ".txt"))) for k in extra)))
    print("合计 train=%d val=%d test(external)=%d" % (
        len(train_stems) + len(extra), len(val_stems),
        len(list((EXTERNAL / "images").glob("*.jpg")))))

    if not args.apply:
        print("\n[dry-run] 加 --apply 才会写出 %s" % OUT)
        return 0

    OUT.mkdir(parents=True, exist_ok=True)
    for split, src_stems in (("val", val_stems), ("train", train_stems)):
        for s in src_stems:
            img = BASE / "images/train" / (s + ".jpg")
            if not img.is_file():
                continue
            link_or_copy(img, OUT / split / "images" / img.name)
            lbl = BASE / "labels/train" / (s + ".txt")
            if lbl.is_file():
                link_or_copy(lbl, OUT / split / "labels" / lbl.name)

    for key in extra:
        img = EXTRA / "images" / (key + ".jpg")
        link_or_copy(img, OUT / "train/images" / img.name)
        rows = ["0 " + " ".join(l.split()[1:]) for l in pot_lines(EXTRA / "labels" / (key + ".txt"))]
        (OUT / "train/labels").mkdir(parents=True, exist_ok=True)
        (OUT / "train/labels" / (key + ".txt")).write_text("\n".join(rows) + "\n", encoding="utf-8")

    (OUT / "data.yaml").write_text(
        "path: %s\ntrain: train/images\nval: val/images\ntest: %s\nnames:\n- pot\n"
        % (str(OUT).replace("\\", "/"), str(EXTERNAL / "images").replace("\\", "/")),
        encoding="utf-8",
    )

    def count(split: str) -> tuple[int, int]:
        imgs = list((OUT / split / "images").glob("*.jpg"))
        boxes = sum(len(lines(OUT / split / "labels" / (i.stem + ".txt"))) for i in imgs)
        return len(imgs), boxes

    print("\n[written] %s" % OUT)
    for split in ("train", "val"):
        n, b = count(split)
        print("  %-5s images=%4d boxes=%4d" % (split, n, b))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
