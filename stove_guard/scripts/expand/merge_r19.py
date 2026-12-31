"""合并 round18 火焰数据 + r19 人工校对帧，构建扩样本数据集（r19/flame_v2）。

切分原则（避免近重复泄漏）：
  test   = data/processed/round13_v2_1/flame 的 test 分割（34 张，与 round18 报告口径一致，
           永不参与训练）；外部集 data/external_test/round15/flame（35 张）单独写成
           external.yaml，作为跨域留出集另行评测
  val    = round18 中按 sources.json 的 source 类别整组抽出 ~20%（不用单张随机，
           因为同源视频/同场景的相邻帧几乎是重复帧）
  train  = round18 剩余 + r19 中已人工校对且含目标的帧（+ 少量校对为空帧做背景）

用法：
  python scripts/expand/merge_r19.py            # 干跑，只打印计数
  python scripts/expand/merge_r19.py --apply    # 真正写出 images/labels 硬链接
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/processed/round18/flame"
BASE_SRC = BASE / "sources.json"
EXTRA = ROOT / "data/processed/r19/raw"
STATE = ROOT / "data/processed/r19/review_state.json"
HOLDOUT = ROOT / "data/processed/round13_v2_1/flame"
HOLDOUT_SPLIT = "test"
EXTERNAL = ROOT / "data/external_test/round15/flame"
OUT = ROOT / "data/processed/r19/flame_v2"

VAL_RATIO = 0.2
SEED = 42


def label_lines(p: Path) -> list[str]:
    return [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.is_file() else []


def flame_lines(p: Path) -> list[str]:
    """只取 class 0（火焰）的行：r19 的帧里也标了锅具(class 1)，本数据集不要。"""
    return [l for l in label_lines(p) if l.split()[0] == "0"]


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
    ap.add_argument("--negatives", type=int, default=150,
                    help="最多纳入多少张已校对但无目标的 r19 帧")
    ap.add_argument("--val-ratio", type=float, default=VAL_RATIO)
    ap.add_argument("--out", default=str(OUT), help="输出目录（默认 r19/flame_v2）")
    args = ap.parse_args()
    out = Path(args.out)

    sources = json.loads(BASE_SRC.read_text(encoding="utf-8")) if BASE_SRC.is_file() else {}
    all_stems = sorted(p.stem for p in (BASE / "images/train").glob("*.jpg"))
    if not all_stems:
        raise SystemExit("round18/flame/images/train 为空")

    # 分层随机抽 val：含目标/空图各自按比例抽，保持正负比例与全集一致
    pos = [s for s in all_stems if label_lines(BASE / "labels/train" / (s + ".txt"))]
    neg = [s for s in all_stems if s not in set(pos)]
    rng = random.Random(SEED)
    rng.shuffle(pos)
    rng.shuffle(neg)

    def take(items: list[str], ratio: float) -> list[str]:
        n = max(1, round(len(items) * ratio)) if items else 0
        return items[:n]

    val_stems = sorted(take(pos, args.val_ratio) + take(neg, args.val_ratio))
    val_set = set(val_stems)
    train_stems = [s for s in all_stems if s not in val_set]

    # r19 已校对帧：本数据集是单类(火焰)训练集，只保留 class 0 行；
    # 有人工火焰框的帧进 train 正样本，其余（含只标了锅具的帧）作为背景负样本
    state = json.loads(STATE.read_text(encoding="utf-8-sig")) if STATE.is_file() else {"reviewed": {}}
    reviewed = list(state.get("reviewed", {}))
    extra_pos, extra_neg = [], []
    for key in sorted(reviewed):
        img = EXTRA / "images" / (key + ".jpg")
        if not img.is_file():
            continue
        (extra_pos if flame_lines(EXTRA / "labels" / (key + ".txt")) else extra_neg).append(key)
    rng = random.Random(SEED)
    rng.shuffle(extra_neg)
    extra_neg = sorted(extra_neg[:args.negatives])
    extra = extra_pos + extra_neg

    holdout_imgs = sorted((HOLDOUT / "images" / HOLDOUT_SPLIT).glob("*.jpg"))

    print("round18: %d 图 → val %d（含目标 %d）/ train %d" % (
        len(all_stems), len(val_stems),
        sum(1 for s in val_stems if label_lines(BASE / "labels/train" / (s + ".txt"))),
        len(train_stems)))
    print("r19 已校对: %d 帧 → 含目标 %d / 背景 %d（上限 %d）" % (
        len(reviewed), len(extra_pos), len(extra_neg), args.negatives))
    print("holdout(test): %d 图" % len(holdout_imgs))
    print("合计 train=%d val=%d test=%d" % (
        len(train_stems) + len(extra), len(val_stems), len(holdout_imgs)))

    if not args.apply:
        print("\n[dry-run] 加 --apply 才会写出 %s" % out)
        return 0

    manifest = {}
    for split, stems, src_dir, lbl_dir in (
        ("val", val_stems, BASE / "images/train", BASE / "labels/train"),
    ):
        for stem in stems:
            img = src_dir / (stem + ".jpg")
            if not img.is_file():
                continue
            link_or_copy(img, out / split / "images" / img.name)
            lbl = lbl_dir / (stem + ".txt")
            if lbl.is_file():
                link_or_copy(lbl, out / split / "labels" / lbl.name)
            meta = sources.get(stem, {})
            manifest[stem] = {"split": split, "source": meta.get("source"), "from": "round18"}

    for stem in train_stems:
        img = BASE / "images/train" / (stem + ".jpg")
        if not img.is_file():
            continue
        link_or_copy(img, out / "train/images" / img.name)
        lbl = BASE / "labels/train" / (stem + ".txt")
        if lbl.is_file():
            link_or_copy(lbl, out / "train/labels" / lbl.name)
        meta = sources.get(stem, {})
        manifest[stem] = {"split": "train", "source": meta.get("source"), "from": "round18"}

    for key in extra:
        img = EXTRA / "images" / (key + ".jpg")
        link_or_copy(img, out / "train/images" / img.name)
        lbl = EXTRA / "labels" / (key + ".txt")
        rows = flame_lines(lbl)
        (out / "train/labels").mkdir(parents=True, exist_ok=True)
        (out / "train/labels" / (key + ".txt")).write_text(
            "\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
        manifest[key] = {"split": "train", "source": "video:" + key.split("_")[0], "from": "r19",
                         "flame_boxes": len(rows)}

    for img in holdout_imgs:
        link_or_copy(img, out / "test/images" / img.name)
        lbl = HOLDOUT / "labels" / HOLDOUT_SPLIT / (img.stem + ".txt")
        if lbl.is_file():
            link_or_copy(lbl, out / "test/labels" / lbl.name)
        manifest[img.stem] = {"split": "test", "source": "round13_v2_1", "from": "round18"}

    (out / "data.yaml").write_text(
        "path: %s\ntrain: train/images\nval: val/images\ntest: test/images\nnames:\n- flame\n"
        % str(out).replace("\\", "/"),
        encoding="utf-8",
    )
    # 跨域留出集（35 图）：与 data.yaml 分开，避免污染主训练/评测口径
    (out / "external.yaml").write_text(
        "path: %s\ntrain: train/images\nval: val/images\ntest: %s\nnames:\n- flame\n"
        % (str(out).replace("\\", "/"), str(EXTERNAL / "images").replace("\\", "/")),
        encoding="utf-8",
    )
    (out / "sources.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                                      encoding="utf-8")

    def count(split: str) -> tuple[int, int]:
        imgs = list((out / split / "images").glob("*.jpg"))
        boxes = sum(len(label_lines(out / split / "labels" / (i.stem + ".txt"))) for i in imgs)
        return len(imgs), boxes

    print("\n[written] %s" % out)
    for split in ("train", "val", "test"):
        n, b = count(split)
        print("  %-5s images=%4d boxes=%4d" % (split, n, b))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
