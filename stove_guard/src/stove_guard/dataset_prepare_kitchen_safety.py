"""Prepare a leakage-aware cookware dataset from Kitchen Safety System v9."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import math
import os
from pathlib import Path
import random
import re
import shutil
from typing import Any

from PIL import Image
import yaml


SOURCE_NAMES = [
    "closed_pan",
    "closed_pot",
    "closed_pot_boiling",
    "dish",
    "fire",
    "gas",
    "human",
    "open_pot",
    "open_pot_boiling",
    "other",
    "pan",
    "smoke",
]
COOKWARE_NAMES = {"closed_pan", "closed_pot", "closed_pot_boiling", "open_pot", "open_pot_boiling", "pan"}
TARGET_NAMES = ["cookware"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SPLIT_NAMES = ("train", "val", "test")
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)


def _io_path(path: Path) -> str:
    """Return a Windows extended-length path when the normal path is too long."""
    absolute = os.path.abspath(path)
    if os.name != "nt" or absolute.startswith("\\\\?\\") or len(absolute) < 240:
        return absolute
    if absolute.startswith("\\\\"):
        return "\\\\?\\UNC\\" + absolute[2:]
    return "\\\\?\\" + absolute


def _source_group(stem: str) -> str:
    """Group Roboflow variants and obvious frames from the same recording."""
    original = re.sub(r"\.rf\.[0-9a-f]{16,}$", "", stem, flags=re.IGNORECASE)
    dated = re.match(r"^(20\d{6})[_-]", original)
    if dated:
        return "recording-day:" + dated.group(1)
    clip_date = re.match(r"^vlcsnap-(20\d{2}-\d{2}-\d{2})", original, flags=re.IGNORECASE)
    if clip_date:
        return "recording-day:" + clip_date.group(1)
    if original.upper().startswith("100_2855_MILK"):
        return "recording-series:100_2855_MILK"
    if re.match(r"^DSC_\d+", original, flags=re.IGNORECASE):
        return "recording-series:DSC"
    return "source:" + original.casefold()


def _class_names(raw: Any) -> list[str]:
    if isinstance(raw, list) and all(isinstance(value, str) for value in raw):
        return raw
    if isinstance(raw, dict):
        try:
            return [str(raw[index] if index in raw else raw[str(index)]) for index in range(len(raw))]
        except (KeyError, TypeError):
            pass
    raise ValueError("source data.yaml must define a complete zero-based class-name list")


def _parse_source_row(row: str, label_path: Path) -> tuple[int, list[float], str]:
    fields = row.split()
    if len(fields) < 5:
        raise ValueError(f"invalid label row in {label_path}: {row}")
    try:
        raw_class = float(fields[0])
        values = [float(value) for value in fields[1:]]
    except ValueError as exc:
        raise ValueError(f"non-numeric label row in {label_path}: {row}") from exc
    if not math.isfinite(raw_class) or not raw_class.is_integer():
        raise ValueError(f"class id must be an integer in {label_path}: {row}")
    class_id = int(raw_class)
    if len(values) == 4:
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"non-finite box in {label_path}: {row}")
        x_center, y_center, width, height = values
        if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 0 < width <= 1 and 0 < height <= 1):
            raise ValueError(f"box values outside normalized bounds in {label_path}: {row}")
        if x_center - width / 2 < -1e-6 or x_center + width / 2 > 1 + 1e-6:
            raise ValueError(f"box extends beyond image width in {label_path}: {row}")
        if y_center - height / 2 < -1e-6 or y_center + height / 2 > 1 + 1e-6:
            raise ValueError(f"box extends beyond image height in {label_path}: {row}")
        return class_id, values, "bbox"
    if len(values) < 6 or len(values) % 2:
        raise ValueError(f"polygon must contain at least three coordinate pairs in {label_path}: {row}")
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in values):
        raise ValueError(f"polygon coordinates outside normalized bounds in {label_path}: {row}")
    return class_id, values, "polygon"


def _to_yolo_box(values: list[float], shape: str) -> tuple[float, float, float, float]:
    if shape == "bbox":
        x_center, y_center, width, height = values
        x_min, x_max = x_center - width / 2, x_center + width / 2
        y_min, y_max = y_center - height / 2, y_center + height / 2
    else:
        xs = values[0::2]
        ys = values[1::2]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
    x_min, x_max = max(0.0, x_min), min(1.0, x_max)
    y_min, y_max = max(0.0, y_min), min(1.0, y_max)
    # A tiny inward margin avoids decimal rounding turning edge-touching boxes
    # into strict-boundary violations in downstream YOLO auditors.
    epsilon = 1e-6
    if x_min <= epsilon:
        x_min = epsilon
    if y_min <= epsilon:
        y_min = epsilon
    if x_max >= 1.0 - epsilon:
        x_max = 1.0 - epsilon
    if y_max >= 1.0 - epsilon:
        y_max = 1.0 - epsilon
    width, height = x_max - x_min, y_max - y_min
    if width <= 0 or height <= 0:
        raise ValueError("source cookware annotation has zero area")
    return (x_min + x_max) / 2, (y_min + y_max) / 2, width, height


class _DisjointGroups:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def add(self, value: str) -> None:
        self.parent.setdefault(value, value)

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left == root_right:
            return
        first, second = sorted((root_left, root_right))
        self.parent[second] = first


def _group_aware_split(groups: dict[str, list[dict[str, Any]]]) -> dict[str, str]:
    """Choose a deterministic approximately 70/15/15 split without group leakage."""
    names = sorted(groups)
    totals = {
        "images": sum(len(items) for items in groups.values()),
        "objects": sum(item["cookware_boxes"] for items in groups.values() for item in items),
    }
    if len(names) < 3:
        raise ValueError("at least three independent source groups are required")
    goals = {split: fraction for split, fraction in zip(SPLIT_NAMES, SPLIT_FRACTIONS)}
    rng = random.Random(42)
    best_score = float("inf")
    best_assignment: dict[str, str] | None = None
    for _ in range(2500):
        assignment: dict[str, str] = {}
        image_totals = Counter()
        object_totals = Counter()
        for group_name in names:
            choice = rng.random()
            split = "train" if choice < 0.70 else "val" if choice < 0.85 else "test"
            assignment[group_name] = split
            image_totals[split] += len(groups[group_name])
            object_totals[split] += sum(item["cookware_boxes"] for item in groups[group_name])
        if any(image_totals[split] == 0 or object_totals[split] == 0 for split in SPLIT_NAMES):
            continue
        score = 0.0
        for split in SPLIT_NAMES:
            image_fraction = image_totals[split] / max(1, totals["images"])
            object_fraction = object_totals[split] / max(1, totals["objects"])
            goal = goals[split]
            score += ((image_fraction - goal) / goal) ** 2
            score += 0.5 * ((object_fraction - goal) / goal) ** 2
        if score < best_score:
            best_score, best_assignment = score, assignment
    if best_assignment is None:
        raise ValueError("could not make non-empty train/val/test group splits")
    return best_assignment


def prepare_kitchen_safety_pot(source_root: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Convert pot/pan labels to one-class boxes and rebuild source-group splits.

    Raw files are never modified. Polygon annotations for cookware classes are
    converted to enclosing axis-aligned boxes. Source siblings and obvious
    recording families are assigned as a group to one split.
    """
    source_root = Path(source_root).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_dir}")
    source_yaml = source_root / "data.yaml"
    if not source_yaml.is_file():
        raise FileNotFoundError(source_yaml)
    metadata = yaml.safe_load(source_yaml.read_text(encoding="utf-8")) or {}
    names = _class_names(metadata.get("names"))
    if names != SOURCE_NAMES:
        raise ValueError(f"unexpected source class order: {names!r}")
    target_ids = {index for index, name in enumerate(names) if name in COOKWARE_NAMES}

    items: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []
    source_counts: Counter[str] = Counter()
    polygon_counts: Counter[str] = Counter()
    source_box_counts: Counter[str] = Counter()
    digest_owner: dict[str, str] = {}
    disjoint = _DisjointGroups()

    for source_split in ("train", "valid", "test"):
        image_dir = source_root / source_split / "images"
        label_dir = source_root / source_split / "labels"
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(f"missing image or label directory for {source_split}")
        for image_path in sorted(image_dir.iterdir(), key=lambda path: path.name.casefold()):
            if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            label_path = label_dir / f"{image_path.stem}.txt"
            try:
                with open(_io_path(label_path), "r", encoding="utf-8") as handle:
                    label_text = handle.read()
            except FileNotFoundError:
                excluded.append({"source_split": source_split, "source_image": image_path.name, "reason": "missing paired label"})
                continue
            try:
                with Image.open(_io_path(image_path)) as image:
                    image.verify()
            except Exception as exc:
                excluded.append({"source_split": source_split, "source_image": image_path.name, "reason": f"unreadable image: {exc}"})
                continue
            digest = hashlib.sha256()
            with open(_io_path(image_path), "rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            source_hash = digest.hexdigest()
            group_name = _source_group(image_path.stem)
            disjoint.add(group_name)
            if source_hash in digest_owner:
                disjoint.union(group_name, digest_owner[source_hash])
            else:
                digest_owner[source_hash] = group_name

            mapped_boxes: list[tuple[float, float, float, float]] = []
            polygon_cookware_boxes = 0
            label_rows = [line for line in label_text.splitlines() if line.strip()]
            for row in label_rows:
                class_id, values, shape = _parse_source_row(row, label_path)
                if not 0 <= class_id < len(names):
                    raise ValueError(f"class id outside source names in {label_path}: {class_id}")
                source_counts[names[class_id]] += 1
                if shape == "polygon":
                    polygon_counts[names[class_id]] += 1
                else:
                    source_box_counts[names[class_id]] += 1
                if class_id in target_ids:
                    mapped_boxes.append(_to_yolo_box(values, shape))
                    polygon_cookware_boxes += shape == "polygon"

            items.append(
                {
                    "source_split": source_split,
                    "source_image": image_path,
                    "source_relative": f"{source_split}/images/{image_path.name}",
                    "source_hash": source_hash,
                    "initial_group": group_name,
                    "cookware_boxes": len(mapped_boxes),
                    "mapped_boxes": mapped_boxes,
                    "polygon_cookware_boxes": polygon_cookware_boxes,
                }
            )

    grouped_items: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        item["group"] = disjoint.find(item["initial_group"])
        grouped_items[item["group"]].append(item)
    group_assignment = _group_aware_split(dict(grouped_items))

    split_counts: dict[str, dict[str, Any]] = {}
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, Any]] = []
    for split in SPLIT_NAMES:
        image_output = output_dir / "images" / split
        label_output = output_dir / "labels" / split
        image_output.mkdir(parents=True, exist_ok=True)
        label_output.mkdir(parents=True, exist_ok=True)
        split_items = [item for item in items if group_assignment[item["group"]] == split]
        split_items.sort(key=lambda item: (item["group"], item["source_relative"].casefold(), item["source_hash"]))
        target_box_count = 0
        positive_images = 0
        polygon_target_count = 0
        for index, item in enumerate(split_items):
            filename = f"{index:06d}{item['source_image'].suffix.lower()}"
            destination_image = image_output / filename
            destination_label = label_output / f"{index:06d}.txt"
            shutil.copyfile(_io_path(item["source_image"]), destination_image)
            label_lines = ["0 " + " ".join(f"{value:.8f}" for value in box) for box in item["mapped_boxes"]]
            destination_label.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")
            target_box_count += len(label_lines)
            positive_images += bool(label_lines)
            polygon_target_count += item["polygon_cookware_boxes"]
            manifest_rows.append(
                {
                    "split": split,
                    "group": item["group"],
                    "source_split": item["source_split"],
                    "source_image": item["source_relative"],
                    "source_sha256": item["source_hash"],
                    "output_image": f"images/{split}/{filename}",
                    "cookware_boxes": len(label_lines),
                }
            )
        split_counts[split] = {
            "images": len(split_items),
            "positive_images": positive_images,
            "negative_images": len(split_items) - positive_images,
            "cookware_boxes": target_box_count,
            "polygon_cookware_boxes_converted": polygon_target_count,
            "source_groups": len({item["group"] for item in split_items}),
        }

    data_yaml = {
        "path": str(output_dir),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": TARGET_NAMES,
        "source_dataset": "Kitchen Safety System v9",
        "source_license": "CC BY 4.0 as stated in the source export README",
        "mapping": {name: "cookware" for name in sorted(COOKWARE_NAMES)},
        "class_semantics": "visible pots and pans only; boiling annotations are mapped to cookware and do not establish dry-burn state",
        "split_strategy": "deterministic 70/15/15 group-aware split; recording-day/series families, Roboflow variants, and byte-identical files remain within one split",
    }
    (output_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")
    report = {
        "source_dataset": "Kitchen Safety System v9",
        "source_data_yaml": str(source_yaml),
        "output_data_yaml": str(output_dir / "data.yaml"),
        "source_license": "CC BY 4.0 as stated in source export README",
        "source_class_names": names,
        "target_class_names": TARGET_NAMES,
        "mapping": data_yaml["mapping"],
        "split_strategy": data_yaml["split_strategy"],
        "source_format_counts": {"bbox_rows": dict(source_box_counts), "polygon_rows": dict(polygon_counts)},
        "source_object_counts": dict(source_counts),
        "source_images": len(items),
        "excluded_images": excluded,
        "exact_duplicate_extra_files": len(items) - len({item["source_hash"] for item in items}),
        "splits": split_counts,
        "items": manifest_rows,
        "limitations": [
            "Only visible cookware presence is trained. The boiling classes are collapsed into cookware and are not used to infer liquid level or dry burning.",
            "The grouped split reduces source-family leakage but remains an evaluation within a public dataset, not a home-kitchen field test.",
            "Segmentation polygons for cookware classes are converted to enclosing axis-aligned detection boxes.",
        ],
    }
    import json

    (output_dir / "preparation_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
