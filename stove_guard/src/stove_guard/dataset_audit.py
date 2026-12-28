"""Validation helpers for a YOLO detection dataset stored on disk."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import math
from pathlib import Path
from typing import Any

import yaml
from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class SplitSummary:
    images: int = 0
    labeled_images: int = 0
    negative_images: int = 0
    boxes_by_class: dict[str, int] = field(default_factory=dict)


@dataclass
class DatasetAudit:
    data_yaml: str
    class_names: list[str]
    splits: dict[str, SplitSummary] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["passed"] = self.passed
        return result


def _read_names(raw_names: Any) -> list[str]:
    if isinstance(raw_names, list) and all(isinstance(name, str) for name in raw_names):
        return raw_names
    if isinstance(raw_names, dict):
        try:
            return [raw_names[index] if index in raw_names else raw_names[str(index)] for index in range(len(raw_names))]
        except (KeyError, TypeError):
            return []
    return []


def _label_directory(image_directory: Path, dataset_root: Path) -> Path | None:
    try:
        relative = list(image_directory.relative_to(dataset_root).parts)
    except ValueError:
        return None
    try:
        image_index = relative.index("images")
    except ValueError:
        return None
    relative[image_index] = "labels"
    return dataset_root.joinpath(*relative)


def _valid_label_row(row: str, class_count: int) -> tuple[int | None, str | None]:
    values = row.split()
    if len(values) != 5:
        return None, "expected five values: class x_center y_center width height"
    try:
        class_value = float(values[0])
        coordinates = [float(value) for value in values[1:]]
    except ValueError:
        return None, "contains a non-numeric value"
    if not math.isfinite(class_value) or not class_value.is_integer():
        return None, "class id must be a finite integer"
    class_id = int(class_value)
    if not 0 <= class_id < class_count:
        return None, f"class id {class_id} is outside [0, {class_count - 1}]"
    if not all(math.isfinite(value) for value in coordinates):
        return None, "coordinates must be finite"
    x_center, y_center, width, height = coordinates
    if not (0.0 <= x_center <= 1.0 and 0.0 <= y_center <= 1.0):
        return None, "box centers must be normalized to [0, 1]"
    if not (0.0 < width <= 1.0 and 0.0 < height <= 1.0):
        return None, "box width and height must be normalized to (0, 1]"
    if x_center - width / 2 < 0 or x_center + width / 2 > 1 or y_center - height / 2 < 0 or y_center + height / 2 > 1:
        return None, "box extends outside the image"
    return class_id, None


def audit_dataset(data_yaml: str | Path, expected_names: list[str] | None = None) -> DatasetAudit:
    """Audit split paths, image/label pairs, YOLO rows, and split leakage."""
    yaml_path = Path(data_yaml).resolve()
    report = DatasetAudit(data_yaml=str(yaml_path), class_names=[])
    if not yaml_path.is_file():
        report.errors.append(f"data YAML does not exist: {yaml_path}")
        return report

    try:
        with yaml_path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
    except (OSError, yaml.YAMLError) as exc:
        report.errors.append(f"cannot read data YAML: {exc}")
        return report

    if not isinstance(config, dict):
        report.errors.append("data YAML root must be a mapping")
        return report

    report.class_names = _read_names(config.get("names"))
    if not report.class_names:
        report.errors.append("data YAML must define class names as a list or zero-based mapping")
        return report
    if len(set(report.class_names)) != len(report.class_names):
        report.errors.append("class names must be unique")
    if expected_names is not None and report.class_names != expected_names:
        report.errors.append(f"class names {report.class_names!r} do not match expected {expected_names!r}")

    dataset_root_raw = config.get("path", ".")
    dataset_root = Path(dataset_root_raw)
    if not dataset_root.is_absolute():
        dataset_root = (yaml_path.parent / dataset_root).resolve()

    split_hashes: dict[str, list[tuple[str, str]]] = {}
    for split in ("train", "val", "test"):
        split_value = config.get(split)
        if split_value is None:
            if split in {"train", "val"}:
                report.errors.append(f"data YAML is missing required '{split}' split")
            continue
        if not isinstance(split_value, str):
            report.errors.append(f"'{split}' must be a single image directory path for this project")
            continue

        image_directory = Path(split_value)
        if not image_directory.is_absolute():
            image_directory = (dataset_root / image_directory).resolve()
        if not image_directory.is_dir():
            report.errors.append(f"{split} image directory does not exist: {image_directory}")
            continue
        label_directory = _label_directory(image_directory, dataset_root)
        if label_directory is None:
            report.errors.append(f"{split} path must be under the dataset's images/ directory")
            continue
        if not label_directory.is_dir():
            report.errors.append(f"{split} label directory does not exist: {label_directory}")
            continue

        image_paths = sorted(path for path in image_directory.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        if not image_paths:
            report.errors.append(f"{split} image directory has no supported images")
            continue
        summary = SplitSummary(boxes_by_class={name: 0 for name in report.class_names})
        seen_stems: set[Path] = set()
        split_hashes[split] = []

        for image_path in image_paths:
            relative_image = image_path.relative_to(image_directory)
            if relative_image.with_suffix("") in seen_stems:
                report.errors.append(f"{split}: duplicate image stem with different extensions: {relative_image}")
            seen_stems.add(relative_image.with_suffix(""))
            label_path = (label_directory / relative_image).with_suffix(".txt")
            if not label_path.is_file():
                report.errors.append(f"{split}: missing label file for {relative_image}")
                continue

            try:
                with Image.open(image_path) as image:
                    image.verify()
            except Exception as exc:  # Pillow raises multiple decoder-specific exception types.
                report.errors.append(f"{split}: unreadable image {relative_image}: {exc}")
                continue

            summary.images += 1
            try:
                digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
                split_hashes[split].append((digest, str(relative_image)))
            except OSError as exc:
                report.errors.append(f"{split}: cannot read image {relative_image}: {exc}")
                continue

            try:
                rows = label_path.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeError) as exc:
                report.errors.append(f"{split}: cannot read label {relative_image.with_suffix('.txt')}: {exc}")
                continue
            nonempty_rows = [row.strip() for row in rows if row.strip()]
            if not nonempty_rows:
                summary.negative_images += 1
                continue
            summary.labeled_images += 1
            for row_number, row in enumerate(nonempty_rows, start=1):
                class_id, error = _valid_label_row(row, len(report.class_names))
                if error:
                    report.errors.append(f"{split}: {relative_image.with_suffix('.txt')}:{row_number}: {error}")
                else:
                    summary.boxes_by_class[report.class_names[class_id]] += 1
        report.splits[split] = summary

    owner_by_hash: dict[str, tuple[str, str]] = {}
    for split, entries in split_hashes.items():
        for digest, relative_path in entries:
            previous = owner_by_hash.get(digest)
            if previous is not None and previous[0] != split:
                report.errors.append(
                    f"duplicate image appears in both {previous[0]} ({previous[1]}) and {split} ({relative_path})"
                )
            elif previous is None:
                owner_by_hash[digest] = (split, relative_path)

    return report
