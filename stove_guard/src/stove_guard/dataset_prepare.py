"""Prepare a traceable three-class stove-state pilot from gc_kitchen v6."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import shutil
from typing import Any

import yaml


SPLIT_ALIASES = {"train": "train", "valid": "val", "val": "val", "test": "test"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SOURCE_TO_TARGET = {
    "gas-stove-flame": "flame",
    "flame-under-pot": "flame",
    "flame-reflection": "flame-reflection",
    "no-flame": "no-flame",
}
TARGET_NAMES = ["flame", "flame-reflection", "no-flame"]


def _class_names(value: Any) -> list[str]:
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value
    if isinstance(value, dict):
        return [str(value.get(index, value.get(str(index), ""))) for index in range(len(value))]
    raise ValueError("source data.yaml must define names as a list or zero-based mapping")


def prepare_gc_kitchen(source_yaml: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Create a three-class YOLO dataset and record every source-class mapping."""
    source_yaml = Path(source_yaml).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_dir}")
    if not source_yaml.is_file():
        raise FileNotFoundError(source_yaml)
    metadata = yaml.safe_load(source_yaml.read_text(encoding="utf-8")) or {}
    if not isinstance(metadata, dict):
        raise ValueError("source data.yaml root must be a mapping")
    names = _class_names(metadata.get("names"))
    for required in SOURCE_TO_TARGET:
        if required not in names:
            raise ValueError(f"source class is missing: {required}")
    root_value = Path(str(metadata.get("path", ".")))
    source_root = root_value if root_value.is_absolute() else (source_yaml.parent / root_value)
    source_root = source_root.resolve()
    class_ids = {name: names.index(name) for name in names}
    per_split: dict[str, Any] = {}
    trace_rows: list[dict[str, str]] = []

    for source_split, target_split in SPLIT_ALIASES.items():
        if source_split not in metadata or target_split in per_split:
            continue
        image_dir = Path(str(metadata[source_split]))
        if not image_dir.is_absolute():
            configured_image_dir = (source_root / image_dir).resolve()
            if configured_image_dir.is_dir():
                image_dir = configured_image_dir
            else:
                # Some Roboflow exports store ../train/images in data.yaml even
                # when the ZIP was extracted as one self-contained directory.
                clean_parts = [part for part in image_dir.parts if part not in {"..", ".", "\\", "/"}]
                local_image_dir = (source_yaml.parent / Path(*clean_parts)).resolve()
                image_dir = local_image_dir if local_image_dir.is_dir() else configured_image_dir
        if not image_dir.is_dir():
            raise FileNotFoundError(f"source {source_split} image directory is missing: {image_dir}")
        relative_parts = image_dir.relative_to(source_root).parts
        if "images" not in relative_parts:
            raise ValueError(f"source split must be under an images directory: {image_dir}")
        index = relative_parts.index("images")
        label_dir = source_root.joinpath(*relative_parts[:index], "labels", *relative_parts[index + 1 :])
        if not label_dir.is_dir():
            raise FileNotFoundError(f"source {source_split} label directory is missing: {label_dir}")

        counts = Counter()
        box_counts = Counter()
        target_images = output_dir / "images" / target_split
        target_labels = output_dir / "labels" / target_split
        target_images.mkdir(parents=True, exist_ok=True)
        target_labels.mkdir(parents=True, exist_ok=True)
        for image in sorted(path for path in image_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES):
            rel = image.relative_to(image_dir)
            label = (label_dir / rel).with_suffix(".txt")
            if not label.is_file():
                raise FileNotFoundError(f"missing paired label: {label}")
            rows = [line.split() for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
            ids: list[int] = []
            for row in rows:
                if len(row) != 5:
                    raise ValueError(f"malformed YOLO label: {label}")
                try:
                    class_id = int(row[0])
                except ValueError as exc:
                    raise ValueError(f"invalid class id in {label}") from exc
                if not 0 <= class_id < len(names):
                    raise ValueError(f"class id outside source names in {label}")
                ids.append(class_id)
            mapped_rows = []
            target_image_classes = set()
            for row in rows:
                target_name = SOURCE_TO_TARGET[names[int(row[0])]]
                target_id = TARGET_NAMES.index(target_name)
                mapped_rows.append(str(target_id) + " " + " ".join(row[1:]))
                box_counts[target_name] += 1
                target_image_classes.add(target_name)
            decision = "mapped:" + ",".join(sorted(target_image_classes)) if mapped_rows else "empty_source_label"

            destination_image = target_images / rel
            destination_label = (target_labels / rel).with_suffix(".txt")
            destination_image.parent.mkdir(parents=True, exist_ok=True)
            destination_label.parent.mkdir(parents=True, exist_ok=True)
            try:
                destination_image.hardlink_to(image)
            except OSError:
                shutil.copy2(image, destination_image)
            destination_label.write_text("\n".join(mapped_rows) + ("\n" if mapped_rows else ""), encoding="utf-8")
            counts["images_included"] += 1
            counts[decision] += 1
            trace_rows.append({"split": source_split, "image": rel.as_posix(), "decision": decision})
        per_split[target_split] = {"images": dict(counts), "boxes_by_class": dict(box_counts)}

    data_yaml = {
        # Ultralytics resolves a relative `path` against its process working
        # directory on some versions, not reliably against this YAML's parent.
        "path": str(output_dir),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": TARGET_NAMES,
        "source_dataset": "gc_kitchen_annotation v6",
        "source_data_yaml": str(source_yaml),
        "mapping": SOURCE_TO_TARGET,
        "class_semantics": "flame is visible gas-stove or under-pot flame; flame-reflection is a separately learned confusion class; no-flame is the source annotated unlit burner state",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")
    report = {
        "source_data_yaml": str(source_yaml),
        "output_data_yaml": str(output_dir / "data.yaml"),
        "source_class_names": names,
        "mapping": SOURCE_TO_TARGET,
        "target_class_names": TARGET_NAMES,
        "class_semantics": data_yaml["class_semantics"],
        "splits": per_split,
        "items": trace_rows,
        "semantic_decision": "Every source class is preserved or explicitly merged: gas-stove-flame and flame-under-pot map to flame; flame-reflection and no-flame remain separate classes. Review this mapping against source images before treating metrics as final.",
        "warning": "Published split membership is preserved. The source audit identified near-duplicate cross-split risk, so test is exploratory and not independent scene-level evidence.",
    }
    (output_dir / "preparation_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
