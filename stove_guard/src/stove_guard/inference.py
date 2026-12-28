"""Adapters between Ultralytics predictions and project scene detections."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .scene import Detection


def names_by_id(raw_names: Any) -> dict[int, str]:
    if isinstance(raw_names, Mapping):
        result: dict[int, str] = {}
        for key, value in raw_names.items():
            try:
                class_id = int(key)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"model class id is not an integer: {key!r}") from exc
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"model class name for id {class_id} is empty or invalid")
            result[class_id] = value.strip()
        return result
    if isinstance(raw_names, Sequence) and not isinstance(raw_names, (str, bytes)):
        if not all(isinstance(value, str) and value.strip() for value in raw_names):
            raise ValueError("model class names must be non-empty strings")
        return {class_id: value.strip() for class_id, value in enumerate(raw_names)}
    raise ValueError("model must expose class names as a list or mapping")


def resolve_class_ids(raw_names: Any, required_names: Sequence[str] = ("flame", "person")) -> dict[str, int]:
    available = names_by_id(raw_names)
    normalized: dict[str, int] = {}
    for class_id, class_name in available.items():
        name = class_name.casefold()
        if name in normalized:
            raise ValueError(f"model has duplicate class name {class_name!r}")
        normalized[name] = class_id
    missing = [name for name in required_names if name.casefold() not in normalized]
    if missing:
        raise ValueError(
            "model is missing required class(es): " + ", ".join(missing) + ". "
            "Use a model trained with the project's flame/person class mapping."
        )
    return {name: normalized[name.casefold()] for name in required_names}


def detections_from_result(result: Any, model_names: Mapping[int, str]) -> list[Detection]:
    """Convert one Ultralytics result into validated project detections."""
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    detections: list[Detection] = []
    for box in boxes:
        class_id = int(box.cls.item())
        if class_id not in model_names:
            continue
        coordinates = tuple(float(value) for value in box.xyxy[0].tolist())
        detections.append(
            Detection(
                class_name=model_names[class_id],
                confidence=float(box.conf.item()),
                xyxy=coordinates,
            )
        )
    return detections
