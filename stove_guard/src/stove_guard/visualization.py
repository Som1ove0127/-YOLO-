"""Consistent, frame-local detection annotations for image and camera views."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .detector import Box


def box_colour(label: str) -> tuple[int, int, int]:
    """BGR colours identify object classes, never the safety of the scene."""
    name = label.casefold()
    if name in {"flame", "gas-stove-flame", "flame-under-pot"}:
        return (53, 57, 229)  # BGR for #E53935
    if name == "person":
        return (132, 205, 92)
    if name in {"pot", "pan", "cookware"}:
        return (238, 174, 65)
    return (180, 188, 199)


def draw_boxes(frame: np.ndarray, boxes: Iterable[Box], *, simulated: bool = False) -> np.ndarray:
    """Draw only this frame's boxes on a copy, with class and confidence text."""
    import cv2

    canvas = frame.copy()
    height, width = canvas.shape[:2]
    scale = max(.4, min(.7, width / 1600 * .7))
    thickness = max(1, round(width / 750))
    for box in boxes:
        x1, y1, x2, y2 = [int(round(value)) for value in (box.x1, box.y1, box.x2, box.y2)]
        x1, x2 = max(0, min(width - 1, x1)), max(0, min(width - 1, x2))
        y1, y2 = max(0, min(height - 1, y1)), max(0, min(height - 1, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        colour = box_colour(box.label)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, thickness)
        label = f"{box.label} SIM" if simulated else f"{box.label} {box.confidence:.0%}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        left = min(x1, max(0, width - tw - 10))
        top = y1 - th - baseline - 8 if y1 >= th + baseline + 8 else y1 + 2
        top = max(0, min(height - th - baseline - 8, top))
        cv2.rectangle(canvas, (left, top), (min(width - 1, left + tw + 10), top + th + baseline + 8), (22, 30, 37), -1)
        cv2.rectangle(canvas, (left, top), (left + 3, top + th + baseline + 8), colour, -1)
        cv2.putText(canvas, label, (left + 6, top + th + 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (247, 250, 252), 1, cv2.LINE_AA)
    return canvas
