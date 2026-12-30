"""Offline playback of original Blender renders exclusively for rule demos.

These are labelled scripted states. No YOLO predictions or training data are
produced by this renderer. Blender is only required to rebuild the assets.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import numpy as np

ASSET_ROOT = Path(__file__).with_name("demo_assets")


@lru_cache(maxsize=1)
def scene_manifest() -> dict:
    return json.loads((ASSET_ROOT / "manifest.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=8)
def _asset(key: str) -> np.ndarray:
    import cv2

    raw = (ASSET_ROOT / f"state_{key}.webp").read_bytes()
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("三维视频素材无法解码，请重新安装项目素材")
    return image


@lru_cache(maxsize=16)
def _sized_asset(key: str, width: int, height: int):
    import cv2

    image = _asset(key)
    h, w = image.shape[:2]
    ratio = min(width / w, height / h)
    rw, rh = max(1, round(w * ratio)), max(1, round(h * ratio))
    left, top = (width - rw) // 2, (height - rh) // 2
    canvas = np.full((height, width, 3), (24, 28, 30), dtype=np.uint8)
    canvas[top:top + rh, left:left + rw] = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_AREA)

    def mapped(box):
        x1, y1, x2, y2 = box
        return (left + x1 * rw, top + y1 * rh, left + x2 * rw, top + y2 * rh)

    boxes = {label: mapped(box) for label, box in scene_manifest()["boxes_normalized"].items()}
    return canvas, boxes


def render_kitchen(width: int, height: int, *, flame: bool, person: bool, pot: bool, seconds: float, seq: int):
    """Return the scripted state and projected bounds with stable lighting.

    SyntheticSource carries an explicit sequence/time heartbeat. Pixel noise
    and global light oscillation are unnecessary. Custom sizes letterbox.
    """
    key = f"{int(flame)}{int(pot)}{int(person)}"
    image, boxes = _sized_asset(key, width, height)
    return (image.copy(), boxes["flame"] if flame else None,
            boxes["cookware"] if pot else None, [boxes["person"]] if person else [])
