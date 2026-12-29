"""Conservative source grouping and reproducible perceptual-hash screening.

These checks detect leakage candidates. They cannot establish scene independence.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image


def source_family(stem: str) -> str:
    return re.sub(r"\.rf\.[0-9a-f]+$", "", stem, flags=re.I).casefold()


def capture_group(stem: str) -> str:
    name = source_family(stem)
    if name.startswith("dsc_"):
        return "capture-series:dsc-unresolved"
    match = re.match(r"screenshot-from-(\d{4}-\d{2}-\d{2})", name)
    if match:
        return "capture-day:" + match[1]
    # An unresolved sample collection must stay together as well.
    if name.startswith("sample"):
        return "capture-series:sample-unresolved"
    return "source:" + name


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def phash(path: Path) -> int:
    """64-bit pHash, 32x32 LANCZOS luminance, DCT 8x8 median incl. DC."""
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    low = cv2.dct(pixels)[:8, :8].flatten()
    return int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "big")


def nearest_hashes(query: list[int], reference: list[int]) -> tuple[list[int], list[int]]:
    """Return exact Hamming nearest distances and indices without NxN storage."""
    if not reference and query:
        raise ValueError("reference cannot be empty")
    refs = np.asarray(reference, dtype=np.uint64)
    lut = np.asarray([i.bit_count() for i in range(256)], dtype=np.uint8)
    distances, indices = [], []
    for value in query:
        xor = np.bitwise_xor(refs, np.uint64(value))
        d = lut[xor.view(np.uint8).reshape(-1, 8)].sum(axis=1)
        index = int(np.argmin(d))
        distances.append(int(d[index]))
        indices.append(index)
    return distances, indices
