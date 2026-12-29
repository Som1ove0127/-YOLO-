"""Recreate local label crops without exporting source pixels or changing labels."""

import json
from pathlib import Path

import cv2
import numpy as np

from stove_guard.dataset_integrity import sha256

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/processed/flame_candidate_v3_reviewed"


def main():
    manifest = json.loads((BASE / "manifest.json").read_text(encoding="utf8"))
    test = {r["sha256"]: r for r in manifest["items"] if r["split"] == "test"}
    tiles = []
    rows = []
    for p in sorted((BASE / "images/test").glob("*.jpg")):
        digest = sha256(p)
        if digest not in test:
            raise ValueError("unknown image")
        image = cv2.imdecode(
            np.frombuffer(p.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR
        )
        h, w = image.shape[:2]
        label = BASE / "labels/test" / p.with_suffix(".txt").name
        entry = {
            "id": p.stem,
            "sha256": digest,
            "labels": sha256(label),
            "group": test[digest]["group"],
            "boxes": [],
        }
        for line in label.read_text().strip().splitlines():
            cls, x, y, a, b = map(float, line.split())
            assert cls == 0 and 0 < a <= 1 and 0 < b <= 1
            side = int(max(a * w, b * h) * 1.1)
            i, j = int(x * w), int(y * h)
            crop = image[max(0, j - side) : j + side, max(0, i - side) : i + side]
            tile = cv2.resize(crop, (220, 220))
            cv2.putText(tile, p.stem, (5, 20), 0, 0.55, (0, 255, 255), 1)
            tiles.append(tile)
            entry["boxes"].append([round(a * w), round(b * h)])
        rows.append(entry)
    assert len(tiles) == 7 and len(rows) == len(test) == 12
    tiles.append(np.zeros_like(tiles[0]))
    image = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    ok, buffer = cv2.imencode(".jpg", image)
    assert ok
    (out / "overhead_review.jpg").write_bytes(buffer.tobytes())
    (out / "overhead_review.json").write_text(
        json.dumps(rows, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
