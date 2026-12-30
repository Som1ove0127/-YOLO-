"""Data partition and inference checks without downloading a training set."""
import json
from collections import Counter
from pathlib import Path

import pytest
from stove_guard.detector import DetectorConfig, StoveDetector

ROOT = Path(__file__).resolve().parents[1]


def test_new_sources_are_grouped(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from train_commons import audit

    rows = json.loads((ROOT / "docs/evidence/round12/commons.json").read_text(encoding="utf8"))
    audit(rows)
    assert Counter(r["split"] for r in rows) == {"train": 35, "val": 11, "test": 17}
    assert sum(bool(r["xyxy_228x136"]) for r in rows if r["split"] == "test") == 9
    with pytest.raises(ValueError, match="Author"):
        audit([rows[0], dict(rows[1], split="test")])
    with pytest.raises(ValueError, match="Duplicate"):
        audit([rows[0], dict(rows[0], id=120)])
    with pytest.raises(ValueError, match="Invalid region"):
        audit([dict(rows[0], xyxy_228x136=[[0, 2, 229, 8]])])


@pytest.mark.parametrize("size", [None, 960])
def test_nms_is_specific_to_cookware(monkeypatch, size):
    calls = []

    class Backend:
        def __init__(self, path, imgsz, device, **kwargs):
            calls.append((path, imgsz, kwargs))
            self.class_names = {0: "cookware"} if path == "pot.pt" else {0: "flame", 1: "person"}

    monkeypatch.setattr("stove_guard.detector._YoloBackend", Backend)
    model = StoveDetector(DetectorConfig(weights="fire.pt", cookware_weights="pot.pt",
                                         imgsz=640, cookware_imgsz=size))
    assert model.load()
    assert calls == [("pot.pt", size or 640, {"iou": .35}), ("fire.pt", 640, {})]


def test_cookware_scan_suppresses_duplicate_boxes(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from scan_cookware import count

    inputs = [([{"xyxy": [0, 0, 1, 1]}], [[0, 0, .4, 1, .6], [0, 0, 1, 1, .9]])]
    assert count(inputs, .35, .35)["fp"] == 0
    assert count(inputs, .35, .5)["fp"] == 1
    assert count(inputs, .35, .35)["tp"] == 1
