"""Small, CPU-only checks for the fixed flame experiment."""
import json
from types import SimpleNamespace

import pytest
import yaml

from scripts import flame_ab as ab


def test_live_data_selection_is_frozen():
    selection = json.loads(ab.SELECTION.read_text(encoding="utf8"))
    assert len(set(selection["control"])) == 1421
    assert len(set(selection["additional"].values())) == 60
    assert all("/train/images/" in p for p in selection["additional"].values())
    assert len([n for n in selection["additional"] if n.startswith("blue_orange_")]) == 25
    assert ab.VAL["split"] == "val"
    assert ab.VAL["conf"] == .001


def test_no_test_data_and_no_different_validation(tmp_path):
    for key in ab.SPLITS:
        cfg = ab.config(tmp_path, key)
        assert "test" not in cfg
        assert cfg["val"] == ("legacy/images" if key == "legacy" else "dev/images")
    assert ab.label(tmp_path / "stove/images/ring.jpg") == tmp_path / "stove/labels/ring.txt"


def test_reject_changed_configuration(tmp_path, monkeypatch):
    weight = tmp_path / "weight"
    weight.write_bytes(b"test")
    monkeypatch.setattr(ab, "BASE", weight)
    monkeypatch.setattr(ab, "BASE_SHA", ab.sha(weight))
    config = dict(ab.config(tmp_path, "control"), val="other/images")
    (tmp_path / "control.yaml").write_text(yaml.safe_dump(config), encoding="utf8")
    with pytest.raises(ValueError, match="configuration"):
        ab.check(tmp_path)


def test_fixed_score_distinguishes_empty_images_and_false_boxes(monkeypatch):
    monkeypatch.setitem(ab.SPLITS, "simple", (3, 1, 2, "fixture"))
    rows = [dict(tp=1, fp=1, fn=1), dict(tp=0, fp=2, fn=0), dict(tp=0, fp=0, fn=0)]
    metrics = ab.operating_point(rows, "simple")
    assert metrics["fp"] == 3
    assert metrics["negative_images"] == 2
    assert metrics["false_positive_images"] == 1
    with pytest.raises(ValueError, match="counts"):
        ab.operating_point(rows[1:], "simple")


def test_loader_rejects_dropped_images(monkeypatch):
    class Dataset:
        labels = [{"cls": []}, {"cls": [0]}]

        def __len__(self):
            return len(self.labels)

    for key in ("stove", "dev"):
        monkeypatch.setitem(ab.SPLITS, key, (2, 1, 1, "fixture"))
    loader = SimpleNamespace(dataset=Dataset())
    trainer = SimpleNamespace(args=SimpleNamespace(name="stove"), train_loader=loader, test_loader=loader)
    ab.verify_training_inputs(trainer)
    loader.dataset.labels.pop()
    with pytest.raises(ValueError, match="counts"):
        ab.verify_training_inputs(trainer)
