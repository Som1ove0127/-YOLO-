from pathlib import Path

from PIL import Image

from stove_guard.dataset_audit import audit_dataset


def _make_dataset(root: Path) -> Path:
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
    Image.new("RGB", (32, 24), color="red").save(root / "images" / "train" / "flame.jpg")
    (root / "labels" / "train" / "flame.txt").write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
    Image.new("RGB", (32, 24), color="blue").save(root / "images" / "train" / "negative.jpg")
    (root / "labels" / "train" / "negative.txt").write_text("", encoding="utf-8")
    Image.new("RGB", (32, 24), color="green").save(root / "images" / "val" / "person.jpg")
    (root / "labels" / "val" / "person.txt").write_text("1 0.5 0.6 0.25 0.7\n", encoding="utf-8")
    data_yaml = root / "data.yaml"
    data_yaml.write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames: [flame, person]\n",
        encoding="utf-8",
    )
    return data_yaml


def test_audit_accepts_valid_yolo_dataset_and_counts_empty_negative_labels(tmp_path):
    report = audit_dataset(_make_dataset(tmp_path), expected_names=["flame", "person"])

    assert report.passed
    assert report.splits["train"].images == 2
    assert report.splits["train"].negative_images == 1
    assert report.splits["train"].boxes_by_class == {"flame": 1, "person": 0}
    assert report.splits["val"].boxes_by_class == {"flame": 0, "person": 1}


def test_audit_accepts_zero_based_mapping_for_class_names(tmp_path):
    data_yaml = _make_dataset(tmp_path)
    data_yaml.write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames: {0: flame, 1: person}\n",
        encoding="utf-8",
    )

    report = audit_dataset(data_yaml, expected_names=["flame", "person"])

    assert report.passed


def test_audit_reports_missing_labels_and_out_of_range_coordinates(tmp_path):
    data_yaml = _make_dataset(tmp_path)
    (tmp_path / "labels" / "val" / "person.txt").write_text("1 1.1 0.6 0.25 0.7\n", encoding="utf-8")
    (tmp_path / "labels" / "train" / "negative.txt").unlink()

    report = audit_dataset(data_yaml, expected_names=["flame", "person"])

    assert not report.passed
    assert any("missing label file" in error for error in report.errors)
    assert any("box centers must be normalized" in error for error in report.errors)


def test_audit_detects_identical_images_in_different_splits(tmp_path):
    data_yaml = _make_dataset(tmp_path)
    (tmp_path / "images" / "val" / "person.jpg").write_bytes(
        (tmp_path / "images" / "train" / "flame.jpg").read_bytes()
    )

    report = audit_dataset(data_yaml)

    assert not report.passed
    assert any("duplicate image appears in both train" in error for error in report.errors)
