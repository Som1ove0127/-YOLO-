from pathlib import Path

from PIL import Image
import yaml

from stove_guard.dataset_prepare import prepare_gc_kitchen


def _write_sample(root: Path, split: str, stem: str, labels: list[str]) -> None:
    image_dir = root / split / "images"
    label_dir = root / split / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (20, 16), color=(30, 80, 120)).save(image_dir / f"{stem}.jpg")
    (label_dir / f"{stem}.txt").write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")


def test_prepare_maps_all_source_classes_and_retains_reflection_as_its_own_class(tmp_path):
    source = tmp_path / "source"
    _write_sample(source, "train", "positive", ["2 0.5 0.5 0.4 0.3", "1 0.2 0.2 0.1 0.1", "3 0.1 0.1 0.05 0.05"])
    _write_sample(source, "train", "negative", ["3 0.5 0.5 0.4 0.3"])
    _write_sample(source, "train", "reflection", ["0 0.5 0.5 0.4 0.3"])
    _write_sample(source, "train", "under-pot-flame", ["1 0.5 0.5 0.4 0.3"])
    _write_sample(source, "valid", "validation-positive", ["2 0.5 0.5 0.4 0.3"])
    names = ["flame-reflection", "flame-under-pot", "gas-stove-flame", "no-flame"]
    (source / "data.yaml").write_text(
        yaml.safe_dump({"path": ".", "train": "train/images", "valid": "valid/images", "test": "test/images", "names": names}),
        encoding="utf-8",
    )
    _write_sample(source, "test", "test-positive", ["2 0.5 0.5 0.4 0.3"])

    output = tmp_path / "prepared"
    report = prepare_gc_kitchen(source / "data.yaml", output)

    assert yaml.safe_load((output / "data.yaml").read_text(encoding="utf-8"))["names"] == ["flame", "flame-reflection", "no-flame"]
    assert (output / "labels" / "train" / "positive.txt").read_text(encoding="utf-8") == (
        "0 0.5 0.5 0.4 0.3\n0 0.2 0.2 0.1 0.1\n2 0.1 0.1 0.05 0.05\n"
    )
    assert (output / "labels" / "train" / "negative.txt").read_text(encoding="utf-8") == "2 0.5 0.5 0.4 0.3\n"
    assert (output / "labels" / "train" / "reflection.txt").read_text(encoding="utf-8") == "1 0.5 0.5 0.4 0.3\n"
    assert (output / "labels" / "train" / "under-pot-flame.txt").read_text(encoding="utf-8") == "0 0.5 0.5 0.4 0.3\n"
    assert report["splits"]["train"]["images"]["images_included"] == 4
    assert report["mapping"]["flame-reflection"] == "flame-reflection"
    assert "near-duplicate" in report["warning"]


def test_prepare_refuses_to_overwrite_nonempty_output(tmp_path):
    source = tmp_path / "source"
    _write_sample(source, "train", "positive", ["2 0.5 0.5 0.4 0.3"])
    _write_sample(source, "valid", "positive", ["2 0.5 0.5 0.4 0.3"])
    _write_sample(source, "test", "positive", ["2 0.5 0.5 0.4 0.3"])
    (source / "data.yaml").write_text(
        "path: .\ntrain: train/images\nvalid: valid/images\ntest: test/images\nnames: [flame-reflection, flame-under-pot, gas-stove-flame, no-flame]\n",
        encoding="utf-8",
    )
    output = tmp_path / "prepared"
    output.mkdir()
    (output / "keep.txt").write_text("do not delete", encoding="utf-8")

    try:
        prepare_gc_kitchen(source / "data.yaml", output)
    except FileExistsError:
        pass
    else:
        raise AssertionError("non-empty output directory must not be overwritten")
    assert (output / "keep.txt").read_text(encoding="utf-8") == "do not delete"
