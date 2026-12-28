from pathlib import Path

from PIL import Image
import yaml

from stove_guard.dataset_prepare_kitchen_safety import (
    SOURCE_NAMES,
    _source_group,
    _to_yolo_box,
    prepare_kitchen_safety_pot,
)


def _write_image(root: Path, split: str, stem: str, rows: list[str]) -> None:
    image_dir = root / split / "images"
    label_dir = root / split / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    color = (80 + sum(stem.encode("utf-8")) % 100, 100, 120)
    Image.new("RGB", (24, 20), color=color).save(image_dir / f"{stem}.jpg")
    (label_dir / f"{stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")


def test_source_group_collapses_roboflow_variants_and_recording_families():
    assert _source_group("20230701_183741_jpg.rf.0123456789abcdef") == _source_group(
        "20230701_183745_jpg.rf.fedcba9876543210"
    )
    assert _source_group("vlcsnap-2023-10-11-11h00m31s268_png.rf.0123456789abcdef") == _source_group(
        "vlcsnap-2023-10-11-11h01m15s345_png.rf.fedcba9876543210"
    )


def test_polygon_to_detection_box_uses_enclosing_bounds():
    box = _to_yolo_box([0.1, 0.2, 0.5, 0.2, 0.5, 0.8, 0.1, 0.8], "polygon")
    assert box == (0.3, 0.5, 0.4, 0.6000000000000001)


def test_edge_touching_box_is_kept_inside_strict_normalized_bounds():
    box = _to_yolo_box([0.0, 0.2, 0.2, 0.2, 0.2, 0.8, 0.0, 0.8], "polygon")
    assert box[0] - box[2] / 2 > 0
    assert box[1] - box[3] / 2 > 0


def test_prepare_builds_single_class_grouped_dataset_and_manifest(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "prepared"
    _write_image(source, "train", "20230701_183741_jpg.rf.0123456789abcdef", ["1 0.5 0.5 0.4 0.3"])
    _write_image(source, "valid", "20230701_183745_jpg.rf.fedcba9876543210", ["8 0.1 0.2 0.5 0.2 0.5 0.8 0.1 0.8"])
    for index in range(10):
        _write_image(source, "train", f"independent_{index}", ["1 0.5 0.5 0.4 0.3"])
    _write_image(source, "test", "negative", ["4 0.5 0.5 0.4 0.3"])
    (source / "data.yaml").write_text(
        yaml.safe_dump({"names": SOURCE_NAMES}, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    report = prepare_kitchen_safety_pot(source, output)

    data = yaml.safe_load((output / "data.yaml").read_text(encoding="utf-8"))
    assert data["names"] == ["cookware"]
    assert report["splits"]["train"]["images"] + report["splits"]["val"]["images"] + report["splits"]["test"]["images"] == 13
    assert all(report["splits"][split]["cookware_boxes"] > 0 for split in ("train", "val", "test"))

    family_rows = [row for row in report["items"] if "20230701_" in row["source_image"]]
    assert len({row["split"] for row in family_rows}) == 1
    polygon_row = next(row for row in report["items"] if "20230701_183745" in row["source_image"])
    label_relative = polygon_row["output_image"].replace("images/", "labels/").rsplit(".", 1)[0] + ".txt"
    values = [float(value) for value in (output / label_relative).read_text(encoding="utf-8").split()[1:]]
    assert values == [0.3, 0.5, 0.4, 0.6]


def test_prepare_refuses_to_overwrite_nonempty_output(tmp_path):
    source = tmp_path / "source"
    _write_image(source, "train", "a", ["1 0.5 0.5 0.4 0.3"])
    _write_image(source, "valid", "b", ["1 0.5 0.5 0.4 0.3"])
    _write_image(source, "test", "c", ["1 0.5 0.5 0.4 0.3"])
    (source / "data.yaml").write_text(yaml.safe_dump({"names": SOURCE_NAMES}, allow_unicode=True), encoding="utf-8")
    output = tmp_path / "prepared"
    output.mkdir()
    (output / "keep.txt").write_text("keep", encoding="utf-8")

    try:
        prepare_kitchen_safety_pot(source, output)
    except FileExistsError:
        pass
    else:
        raise AssertionError("non-empty output directory must not be overwritten")
    assert (output / "keep.txt").read_text(encoding="utf-8") == "keep"
