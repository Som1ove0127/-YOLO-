import hashlib
import json
from pathlib import Path
import shutil

import pytest
from PIL import Image

from scripts import flame_localize as trials
from scripts import audit_flame_inputs as audit
from scripts import flame_focus as focus
from scripts import check_flame_focus as groups
from stove_guard.web import flame_evidence as evidence

ROOT = Path(__file__).resolve().parents[1]
RUN = "flame_ab_0101"


def test_dim_targets_move_with_the_image():
    image = Image.new("RGB", (100, 50), "white")
    dim, boxes = focus.dim_variant(image, [(0.25, .5, .4, .7)])
    assert dim.size == image.size
    assert boxes[0] == pytest.approx((.68, .5, .288, .504))
    assert dim.getpixel((0, 0)) == (114, 114, 114)
    assert dim.getpixel((50, 25))[0] < 255
    assert focus.normalized([[0, 0, 300, 220]]) == [(.5, .5, 1., 1.)]
    for coords in ([], [[2, 0, 1, 15]], [[1, 2, 301, 45]], [[2, 2, 4, 4]] * 2):
        with pytest.raises(ValueError):
            focus.normalized(coords)


def test_recovered_targets_and_slices_have_matching_digests():
    directory = ROOT / "docs/evidence/flame_trials/flame_focus_0101"
    protocol = json.loads((directory / "protocol.json").read_bytes())
    assert protocol["review_sha256"] == trials.ab.sha(focus.REVIEW)
    assert protocol["start_sha256"] == focus.START == evidence.STOVE
    review = json.loads(focus.REVIEW.read_bytes())
    assert len(review["add"]) == 38 and sum(map(len, review["add"].values())) == 39
    assert not set(review["exclude"]).intersection(review["add"])
    assert len(set(review["exclude"])) == 99
    assert protocol["variants"] == 414
    group = json.loads(groups.GROUPS.read_bytes())
    rows = {n: {"tp": 1, "fp": 0, "fn": 0} for names in group.values() for n in names}
    assert groups.inspect(rows, group)["weak"]["hits"] == 54
    rows[group["small"][0]]["fn"] = 1
    with pytest.raises(ValueError):
        groups.inspect(rows, group)
    for size, conf, suffix in [(640, .45, ""), (960, .45, ""), (640, .5, "_conf50"), (640, .55, "_conf55")]:
        record = json.loads((directory / f"groups_{size}{suffix}.json").read_bytes())
        assert record["val"]["conf"] == conf
        assert record["group_sha256"] == trials.ab.sha(groups.GROUPS)
        assert record["val"]["imgsz"] == size
        for key, model in record["models"].items():
            source = directory.parent / RUN if key == "stove" else directory
            original = evidence.read_record(source / f"{key}_dev.json", key)
            assert model["sha256"] == original["sha256"]
            assert model["counts"]["conf"] == conf
            assert model["counts"]["tp"] + model["counts"]["fn"] == 374
            if size == 640 and conf == .45:
                assert model["counts"] == original["operating_point"]
    assert "难例分析" in evidence.render(ROOT)


def test_training_box_review_only_has_declared_training_images():
    fixes = trials.annotations()
    assert len(fixes) == 90
    assert sum(len(s.splitlines()) for s in fixes.values()) == 122
    assert trials.encode([[0, 0, 200, 144]]) == b"0 0.50000000 0.50000000 1.00000000 1.00000000\n"
    for boxes in ([], [[1, 2, 3, 145]], [[1, 4, 1, 5]], [[0, 0, 2, 2]] * 2):
        with pytest.raises(ValueError):
            trials.encode(boxes)
    assert trials.config("relabel")["val"] == trials.config("box_dfl")["val"]
    assert trials.config("relabel")["train"] != trials.config("box_dfl")["train"]


def test_packaged_evidence_separates_operating_point_and_validation(tmp_path):
    assert evidence.render(tmp_path) == ""
    root = tmp_path / "docs/evidence/flame_trials" / RUN
    shutil.copytree(ROOT / "docs/evidence/flame_trials" / RUN, root)
    page = evidence.render(tmp_path)
    assert "754 张开发图" in page and "U2-640" in page and "41.62%" in page
    assert "9 / 481" in page and "A · 清洗训练集" in page
    assert "原 50 张验证图" in page
    assert "已达标" not in page
    assert page.count("<polyline") == 2 and "第 2 轮 · 42.30%" in page
    (root / "stove.csv").write_text("epoch\n1\n", encoding="utf8")
    assert evidence.render(tmp_path).count("<polyline") == 1


def test_source_diagnostics_separate_negative_images_and_unmatched_boxes():
    rows = audit.breakdown({
        "upstream_valid__kitchen_safety_valid_a.jpg": dict(tp=1, fp=2, fn=1),
        "upstream_valid__kitchen_safety_valid_b.jpg": dict(tp=0, fp=2, fn=0),
    })
    assert rows == {"kitchen_safety": dict(images=2, positives=1, targets=2, tp=1,
                                            fp=4, fn=1, negative_hits=1)}
    with pytest.raises(ValueError):
        audit.breakdown({"unexpected.jpg": {}})
    assert audit.compare(["a", "a", "b"], {"train": ["a", "a"]}) == dict(
        images=3, distinct=2, matches={"train": 2})


def test_frozen_profiles_and_curves_match_retested_models():
    folder = ROOT / "docs/evidence/flame_trials"
    reports = json.loads((folder / "reference/errors.json").read_bytes())
    for key in ("u2_640", "stove"):
        record = evidence.read_record(folder / RUN / f"{key}_dev.json", key)
        assert reports[key]["sha256"] == record["sha256"]
        groups = reports[key]["sources"]
        assert set(groups) == set(audit.SOURCES)
        for field, n in zip(("images", "positives", "targets"), record["counts"]):
            assert sum(row[field] for row in groups.values()) == n
        for field in ("tp", "fp", "fn"):
            assert sum(row[field] for row in groups.values()) == record["operating_point"][field]
    for run, models in evidence.RUNS.items():
        for name in models:
            evidence.read_record(folder / run / f"{name}_dev.json", name)
    assert evidence.render(ROOT).count("<polyline") == 11


def test_checkout_preserves_original_annotation_digests():
    base = ROOT / "docs/evidence"
    folder = base / "flame_trials"
    protocol = json.loads((folder / "flame_localize_0101/protocol.json").read_bytes())
    assert hashlib.sha256((base / "flame_training_boxes.json").read_bytes()).hexdigest() == protocol["review_sha256"]
    burner = json.loads((folder / "flame_burner_0101/protocol.json").read_bytes())
    assert hashlib.sha256((base / "flame_second_burner.json").read_bytes()).hexdigest() == burner["review_sha256"]
    warm = folder / "flame_warm_0101"
    interval = json.loads((warm / "bootstrap.json").read_bytes())
    assert hashlib.sha256((warm / "sources.json").read_bytes()).hexdigest() == interval["source_sha256"]
    digest = hashlib.sha256((base / "flame_ring_review.json").read_bytes()).hexdigest()
    for f in (folder / "checks").glob("*.json"):
        assert json.loads(f.read_bytes())["manifest_sha256"] == digest


def test_replay_must_use_same_checkpoint_and_video(tmp_path):
    root = tmp_path / "docs/evidence/flame_trials"
    shutil.copytree(ROOT / "docs/evidence/flame_trials", root)
    assert "125 / 125" in evidence.render(tmp_path)
    path = root / "checks/stove.json"
    row = json.loads(path.read_bytes())
    row["video_sha256"] = "0" * 64
    path.write_text(json.dumps(row), encoding="utf8")
    assert "125 / 125" not in evidence._supplement(tmp_path, {"stove": ("B", row["weight_sha256"])})


@pytest.mark.parametrize("field,value", [
    ("map50_95", .99), ("counts", [24, 15, 16]), ("split", "legacy"),
    ("sha256", "missing"), ("ap_by_iou", [1] * 9), ("operating_point", {}),
])
def test_bad_local_results_cannot_override_current_scores(tmp_path, field, value):
    root = tmp_path / "models/runs" / RUN
    shutil.copytree(ROOT / "docs/evidence/flame_trials" / RUN, root)
    path = root / "u2_640_dev.json"
    row = json.loads(path.read_bytes())
    row[field] = value
    path.write_text(json.dumps(row), encoding="utf8")
    page = evidence.render(tmp_path)
    assert "已略过 U2-640" in page and "41.62%" not in page
    assert "A · 清洗训练集" in page
    path.write_text("{", encoding="utf8")
    assert "已略过 U2-640" in evidence.render(tmp_path)


def test_incompatible_batches_are_excluded(tmp_path):
    root = tmp_path / "models/runs" / RUN
    shutil.copytree(ROOT / "docs/evidence/flame_trials" / RUN, root)
    path = root / "protocol.json"
    config = json.loads(path.read_bytes())
    config["val"]["batch"] = 16
    path.write_text(json.dumps(config), encoding="utf8")
    page = evidence.render(tmp_path)
    assert "已略过" in page and "41.62%" not in page
