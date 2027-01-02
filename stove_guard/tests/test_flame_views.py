"""Checks for frozen evidence, view matching, and request isolation."""
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from scripts import expand_flame_train as extra
from stove_guard.flame_views import consensus, combine, matrix, weighted_consensus
from stove_guard.web import flame_evidence as dashboard


def test_single_view_cannot_create_an_agreed_detection():
    one = np.array([[10, 10, 20, 20, .92]], dtype=np.float32)
    blank = np.empty((0, 5), dtype=np.float32)
    result = consensus(one, blank, blank, blank)
    assert result[0, 4] == pytest.approx(.23)
    assert consensus(blank, blank, blank, blank).shape == (0, 5)
    assert np.allclose(consensus(one, one, one, one), one)
    assert combine(one, blank)[0, 4] == pytest.approx(.46)
    assert one[0, 4] == pytest.approx(.92)
    with pytest.raises(ValueError):
        consensus(one)


def test_paired_views_use_two_to_one_ranking_and_coordinates():
    primary = np.array([[0, 0, 10, 10, .9]], dtype=np.float32)
    secondary = np.array([[1, 0, 11, 10, .6]], dtype=np.float32)
    blank = np.empty((0, 5), dtype=np.float32)
    result = weighted_consensus(*([primary]*4 + [secondary]*4))
    assert len(result) == 1
    assert result[0, 0] == pytest.approx(.25)
    assert result[0, 4] == pytest.approx(.8 * (2 + 9/11) / 3)
    missing = weighted_consensus(*([blank]*4 + [secondary]*4))
    assert missing[0, 4] == pytest.approx(.2)
    with pytest.raises(ValueError):
        weighted_consensus(primary, secondary)


def test_only_one_box_per_view_can_vote():
    original = np.array([[0, 0, 10, 10, .9], [1, 0, 11, 10, .6]], dtype=np.float32)
    other = np.array([[2, 0, 12, 10, .8]], dtype=np.float32)
    result = consensus(original, other)
    assert matrix(original, other)[0, 0] == pytest.approx(2 / 3)
    assert len(result) == 2
    assert result[0, 0] == pytest.approx(1.6/1.7)
    assert result[0, 4] == pytest.approx(.85 * (1 + 2/3) / 2)
    assert result[1, 4] == pytest.approx(.3)


def test_view_boxes_return_to_input_pixels():
    torch = pytest.importorskip("torch")
    from stove_guard.flame_views import augmented_outputs
    def boxes(tensor):
        h, w = tensor.shape[-2:]
        return [{"bboxes": torch.tensor([[.125*w, .25*h, .5*w, .75*h]])}]
    outputs = augmented_outputs(torch.zeros((1, 3, 320, 640)), lambda x: x, boxes, multiscale=True)
    assert len(outputs) == 3
    assert outputs[0][0]["bboxes"].tolist()[0] == pytest.approx([320, 80, 560, 240])
    extra_views = augmented_outputs(torch.zeros((1, 3, 320, 640)), lambda x: x, boxes,
                                    multiscale=True, extended=True)
    assert len(extra_views) == 7
    for output in extra_views[::2]:
        assert output[0]["bboxes"].tolist()[0] == pytest.approx([320, 80, 560, 240])
    for output in outputs[1:]:
        assert output[0]["bboxes"].tolist()[0] == pytest.approx([80, 80, 320, 240])


def test_train_file_families_and_labels(tmp_path):
    assert extra.family(Path("upstream_valid__kitchen_safety_valid_01_jpg.rf.a.jpg")) == extra.family(
        Path("u2__ex_kitchen_safety_01_jpg.rf.b.jpg"))
    assert extra.family(Path("example_name_1234abcd.jpg")) == "example_name"
    label = tmp_path / "labels/test.txt"
    label.parent.mkdir()
    path = tmp_path / "images/test.jpg"
    label.write_text("0 .5 .5 .25 .25\n1 .7 .7 .1 .1\n")
    assert extra.labels(path, 0) == ["0 .5 .5 .25 .25"]
    label.write_text("0 .9 .5 .8 .1\n")
    assert extra.labels(path, 0) is None


def test_reports_skip_changed_or_missing_views(tmp_path):
    source = Path(__file__).resolve().parents[1] / "docs/evidence/flame_trials"
    target = tmp_path / "docs/evidence/flame_trials"
    shutil.copytree(source, target)
    ready = dashboard.render(tmp_path)
    assert "data-flame-views" in ready and "44.79%" in ready
    assert "46.00%" in ready
    assert "46.19%" in ready and "58.32%" in ready
    assert "45.02%" in ready and "E + I + K · 12 次推理" in ready
    equal = target / "views/equal_k_dev.json"
    item = json.loads(equal.read_bytes())
    item["weights"] = [2, 1, 1]
    equal.write_text(json.dumps(item))
    assert dashboard.render(tmp_path).count("E + I + K · 12 次推理") == 2
    special = target / "views/triple_ring39.json"
    item = json.loads(special.read_bytes())
    item["split_sha256"] = dashboard.DEV[3]
    special.write_text(json.dumps(item))
    assert "58.32%" not in dashboard.render(tmp_path)
    assert "46.19%" in dashboard.render(tmp_path)
    triple = target / "views/triple_dev.json"
    original = json.loads(triple.read_bytes())
    for key, value in (("third_sha256", "0"*64), ("secondary_sha256", "1"*64), ("passes", 8), ("weights", [1, 1, 1])):
        triple.write_text(json.dumps(dict(original, **{key: value})))
        assert "46.19%" not in dashboard.render(tmp_path)
    pair = target / "views/balanced_dev.json"
    item = json.loads(pair.read_bytes())
    item["secondary_sha256"] = "0" * 64
    pair.write_text(json.dumps(item))
    assert "46.00%" not in dashboard.render(tmp_path)
    path = target / "views/recover_dev.json"
    item = json.loads(path.read_bytes())
    item["operating_point"]["conf"] = .45
    path.write_text(json.dumps(item))
    assert "44.79%" not in dashboard.render(tmp_path)
    shutil.rmtree(target / "views")
    assert "data-flame-views" not in dashboard.render(tmp_path)
    assert "42.66%" in dashboard.render(tmp_path)


def test_triple_vote_obeys_weights_and_isolated_dissent():
    from stove_guard.flame_views import triple_consensus
    one = np.array([[0, 1, 11, 9, .8]], dtype=np.float32)
    blank = np.empty((0, 5), dtype=np.float32)
    for idx, score in enumerate((.4, .2, .2)):
        arrays = [one if k // 4 == idx else blank for k in range(12)]
        assert triple_consensus(*arrays)[0, 4] == pytest.approx(score)
    assert np.allclose(triple_consensus(*([one]*12)), one)
    with pytest.raises(ValueError):
        triple_consensus(*([one]*8))


def test_rotation_screen_detects_mirrored_frame(tmp_path):
    from PIL import Image
    from scripts.audit_flame_rotations import codes
    a = np.random.default_rng(42).integers(0, 256, (32, 32), dtype=np.uint8)
    Image.fromarray(a).save(tmp_path/"a.png")
    Image.fromarray(np.fliplr(np.rot90(a))).save(tmp_path/"b.png")
    assert codes(tmp_path/"a.png")[0] in codes(tmp_path/"b.png")


def test_extra_flame_images_require_visible_warm_region():
    from scripts.train_flame_warm import visible
    img = np.zeros((32, 32, 3), np.uint8)
    row = ["0 .5 .5 .5 .5"]
    assert visible(img, []) and not visible(img, row)
    img[8:24, 8:24] = [0, 190, 250]
    assert visible(img, row) and not visible(img, row * 5)


def test_calibration_features_handle_missing_detector_and_keep_original():
    from stove_guard.flame_quality import features, adjust
    a = np.array([[0, 0, 10, 10, .6]], dtype=np.float32)
    x = features(a, [a]*4 + [np.empty((0, 5))]*4)
    assert x.shape == (1, 29) and np.isfinite(x).all()
    assert adjust(a, np.array([.15]), .5)[0, 4] == pytest.approx(.3)
    assert a[0, 4] == pytest.approx(.6)


def test_burner_additions_are_confined_to_the_training_grid():
    from scripts.train_flame_burner import REVIEW, normalized
    record = json.loads(REVIEW.read_bytes())
    assert record["grid"] == 640 and len(record["additions"]) == 20
    for name, box in record["additions"].items():
        assert all(0 < x < 1 for x in normalized(name, box))
    with pytest.raises(ValueError):
        normalized("upstream_valid__kitchen_safety_001.jpg", [1, 2, 55, 66])
    with pytest.raises(ValueError):
        normalized("u2__ex_kitchen_safety_001.jpg", [1, 2, 55, 641])


def test_live_consensus_matches_full_clustering_above_threshold():
    rng = np.random.default_rng(9)
    views = []
    for _ in range(16):
        boxes = np.array([[1, 2, 20, 21], [50, 50, 65, 70], [0, 50, 9, 60]])
        scores = rng.uniform(0, 1, (3, 1))
        scores[-1, 0] *= .2
        views.append(np.column_stack((boxes + rng.random(boxes.shape), scores)).astype(np.float32))
    full = consensus(*views)
    live = consensus(*views, minimum=.3)
    assert len(full) > len(live) > 0
    np.testing.assert_array_equal(full[full[:, 4] >= .3], live[live[:, 4] >= .3])
