import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest

from scripts import check_flame_previews as preview, inspect_flame_variants as variants
from scripts import train_flame_blue_pair as pair, train_flame_family as stage
from stove_guard.web import flame_evidence as panel


TRIALS = Path(__file__).resolve().parents[1] / "docs/evidence/flame_trials"
BASE = TRIALS / "flame_family_stage4"
PAIR = TRIALS / "flame_blue_pair_stage4"


def load(p):
    return json.loads(p.read_bytes())


def test_selection_is_order_invariant_and_respects_clip_and_label_holds():
    video = "kitchen_safety_PXL_20240915_091533721"
    row = dict(source_key=video+"_453_png", sha256="b", boxes="1", hold_reason="")
    other = dict(row, sha256="a")
    for rows in ([row, other], [other, row]):
        assert stage.choose(rows, set()) == (other, "keep")
        assert stage.choose(rows, {video}) == (None, "shared_clip")
    assert stage.choose([row, dict(other, hold_reason="conflict")], set()) == (None, "prior_hold")
    with pytest.raises(ValueError):
        stage.choose([row, dict(other, boxes="0")], set())
    with pytest.raises(ValueError):
        stage.choose([row, dict(other, source_key="different")], set())


def test_projection_rejects_cropped_targets_and_featureless_images():
    box = [.5, .5, .25, .125]
    assert variants.project(box, [[0, -1, 640], [1, 0, 0]]) == [280, 240, 360, 400]
    assert variants.project(box, [[1, 0, 300], [0, 1, 0]]) is None
    blank = Image.new("RGB", (96, 96))
    assert variants.align(blank, blank) is None


def test_local_color_change_preserves_background_and_visible_blue():
    frame = np.full((64, 64, 3), (244, 50, 30), dtype=np.uint8)
    frame[23:30] = (30, 50, 255)
    original = frame.copy()
    boxes = [(.5, .5, .5, .5)]
    changed = pair.soften(frame, boxes)
    assert changed is not None and np.array_equal(frame, original)
    diff = np.any(changed != frame, axis=2)
    assert diff[16:48, 16:48].any() and not diff[23:30].any()
    diff[16:48, 16:48] = False
    assert not diff.any()
    assert not (pair.mask(changed) & ~pair.mask(frame)).any()
    assert pair.mask(changed)[16:48, 16:48].sum() >= .75*pair.mask(frame)[16:48, 16:48].sum()
    assert pair.soften(frame, []) is None
    assert pair.soften(frame[:, :, ::-1].copy()[:22], boxes) is None


def test_preflight_detects_new_blue_outside_boxes_and_moved_labels():
    def sample(img, boxes):
        return img, boxes, preview.blue_masks(img, boxes)
    frame = Image.new("RGB", (100, 100))
    img = frame.copy()
    img.paste("blue", (0, 0, 10, 10))
    boxes = [(.5, .5, .5, .5)]
    assert preview.measure(sample(frame, boxes), sample(img, boxes), False) == (.01, [0])
    with pytest.raises(ValueError):
        preview.measure(sample(frame, boxes), sample(img, [(.4, .4, .5, .5)]), False)


def test_audit_and_development_counts_remain_separate():
    selected = load(BASE/"selection.json")
    assert selected["input"] == panel.N_SPLIT
    assert selected["train"] == panel.FAMILY_SPLIT == stage.SPLIT
    assert selected["dev"] == panel.DEV
    assert selected["reasons"]["keep"] == 1722 and sum(selected["reasons"].values()) == 1898
    assert load(BASE/"protocol.json")["train"] == load(TRIALS/"flame_screened_stage3/protocol.json")["train"]
    audit = load(BASE/"handoff.json")
    assert sum(int(k)*v for k, v in audit["variants"].items()) == audit["checked_files"] == 2448
    aligned = load(BASE/"alignment_summary.json")
    assert aligned["preview"] == audit["compared_centers"] == 95
    report = load(BASE/"preflight.json")
    summary = report["summary"]
    assert summary["adopted"] == aligned["adopted"] == selected["new_synthetic_images"] == 0
    assert summary["outputs"] + summary["drops"] == 3*summary["sources"]
    assert summary["boxes"] == audit["box_status"]["keep"] == sum(r["boxes"] for r in report["rows"])


def test_all_checkpoints_share_the_fixed_evaluation_and_training_plan():
    base = panel.read_record(BASE/"family_dev.json", "family")
    for name in ("dev", "external35", "ring39"):
        assert load(TRIALS/f"views/family_{name}.json")["sha256"] == base["sha256"]
    plan = load(PAIR/"plan.json")
    digest = hashlib.sha256((PAIR/"plan.json").read_text(encoding="utf8").replace("\n", "\r\n").encode()).hexdigest()
    assert plan["muted"][3] != plan["unchanged"][3]
    assert plan["train"] == pair.PARAMS and plan["changed"] == 113
    focus = load(PAIR/"focus.json")
    for name in ("family", *pair.ARMS):
        root = BASE if name == "family" else PAIR/name
        with (root/f"{name}.csv").open(encoding="utf-8-sig") as f:
            assert [int(r["epoch"]) for r in csv.DictReader(f)] == list(range(1, 25 if name == "family" else 4))
        row = load(root/f"{name}_dev.json")
        assert focus["models"][name]["counts"] == row["operating_point"]
        assert focus["models"][name]["sha256"] == row["sha256"]
        if name != "family":
            spec = load(root/"protocol.json")
            assert spec["plan_sha256"] == digest
            assert spec["start_sha256"] == base["sha256"]
            assert spec["train"] == plan["train"] and spec["val"] == load(BASE/"protocol.json")["val"]


def test_pair_is_hidden_if_fixed_threshold_replay_disagrees(tmp_path):
    dest = tmp_path/"docs/evidence/flame_trials"
    for folder in (BASE, PAIR):
        shutil.copytree(folder, dest/folder.name)
    assert "data-blue-pair" in panel.render(tmp_path)
    p = dest/PAIR.name/"focus.json"
    result = load(p)
    result["models"]["muted"]["counts"]["tp"] += 1
    p.write_text(json.dumps(result), encoding="utf8")
    assert "data-blue-pair" not in panel.render(tmp_path)
