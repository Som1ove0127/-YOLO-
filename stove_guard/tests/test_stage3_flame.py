import csv
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest

from scripts import audit_flame_families as families
from scripts import gate_flame_package as gate, rank_flame_views as scores
from scripts import review_flame_conflicts as review, screen_flame_scenes as screen
from stove_guard.web import flame_evidence as panel

TRIALS = Path(__file__).resolve().parents[1] / "docs/evidence/flame_trials"
Q = TRIALS / "flame_independent_stage3"
N = TRIALS / "flame_screened_stage3"


def load(path):
    return json.loads(path.read_bytes())


def test_exact_groups_normalize_boxes_and_quarantine_disagreement():
    a = "0 .5 .5 .2 .2"
    b = "0 .25 .4 .1 .1"
    pair = gate.canonical(a+"\n"+b)
    assert gate.canonical(b+"\n"+a) == pair
    rows = [(None, None, pair)]*2
    assert not gate.reason(rows, "key", set(), set())
    assert gate.reason([*rows, (None, None, ())], "key", set(), set()) == "conflict"
    assert gate.reason(rows, "key", {"key"}, set()) == "exact_eval"
    assert gate.reason(rows, "key", set(), {"key"}) == "review"
    for invalid in (a+"\n"+a, "0 .1 .5 .8 .2", "0 .5 .5 nan .1", "1 .5 .5 .3 .3"):
        with pytest.raises(ValueError):
            gate.canonical(invalid)


def test_rgb_audit_distinguishes_darkening_and_red_blue_swaps():
    frame = np.zeros((32, 32, 3), np.uint8)
    frame[:16, :, 0] = 255
    frame[16:, :, 2] = 240
    image = Image.fromarray(frame)
    assert gate.chroma(image, gate.night(image, 1.5, .6)) > .95
    assert gate.chroma(image, Image.fromarray(frame[:, :, ::-1])) < -.95
    assert gate.chroma(image, Image.new("RGB", (32, 32))) is None


def test_shortlist_matches_rotation_and_mirror_even_under_exposure_change():
    rng = np.random.default_rng(47)
    dev = rng.random((4, 24, 24))
    train = np.stack([np.rot90(dev[0]), np.rot90(dev[3][:, ::-1], 3)*.4+.1])
    corr, flip = screen.shortlist(train, dev)
    assert corr.argmax(1).tolist() == [0, 3]
    assert not flip[0, 0] and flip[1, 3]
    assert min(corr.max(1)) > .999
    assert not screen.normalized(np.zeros((1, 24, 24))).any()


def test_rebuild_rejects_ambiguous_revisions():
    name = "u2__ex_kitchen_safety_sample.jpg"
    edits = {name: [[30, 22, 60, 44]]}
    assert review.reconstruct(name, (), edits, {}) == ("focus", [(.15, .15, .1, .1)])
    with pytest.raises(ValueError):
        review.reconstruct(name, (), edits, {name: [1, 2, 3, 4]})
    with pytest.raises(ValueError):
        review.reconstruct(name, ((.5, .5, .2, .2),), edits, {})


def test_ranking_requires_local_blue_with_multiple_weights():
    frame = np.zeros((48, 48, 3), np.uint8)
    frame[10:20, 10:20, 0] = 255
    box = np.array([[10, 10, 20, 20, .2]], np.float32)
    one = scores.rank(box, [box]*4, frame)
    many = scores.rank(box, [box]*8, frame)
    assert one["blue"][0, 4] == box[0, 4] < many["blue"][0, 4]
    assert scores.blue_energy(frame[:, :, ::-1], box)[0] == 0
    with pytest.raises(ValueError):
        scores.rank(box, [box]*3, frame)


def test_audit_counts_and_recovered_labels_are_separate():
    intake, scenes, conflicts = (load(N / name) for name in ("intake.json", "scenes.json", "conflicts.json"))
    assert intake["unique"] == intake["source_files"] == 3054
    assert intake["exact_eval_overlap"] == intake["night"]["before"]["reversed"] == 0
    assert intake["candidate"] == scenes["input"]
    assert scenes["input"][0]-scenes["quarantined"] == panel.N_SPLIT[0]
    assert scenes["retained"] == panel.N_SPLIT
    assert scenes["dev"] == panel.DEV
    summary = conflicts["summary"]
    assert summary["train"] == panel.Q_SPLIT and summary["automatic_recovery"] == 0
    assert len({r["sha256"] for r in conflicts["rows"]}) == summary["conflicts"] == 57
    assert sum(r["scene"] for r in conflicts["rows"]) == summary["scene_candidates"] == 4
    assert sum(len(r["added"]) for r in conflicts["rows"]) == summary["boxes_added"] == 58
    assert summary["ring_exact_overlap"] == {"N": 0, "Q": 0}
    result = load(Q/"ranking_EIPM.json")["results"]
    assert result["control"]["weak"] == {"hit": 33, "low": 19, "loose": 2, "absent": 0}
    assert result["both"]["thresholds"]["0.3"]["fp"] > result["control"]["thresholds"]["0.3"]["fp"]


def test_family_audit_detects_export_variants_after_exact_filtering():
    source = "kitchen_safety_PXL_20240902_123456_jpg"
    assert families.source_key("r20__u2__ex_"+source+".rf.old.jpg") == source
    assert families.source_key("upstream_valid__kitchen_safety_valid_PXL_20240902_123456_jpg.rf.b.jpg") == source
    assert families.day(source) == "20240902"
    report = load(N/"families.json")
    assert report["conflict_families"] == {"keys": 55, "files": 104, "fewer_boxes": 104}
    assert sum(report["hold_reasons"].values()) == report["hold_files"] == 214
    assert report["N"]["keys"] == sum(report["N"]["sizes"].values()) == 1898
    assert sum(int(k)*v for k, v in report["N"]["sizes"].items()) == panel.N_SPLIT[0]


def test_coco_runs_match_protocol_and_curves():
    protocol = load(Q/"protocol.json")
    for folder, name in ((Q, "independent"), (N, "screened")):
        spec = load(folder/"protocol.json")
        for k in ("train", "val", "start_sha256", "torch", "ultralytics"):
            assert spec[k] == protocol[k]
        model = panel.read_record(folder/f"{name}_dev.json", name)
        with (folder/f"{name}.csv").open(encoding="utf-8-sig") as f:
            assert [int(r["epoch"]) for r in csv.DictReader(f)] == list(range(1, 25))
        for split in ("dev", "external35", "ring39"):
            assert load(TRIALS/f"views/{name}_{split}.json")["sha256"] == model["sha256"]


def test_fourth_checkpoint_and_training_fingerprint_required(tmp_path):
    dest = tmp_path/"docs/evidence/flame_trials"
    shutil.copytree(TRIALS, dest)
    label = "E + I + P + Q · 16 次推理"
    assert panel.render(tmp_path).count(label) == 3
    path = dest/"views/quad_q_dev.json"
    changed = load(path)
    changed["fourth_sha256"] = load(dest/"views/quad_p_dev.json")["fourth_sha256"]
    path.write_text(json.dumps(changed))
    assert panel.render(tmp_path).count(label) == 2
    path = dest/Q.name/"protocol.json"
    changed = load(path)
    changed["splits"]["independent"] = panel.N_SPLIT
    path.write_text(json.dumps(changed))
    assert label not in panel.render(tmp_path)
