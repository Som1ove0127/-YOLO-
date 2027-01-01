import csv
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from scripts import check_flame_edges as check, train_flame_edges as train, probe_flame_rotation as probe
from stove_guard.web import flame_evidence as panel

ROOT = Path(__file__).resolve().parents[1]
TRIALS = ROOT/"docs/evidence/flame_trials"
EDGES = TRIALS/"flame_edges_stage5"


def load(path):
    return json.loads(path.read_bytes())


def test_manual_edits_reject_clipping_duplicates_and_bad_ids():
    old = [[0, 0, 320, 320]]
    replacement = dict(index=0, xyxy=[80, 80, 240, 240])
    added = dict(index=None, xyxy=[320, 320, 640, 640])
    result = train.revise(old, [replacement, added])
    assert result == [(.25, .25, .25, .25), (.75, .75, .5, .5)]
    assert old == [[0, 0, 320, 320]]
    for edits in ([replacement]*2, [added]*2, [dict(added, index=1)], [dict(added, index=-1)],
                  [dict(added, xyxy=[0, 0, 670, 32])], [dict(added, xyxy=[0, 0, 11, 0])]):
        with pytest.raises(ValueError):
            train.revise(old, edits)


def test_review_contains_only_bounded_training_corrections():
    review = load(EDGES/"edits.json")
    assert review["source"] == panel.FAMILY_SPLIT and review["grid"] == 640
    assert len({r["sha256"] for r in review["files"].values()}) == len(review["files"]) == 102
    edits = []
    for name, entry in review["files"].items():
        assert Path(name).name == name and name.startswith("r20__u2__ex_")
        for row in entry["edits"]:
            assert (row["index"] is None) == ("fyp_pot_fire" in name)
            assert all(0 < v <= 1 for v in train.convert(row["xyxy"]))
            edits.append(row)
    assert len(edits) == 165 and sum(row["index"] is None for row in edits) == 5


def test_non_square_rotation_roundtrip_and_empty_views():
    for k, rect in enumerate(([3, 2, 9, 6], [2, 11, 6, 17], [11, 4, 17, 8], [4, 3, 8, 9])):
        if k:
            assert np.stack(probe.undo(np.array([rect]), k, 10, 20), axis=1).tolist() == [[3, 2, 9, 6]]
    empty = np.empty((0, 5), np.float32)
    one = np.array([[3, 2, 9, 6, .8]], np.float32)
    assert not len(probe.assist(empty, [one, empty, empty]))
    assert len(probe.assist(empty, [one, one, empty])) == 1
    assert np.array_equal(probe.assist(one, [empty]*3), one)


def test_development_splits_and_frozen_p_are_consistent():
    focus = load(EDGES/"focus.json")
    report = load(EDGES/"sources.json")
    assert report["dev"] == panel.DEV and report["ring_sha256"] == panel.RING[3]
    assert focus["group_sha256"] == panel.GROUP_SHA and focus["split_sha256"] == panel.DEV[3]
    assert focus["val"] == dict(report["val"], conf=.45)
    for key in ("overlap", "original", "revised"):
        d = TRIALS/"flame_overlap_stage2" if key == "overlap" else EDGES/key
        record = load(d/f"{key}_dev.json")
        summary = report["models"][key]
        panel._validate_scores(record, .45)
        assert summary["sha256"] == record["sha256"] == focus["models"][key]["sha256"]
        assert focus["models"][key]["counts"] == record["operating_point"]
        assert summary["full"] == pytest.approx(record["map50_95"], abs=1e-6)
        assert {k: (v["images"], v["targets"]) for k, v in summary["sources"].items()} == check.SOURCES
        assert sum(g["targets"] for g in summary["sources"].values()) == 374
        if key == "overlap":
            continue
        spec = load(d/"protocol.json")
        assert spec["start_sha256"] == train.audit.P_HASH
        assert spec["train"] == train.PARAMS
        assert spec["splits"]["dev"] == panel.DEV and spec["val"] == report["val"]
        assert spec["review_sha256"] == (train.review_hash() if key == "revised" else None)
        with (d/f"{key}.csv").open(encoding="utf-8-sig") as f:
            assert [int(row["epoch"]) for row in csv.DictReader(f)] == [1, 2, 3]


def test_secondary_trials_have_separate_metrics_and_against_same_control():
    rotations = load(EDGES/"rotation.json")
    assert rotations["dev"] == panel.DEV
    baseline = load(TRIALS/"flame_overlap_stage2/audit.json")["cached_map50_95"]["EIPM"]
    assert rotations["results"]["control"]["map50_95"] == pytest.approx(baseline, abs=1e-7)
    sizes = load(EDGES/"sizes.json")
    assert sizes["sha256"] == train.audit.P_HASH
    assert set(sizes["sizes"]) == {"640", "800", "960"}
    for size, info in sizes["sizes"].items():
        panel._validate_scores(info, .45)
        assert info["val"] == dict(train.ab.VAL, imgsz=int(size))
    assert sizes["sizes"]["640"]["groups"] == load(EDGES/"focus.json")["models"]["overlap"]["groups"]


def test_edges_panel_requires_matched_protocol(tmp_path):
    dest = tmp_path/"docs/evidence/flame_trials"
    for d in (TRIALS/"flame_overlap_stage2", EDGES):
        shutil.copytree(d, dest/d.name)
    assert "data-flame-edges" in panel.render(tmp_path)
    path = dest/EDGES.name/"revised/protocol.json"
    record = load(path)
    record["train"]["lr0"] *= 2
    path.write_text(json.dumps(record), encoding="utf8")
    assert "data-flame-edges" not in panel.render(tmp_path)
