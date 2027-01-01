import csv
import json
import shutil

import numpy as np
import pytest

from scripts import train_flame_kitchen as trial, bootstrap_flame_kitchen as paired
from stove_guard.web import flame_evidence as panel


def load(path):
    return json.loads(path.read_bytes())


def test_keep_one_kind_of_change_and_do_not_edit_original():
    boxes = [[0, 0, 32, 32], [32, 32, 64, 64]]
    add = dict(index=None, xyxy=[64, 64, 80, 80])
    remove = dict(index=0, xyxy=[])
    move = dict(add, index=1)
    assert len(trial.correction("missing", boxes, add)) == 3
    assert trial.correction("spurious", boxes, remove) == [trial.base.convert(boxes[1])]
    assert trial.correction("boundary", boxes, move)[1] == trial.base.convert(add["xyxy"])
    assert boxes == [[0, 0, 32, 32], [32, 32, 64, 64]]
    for name, item in (("spurious", add), ("boundary", add), ("missing", move),
                       ("spurious", move), ("spurious", dict(remove, index=-1))):
        with pytest.raises(ValueError):
            trial.correction(name, boxes, item)
    with pytest.raises(ValueError):
        trial.correction("spurious", boxes[:1], remove)


def test_resampling_preserves_negatives_and_rejects_misalignment():
    data = dict(files=["a", "b", "c"], counts=[1, 0, 0], offsets=[1, 1, 2],
                hits=np.zeros((2, 10)), conf=np.array([.1, .4]))
    rows = paired.unpack(data, data["files"], data["counts"])
    assert [len(r[2]) for r in rows] == [1, 0, 1]
    for changed in (dict(files=["a", "c", "b"]), dict(counts=[0, 1, 0]), dict(offsets=[2, 1, 2])):
        with pytest.raises(ValueError):
            paired.unpack(dict(data, **changed), data["files"], data["counts"])


def test_review_manifests_and_training_records():
    seen = set()
    control = load(trial.base.REVIEW.parent/"original/protocol.json")
    for name, (size, count) in trial.ARMS.items():
        changes, digest = trial.review(name)
        for filename, item in changes.items():
            assert trial.s.families.source_key(filename).startswith(("kitchen_safety_", "kitchen_detection_"))
            assert item["sha256"] not in seen
            seen.add(item["sha256"])
            assert (item["index"] is None) == (name == "missing")
            if name == "spurious":
                assert item["xyxy"] == []
            else:
                assert all(0 < v <= 1 for v in trial.base.convert(item["xyxy"]))
        path = trial.EVIDENCE/name
        spec = load(path/"protocol.json")
        assert len(changes) == size
        assert spec["splits"][name][:3] == [1722, 1112, count]
        assert spec == dict(control, splits={name: spec["splits"][name], "dev": panel.DEV}, review_sha256=digest)
        with (path/f"{name}.csv").open(encoding="utf-8-sig") as f:
            assert [int(r["epoch"]) for r in csv.DictReader(f)] == [1, 2, 3]
    assert len(seen) == 18


def test_full_scores_and_paired_estimates():
    src, groups, boot = [load(trial.EVIDENCE/f"{k}.json") for k in ("sources", "focus", "paired")]
    assert src["dev"] == boot["dev"] == panel.DEV and groups["split_sha256"] == panel.DEV[3]
    assert src["ring_sha256"] == panel.RING[3] and groups["group_sha256"] == panel.GROUP_SHA
    assert src["val"] == trial.ab.VAL and groups["val"] == dict(src["val"], conf=.45)
    for key in ("overlap", "original", *trial.ARMS):
        path = trial.EVIDENCE/key
        if key == "overlap":
            path = trial.EVIDENCE.parent/"flame_overlap_stage2"
        elif key == "original":
            path = trial.base.REVIEW.parent/"original"
        row = load(path/f"{key}_dev.json")
        panel._validate_scores(row, .45)
        a, b, c = [r["models"][key] for r in (src, groups, boot)]
        assert row["sha256"] == a["sha256"] == b["sha256"] == c["sha256"]
        assert b["counts"] == row["operating_point"]
        assert a["full"] == pytest.approx(row["map50_95"], abs=1e-6)
        assert {k: (v["images"], v["targets"]) for k, v in a["sources"].items()} == trial.sources.SOURCES
        for name, (_, targets) in trial.sources.SOURCES.items():
            hits = c["matches_by_iou"][name]
            assert len(hits) == 10 and all(0 <= n <= targets for n in hits)
        assert c["quantiles"] == sorted(c["quantiles"])
    assert boot["models"]["original"]["delta_vs_original"] == [0]*3
    assert boot["models"]["overlap"]["delta_vs_p"] == [0]*3


def test_kitchen_panel_requires_matched_evidence(tmp_path):
    for folder in (trial.EVIDENCE, trial.base.REVIEW.parent, trial.EVIDENCE.parent/"flame_overlap_stage2"):
        shutil.copytree(folder, tmp_path/"docs/evidence/flame_trials"/folder.name)
    assert "data-flame-kitchen" in panel.render(tmp_path)
    path = tmp_path/"docs/evidence/flame_trials"/trial.EVIDENCE.name/"paired.json"
    boot = load(path)
    boot["models"]["missing"]["sha256"] = "0"*64
    path.write_text(json.dumps(boot), encoding="utf8")
    assert "data-flame-kitchen" not in panel.render(tmp_path)


def test_short_side_loss_normalizes_positive_weights():
    import torch
    from scripts.train_flame_short_side import regression_weights
    target = torch.tensor([[[0., 0., 4., 6.], [0., 0., 4., 6.], [0., 0., 1., 1.]]])
    stride = torch.tensor([[8.], [16.], [8.]])
    scores = torch.tensor([[[1.], [1.], [0.]]])
    weighted, side = regression_weights(target, stride, scores)
    assert side.flatten().tolist() == [32, 64, 8]
    assert weighted.flatten().tolist() == pytest.approx([1.2, .8, 0])
    assert scores.flatten().tolist() == [1., 1., 0.]
    assert not regression_weights(target, stride, scores*0)[0].any()


def test_short_side_trial_matches_control_and_has_active_loss():
    from scripts import train_flame_short_side as narrow
    path = trial.EVIDENCE.parent/narrow.RUN.name
    spec = load(path/"protocol.json")
    control = load(trial.base.REVIEW.parent/"original/protocol.json")
    assert spec == dict(control, loss=narrow.LOSS, splits={"narrow": trial.s.SPLIT, "dev": panel.DEV})
    with (path/"calls.csv").open(encoding="utf-8-sig") as f:
        calls = list(csv.DictReader(f))
    assert [int(row["epoch"]) for row in calls] == [1, 2, 3]
    for row in calls:
        assert int(row["batches"]) == 144
        assert 0 < int(row["short_anchors"]) < int(row["positive_anchors"])
    row = load(path/"narrow_dev.json")
    assert row["sha256"] == load(path/"sources.json")["models"]["narrow"]["sha256"]
    assert "data-flame-narrow" in panel.render(trial.ab.ROOT)
