"""Integrity and geometry checks for the new offline experiments."""
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from scripts.compare_flame_precision import refine
from scripts.rotate_flame_views import restore
from scripts.train_flame_oriented import rotate_box, FINGERPRINT, REJECT
from stove_guard.web import flame_evidence as panel

EVIDENCE = Path(__file__).resolve().parents[1] / "docs/evidence/flame_trials"


@pytest.mark.parametrize("angle, rotated", [
    (90, [20, 140, 50, 190]),
    (180, [140, 50, 190, 80]),
    (270, [50, 10, 80, 60]),
])
def test_quarter_turns_in_rectangular_images(angle, rotated):
    data = np.array([rotated], np.float32)
    np.testing.assert_allclose(restore(data, angle, 100, 200), [[10, 20, 60, 50]])
    assert data.tolist() == [rotated]
    with pytest.raises(ValueError):
        restore(data, 45, 100, 200)


def test_training_box_turns():
    box = (.175, .35, .25, .3)
    assert rotate_box(box, True) == pytest.approx((.65, .175, .3, .25))
    assert rotate_box(box, False) == pytest.approx((.35, .825, .3, .25))
    assert rotate_box(rotate_box(box, False), True) == pytest.approx(box)


def test_box_refinement_keeps_scores_and_ignores_other_fires():
    primary = np.array([[0., 0., 10., 10., .8]])
    other = np.array([[1., 0., 11., 10., .8], [90., 20., 95., 28., .9]])
    for mode in ("median", "soft", "confidence"):
        result = refine(primary, [primary, other], mode)
        assert 0 < result[0, 0] <= .5 and result[0, 4] == .8
        assert primary[0, 0] == 0
        assert refine(primary[:0], [], mode).shape == (0, 5)


def test_training_digests_and_paired_evidence():
    base = EVIDENCE/"flame_oriented_next"
    protocol = json.loads((base/"protocol.json").read_bytes())
    screening = protocol["screening"]
    assert screening["pool_sha256"] == FINGERPRINT
    assert screening["excluded"] == sorted(REJECT)
    assert 106 - len(REJECT) == sum(screening["additions"].values()) == 65
    assert screening["before_rotation"][:3] == [1538, 1158, 1659]
    assert screening["rotations"] == 272
    assert screening["split"] == protocol["splits"]["oriented"]
    assert screening["split"][:3] == [1810, 1430, 2217]
    boot = json.loads((base/"bootstrap.json").read_bytes())
    assert boot["split"] == panel.DEV and boot["draws"] == 1000
    assert boot["quantiles"]["delta"][0] < 0 < boot["quantiles"]["delta"][2]
    for name in ("fusion.json", "added.json"):
        assert boot["source_sha256"][name] == hashlib.sha256((base/name).read_bytes()).hexdigest()
        report = json.loads((base/name).read_bytes())
        for point in report["results"].values():
            assert len(point["ap"]) == 10 and np.mean(point["ap"]) == pytest.approx(point["map50_95"])
        for meta in report["inputs"].values():
            assert meta["split_sha256"] == panel.DEV[3]


def test_quad_requires_checkpoint_and_pass_count(tmp_path):
    target = tmp_path/"docs/evidence/flame_trials"
    shutil.copytree(EVIDENCE, target)
    label = "E + I + K + M · 16 次推理"
    assert label in panel.render(tmp_path)
    path = target/"views/quad_dev.json"
    record = json.loads(path.read_bytes())
    for update in (dict(fourth_sha256="0"*64), dict(passes=12), dict(weights=[2,1,1,1])):
        path.write_text(json.dumps(dict(record, **update)))
        rendered = panel.render(tmp_path).split("data-flame-views>")[1].split("</details>")[0]
        assert label not in rendered and "E + I + K · 12 次推理" in rendered


def test_external_report_is_separate_and_requires_matching_images(tmp_path):
    target = tmp_path/"docs/evidence/flame_trials"
    shutil.copytree(EVIDENCE, target)
    report = panel.render(tmp_path)
    assert "data-external-views" in report and "18.05%" in report and "46.61%" in report
    path = target/"views/quad_external35.json"
    entry = json.loads(path.read_bytes())
    entry["split_sha256"] = panel.DEV[3]
    path.write_text(json.dumps(entry))
    report = panel.render(tmp_path)
    assert "18.05%" not in report and "46.61%" in report and "18.73%" in report
