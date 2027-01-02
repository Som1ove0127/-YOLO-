import numpy as np
import pytest

from scripts.holdout_eipm import NAMES, PASSES, PRIMARY, metrics, predictions


def test_only_preselected_fusion_and_four_controls():
    assert NAMES == ("WBF-EM-TTA", "single-E", "single-M", "single-P", "single-I")
    assert len(PASSES) == 8
    data = {name: [np.array([[0., 0., 1., 1., .6]])] for name in PASSES}
    for key in ("P_base", "I_base"):
        data[key][0][0, 4] = .9
    assert predictions(data, PRIMARY)[0][0, 4] == pytest.approx(.6)
    assert predictions(data, "single-P")[0][0, 4] == pytest.approx(.9)


def test_locked_threshold_preserves_ap_and_counts_background_false_positives():
    pytest.importorskip("ultralytics")
    gt = [np.array([[0., 0., 1., 1.]]), np.empty((0, 4))]
    preds = [np.array([[0., 0., 1., 1., .4]]), np.array([[0., 0., 1., 1., .7]])]
    strict = metrics(preds, gt, .5)
    loose = metrics(preds, gt, .4)
    assert strict["map50_95"] == loose["map50_95"] == pytest.approx(.5)
    assert (strict["tp"], strict["fp"], strict["fn"]) == (0, 1, 1)
    assert (loose["tp"], loose["fp"], loose["fn"]) == (1, 1, 0)
    assert strict["background_with_fp"] == 1


def test_extra_prediction_on_same_target_is_a_false_positive():
    pytest.importorskip("ultralytics")
    gt = [np.array([[0., 0., 1., 1.]])]
    preds = [np.array([[0., 0., 1., 1., .6], [0., 0., 1., 1., .9]])]
    row = metrics(preds, gt, .5)
    assert row["precision"] == pytest.approx(.5)
    assert row["recall"] == pytest.approx(1.)
    assert row["f1"] == pytest.approx(2/3)
