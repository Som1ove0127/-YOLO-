import numpy as np
import pytest

from scripts.score_eipm import evaluate, fuse, recipes


def test_unique_recipes():
    assert len(set((k, g, tuple(v), tuple(w)) for k, g, v, w in recipes())) == 36


@pytest.mark.parametrize("method", ["WBF", "WNMS"])
def test_fusion_uses_one_vote_per_source(method):
    a = np.array([[0., 0., .8, 1., .9], [0., 0., .8, 1., .7]])
    b = np.array([[.1, 0., .9, 1., .6]])
    result = fuse([a, b], [1, 1], method)
    assert result[0, 0] == pytest.approx(.04)
    assert result[0, 4] == pytest.approx(.75 if method == "WBF" else .9)


def test_wbf_missing_vote_and_empty_frame():
    empty = np.empty((0, 5))
    hit = np.array([[0., 0., 1., 1., .6]])
    assert fuse([empty, empty], [1, 1]).shape == (0, 5)
    assert fuse([hit, empty], [2, 1])[0, 4] == pytest.approx(.4)


def test_false_positive_on_background_lowers_ap():
    pytest.importorskip("ultralytics")
    hit = np.array([[0., 0., 1., 1., .7]])
    truth = [hit[:, :4], np.empty((0, 4))]
    assert evaluate([hit, np.empty((0, 5))], truth)["map50_95"] == pytest.approx(1)
    fp = hit.copy()
    fp[0, 4] = .9
    assert evaluate([hit, fp], truth)["map50_95"] == pytest.approx(.5)
