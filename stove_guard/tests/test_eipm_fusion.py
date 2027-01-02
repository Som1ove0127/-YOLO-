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


def test_live_em_mirror_and_scales():
    from types import SimpleNamespace
    from stove_guard.flame_wbf import predict_em
    torch = pytest.importorskip("torch")
    calls = []

    class Fake:
        def predict(self, frames, **kwargs):
            calls.append((kwargs["imgsz"], len(frames)))
            assert not kwargs["rect"] and not kwargs["half"] and kwargs["conf"] == .001
            for frame in frames:
                flipped = frame[0, 0, 0] == 0
                box = [.6, .25, .9, .75] if flipped else [.1, .25, .4, .75]
                yield SimpleNamespace(boxes=SimpleNamespace(xyxyn=torch.tensor([box]), conf=torch.tensor([.7])))

    image = np.zeros((100, 200, 3), np.uint8)
    image[:, 0] = 255
    result = predict_em(image, (Fake(), Fake()), "cpu", .42)
    assert calls == [(640, 2), (800, 1)] * 2
    assert len(result) == 1 and result[0][1] == pytest.approx(.7)
    assert result[0][2] == pytest.approx((20, 25, 80, 75))
