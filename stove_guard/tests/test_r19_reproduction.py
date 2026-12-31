import json

import pytest

from scripts.expand import audit_r19 as audit


def test_one_to_one_boundary_and_duplicate():
    rows = [["a", "0", "0", "0", "2", "1"]]
    guesses = [["a", ".2", "0", "0", "2", "1"], ["a", ".6", "0", "0", "1", "1"]]
    ranked = audit.rank(rows, guesses, {"a"})
    assert ranked == [(.6, "a", 1), (.2, "a", 0)]
    assert audit.ap(ranked, 1, {"a": 1}) == (1, 1)
    assert audit.fixed(ranked, 1)["fp"] == 0


def test_envelope_and_bootstrap_multiplicity():
    # One false alarm before one TP out of two objects. Recall >= 0 through 0.5.
    ranked = [(.9, "negative", 0), (.8, "positive", 1)]
    assert audit.ap(ranked, 2, {"negative": 1, "positive": 1}) == pytest.approx((.5*51/101, .25))
    assert audit.ap(ranked, 4, {"negative": 0, "positive": 2}) == pytest.approx((51/101, .5))
    assert audit.ap([], 2, {}) == (0, 0)


def test_paired_identical_and_empty_image(monkeypatch):
    monkeypatch.setattr(audit, "REPS", 100)
    ranks = {key: [(.9, "x", 1)] for key in audit.MODELS}
    result = audit.paired(ranks, [["x"]], {"x": "1", "empty": "2"})
    assert 0 < result["valid"] < 100
    assert result["ci95"]["delta"] == [0, 0]


@pytest.mark.parametrize("split", ["test", "external"])
def test_recompute_from_archives(split, monkeypatch):
    monkeypatch.setattr(audit, "REPS", 50)
    ids = json.loads((audit.EV / "audit_images.json").read_text())[split]
    computed = audit.run(split, ids)
    archive = json.loads((audit.EV / "audit_metrics.json").read_text())[split]
    for name in audit.MODELS:
        assert computed[name]["ap101"] == pytest.approx(archive[name]["ap101"])
        assert computed[name]["at_045"] == archive[name]["at_045"]
