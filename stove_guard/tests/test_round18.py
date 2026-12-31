"""CPU checks of the train-only additions and the validation decision."""
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'


@pytest.fixture
def comparison(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import compare_round18
    return compare_round18


def test_additions_are_disjoint(comparison):
    import build_round18 as flame
    import cookware_round18 as pot
    for pos, neg, held in [(flame.FIRE, flame.NEG, flame.CHALLENGE), (pot.POS, pot.NEG, pot.CHALLENGE)]:
        items = [*pos, *neg, *held]
        assert len(items) == len(set(items))
    assert not set(flame.CHALLENGE + pot.CHALLENGE).intersection(
        set(flame.FIRE) | set(flame.NEG) | set(pot.POS) | set(pot.NEG))
    for boxes in flame.FIRE.values():
        for l, t, r, b in boxes:
            assert 0 <= l < r <= 400 and 0 <= t < b <= 250
    assert sum(map(len, flame.FIRE.values())) == 9


def test_matched_hyperparameters(comparison):
    import train_round18 as trains
    assert trains.settings('n') == trains.settings('s')
    assert trains.settings('r13')['lr0'] < trains.settings('n')['lr0']
    with pytest.raises(ValueError):
        trains.name('n', 13)


def case(f1, recall=.5, fp=0):
    return dict(f1=f1, recall=recall, empty_with_fp=fp, map50=.6)


@pytest.mark.parametrize('tag', ['validation', 'old_val'])
@pytest.mark.parametrize('bad', [case(.99, recall=.4), case(.99, fp=1), case(.49)])
def test_both_sets_must_pass(comparison, tag, bad):
    import compare_cookware18
    ref = dict(validation=case(.5), old_val=case(.5))
    other = dict(validation=case(.95), old_val=case(.95), test=case(1))
    other[tag] = bad
    assert comparison.select(dict(r13=ref, other=other)) == 'r13'
    assert not compare_cookware18.eligible(other, ref)


def test_select_ignores_holdout(comparison):
    ref = dict(validation=case(.5), old_val=case(.5), test=case(1))
    candidate = dict(validation=case(.8), old_val=case(.6), test=case(0))
    assert comparison.select(dict(r13=ref, candidate=candidate)) == 'candidate'
