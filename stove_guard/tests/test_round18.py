"""CPU checks of the train-only additions and the validation decision."""
import csv
import json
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


def test_same_hit_counts_can_hide_regressions(comparison):
    from diagnose_round18 import interval, paired

    truth = [dict(xyxy=[0., 0., .25, .25]), dict(xyxy=[.5, .5, 1., 1.])]
    a, b = [dict(t, confidence=.8) for t in truth]
    changes = paired([([a], truth)], [([b], truth)])
    assert changes[0]['recovered'] == changes[0]['lost'] == 1
    assert changes[0]['same_hits'] == 0
    result = interval(['a', 'a'], changes * 2)
    assert result['groups'] == 1 and result['recall_delta_p025_p975'] == [0, 0]
    with pytest.raises(ValueError):
        paired([([a], truth)], [([b], truth[::-1])])


def test_empty_frames_are_not_positive_samples(comparison):
    from diagnose_round18 import interval, paired

    case = [([dict(xyxy=[0., 0., .25, .25], confidence=.3)], [])]
    result = interval(['example'], paired(case, case))
    assert not result['valid_draws'] and result['recall_delta_p025_p975'] is None


def test_rescue_requires_a_model_and_preserves_primary(comparison):
    import numpy as np
    from fusion_round18 import rescue

    frame = np.full((24, 24, 3), (255, 90, 0), dtype=np.uint8)
    hit = (0, .8, [0, 0, 12, 12])

    class Backend:
        def __init__(self, *hits):
            self.hits = list(hits)

        def predict(self, frame, conf):
            return self.hits

    assert rescue(frame, Backend(hit), None) == ([hit], False)
    assert rescue(frame, Backend(), Backend()) == ([], True)
    assert rescue(frame, Backend(), Backend(hit), Backend(hit)) == ([hit], True)
    assert rescue(frame, Backend(), Backend(hit), Backend((0, .99, [12, 12, 24, 24]))) == ([], True)
    assert rescue(frame * 0, Backend(), Backend(hit)) == ([], True)


def test_saved_comparisons_match_frozen_inputs(comparison):
    import cookware_round18 as pot
    import train_round18 as flame
    from thresholds_cookware18 import select

    folder = SCRIPTS.parent / 'docs/evidence/round18'

    def read(name):
        return json.loads((folder / (name + '.json')).read_bytes())

    report = read('comparison')
    pans = read('pot_comparison')
    assert report['selected'] == comparison.select(report['trials'])
    assert report['data']['dataset'] == flame.LOCK
    assert pans['data']['dataset'] == pot.LOCK
    assert select(read('pot_thresholds')['grid'], pans['trials']['r15']) == read('pot_thresholds')['selected']
    epochs = 0
    for data in (report, pans):
        assert min(data['data']['min_phash'].values()) > 8
        for key, row in data['trials'].items():
            assert row['detector_frames'] == 42
            if 'epochs' not in row:
                continue
            assert row['dataset'] == data['data']['dataset']
            with (folder / (key+'.csv')).open(encoding='utf-8-sig') as f:
                log = list(csv.DictReader(f))
            assert len(log) == row['epochs']
            assert float(log[-1]['time']) == row['seconds']
            epochs += len(log)
    assert epochs == 240
    for key, row in report['trials'].items():
        delta = read('paired')[key]['all']
        assert delta['same_hits'] + delta['recovered'] == row['test']['tp']
        assert delta['same_hits'] + delta['lost'] == report['trials']['r13']['test']['tp']
        assert read('nist')['trials'][key]['weights_sha256'] == row['best']
    cpu = read('default_cpu_recheck')
    assert cpu['device'] == 'cpu' and cpu['model'] == 'flame-r13+pot-r15+yolo11n'
    assert cpu['seconds'] == [2, 5, 8] and not cpu['replay']['simulated']
    assert len(cpu['replay']['event_ids']) == 1 and cpu['snapshot'] and cpu['live_events'] == 0
    levels = {'notice', 'warning', 'emergency'}
    assert set(cpu['replay']['milestones']) == levels
    for key in report['trials']:
        replay = read('replay_' + key + '_r15')
        assert replay['flame_sha'] == report['trials'][key]['best']
        assert replay['pot_sha'] == pans['trials']['r15']['best']
        for field in ('video_sha256', 'seconds', 'stove', 'work'):
            assert replay[field] == cpu[field]
        summary = replay['summary']
        assert not summary['simulated'] and summary['valid_frames'] == summary['processed_frames'] > 0
        assert replay['events'] == len(summary['event_ids'])
        assert replay['passed'] == (replay['events'] == 1 and set(summary['milestones']) == levels)
    assert read('replay_r13_newpot')['pot_sha'] == pans['trials'][pot.TRIAL]['best']
