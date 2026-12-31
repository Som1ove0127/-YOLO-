"""Small CPU-only checks of the compositor and recorded paired trials."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'docs/evidence/round16'


@pytest.fixture
def experiment(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    import synthesize_round16
    return synthesize_round16


def test_blue_extraction_requires_signal(experiment):
    for bgr in [(150, 150, 150), (10, 45, 210)]:
        with pytest.raises(ValueError, match='No usable'):
            experiment.extract(np.full((80, 110, 3), bgr, np.uint8))


@pytest.mark.parametrize('pot', [True, False])
def test_visible_boxes_and_no_background_mutation(experiment, pot):
    frame = np.full((250, 400, 3), 20, dtype=np.uint8)
    source = np.zeros((70, 110, 3), dtype=np.uint8)
    cv2.ellipse(source, (55, 35), (44, 23), 0, 0, 360, (250, 145, 14), 6)
    matte = experiment.extract(source)
    site = ('example', 160, 135, 40, 18, 4, pot)
    im, (x, y, w, h) = experiment.composite(frame, matte, site, 0)
    assert np.all(frame == 20)
    assert np.array_equal(frame[:70], im[:70])
    assert abs(x*400 - 160) < 3 and abs(y*250 - 135) < 3
    assert .10 < w < .21 and .06 < h < .16
    assert im[:, :, 0].max() > 140
    with pytest.raises(ValueError, match='Insufficient visible'):
        experiment.composite(frame, np.zeros_like(matte), site, 1)


def test_samples_are_train_only_and_paired(experiment):
    from train_round16 import LOCK
    raw = (EVIDENCE / 'manifest.json').read_bytes().replace(b'\r\n', b'\n')
    assert experiment.sha(raw) == LOCK
    meta = json.loads(raw)
    assert len(meta['pairs']) == 54
    assert sum(x['under_pot'] for x in meta['pairs']) == 15
    assert len({(x['control'], x['exposure']) for x in meta['pairs']}) == 54
    assert not set(meta['backgrounds']).intersection(meta['donors'])
    for item in meta['pairs']:
        assert item['background'] in meta['backgrounds'] and item['donor'] in meta['donors']
        a, b, w, h = item['box']
        assert 0 <= a-w/2 < a+w/2 <= 1 and 0 <= b-h/2 < b+h/2 <= 1
    for _, base, *_ in experiment.SPLITS:
        assert not base.is_relative_to(experiment.DATA)


def test_scores_match_trial_logs_and_page(experiment, tmp_path):
    from compare_round16 import summarize
    from stove_guard.web.model_panel import _round14, _round16

    report = json.loads((EVIDENCE / 'comparison.json').read_bytes())
    assert report['means'] == summarize(report['trials'])
    page = _round16(ROOT)
    assert not _round16(tmp_path)
    assert page and page in _round14(ROOT)
    for arm in (*experiment.ARMS, 'pot'):
        info = report['screening'][arm]
        assert (info['images'], info['positives'], info['boxes']) == (265, 210, 297)
        assert min(info['min_phash'].values()) > 8
        assert f"{report['means'][arm]['test']['map50']:.2%}" in page
    for key, run in report['trials'].items():
        if key != 'r13':
            with (EVIDENCE / (key+'.csv')).open() as f:
                assert len(list(csv.DictReader(f))) == run['epochs']
            assert run['detector_frames'] == 42
            assert run['parent'] == report['trials']['r13']['best']


def test_validation_grid_matches_scores_and_decision(experiment):
    from thresholds_round16 import eligible
    from train_round16 import ARMS, SEEDS, name

    data = json.loads((EVIDENCE / 'thresholds.json').read_bytes())
    trials = json.loads((EVIDENCE / 'comparison.json').read_bytes())['trials']
    grid = data['grid']
    assert set(grid) == {f'{v/100:.2f}' for v in range(15, 66, 5)}
    for key, row in trials.items():
        assert set(grid['0.45'][key]) == {'validation', 'old_val'}
        for tag, stats in grid['0.45'][key].items():
            assert all(row[tag][k] == v for k, v in stats.items())
    ref = grid['0.45']['r13']
    assert eligible(ref, [ref, ref])
    for arm in ARMS:
        accepted = [t for t, scores in grid.items()
                    if eligible(ref, [scores[name(arm, s)] for s in SEEDS])]
        assert accepted == data['accepted'][arm] == []
