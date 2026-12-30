"""Offline checks of training isolation and candidate selection."""
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def experiment(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import compare_round14
    return compare_round14


def test_replay_filters_history_and_copies(experiment):
    from train_round14 import replay

    def row(uid, phash, split='train', digest=None):
        return dict(uid=uid, source='flame_v7', orig_split=split, phash=phash, sha256=digest or uid)

    old = [row('a', 0, 'test'), row('b', 255), row('c', 2**32-1),
           row('d', 2**32-1, digest='c'), row('e', 2**64-2), row('f', 2**32-1, digest='x')]
    reviewed = [dict(split='val', uid='x', image_sha='x', phash=2**64-1)]
    assert [x['uid'] for x in replay('flame', old, reviewed)] == ['c']


def test_guard_old_recall_and_empty_frames(experiment):
    def item(key, score, old_recall=.8, empty=0):
        return dict(key=key, size=640, conf=.45,
                    new=dict(f1=score, recall=.5, empty_with_fp=empty),
                    prior=dict(f1=.8, recall=old_recall, empty_with_fp=0))

    grid = [item('base', .4), item('more_fp', .95, empty=1),
            item('missed', .98, old_recall=.7), item('safe', .55)]
    assert experiment.select(grid, 'flame')['key'] == 'safe'
    assert experiment.select(grid[:-1], 'flame')['key'] == 'base'


def test_full_frame_blue_augmentation(experiment):
    from train_round14_blue import augment

    image = np.full((100, 64, 3), 160, dtype=np.uint8)
    image[20:80, 16:48] = 240
    for gamma, scale in [(1.48, .72), (.7, 1.25)]:
        result = augment(image, gamma, scale)
        assert result.shape == (round(100 * scale), 64, 3)
        assert (result[0, 0, 0] < 160) == (gamma > 1)
        assert result[round(50 * scale), 32, 0] > result[0, 0, 0]


def test_agreement_and_suppression(experiment):
    from fuse_round14 import combine, diagnose
    box = dict(xyxy=[0, 0, .4, .4], confidence=.37)
    partner = dict(box, confidence=.8)
    args = dict(threshold=.35, strong=.45, extra=.75, agree=.55)
    assert combine([box], [], **args) == []
    assert combine([box], [partner], **args) == [box]
    assert combine([], [partner], **args) == [partner]
    assert diagnose([([box], [partner])], .45)['below_threshold'] == 1


def test_color_requires_detection(experiment):
    from blue_review_round14 import fraction, retain
    frame = np.zeros((18, 18, 3), dtype=np.uint8)
    frame[:, :, 0] = 255
    assert fraction(frame, [0, 0, 1, 1]) == 1.
    assert retain([], .2, .05) == []
    assert retain([dict(confidence=.16, fraction=1.)], .2, .05) == []


def test_published_profiles_match_evaluation(experiment):
    from stove_guard.web.model_panel import _round14

    root = Path(__file__).resolve().parents[1]
    ev = root / 'docs/evidence/round14'
    ap = json.loads((ev / 'ap.json').read_text())
    profiles = json.loads((ev / 'profiles.json').read_text())
    panel = _round14(root)
    assert len(profiles) == 5
    for key, record in profiles.items():
        assert ap[key]['sha256'] == record['sha256']
        assert ap[key]['test']['images'] == record['new']['images']
        assert f"{ap[key]['test']['map50']:.2%}" in panel
        assert f"{ap[key]['validation']['map50']:.2%}" in panel
    for task in ('flame', 'cookware', 'blue'):
        data = json.loads((ev / (task + '_selection.json')).read_text())
        assert experiment.select(data['grid'], 'flame' if task == 'blue' else task) == data['choice']
