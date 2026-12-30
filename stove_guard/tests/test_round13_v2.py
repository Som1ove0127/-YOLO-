"""Synthetic and published evidence regressions, no workspace datasets or CUDA required."""
import csv
import json
from pathlib import Path

import pytest


@pytest.fixture
def builder(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import build_round13_v2
    return build_round13_v2


def test_original_test_and_links_cannot_train(builder):
    for original, v1, origins in [
        ('test', set(), {'test'}), ('train', {'val'}, {'train'}),
        ('train', {'train'}, {'train','test'}), ('train', set(), {'train','val'}),
    ]:
        with pytest.raises(ValueError):
            builder.protect('train', original, v1, origins)
    builder.protect('test', 'test', {'test'}, {'train','test'})
    with pytest.raises(ValueError):
        builder.protect('test', 'train', set(), {'train'}, historic=True)


def test_reviewed_box_normalization(builder):
    assert builder.reviewed_label('empty') == b''
    assert list(map(float, builder.reviewed_label('400 360 100 90 300 270').split())) == [0,.5,.5,.5,.5]
    with pytest.raises(ValueError):
        builder.reviewed_label('400 360 100 90 401 270')


def test_selection_frozen_and_state_repairs(builder):
    selection = builder.read_selection()
    assert len({(x['uid'],x['task']) for x in selection}) == len(selection)
    flames = {r['uid']:r for r in selection if r['task']=='flame'}
    for uid in ('N035904','N035933','N035927'):
        assert builder.reviewed_label(flames[uid]['reference_xyxy'])
    assert not {'N035845','N035905','N036035'} & flames.keys()


def test_cross_task_leakage_and_distance(builder):
    a = dict(uid='a', task='flame', split='train', image_sha='a', pixels='a', group='a', phash=0)
    b = dict(uid='b', task='cookware', split='test', image_sha='b', pixels='b', group='b', phash=511)
    assert builder.check_separation([a,b]) == 9
    for key in ('uid','image_sha','pixels','group'):
        with pytest.raises(ValueError):
            builder.check_separation([a,{**b,key:a[key]}])
    with pytest.raises(ValueError):
        builder.check_separation([a,dict(b,phash=255)])


def test_fixed_metrics_and_selection(builder):
    from compare_round13_v2 import summarize, winner
    metrics = summarize([dict(tp=1,fp=1,fn=1),dict(tp=0,fp=2,fn=0)])
    assert metrics['empty_with_fp'] == 1
    assert metrics['precision'] == .25 and metrics['recall'] == .5
    a = dict(fixed=dict(f1=.5), map50_95=.3)
    b = dict(fixed=dict(f1=.51), map50_95=.2)
    assert winner({'stable':a, 'scale':b}) == 'scale'
    assert winner({'stable':a, 'scale':dict(a,map50_95=.2)}) == 'stable'


def test_balance_rejects_regressions(builder):
    from balance_round13_v2 import choose

    def candidate(alpha, new, old, neg=0, old_neg=0):
        return dict(alpha=alpha, conf=.45, new=dict(f1=new, empty_with_fp=neg),
                    prior=dict(f1=old, empty_with_fp=old_neg))

    allowed = candidate(.25, .7, .79)
    grid = [candidate(0, .5, .8), allowed, candidate(.5, .9, .77),
            candidate(.75, .85, .85, neg=1), candidate(1, .8, .8, old_neg=1)]
    assert choose(grid, .45) is allowed


@pytest.mark.parametrize('task', ['flame', 'cookware'])
def test_published_results_match_logs_and_detector(builder, task):
    from balance_round13_v2 import choose
    from compare_round13_v2 import CONF, LOCK, OPTIONS, run_name, summarize, winner

    def load(key):
        return json.loads((builder.EVIDENCE / (key + '.json')).read_text(encoding='utf8'))

    audit, pure = load('audit'), load(task)
    grid, detector = load(task + '_balance'), load('detector')
    assert audit['lock_sha'] == LOCK == pure['lock']
    assert audit['selection'] == builder.SELECTION_SHA
    assert audit['minimum_v9_phash'] > 8
    assert pure['selected'] == winner(pure['validation'])
    for arm in OPTIONS:
        with (builder.EVIDENCE / (run_name(task, arm) + '.csv')).open() as f:
            log = list(csv.DictReader(f))
        assert len(log) == pure[arm]['epochs']
        assert float(log[-1]['time']) == pure[arm]['seconds']
    for group in ('validation', 'test'):
        for case in pure[group].values():
            assert summarize(case['rows']) == case['fixed']
    assert grid['selected'] == choose(grid['grid'], CONF[task])
    fixed = [x for x in grid['grid'] if x['conf'] == CONF[task]]
    assert grid['fixed_threshold'] == choose(fixed, CONF[task])
    assert detector['baseline'][task] == pure['test']['baseline']['fixed']
    for variant in ('calibrated', 'default_threshold'):
        assert detector[variant][task] == grid[variant]['new']
        assert detector[variant][task + '_sha'] == grid[variant]['sha256']
