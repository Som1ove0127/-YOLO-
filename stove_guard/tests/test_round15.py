"""No private training data, model downloads or GPU needed."""
import csv
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'docs/evidence/round15'


@pytest.fixture
def experiment(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    import train_round15
    return train_round15


@pytest.mark.parametrize('reason', ['test', 'val', 'external', 'invalid', 'old', 'decoded'])
def test_entire_family_excluded(experiment, reason):
    from audit_round15 import clusters

    inv = {uid: dict(phash=h, sha256=uid, source='sample', split_hint='train',
                     decode_ok=True, rel=uid + '.jpg')
           for uid, h in [('a', 0), ('b', 255), ('c', 65535), ('d', 2**40-1)]}
    splits = {u: 'train' for u in inv}
    pixels = dict(zip('abcd', 'abcd'))
    if reason in ('test', 'val'):
        inv['a']['split_hint'] = reason
    elif reason == 'external':
        splits['a'] = 'external'
    elif reason == 'invalid':
        pixels['a'] = None
    elif reason == 'decoded':
        pixels['a'] = pixels['x'] = 'same'
        inv['x'] = dict(inv['a'], phash=2**64-1, sha256='x', rel='x.jpg', split_hint='test')
    accepted, cross, _ = clusters(inv, {}, pixels, {'previous': 1} if reason == 'old' else {}, splits)
    assert accepted == {'d': 'd'}
    if reason == 'external':
        assert cross == [['a', 'b', 8]]


def test_reviewed_fire_boxes_and_empty_stoves(experiment, tmp_path):
    m = experiment
    assert not set(m.FIRE).intersection(m.NO_FIRE)
    assert not set(m.PANS).intersection(m.NO_PAN)
    for number in [*m.FIRE, *m.NO_FIRE]:
        file = tmp_path / f'{number}.txt'
        file.write_text(m.labels('flame', number, None))
        assert len(m.target_rows(file)) == len(m.FIRE.get(number, []))
    assert m.labels('flame', 619, None)
    assert m.labels('flame', 986, None)
    assert m.labels('cookware', 197, None) == ''


def test_report_matches_detector_and_logs(tmp_path):
    from stove_guard.web.model_panel import _reviewed_results, _round14

    report = json.loads((EVIDENCE / 'comparison.json').read_bytes())
    page = _round14(ROOT)
    for task in ('flame', 'cookware'):
        entry = report[task]
        with (EVIDENCE / (task + '.csv')).open() as f:
            assert len(list(csv.DictReader(f))) == entry['epochs']
        assert entry['best'] == report['detector'][task + '_sha']
        assert f"{entry['test']['map50']:.2%}" in page
        assert f"{entry['validation']['map50']:.2%}" in page
        assert entry['test']['images'] == report['detector'][task]['images']
    path = tmp_path / 'docs/evidence/round15/comparison.json'
    path.parent.mkdir(parents=True)
    report['detector']['flame']['tp'] += 1
    path.write_text(json.dumps(report))
    assert not _reviewed_results(tmp_path)
