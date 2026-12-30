"""Small synthetic cases. No local image collection is required."""
import sys
from pathlib import Path

import pytest


@pytest.fixture
def screen(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import screen_round13
    return screen_round13


def test_rf_family_connects_through_nonexported_member(screen):
    items = {
        'a': dict(source='s', name='Pan.rf.ZAvK9NbGIPZit2SVXGV6.jpg', sha256='a'),
        'b': dict(source='s', name='pan.rf.12345678.jpg', sha256='b'),
        'c': dict(source='z', name='copy.png', sha256='b'),
        'd': dict(source='z', name='pan.jpg', sha256='d'),
    }
    ids = screen.components(items, {k:k for k in items})
    assert ids['a'] == ids['b'] == ids['c']
    assert ids['d'] != ids['a']


def test_protect_test_and_its_training_relatives(screen):
    row = dict(split='train', original='test')
    assert 'original_test' in screen.protected(row, {'test'}, {'train'})
    row['original'] = 'train'
    assert set(screen.protected(row, {'train','test'}, {'train','val'})) == {'test_link','split_link'}
    assert not screen.protected(row, {'train'}, {'train'})


def test_mixed_on_off_cannot_be_flame_negative(screen):
    row = dict(source='gas-stove-safety', n_boxes='0', dark=False, quarantine=False)
    for classes in ([0,1], [1,0], [1]):
        assert 'on_as_negative' in screen.source_flags(dict(row, orig_classes=classes))
    assert screen.source_flags(dict(row, orig_classes=[0])) == ['state_only']


def test_label_conflict_is_task_specific(screen):
    a = dict(task='flame', pixel='p', label_sha256='a')
    b = dict(a, task='cookware', label_sha256='b')
    assert not screen.conflicts([a, b])
    c = dict(a, label_sha256='c')
    assert screen.conflicts([a, b, c]) == {('flame','p'): [a,c]}


def test_phash_distance_boundary_is_inclusive(screen):
    rows = [dict(uid='a', phash=255), dict(uid='b', phash=511)]
    assert screen.nearest(rows, [dict(uid='other', phash=0)]) == {'a':'other:8'}


@pytest.mark.parametrize('label', ['1 .5 .5 .2 .2', '0 nan .5 .2 .2', '0 .2 .5 .6 .2', '0 .2 .5 .1 0'])
def test_invalid_detection_is_rejected(screen, tmp_path, label):
    from audit_round13 import target_rows
    path = tmp_path/'label.txt'
    path.write_text(label, encoding='utf8')
    with pytest.raises(ValueError):
        target_rows(path)
