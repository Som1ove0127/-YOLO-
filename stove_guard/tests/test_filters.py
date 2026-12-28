"""滑动窗口去抖：命中比例、最小样本数、边界窗口与时间单调性。"""

import pytest

from stove_guard.filters import VoteWindow


def test_zero_window_passes_single_frame_through():
    vote = VoteWindow(window_seconds=0, ratio=0.6, min_samples=3)
    assert vote.update(True, 0.0) is True
    assert vote.update(False, 0.1) is False
    assert vote.sample_count == 1


def test_min_samples_prevents_single_frame_flicker():
    vote = VoteWindow(window_seconds=2.0, ratio=0.8, min_samples=3)
    assert vote.update(True, 0.0) is False
    assert vote.update(True, 0.1) is False
    assert vote.update(True, 0.2) is True
    assert vote.update(False, 0.3) is False
    assert vote.update(True, 0.4) is True


def test_hits_expire_outside_window():
    vote = VoteWindow(window_seconds=1.0, ratio=0.6, min_samples=3)
    assert vote.update(True, 0.0) is False
    assert vote.update(True, 0.1) is False
    assert vote.update(True, 0.2) is True
    assert vote.update(False, 0.3) is True
    assert vote.update(False, 1.35) is False
    assert vote.sample_count == 1, "窗口外的旧样本必须被清掉"


def test_reset_and_invalid_arguments():
    with pytest.raises(ValueError):
        VoteWindow(window_seconds=-1, ratio=0.5)
    with pytest.raises(ValueError):
        VoteWindow(window_seconds=1, ratio=1.5)
    with pytest.raises(ValueError):
        VoteWindow(window_seconds=1, ratio=0.5, min_samples=0)

    vote = VoteWindow(window_seconds=1, ratio=0.5)
    vote.update(True, 5)
    with pytest.raises(ValueError):
        vote.update(True, 4)
    vote.reset()
    assert vote.sample_count == 0
    vote.update(True, 1)
