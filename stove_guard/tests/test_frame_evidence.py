"""Exercise frame evidence, window votes, episode storage and notification together."""

import numpy as np
import pytest

from stove_guard.evaluator import EpisodeRecorder
from stove_guard.sources import Annotation, FramePacket
from stove_guard.state_machine import RiskState, RiskStateMachine, Thresholds, Tick
from stove_guard.storage import Storage
from stove_guard.temporal import Observation, TemporalFilter


def _sequence(change_at, duration, *, returning=False):
    temporal = TemporalFilter()
    machine = RiskStateMachine(Thresholds(2, 4, 6), confirm_clear=.6)
    image = np.full((80, 80, 3), 100, dtype=np.uint8)
    for i in range(50):
        ts = i / 5
        changed = change_at <= i < change_at + duration
        ann = Annotation(flame=returning or not changed, person=returning and changed)
        packet = FramePacket(image, ts, i, ann, {"source": "synthetic"})
        obs = temporal.process(packet, now=ts)
        assert obs.valid
        yield obs, machine.update(obs.to_tick(ts))


@pytest.mark.parametrize("returning", [True, False], ids=["return", "off"])
@pytest.mark.parametrize("index,expected", [(12, []), (22, ["notice"]), (32, ["notice", "warning"])])
def test_change_at_threshold_blocks_stale_notifications(tmp_path, returning, index, expected):
    storage = Storage(tmp_path / "events.db")
    alerts = []
    try:
        recorder = EpisodeRecorder(storage, camera_id="1", camera_name="test", on_alert=alerts.append)
        rows = list(_sequence(index, 50, returning=returning))
        obs, first = rows[index]
        assert obs.flame and not obs.person  # vote still lags behind the frame
        assert obs.frame_person is returning and obs.frame_flame is returning
        assert first.clearance_pending and not first.alert_triggered and not first.level_up
        for obs, result in rows:
            recorder.apply(result, obs, now=1000 + obs.ts)
        assert [a.level for a in alerts] == expected
        assert len(storage.list_events()) == int(bool(expected))
        assert sum(result.alert_cleared for _, result in rows) == int(bool(expected))
        assert rows[index + 10][1].state is RiskState.MONITORING
    finally:
        storage.close()


@pytest.mark.parametrize("frames", [1, 2, 3, 4])
def test_brief_miss_keeps_one_episode_and_catches_up(frames):
    rows = list(_sequence(22, frames))
    assert rows[22][1].clearance_pending
    assert not any(r.alert_cleared for _, r in rows)
    assert [r.level.value for _, r in rows if r.alert_triggered or r.level_up] == [
        "notice", "warning", "emergency"]
    if frames == 1:
        assert rows[23][1].level_up


def test_vote_alone_cannot_start_timer_or_count_fault_time():
    m = RiskStateMachine(Thresholds(2, 4, 6, recovery_healthy_seconds=0), confirm_clear=.6)
    assert m.update(Tick(0, True, False, frame_person=True)).away_since is None
    assert m.update(Tick(5, True, False)).elapsed_seconds == 0
    assert m.update(Tick(7, True, False)).alert_triggered
    m.update(Tick(8, False, False, healthy=False))
    hold = m.update(Tick(100, True, False, frame_flame=False))
    assert hold.clearance_pending and hold.alert_active
    assert m.update(Tick(101, True, False)).elapsed_seconds == 3


def test_recovery_grace_is_bounded_by_two_confirmation_periods():
    m = RiskStateMachine(Thresholds(2, 4, 6), confirm_clear=.6)
    m.update(Tick(0, True, False))
    m.update(Tick(2, True, False))
    m.update(Tick(3, False, False))
    assert m.update(Tick(3.7, False, False, frame_flame=True, frame_person=False)).clearance_pending
    assert m.update(Tick(4.3, False, False, frame_flame=True, frame_person=False)).alert_cleared


def test_repeat_due_on_conflicting_frame_waits_for_confirmation(tmp_path):
    storage = Storage(tmp_path / "events.db")
    notifications = []
    try:
        recorder = EpisodeRecorder(storage, camera_id="1", camera_name="test", on_alert=notifications.append)
        machine = RiskStateMachine(Thresholds(60, 120, 240), confirm_clear=.6)
        for ts in (0, 60, 120, 240, 600, 601):
            obs = Observation(ts, True, True, False, frame_flame=ts != 600, frame_person=False)
            result = machine.update(obs.to_tick(ts))
            effect = recorder.apply(result, obs, now=1000 + ts)
            if ts == 600:
                assert result.clearance_pending and effect["action"] == "none"
            if ts == 601:
                assert effect["action"] == "repeated"
        assert [a.level for a in notifications] == ["notice", "warning", "emergency", "emergency"]
        assert len(storage.list_events()) == 1
    finally:
        storage.close()
