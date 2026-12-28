import pytest

from stove_guard.risk import RiskState, UnattendedFlameMonitor
from stove_guard.scene import SceneObservation


def test_alert_triggers_only_after_continuous_unattended_threshold():
    monitor = UnattendedFlameMonitor(unattended_seconds=10)
    unattended = SceneObservation(valid=True, flame_present=True, person_present=False)

    assert monitor.update(unattended, 0).state is RiskState.UNATTENDED
    at_nine_seconds = monitor.update(unattended, 9)
    assert at_nine_seconds.state is RiskState.UNATTENDED
    assert not at_nine_seconds.alert_triggered

    at_ten_seconds = monitor.update(unattended, 10)
    assert at_ten_seconds.state is RiskState.ALERT
    assert at_ten_seconds.alert_triggered
    assert at_ten_seconds.alert_active

    repeated = monitor.update(unattended, 11)
    assert repeated.state is RiskState.ALERT
    assert not repeated.alert_triggered


def test_person_presence_clears_candidate_and_active_alert():
    monitor = UnattendedFlameMonitor(unattended_seconds=5)
    unattended = SceneObservation(valid=True, flame_present=True, person_present=False)
    attended = SceneObservation(valid=True, flame_present=True, person_present=True)

    monitor.update(unattended, 0)
    monitor.update(unattended, 5)
    result = monitor.update(attended, 6)

    assert result.state is RiskState.ATTENDED
    assert result.alert_cleared
    assert not result.alert_active


def test_camera_failure_does_not_create_alert_and_retains_active_alert():
    monitor = UnattendedFlameMonitor(unattended_seconds=5)
    unattended = SceneObservation(valid=True, flame_present=True, person_present=False)

    monitor.update(unattended, 0)
    unknown = monitor.update(SceneObservation.unavailable(), 1)
    assert unknown.state is RiskState.UNKNOWN
    assert not unknown.alert_active

    monitor.update(unattended, 2)
    monitor.update(unattended, 7)
    unknown_after_alert = monitor.update(SceneObservation.unavailable(), 8)
    assert unknown_after_alert.state is RiskState.UNKNOWN
    assert unknown_after_alert.alert_active

    safe = monitor.update(SceneObservation(valid=True, flame_present=False), 9)
    assert safe.state is RiskState.SAFE
    assert safe.alert_cleared


def test_time_must_be_monotonic_and_threshold_positive():
    with pytest.raises(ValueError):
        UnattendedFlameMonitor(0)
    with pytest.raises(ValueError):
        UnattendedFlameMonitor(float("nan"))

    monitor = UnattendedFlameMonitor(5)
    monitor.update(SceneObservation(valid=True), 2)
    with pytest.raises(ValueError):
        monitor.update(SceneObservation(valid=True), 1)
    with pytest.raises(ValueError):
        monitor.update(SceneObservation(valid=True), float("nan"))
