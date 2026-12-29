"""五态状态机：阈值、分级升级、故障冻结、恢复确认与事件唯一性。"""

import pytest

from stove_guard.state_machine import (
    RiskState,
    RiskStateMachine,
    Thresholds,
    Tick,
    WarningLevel,
)


def _thresholds(**overrides: float) -> Thresholds:
    values = {"notice_seconds": 3.0, "warning_seconds": 6.0, "emergency_seconds": 9.0, "recovery_healthy_seconds": 0.0}
    values.update(overrides)
    return Thresholds(**values)


def _away(ts: float, confidence: float = 0.8) -> Tick:
    return Tick(ts=ts, flame=True, person=False, flame_confidence=confidence)


def _attended(ts: float) -> Tick:
    return Tick(ts=ts, flame=True, person=True)


def _no_flame(ts: float) -> Tick:
    return Tick(ts=ts, flame=False, person=False)


def test_thresholds_validate_order_and_numbers():
    with pytest.raises(ValueError):
        Thresholds(notice_seconds=10, warning_seconds=5, emergency_seconds=20)
    with pytest.raises(ValueError):
        Thresholds(notice_seconds=float("nan"))
    with pytest.raises(ValueError):
        Thresholds(notice_seconds=0)
    with pytest.raises(ValueError):
        Thresholds(notice_seconds=5, warning_seconds=5, emergency_seconds=5, recovery_healthy_seconds=-1)


def test_level_for_boundaries():
    thresholds = _thresholds()
    assert thresholds.level_for(0) is WarningLevel.NONE
    assert thresholds.level_for(2.99) is WarningLevel.NONE
    assert thresholds.level_for(3) is WarningLevel.NOTICE
    assert thresholds.level_for(5.99) is WarningLevel.NOTICE
    assert thresholds.level_for(6) is WarningLevel.WARNING
    assert thresholds.level_for(9) is WarningLevel.EMERGENCY
    assert thresholds.level_for(99) is WarningLevel.EMERGENCY


def test_away_timer_escalates_once_per_level():
    machine = RiskStateMachine(_thresholds())

    first = machine.update(_away(0))
    assert first.state is RiskState.AWAY_TIMER
    assert first.level is WarningLevel.NONE
    assert not first.alert_active

    below = machine.update(_away(2.5))
    assert below.state is RiskState.AWAY_TIMER
    assert not below.alert_triggered

    notice = machine.update(_away(3))
    assert notice.state is RiskState.RISK_ALERT
    assert notice.level is WarningLevel.NOTICE
    assert notice.alert_triggered and notice.alert_active
    assert not notice.level_up

    warning = machine.update(_away(6))
    assert warning.level is WarningLevel.WARNING
    assert warning.level_up
    assert not warning.alert_triggered

    emergency = machine.update(_away(9))
    assert emergency.level is WarningLevel.EMERGENCY
    assert emergency.level_up

    steady = machine.update(_away(10))
    assert steady.level is WarningLevel.EMERGENCY
    assert not steady.level_up
    assert steady.alert_active


def test_person_returns_clears_alert_once():
    machine = RiskStateMachine(_thresholds())
    machine.update(_away(0))
    machine.update(_away(4))

    cleared = machine.update(_attended(5))
    assert cleared.state is RiskState.MONITORING
    assert cleared.alert_cleared and not cleared.alert_active
    assert cleared.level is WarningLevel.NONE
    assert cleared.reason

    again = machine.update(_attended(6))
    assert not again.alert_cleared


def test_flame_out_clears_and_resets_timer():
    machine = RiskStateMachine(_thresholds())
    machine.update(_away(0))
    machine.update(_away(8))

    result = machine.update(_no_flame(9))
    assert result.state is RiskState.MONITORING
    assert result.alert_cleared
    assert result.elapsed_seconds == 0.0

    restarted = machine.update(_away(20))
    assert restarted.state is RiskState.AWAY_TIMER
    assert restarted.elapsed_seconds == 0.0


def test_fault_never_counts_as_safe_and_freezes_timer():
    machine = RiskStateMachine(_thresholds(notice_seconds=10.0, warning_seconds=20.0, emergency_seconds=30.0))
    machine.update(_away(0))
    healthy_until = machine.update(_away(4))
    assert healthy_until.elapsed_seconds == 4.0

    fault = machine.update(Tick(ts=5, flame=False, person=False, healthy=False, fault_kind="black", fault_detail="画面全黑"))
    assert fault.state is RiskState.FAULT
    assert fault.elapsed_seconds == 4.0
    assert not fault.alert_active
    assert "不可用" in fault.reason

    frozen = machine.update(Tick(ts=19, flame=False, person=False, healthy=False, fault_kind="black"))
    assert frozen.state is RiskState.FAULT
    assert frozen.elapsed_seconds == 4.0

    resumed = machine.update(_away(20))
    assert resumed.state is RiskState.AWAY_TIMER
    assert resumed.elapsed_seconds == 4.0, "故障期间的时间不应计入离人时长"


def test_fault_keeps_active_alert_and_requires_healthy_run_to_recover():
    machine = RiskStateMachine(_thresholds(recovery_healthy_seconds=3.0))
    machine.update(_away(0))
    triggered = machine.update(_away(5))
    assert triggered.alert_active

    fault = machine.update(Tick(ts=6, flame=False, person=False, healthy=False, fault_kind="frozen"))
    assert fault.state is RiskState.FAULT
    assert fault.alert_active, "故障不能清除已触发的预警"

    early = machine.update(_attended(7))
    assert early.state is RiskState.FAULT
    assert early.reason.startswith("恢复确认中")

    still_early = machine.update(_attended(9.5))
    assert still_early.state is RiskState.FAULT

    recovered = machine.update(_attended(10))
    assert recovered.state is RiskState.MONITORING
    assert recovered.alert_cleared


def test_exactly_one_trigger_per_episode():
    machine = RiskStateMachine(_thresholds())
    triggers = 0
    for second in range(0, 120):
        triggers += int(machine.update(_away(float(second))).alert_triggered)
    assert triggers == 1


def test_rejects_bad_input_and_non_monotonic_time():
    machine = RiskStateMachine(_thresholds())
    with pytest.raises(TypeError):
        machine.update(("t", True, False))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        machine.update(Tick(ts=float("nan"), flame=True, person=False))
    machine.update(_away(5))
    with pytest.raises(ValueError):
        machine.update(_away(4))


def test_reset_returns_to_init():
    machine = RiskStateMachine(_thresholds())
    machine.update(_away(0))
    machine.update(_away(10))
    machine.reset()
    assert machine.state is RiskState.INIT
    assert machine.snapshot()["level"] == "none"


@pytest.mark.parametrize("gap", [_attended, _no_flame])
def test_short_interruption_freezes_without_reopening(gap):
    m = RiskStateMachine(_thresholds(), confirm_clear=0.6)
    m.update(_away(0))
    assert m.update(_away(4)).alert_triggered
    hold = m.update(gap(4.2))
    assert hold.clearance_pending and hold.alert_active and not hold.alert_cleared
    resumed = m.update(_away(4.6))
    assert resumed.elapsed_seconds == 4 and not resumed.alert_triggered
    assert m.update(_away(6.7)).level_up
    m.update(gap(7))
    assert m.update(gap(7.7)).alert_cleared
    assert not m.update(gap(8)).alert_cleared


def test_fault_resets_clear_confirmation():
    m = RiskStateMachine(_thresholds(), confirm_clear=0.6)
    m.update(_away(0))
    m.update(_away(4))
    m.update(_no_flame(4.2))
    m.update(Tick(5, False, False, healthy=False))
    assert m.update(_no_flame(20)).clearance_pending
    assert m.update(_away(20.2)).elapsed_seconds == 4


@pytest.mark.parametrize(("pot", "message"), [(True,"检测到锅具"), (False,"疑似空灶"), (None,"锅具状态未知")])
def test_pot_is_context_not_a_veto(pot, message):
    m = RiskStateMachine(_thresholds())
    m.update(_away(0))
    alert = m.update(Tick(3, True, False, pot=pot))
    assert alert.alert_triggered and message in alert.reason
