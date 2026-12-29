"""事件记录器：一次事件、分级升级、重复提醒、故障不关闭、确认静默与截图。"""

import time
from pathlib import Path

import pytest

from stove_guard.evaluator import EpisodePolicy, EpisodeRecorder
from stove_guard.state_machine import RiskResult, RiskState, WarningLevel
from stove_guard.storage import Storage
from stove_guard.temporal import Observation


def _observation(**overrides) -> Observation:
    values = {"ts": 0.0, "valid": True, "flame": True, "person": False}
    values.update(overrides)
    return Observation(**values)


def _alert(level: WarningLevel, elapsed: float, *, trigger: bool = False, level_up: bool = False) -> RiskResult:
    return RiskResult(
        state=RiskState.RISK_ALERT,
        elapsed_seconds=elapsed,
        level=level,
        alert_active=True,
        alert_triggered=trigger,
        level_up=level_up,
        reason="灶眼有火且作业区无人",
        flame_present=True,
        person_present=False,
        flame_confidence=0.83,
    )


@pytest.fixture()
def env(tmp_path):
    storage = Storage(tmp_path / "events.db")
    payloads = []
    policy = EpisodePolicy(repeat_seconds=300.0, snapshot_dir=tmp_path / "snaps")
    recorder = EpisodeRecorder(
        storage,
        camera_id="1",
        camera_name="厨房 1",
        policy=policy,
        on_alert=payloads.append,
    )
    yield storage, recorder, payloads, tmp_path
    storage.close()


def test_one_event_per_episode_with_escalation(env):
    storage, recorder, payloads, _ = env

    opened = recorder.apply(_alert(WarningLevel.NOTICE, 60, trigger=True), _observation())
    assert opened["action"] == "opened"
    event_id = opened["event_id"]
    assert [payload.level for payload in payloads] == ["notice"]

    same = recorder.apply(_alert(WarningLevel.NOTICE, 75), _observation())
    assert same["action"] == "none", "同一等级不能重复建事件"

    escalated = recorder.apply(_alert(WarningLevel.WARNING, 130, level_up=True), _observation())
    assert escalated["action"] == "escalated"
    assert [payload.level for payload in payloads] == ["notice", "warning"]

    event = storage.get_event(event_id)
    assert event["peak_level"] == "warning"
    assert event["triggered_at"] is not None
    assert event["snapshot_path"] == ""

    cleared = recorder.apply(
        RiskResult(state=RiskState.MONITORING, alert_cleared=True, reason="检测到作业区内有人员"),
        _observation(person=True),
    )
    assert cleared["action"] == "cleared"
    closed = storage.get_event(event_id)
    assert closed["ended_at"] is not None
    assert closed["end_reason"].startswith("cleared")

    second = recorder.apply(_alert(WarningLevel.NOTICE, 60, trigger=True), _observation())
    assert second["event_id"] != event_id, "清除后新离人必须新建事件"


def test_snapshot_is_saved_relative_to_snapshot_dir(env):
    storage, recorder, _, tmp_path = env
    result = recorder.apply(
        _alert(WarningLevel.NOTICE, 30, trigger=True),
        _observation(),
        frame_jpeg=b"\xff\xd8fake-jpeg\xff\xd9",
        now=time.time(),
    )
    event = storage.get_event(result["event_id"])
    relative = event["snapshot_path"]
    assert relative and relative.endswith(".jpg")
    assert (tmp_path / "snaps" / relative).exists()
    assert not Path(relative).is_absolute()


def test_repeat_respects_interval_and_quiet_period(env):
    storage, recorder, payloads, _ = env
    now = time.time()
    opened = recorder.apply(_alert(WarningLevel.NOTICE, 60, trigger=True), _observation(), now=now)
    event_id = opened["event_id"]

    early = recorder.apply(_alert(WarningLevel.NOTICE, 90), _observation(), now=now + 10)
    assert early["action"] == "none"

    repeated = recorder.apply(_alert(WarningLevel.NOTICE, 400), _observation(), now=now + 400)
    assert repeated["action"] == "repeated"
    assert repeated["repeat"] == 1
    assert storage.get_event(event_id)["repeat_count"] == 1

    recorder.acknowledge(event_id, "alice", "已回厨房", quiet_minutes=10)
    quieted = recorder.apply(_alert(WarningLevel.NOTICE, 500), _observation(), now=now + 500)
    assert quieted["action"] == "none", "确认后的静默期内不应重复打扰"


def test_fault_never_closes_an_open_event(env):
    storage, recorder, _, _ = env
    opened = recorder.apply(_alert(WarningLevel.WARNING, 130, trigger=True), _observation())
    event_id = opened["event_id"]

    fault = RiskResult(
        state=RiskState.FAULT,
        alert_active=True,
        fault_kind="frozen",
        fault_detail="连续 10 帧无变化",
        reason="监测不可用，不能判定为安全",
    )
    effects = recorder.apply(fault, _observation(valid=False, flame=False, person=False))
    assert effects["action"] == "fault"

    event = storage.get_event(event_id)
    assert event["ended_at"] is None, "监测不可用时事件必须保持开启"
    assert event["current_level"] == "warning"


def test_fault_before_any_event_does_not_open_one(env):
    storage, recorder, payloads, _ = env
    fault = RiskResult(state=RiskState.FAULT, fault_kind="black", fault_detail="黑帧", reason="监测不可用")
    effects = recorder.apply(fault, _observation(valid=False, flame=False, person=False))
    assert effects["action"] == "fault"
    assert storage.list_events() == []
    assert payloads == []


def test_pending_clearance_suppresses_repeats_and_faults_recur(env):
    storage, recorder, payloads, _ = env
    opened = recorder.apply(_alert(WarningLevel.NOTICE, 60, trigger=True), _observation(), now=1000)
    pending = RiskResult(RiskState.RISK_ALERT, alert_active=True, clearance_pending=True, level=WarningLevel.NOTICE)
    fault = RiskResult(RiskState.FAULT, fault_kind="no_frame")
    for result in [fault, fault, pending, fault]:
        recorder.apply(result, _observation(), now=1400)
    actions = storage.event_actions(opened["event_id"])
    assert sum(a["action"] == "fault" for a in actions) == 2
    assert len(payloads) == 1


@pytest.mark.parametrize("source, simulated, expected", [
    ("live", False, "live"), ("video", False, "video"), ("live", True, "demo")
])
def test_capture_source_is_frozen_at_trigger(env, source, simulated, expected):
    db, recorder, _, root = env
    recorder.policy = EpisodePolicy(source_kind=source).with_snapshot_dir(root)
    opened = recorder.apply(_alert(WarningLevel.NOTICE, 60, trigger=True), _observation(simulated=simulated))
    assert db.get_event(opened["event_id"])["source_kind"] == expected
