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
    assert closed["observed_seconds"] == 130 and cleared["elapsed_seconds"] == 130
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


def test_only_observed_time_survives_faults_and_stop(env):
    db, recorder, _, _ = env
    now = time.time() - 600
    recorder.apply(RiskResult(state=RiskState.AWAY_TIMER), _observation(), now=now)
    event_id = recorder.apply(_alert(WarningLevel.WARNING, 16, trigger=True), _observation(),
                              now=now+2, clock_rate=8)["event_id"]
    recorder.apply(RiskResult(state=RiskState.FAULT, fault_kind="offline"), _observation(valid=False),
                   now=now+200)
    assert db.get_event(event_id)["observed_seconds"] == 16
    recorder.apply(_alert(WarningLevel.WARNING, 17.5), _observation(), now=now+400)
    recorder.apply(_alert(WarningLevel.WARNING, 17.8), _observation(), now=now+401)
    recorder.stop_observing("monitor_stopped", action="monitor_stop", detail="停止观察")
    recorder.stop_observing("video_ended", action="video_ended", detail="不能重复结束")
    event = db.get_event(event_id)
    assert event["observed_seconds"] == 17.8 and event["camera_name"] == "厨房 1"
    assert event["end_reason"] == "monitor_stopped"
    assert [a["action"] for a in db.event_actions(event_id)] == ["fault", "monitor_stop"]
    assert db.summarize_events()["totals"]["avg_duration_seconds"] == 17.8


def test_snapshot_write_failure_preserves_notification(env):
    db, recorder, payloads, root = env
    (root / "snaps").write_text("file blocks directory")
    result = recorder.apply(_alert(WarningLevel.NOTICE, 60, trigger=True), _observation(), b"frame")
    assert len(payloads) == 1
    assert db.event_actions(result["event_id"])[0]["action"] == "snapshot_failed"
    assert db.get_event(result["event_id"])["observed_seconds"] == 60


def test_ack_is_first_writer_wins_and_restart_keeps_last_measurement(env):
    from concurrent.futures import ThreadPoolExecutor

    db, recorder, _, _ = env
    event_id = recorder.apply(_alert(WarningLevel.EMERGENCY, 245, trigger=True), _observation())["event_id"]
    db.escalate_event(event_id, level="notice", confidence=0.35)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda i: db.ack_event(event_id, user=str(i), note=str(i),
                                                      quiet_seconds=60*(i+1)), range(4)))
    assert all(row == results[0] for row in results)
    assert results[0]["peak_level"] == "emergency" and results[0]["peak_flame_confidence"] == 0.83
    assert results[0]["acked_by"] == results[0]["ack_note"]
    assert len([row for row in db.logs() if row["kind"] == "ack"]) == 1
    assert recorder.recover() == 1 and recorder.recover() == 0
    assert [a["action"] for a in db.event_actions(event_id)] == ["ack", "restart"]
    assert db.get_event(event_id)["observed_seconds"] == 245


def test_expiry_during_escalation_keeps_evidence_and_notifies_once(env):
    from datetime import datetime, timezone
    from stove_guard.web.history import frames
    db, recorder, payloads, tmp = env
    now = time.time()
    opening = recorder.apply(_alert(WarningLevel.NOTICE, 60, trigger=True), _observation(), b"one", now=now)
    ident = opening["event_id"]
    db.exempt_event(ident, user="test", minutes=10, now=datetime.fromtimestamp(now, timezone.utc))
    recorder.apply(_alert(WarningLevel.WARNING, 120, level_up=True), _observation(), b"two", now=now+60)
    effect = recorder.apply(_alert(WarningLevel.EMERGENCY, 661, level_up=True), _observation(), b"three", now=now+601)
    assert effect["escalated"] and effect["action"] == "exemption_expired"
    recorder.apply(_alert(WarningLevel.EMERGENCY, 662), _observation(), b"extra", now=now+602)
    assert [p.level for p in payloads] == ["notice", "emergency"]
    recorder.apply(RiskResult(state=RiskState.FAULT, fault_kind="stream"), _observation(valid=False), b"offline")
    recorder.stop_observing("end", action="stopped", detail="停止")
    shots = frames(db.event_actions(ident))
    assert list(shots) == ["notice", "warning", "emergency"]
    assert [(tmp / "snaps" / row["path"]).read_bytes() for row in shots.values()] == [b"one", b"two", b"three"]
