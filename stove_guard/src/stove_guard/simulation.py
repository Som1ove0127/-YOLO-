"""Deterministic 3D scene schedules. No camera workers, inference or external alerts."""
from __future__ import annotations

from .service import SIMULATION_LIMITS
from .state_machine import RiskStateMachine, Tick
from .storage import iso, utc_now

DURATION = 51
# [time, burner (0..3), pan present, operator present]
SCRIPT = [[0, 2, True, True], [3, 2, True, False], [45, 0, True, False], [48, 2, True, True]]
LABELS = {"notice": "轻提示", "warning": "警示", "emergency": "紧急"}
LIMITS = [SIMULATION_LIMITS.notice_seconds, SIMULATION_LIMITS.warning_seconds,
          SIMULATION_LIMITS.emergency_seconds]


def valid_time(t):
    # Binary fractions let a change exactly on a threshold be replayed without drift.
    return type(t) in (int, float) and 0 <= t <= DURATION and t * 64 == int(t * 64)


def schedule(changes, until=DURATION):
    """Resolve changes and threshold crossings with the production risk machine."""
    if not valid_time(until) or not isinstance(changes, list) or not 1 <= len(changes) <= 128:
        raise ValueError("仿真时长或操作次数超出范围")
    previous = -1
    times = set()
    for item in changes:
        if not isinstance(item, list) or len(item) != 4:
            raise ValueError("操作数据格式错误")
        t, heat, pot, person = item
        if (not valid_time(t) or t <= previous or type(heat) is not int or heat not in range(4)
                or type(pot) is not bool or type(person) is not bool):
            raise ValueError("请按时间顺序设置有效的灶台状态")
        previous = t
        times.update([t, *(t + limit for limit in LIMITS)])
    if changes[0][0] != 0:
        raise ValueError("缺少初始状态")

    machine = RiskStateMachine(SIMULATION_LIMITS)
    frames, episodes = [], []
    states = {item[0]: item[1:] for item in changes}
    active = None
    last = None
    for t in sorted(times | {until}):
        if t > until:
            break
        if t in states:
            heat, pot, person = states[t]
        result = machine.update(Tick(t, flame=bool(heat), pot=pot, person=person))
        level = result.level.value
        if result.alert_triggered:
            active = dict(start=result.away_since, trigger=t, milestones=[])
            episodes.append(active)
        if result.alert_triggered or result.level_up:
            active["milestones"].append([t, level])
        if result.alert_cleared:
            active.update(end=t, reason="cleared: " + result.reason)
            active = None
        state = [heat, pot, person, level, result.away_since]
        if state != last:
            frames.append([t, *state])
            last = state
    if active:
        active.update(end=until, reason="simulation_ended" if until == DURATION else "monitor_stopped")
    return {"frames": frames, "episodes": episodes, "duration": DURATION, "limits": LIMITS}


def archive(storage, plan, until, acknowledgements, username):
    """Save only an explicit admin request. No live rows, sockets, audio or notifications."""
    if not isinstance(acknowledgements, list) or len(acknowledgements) > 8 or not all(
        valid_time(t) and t <= until for t in acknowledgements
    ):
        raise ValueError("确认时间无效")
    if not plan["episodes"]:
        raise ValueError("尚未触发预警，无需保存")
    now = iso(utc_now())
    ids = []
    with storage.transaction() as connection:
        for episode in plan["episodes"]:
            start, end = episode["start"], episode["end"]
            ack = min((t for t in acknowledgements if episode["trigger"] <= t <= end), default=None)
            level = episode["milestones"][-1][1]
            # This is a submitted timeline. Wall times identify submission, not a live capture.
            cursor = connection.execute(
                "INSERT INTO events(camera_id,camera_name,source_kind,model_version,rule_version,"
                "started_at,triggered_at,ended_at,observed_seconds,end_reason,peak_level,current_level,"
                "acked_by,acked_at,ack_note) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("simulation-3d", "三维仿真灶台", "demo", "synthetic", "interactive-3d-v1",
                 now, now, now, end-start, episode["reason"], level, level, username if ack is not None else None,
                 now if ack is not None else None, "仿真中已确认" if ack is not None else ""))
            ids.append(cursor.lastrowid)
            actions = [(start, "simulation_position", "", "灶台有火，作业区无人")]
            actions += [(t, "simulation_position", "", LABELS[lv]) for t, lv in episode["milestones"]]
            if ack is not None:
                actions.append((ack, "ack", username, "仿真中已确认"))
            reason = episode["reason"]
            actions.append((end, "simulation_position", "", reason.removeprefix("cleared: ")
                            if reason.startswith("cleared:") else "结束仿真，停止观察"))
            connection.executemany(
                "INSERT INTO event_actions(event_id,ts,action,user_id,detail) VALUES(?,?,?,?,?)",
                [(ids[-1], now, kind, user, f"仿真 {t:.2f} 秒 · {text}") for t, kind, user, text
                 in sorted(actions, key=lambda row: row[0])])
    return ids
