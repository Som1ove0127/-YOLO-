"""One definition of event duration and outcome for UI, statistics and exports."""
from datetime import datetime, timezone


def duration_seconds(event, *, now=None):
    """Use the risk clock. Only legacy rows lack a measurement."""
    if event.get("observed_seconds") is not None:
        return float(event["observed_seconds"])
    if not event.get("started_at") or (not event.get("ended_at") and now is None):
        return None

    def instant(value):
        dt = datetime.fromisoformat(value)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)

    try:
        end = instant(event["ended_at"]) if event.get("ended_at") else now
        return max(0.0, (end - instant(event["started_at"])).total_seconds())
    except (TypeError, ValueError):
        return None


def duration_basis(event):
    if event.get("observed_seconds") is None:
        return "旧记录 · 按起止时间估算"
    return {"video": "视频离人计时", "demo": "仿真离人计时"}.get(event.get("source_kind"), "有效离人计时")


def event_outcome(event):
    """A capture ending is a different outcome from a confirmed clearance."""
    if not event.get("ended_at"):
        return "进行中"
    reason = str(event.get("end_reason") or "")
    if reason.startswith("cleared:"):
        return "预警已解除"
    if reason == "simulation_ended":
        return "仿真结束"
    if reason == "video_ended":
        return "视频结束"
    if reason == "monitor_stopped":
        return "观察已停止"
    if reason in {"restart", "console_started", "console_started_standby"}:
        return "服务重启"
    return "已结束"


def decision_note(result, observation, limits) -> str:
    """Freeze the effective threshold and observed signals at this level change."""
    level = result.level.value
    target = getattr(limits, level + "_seconds")
    prefix = f"{result.level_label} · 已观测离人 {result.elapsed_seconds:.1f} 秒，达到 {target:g} 秒阈值"
    if observation.simulated:
        return prefix + "。仿真脚本设定有火、无人。"
    if observation.flame_source in {"heuristic", "color", "coco"}:
        flame = "火焰为颜色辅助信号"
    elif observation.frame_flame and observation.flame_confidence > 0:
        flame = f"火焰置信度 {observation.flame_confidence:.1%}"
    else:
        flame = "火焰依据时间窗口判断，本帧无可用置信度"
    pot = ("锅具待确认" if observation.pot_pending else "锅具状态未知" if observation.pot is None
           else "未检出锅具" if not observation.pot else "检出锅具")
    if observation.pot and observation.pot_confidence > 0:
        pot += f" {observation.pot_confidence:.1%}"
    advice = {"notice": "请回到灶台查看。", "warning": "请尽快核查火源和锅具。",
              "emergency": "请立即核查现场，确保安全后关闭火源。"}[level]
    return (prefix + "。连续判定灶台有火、作业区未检出人员。"
            + flame + "，" + pot + "。" + advice)
