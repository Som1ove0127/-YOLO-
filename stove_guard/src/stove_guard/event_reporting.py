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
