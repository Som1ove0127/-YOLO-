"""Display event-linked evidence and local-time distributions without duplicating images."""
import json
import math
from pathlib import Path

from ..evaluator import snapshot_path
from . import html as H

STAGES = {"notice": "轻提示", "warning": "警示", "emergency": "紧急", "cleared": "风险解除"}


def frames(actions):
    """Only expose known stages associated with this event. Preserve the first capture per stage."""
    result = {}
    for action in actions:
        if action["action"] != "keyframe":
            continue
        try:
            data = json.loads(action["detail"])
            stage = data["stage"]
            if stage not in STAGES or not isinstance(data["path"], str) or not data["path"].endswith(".jpg"):
                continue
            if not isinstance(data["at"], str) or not 0 <= float(data["elapsed"]) < math.inf:
                continue
            result.setdefault(stage, data)
        except (ValueError, TypeError, KeyError, OverflowError):
            continue
    return result


def gallery(root: Path, event: dict, shots: dict) -> tuple[str, bool]:
    """The original snapshot URL remains available for old records."""
    buttons = []
    first = None
    for stage, data in shots.items():
        label = STAGES[stage]
        stamp = H.fmt_time(data["at"])
        seconds = f'{float(data["elapsed"]):.1f} 秒'
        url = f'/api/snapshot/{int(event["id"])}?stage={stage}'
        path = snapshot_path(root, data["path"])
        title = f"{label} · {stamp} · 离人计时 {seconds}"
        ready = path is not None and path.is_file()
        selected = ready and first is None
        if selected:
            first = (url, title)
        preview = (f'<img src="{url}" alt="">' if ready else '<span class="shot-gone">已清理</span>')
        disabled = "" if ready else " disabled"
        buttons.append(
            f'<button type="button" data-shot="{stage}" data-caption="{H.esc(title)}" '
            f'aria-pressed="{str(selected).lower()}"{disabled}>{preview}'
            f'<strong>{label}</strong><span>{seconds}</span></button>')
    if not first:
        return '<p class="muted">截图已清理或无法访问，事件记录仍可查看。</p>', False
    url, title = first
    return (f'<img id="event-snapshot" class="snapshot" src="{url}" alt="{H.esc(title)}">'
            f'<p class="shot-caption" aria-live="polite">{H.esc(title)}</p>'
            '<div class="shot-strip" role="group" aria-label="按预警阶段查看关键帧">'
            + "".join(buttons) + '</div>'
            '<p class="muted">画面对应选中时刻。各次升级的判定依据可在处置时间线查看。</p>'), True


def hourly_summary(counts):
    peak = max(counts)
    if not peak:
        return '<p class="muted">暂无可分析的预警。请选择有记录的来源和日期范围。</p>'
    hours = [h for h,n in enumerate(counts) if n == peak]
    times = "、".join(f"{h:02d} 时" for h in hours[:4])
    if len(hours) > 4:
        times += f"等 {len(hours)} 个小时段"
    summary = (f"记录最多的时段为 {times}，每个时段 {peak} 次。" if len(hours) > 1
               else f"记录最多的时段为 {hours[0]:02d}:00 至 {hours[0]+1:02d}:00，共 {peak} 次。")
    bars = []
    for h, n in enumerate(counts):
        label = f"{h:02d} 时 {n} 次"
        bars.append(f'<div class="hour-slot" role="listitem" aria-label="{label}" title="{label}">'
                    f'<b>{n or ""}</b><div><i style="height:{n/peak:.2%}"></i></div><span>{h:02d}</span></div>')
    return (f'<p>{summary}</p><div class="hour-grid" role="list" aria-label="按离人起始小时统计">'
            + "".join(bars) + '</div><p class="muted">按本地时间汇总，每条事件只计一次。未按各时段实际监测时长校正，次数不代表发生概率。</p>')
