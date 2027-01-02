"""Alert contents and suppression rules, independent of delivery channels."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

from .timestamps import parse_iso

LEVEL_LABELS = {"notice": "轻提示", "warning": "警示", "emergency": "紧急"}


@dataclass(frozen=True)
class AlertPayload:
    event_id: int
    camera_id: str
    camera_name: str
    level: str
    state: str
    elapsed_seconds: float
    reason: str
    triggered_at: str
    snapshot_path: str = ""
    repeat: int = 0
    outage_since: float | None = None

    @property
    def title(self) -> str:
        if self.state == "fault":
            return f"【紧急核查】{self.camera_name} 监测中断"
        return f"【{LEVEL_LABELS.get(self.level, self.level)}】{self.camera_name} 灶台离人预警"

    def text(self) -> str:
        lines = [
            self.title,
            f"发生时间：{self.triggered_at}",
            f"持续时长：{self.elapsed_seconds:.1f} 秒",
            f"判定依据：{self.reason}",
            f"设备：{self.camera_name}（{self.camera_id}）",
            f"事件编号：#{self.event_id}",
        ]
        if self.repeat:
            lines.append(f"重复提醒第 {self.repeat} 次（上一级已提醒，仍未处置）")
        return "\n".join(lines)

    def as_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "camera_id": self.camera_id,
            "camera_name": self.camera_name,
            "level": self.level,
            "level_label": LEVEL_LABELS.get(self.level, self.level),
            "state": self.state,
            "elapsed_seconds": round(self.elapsed_seconds, 1),
            "reason": self.reason,
            "triggered_at": self.triggered_at,
            "repeat": self.repeat,
        }


def suppression_reason(event: Mapping[str, Any] | None, now: float) -> str:
    if not event:
        return ""
    if event.get("ended_at"):
        return "事件已结束"
    moment = datetime.fromtimestamp(now, timezone.utc)
    for field, label in (("exempt_until", "限时豁免"), ("quiet_until", "确认静默")):
        try:
            until = parse_iso(event.get(field))
            if until and until > moment:
                return label
        except (ValueError, TypeError):
            continue
    return ""
