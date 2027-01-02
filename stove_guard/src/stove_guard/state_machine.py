"""Five-state risk machine: INIT / MONITORING / AWAY_TIMER / RISK_ALERT / FAULT.

The machine is deliberately pure: it consumes one :class:`Tick` per processed
frame and returns a :class:`RiskResult`.  All wall-clock side effects (SQLite,
sound, web push) live outside, which is what makes the transition table cheap to
test without a camera.

Safety rules encoded here:

* a fault (black frame, frozen image, model error, stream loss) never clears an
  active alert and never counts as "safe"; it suspends the away timer instead of
  letting unavailable frames advance it;
* the away timer counts only *observable* unattended time — the fault interval
  is subtracted when monitoring recovers;
* one episode produces exactly one alert latch: ``alert_triggered`` is only true
  on the frame that first crosses the notice threshold, and ``alert_cleared``
  only on the frame that ends the episode (person back or flame out).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math


class RiskState(str, Enum):
    INIT = "init"
    MONITORING = "monitoring"
    AWAY_TIMER = "away_timer"
    RISK_ALERT = "risk_alert"
    FAULT = "fault"


class WarningLevel(str, Enum):
    NONE = "none"
    NOTICE = "notice"
    WARNING = "warning"
    EMERGENCY = "emergency"


STATE_LABELS = {
    RiskState.INIT: "初始化",
    RiskState.MONITORING: "正常监测",
    RiskState.AWAY_TIMER: "离人计时",
    RiskState.RISK_ALERT: "风险提醒",
    RiskState.FAULT: "监测不可用",
}

STATE_LABELS_EN = {
    RiskState.INIT: "init",
    RiskState.MONITORING: "monitoring",
    RiskState.AWAY_TIMER: "away_timer",
    RiskState.RISK_ALERT: "risk_alert",
    RiskState.FAULT: "fault",
}

LEVEL_LABELS = {
    WarningLevel.NONE: "无",
    WarningLevel.NOTICE: "轻提示",
    WarningLevel.WARNING: "警示",
    WarningLevel.EMERGENCY: "紧急",
}

LEVEL_ORDER = {
    WarningLevel.NONE: 0,
    WarningLevel.NOTICE: 1,
    WarningLevel.WARNING: 2,
    WarningLevel.EMERGENCY: 3,
}


def parse_level(value: str | None) -> WarningLevel:
    if not value:
        return WarningLevel.NONE
    try:
        return WarningLevel(str(value))
    except ValueError as exc:
        raise ValueError(f"未知等级：{value}") from exc


@dataclass(frozen=True)
class Tick:
    """One processed frame, after de-bouncing and health checks."""

    ts: float
    flame: bool
    person: bool
    healthy: bool = True
    fault_kind: str = ""
    fault_detail: str = ""
    flame_confidence: float | None = None
    pot: bool | None = None
    frame_flame: bool | None = None
    frame_person: bool | None = None


@dataclass(frozen=True)
class RiskResult:
    state: RiskState
    elapsed_seconds: float = 0.0
    level: WarningLevel = WarningLevel.NONE
    alert_active: bool = False
    alert_triggered: bool = False
    alert_cleared: bool = False
    clearance_pending: bool = False
    level_up: bool = False
    reason: str = ""
    fault_kind: str = ""
    fault_detail: str = ""
    flame_present: bool = False
    person_present: bool = False
    state_since: float | None = None
    away_since: float | None = None
    flame_confidence: float | None = None

    @property
    def state_label(self) -> str:
        return STATE_LABELS[self.state]

    @property
    def level_label(self) -> str:
        return LEVEL_LABELS[self.level]

    def as_dict(self) -> dict[str, object]:
        return {
            "state": self.state.value,
            "state_label": self.state_label,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "level": self.level.value,
            "level_label": self.level_label,
            "alert_active": self.alert_active,
            "alert_triggered": self.alert_triggered,
            "alert_cleared": self.alert_cleared,
            "clearance_pending": self.clearance_pending,
            "level_up": self.level_up,
            "reason": self.reason,
            "fault_kind": self.fault_kind,
            "fault_detail": self.fault_detail,
            "flame_present": self.flame_present,
            "person_present": self.person_present,
            "flame_confidence": self.flame_confidence,
        }


@dataclass(frozen=True)
class Thresholds:
    """All times are seconds of *continuous, observable* unattended flame."""

    notice_seconds: float = 60.0
    warning_seconds: float = 120.0
    emergency_seconds: float = 240.0
    recovery_healthy_seconds: float = 3.0

    def __post_init__(self) -> None:
        values = {
            "notice_seconds": self.notice_seconds,
            "warning_seconds": self.warning_seconds,
            "emergency_seconds": self.emergency_seconds,
            "recovery_healthy_seconds": self.recovery_healthy_seconds,
        }
        for name, value in values.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"{name} 必须是有限数字")
            if value < 0:
                raise ValueError(f"{name} 不能为负数")
        if not 1 <= self.notice_seconds <= self.warning_seconds <= self.emergency_seconds:
            raise ValueError("阈值必须满足 1 ≤ 轻提示 ≤ 警示 ≤ 紧急")

    def as_dict(self) -> dict[str, float]:
        return {
            "notice_seconds": self.notice_seconds,
            "warning_seconds": self.warning_seconds,
            "emergency_seconds": self.emergency_seconds,
            "recovery_healthy_seconds": self.recovery_healthy_seconds,
        }

    def label(self) -> str:
        return f"{self.notice_seconds:g} / {self.warning_seconds:g} / {self.emergency_seconds:g} 秒"

    def level_for(self, elapsed: float) -> WarningLevel:
        if elapsed >= self.emergency_seconds:
            return WarningLevel.EMERGENCY
        if elapsed >= self.warning_seconds:
            return WarningLevel.WARNING
        if elapsed >= self.notice_seconds:
            return WarningLevel.NOTICE
        return WarningLevel.NONE


class RiskStateMachine:
    """Pure five-state machine; call :meth:`update` once per processed frame."""

    def __init__(self, thresholds: Thresholds | None = None, *, confirm_clear: float = 0.0) -> None:
        if not math.isfinite(confirm_clear) or confirm_clear < 0:
            raise ValueError("解除确认时长无效")
        self.confirm_clear = confirm_clear
        self._clear_since: float | None = None
        self.thresholds = thresholds or Thresholds()
        self.state = RiskState.INIT
        self._state_since: float | None = None
        self._last_ts: float | None = None
        self._away_since: float | None = None
        self._elapsed = 0.0
        self._level = WarningLevel.NONE
        self._alert_latched = False
        self._healthy_since: float | None = None
        self._fault_started: float | None = None
        self._fault_kind = ""

    # ------------------------------------------------------------------ helpers
    def _enter(self, state: RiskState, ts: float) -> None:
        if self.state is not state:
            self.state = state
            self._state_since = ts

    def _reset_episode(self) -> None:
        self._clear_since = None
        self._away_since = None
        self._elapsed = 0.0

    def _break_episode(self, ts: float) -> bool:
        """End the current unattended episode; returns whether an alert was open."""
        was_latched = self._alert_latched
        self._alert_latched = False
        self._level = WarningLevel.NONE
        self._reset_episode()
        return was_latched

    def reset(self) -> None:
        self.__init__(thresholds=self.thresholds, confirm_clear=self.confirm_clear)

    def resume(self, elapsed: float, level: WarningLevel, ts: float) -> None:
        """Resume in FAULT until fresh evidence passes the normal recovery gate."""
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("已观测时长无效")
        self.reset()
        self._elapsed = elapsed
        self._away_since = ts - elapsed
        self._level = level
        self._alert_latched = level is not WarningLevel.NONE
        self._update_fault(Tick(ts, False, False, healthy=False, fault_kind="restart"))

    def snapshot(self) -> dict[str, object]:
        return {
            "state": self.state.value,
            "elapsed_seconds": round(self._elapsed, 2),
            "level": self._level.value,
            "alert_active": self._alert_latched,
            "away_since": self._away_since,
            "fault_kind": self._fault_kind,
        }

    # ------------------------------------------------------------------- update
    def update(self, tick: Tick) -> RiskResult:
        if not isinstance(tick, Tick):
            raise TypeError("update() 需要 Tick")
        ts = tick.ts
        if not isinstance(ts, (int, float)) or isinstance(ts, bool) or not math.isfinite(ts):
            raise ValueError("时间戳必须是有限数字")
        if self._last_ts is not None and ts < self._last_ts:
            raise ValueError("时间戳必须单调不减")
        self._last_ts = ts

        if not tick.healthy:
            self._clear_since = None
            return self._update_fault(tick)

        if self.state is RiskState.FAULT:
            if self._healthy_since is None:
                self._healthy_since = ts
            if ts - self._healthy_since < self.thresholds.recovery_healthy_seconds:
                return RiskResult(
                    state=RiskState.FAULT,
                    elapsed_seconds=round(self._elapsed, 2),
                    level=self._level,
                    alert_active=self._alert_latched,
                    reason="恢复确认中（需要连续健康画面）",
                    fault_kind=self._fault_kind,
                    fault_detail=tick.fault_detail,
                    state_since=self._state_since,
                    away_since=self._away_since,
                    flame_confidence=tick.flame_confidence,
                )
            # Monitoring is back: re-anchor the away timer so the frozen elapsed
            # value survives and unavailable frames never advance the judgement.
            if self._away_since is not None:
                self._away_since = ts - self._elapsed
            self._fault_started = None
            self._healthy_since = None
            self._fault_kind = ""

        if tick.flame and not tick.person:
            if self._clear_since is not None:
                self._away_since = ts - self._elapsed
                self._clear_since = None
            # A stale majority cannot open, escalate or repeat an alert.
            # Keep the anchor: scattered misses must not starve the timer.
            if tick.frame_person or tick.frame_flame is False:
                reason = "当前帧检测到人员，复核中" if tick.frame_person else "当前帧未检出火焰，复核中"
                return self._pending(tick, reason)
        elif self._away_since is not None and self.confirm_clear:
            if self._clear_since is None:
                self._clear_since = ts
            # Allow at most one extra confirmation interval when the frame
            # recovers ahead of the vote. Never hold a negative vote forever.
            recovering = tick.frame_flame is True and tick.frame_person is False
            wait = self.confirm_clear * (2 if recovering else 1)
            if ts - self._clear_since < wait:
                reason = "人员返回确认中，计时暂停" if tick.person else "火焰暂未检出，计时暂停并复核"
                if recovering:
                    reason = "当前帧有火且无人，等待连续画面确认"
                return self._pending(tick, reason)

        if not tick.flame:
            cleared = self._break_episode(ts)
            self._enter(RiskState.MONITORING, ts)
            return RiskResult(
                state=RiskState.MONITORING,
                level=WarningLevel.NONE,
                alert_active=False,
                alert_cleared=cleared,
                reason="未检测到灶眼火焰",
                flame_present=False,
                person_present=tick.person,
                state_since=self._state_since,
                flame_confidence=tick.flame_confidence,
            )

        if tick.person:
            cleared = self._break_episode(ts)
            self._enter(RiskState.MONITORING, ts)
            return RiskResult(
                state=RiskState.MONITORING,
                level=WarningLevel.NONE,
                alert_active=False,
                alert_cleared=cleared,
                reason="检测到作业区内有人员",
                flame_present=True,
                person_present=True,
                state_since=self._state_since,
                flame_confidence=tick.flame_confidence,
            )

        context = {True: "检测到锅具", False: "未检出锅具，疑似空灶用火", None: "锅具状态未知"}[tick.pot]
        if self._away_since is None:
            self._away_since = ts
        self._elapsed = max(0.0, ts - self._away_since)
        level = self.thresholds.level_for(self._elapsed)
        previous_level = self._level
        # A threshold change must not undo the level of an unresolved incident.
        if self._alert_latched and LEVEL_ORDER[level] < LEVEL_ORDER[previous_level]:
            level = previous_level
        was_latched = self._alert_latched
        level_up = False
        triggered = False

        if level is WarningLevel.NONE:
            self._level = level
            self._enter(RiskState.AWAY_TIMER, ts)
            state = RiskState.AWAY_TIMER
        else:
            self._alert_latched = True
            self._level = level
            self._enter(RiskState.RISK_ALERT, ts)
            state = RiskState.RISK_ALERT
            triggered = not was_latched
            level_up = (not triggered) and LEVEL_ORDER[level] > LEVEL_ORDER[previous_level]

        return RiskResult(
            state=state,
            elapsed_seconds=round(self._elapsed, 2),
            level=level,
            alert_active=self._alert_latched,
            alert_triggered=triggered,
            level_up=level_up,
            reason=f"灶眼有火且作业区无人（已持续 {self._elapsed:.1f}s）· {context}",
            flame_present=True,
            person_present=False,
            state_since=self._state_since,
            away_since=self._away_since,
            flame_confidence=tick.flame_confidence,
        )

    def _pending(self, tick: Tick, reason: str) -> RiskResult:
        if self._away_since is None:
            self._enter(RiskState.MONITORING, tick.ts)
        else:
            self._enter(RiskState.RISK_ALERT if self._alert_latched else RiskState.AWAY_TIMER, tick.ts)
        return RiskResult(
            state=self.state, elapsed_seconds=round(self._elapsed, 2),
            level=self._level, alert_active=self._alert_latched,
            clearance_pending=True, state_since=self._state_since,
            away_since=self._away_since, flame_present=tick.flame,
            person_present=tick.person, flame_confidence=tick.flame_confidence,
            reason=reason,
        )

    def _update_fault(self, tick: Tick) -> RiskResult:
        self._fault_kind = tick.fault_kind or "unknown"
        self._healthy_since = None
        if self._fault_started is None:
            self._fault_started = tick.ts
        self._enter(RiskState.FAULT, tick.ts)
        return RiskResult(
            state=RiskState.FAULT,
            elapsed_seconds=round(self._elapsed, 2),
            level=self._level,
            alert_active=self._alert_latched,
            reason="监测不可用，不能判定为安全",
            fault_kind=self._fault_kind,
            fault_detail=tick.fault_detail,
            state_since=self._state_since,
            away_since=self._away_since,
            flame_confidence=tick.flame_confidence,
        )
