"""Legacy single-zone monitor kept for the CSV logger and older callers.

The canonical implementation is :mod:`stove_guard.state_machine`.  This module
adapts ``SceneObservation`` to a ``Tick`` and renames the five states back to the
historical names (SAFE/ATTENDED/UNATTENDED/ALERT/UNKNOWN) so existing scripts and
the CSV event log keep working unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

from .scene import SceneObservation
from .state_machine import RiskResult as MachineResult
from .state_machine import RiskState as MachineState
from .state_machine import RiskStateMachine, Thresholds, Tick


class RiskState(str, Enum):
    UNKNOWN = "unknown"
    SAFE = "safe"
    ATTENDED = "attended"
    UNATTENDED = "unattended"
    ALERT = "alert"


@dataclass(frozen=True)
class RiskResult:
    state: RiskState
    elapsed_seconds: float
    alert_active: bool
    alert_triggered: bool = False
    alert_cleared: bool = False


def _legacy_state(result: MachineResult, observation: SceneObservation) -> RiskState:
    if result.state is MachineState.FAULT:
        return RiskState.UNKNOWN
    if result.state is MachineState.RISK_ALERT:
        return RiskState.ALERT
    if result.state is MachineState.AWAY_TIMER:
        return RiskState.UNATTENDED
    if not observation.valid:
        return RiskState.UNKNOWN
    if observation.flame_present and observation.person_present:
        return RiskState.ATTENDED
    if observation.person_present and not observation.flame_present:
        return RiskState.SAFE
    return RiskState.SAFE


class UnattendedFlameMonitor:
    """Deprecated: use :class:`stove_guard.state_machine.RiskStateMachine`."""

    def __init__(self, unattended_seconds: float) -> None:
        self._validate(unattended_seconds)
        self.unattended_seconds = float(unattended_seconds)
        self._machine = RiskStateMachine(
            Thresholds(
                notice_seconds=self.unattended_seconds,
                warning_seconds=max(self.unattended_seconds, self.unattended_seconds * 2),
                emergency_seconds=max(self.unattended_seconds, self.unattended_seconds * 4),
                recovery_healthy_seconds=0.0,
            )
        )
        self._last: RiskResult | None = None

    @staticmethod
    def _validate(seconds: object) -> None:
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
            raise ValueError("提醒时限必须是数字")
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("提醒时限必须是大于 0 的有限秒数")

    def update(self, observation: SceneObservation, now: float) -> RiskResult:
        tick = Tick(
            ts=now,
            flame=bool(observation.valid and observation.flame_present),
            person=bool(observation.valid and observation.person_present),
            healthy=bool(observation.valid),
            fault_kind="" if observation.valid else "no_frame",
            fault_detail="" if observation.valid else "无法获得有效画面",
        )
        machine_result = self._machine.update(tick)
        state = _legacy_state(machine_result, observation)
        result = RiskResult(
            state=state,
            elapsed_seconds=machine_result.elapsed_seconds,
            alert_active=machine_result.alert_active,
            alert_triggered=machine_result.alert_triggered,
            alert_cleared=machine_result.alert_cleared,
        )
        self._last = result
        return result

    def machine_state(self) -> dict[str, object]:
        """Latest machine-level snapshot (state/level/latch) for dashboards."""
        return self._machine.snapshot()
