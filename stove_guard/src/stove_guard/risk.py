"""Conservative temporal logic for unattended-flame warning decisions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

from .scene import SceneObservation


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


class UnattendedFlameMonitor:
    """Warn after flame remains visible in-zone while no person is nearby.

    This monitor does not infer that a pot is dry. A camera failure is reported
    as unknown and never creates a new alert. An already active alert stays
    latched through camera failures until a valid frame shows the flame absent
    or a person present.
    """

    def __init__(self, unattended_seconds: float) -> None:
        if not math.isfinite(unattended_seconds) or unattended_seconds <= 0:
            raise ValueError("unattended_seconds must be greater than zero")
        self.unattended_seconds = float(unattended_seconds)
        self._candidate_since: float | None = None
        self._last_time: float | None = None
        self._alert_active = False

    def update(self, observation: SceneObservation, now: float) -> RiskResult:
        if not math.isfinite(now) or now < 0:
            raise ValueError("now must be non-negative")
        if self._last_time is not None and now < self._last_time:
            raise ValueError("now must be monotonic")
        self._last_time = now

        if not observation.valid:
            self._candidate_since = None
            return RiskResult(RiskState.UNKNOWN, 0.0, self._alert_active)

        if not observation.flame_present:
            return self._clear(RiskState.SAFE)

        if observation.person_present:
            return self._clear(RiskState.ATTENDED)

        if self._candidate_since is None:
            self._candidate_since = now
        elapsed = max(0.0, now - self._candidate_since)
        if elapsed >= self.unattended_seconds:
            triggered = not self._alert_active
            self._alert_active = True
            return RiskResult(RiskState.ALERT, elapsed, True, alert_triggered=triggered)

        return RiskResult(RiskState.UNATTENDED, elapsed, self._alert_active)

    def _clear(self, state: RiskState) -> RiskResult:
        cleared = self._alert_active
        self._candidate_since = None
        self._alert_active = False
        return RiskResult(state, 0.0, False, alert_cleared=cleared)
