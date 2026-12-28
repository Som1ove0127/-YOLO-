"""Small, privacy-conscious CSV event log for monitor state changes."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from .risk import RiskResult

UNAVAILABLE_STATES = frozenset({"unknown", "fault", "init"})


class EventLogger:
    """Append alert and camera-availability transitions without storing frames."""

    FIELDS = ("timestamp_utc", "event", "state", "elapsed_seconds", "details")

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = Lock()
        self._camera_available: bool | None = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists() or self.path.stat().st_size == 0:
            with self.path.open("w", newline="", encoding="utf-8") as stream:
                csv.DictWriter(stream, fieldnames=self.FIELDS).writeheader()

    def record(self, result: RiskResult) -> None:
        """Record only noteworthy transitions to avoid one row per video frame."""
        events: list[tuple[str, str]] = []
        available = str(result.state.value) not in UNAVAILABLE_STATES
        if self._camera_available is not None and available != self._camera_available:
            events.append(("camera_restored" if available else "camera_unavailable", ""))
        self._camera_available = available
        if result.alert_triggered:
            events.append(("alert_triggered", "unattended flame timeout reached"))
        if result.alert_cleared:
            events.append(("alert_cleared", "valid observation showed flame absent or person present"))
        for event, details in events:
            self._append(event, result.state.value, result.elapsed_seconds, details)

    def _append(self, event: str, state: str, elapsed: float, details: str) -> None:
        row = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "event": event,
            "state": state,
            "elapsed_seconds": f"{elapsed:.1f}",
            "details": details,
        }
        with self._lock, self.path.open("a", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=self.FIELDS).writerow(row)


def sound_alert() -> None:
    """Emit a short local audible cue, with a terminal fallback off Windows."""
    try:
        import winsound

        winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
    except (ImportError, RuntimeError):
        print("\a", end="", flush=True)
