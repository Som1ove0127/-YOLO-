"""Turn the risk stream into database events (one event per unattended episode).

The recorder owns the event lifecycle: create on the first graded alert, escalate
and repeat while it persists, close when a valid observation clears it, and never
close on a fault.  Notifications are delegated to a callback so this module stays
testable without sound or network.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import json
import logging
import uuid
import threading
import time
from typing import Any, Callable

from .alerts import AlertPayload, suppression_reason
from .state_machine import RiskResult, RiskState, RiskStateMachine, WarningLevel, parse_level
from .interfaces import EpisodeStore
from .temporal import Observation

LEVEL_BY_WARNING = {
    WarningLevel.NOTICE: "notice",
    WarningLevel.WARNING: "warning",
    WarningLevel.EMERGENCY: "emergency",
    WarningLevel.NONE: "none",
}


@dataclass(frozen=True)
class EpisodePolicy:
    repeat_seconds: float = 300.0
    snapshot_dir: Path | None = None
    rule_version: str = "v1"
    model_version: str = "unversioned"
    zone_version: str = "v1"
    source_kind: str = "unknown"

    def with_snapshot_dir(self, path: Path) -> "EpisodePolicy":
        return EpisodePolicy(
            repeat_seconds=self.repeat_seconds,
            snapshot_dir=Path(path),
            rule_version=self.rule_version,
            model_version=self.model_version,
            zone_version=self.zone_version,
            source_kind=self.source_kind,
        )


def _wall_iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds")


class EpisodeRecorder:
    """One recorder per camera; not thread-safe by itself (owned by the worker)."""

    def __init__(
        self,
        storage: EpisodeStore,
        camera_id: str,
        camera_name: str,
        policy: EpisodePolicy | None = None,
        on_alert: Callable[[AlertPayload], None] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.storage = storage
        self.camera_id = camera_id
        self.camera_name = camera_name
        self.policy = policy or EpisodePolicy()
        self.on_alert = on_alert
        self.clock = clock
        self.event_id: int | None = None
        self.current_level = "none"
        self._last_notify = 0.0
        self._last_fault = ""
        self._lock = threading.Lock()
        self._elapsed = 0.0
        self._checkpoint = 0.0
        self._episode_start = None
        self._saved_at: float | None = None
        self.outage_since: float | None = None
        self.outage_warned = False

    # ------------------------------------------------------------------ lifecycle
    def recover(self) -> int:
        """Close events left open by a crash/restart; returns how many were closed."""
        return self.storage.close_orphan_events(reason="restart")

    def resume_live(self, machine: RiskStateMachine) -> bool:
        if self.policy.source_kind != "live":
            return False
        saved = self.storage.live_checkpoint(self.camera_id)
        if not saved:
            return False
        self.event_id = saved["event_id"]
        level = parse_level(saved["current_level"])
        self.current_level = level.value
        self._elapsed = self._checkpoint = max(saved["elapsed"], saved["observed_seconds"] or 0)
        self._episode_start = saved["started"]
        self._saved_at = saved["saved"]
        self._last_notify = saved["last_notify"]
        self.outage_since = saved["outage_since"] if saved["outage_since"] is not None else saved["saved"]
        self.outage_warned = bool(saved["warned"])
        machine.resume(self._elapsed, level, self.clock())
        return True

    def _persist(self, now: float) -> None:
        if self._episode_start is None:
            if self._saved_at is not None:
                self.storage.clear_live_checkpoint(self.camera_id)
                self._saved_at = None
            return
        self.storage.save_live(self.camera_id, self._episode_start, now, self._elapsed,
                               self.event_id, self._last_notify, self.outage_since, self.outage_warned)
        self._saved_at = now

    def begin_outage(self, now: float) -> None:
        with self._lock:
            if self.outage_since is None:
                self.outage_since = now
                self._persist(now)

    def check_outage(self, now: float, delay: float) -> None:
        """One separate fault reminder per interruption, without changing risk level."""
        with self._lock:
            if (self.outage_since is None or self.outage_warned or self._episode_start is None
                    or now - self.outage_since < delay):
                return
            if self.event_id and suppression_reason(self.storage.get_event(self.event_id), now):
                return
            detail = (f"监测中断 {int(now-self.outage_since)} 秒，离人用火风险未解除，"
                      f"中断前已观测 {self._elapsed:.1f} 秒，请立即核查现场")
            if self.event_id:
                self.storage.add_event_action(self.event_id, action="outage_alert", detail=detail)
            self.storage.record_health(self.camera_id, "fault:outage_alert", detail)
            if self.on_alert:
                self.on_alert(AlertPayload(self.event_id or 0, self.camera_id, self.camera_name,
                                           "emergency", "fault", self._elapsed, detail, _wall_iso(now),
                                           outage_since=self.outage_since))
            self.outage_warned = True
            self._persist(now)

    def apply(
        self,
        result: RiskResult,
        observation: Observation,
        frame_jpeg: bytes | None = None,
        now: float | None = None,
        *, clock_rate: float = 1.0,
    ) -> dict[str, Any]:
        now = self.clock() if now is None else now
        with self._lock:
            effects = self._apply(result, observation, frame_jpeg, now, clock_rate)
            if self.policy.source_kind == "live" and not observation.simulated:
                previous = self.outage_since
                if result.state is RiskState.FAULT:
                    if previous is None:
                        self.outage_since = now
                elif not result.clearance_pending:
                    if previous is not None and self.event_id:
                        self.storage.add_event_action(self.event_id, action="stream_restored",
                            detail=f"连续健康画面已确认，中断 {max(0, now-previous):.1f} 秒未计入离人时长")
                    self.outage_since = None
                    self.outage_warned = False
                if (self._saved_at is None or self._episode_start is None or previous != self.outage_since
                        or effects["action"] != "none"
                        or (result.state is not RiskState.FAULT and now - self._saved_at >= 1)):
                    self._persist(now)
            return effects

    def _apply(self, result: RiskResult, observation: Observation, frame_jpeg: bytes | None, now: float, clock_rate: float) -> dict[str, Any]:
        effects: dict[str, Any] = {"event_id": self.event_id, "action": "none"}
        level = LEVEL_BY_WARNING.get(result.level, "none")

        if result.state is not RiskState.FAULT:
            self._last_fault = ""
        # Wall timestamps locate a session in history. The state machine alone
        # decides how much unattended time counts, including pauses and faults.
        if not result.clearance_pending and result.state in (RiskState.AWAY_TIMER, RiskState.RISK_ALERT):
            if self._episode_start is None:
                self._episode_start = now - result.elapsed_seconds / clock_rate
            self._elapsed = max(self._elapsed, result.elapsed_seconds)
        elif result.state == RiskState.MONITORING and self.event_id is None:
            self._reset_clock()
        if result.clearance_pending:
            return effects

        if result.alert_triggered and self.event_id is None:
            snapshot = self._save_snapshot(frame_jpeg, now) if frame_jpeg else ""
            started = self._episode_start if self._episode_start is not None else now
            event_id = self.storage.open_event(
                camera_id=self.camera_id,
                started_at=_wall_iso(started),
                rule_version=self.policy.rule_version,
                model_version=self.policy.model_version,
                zone_version=self.policy.zone_version,
                snapshot_path=snapshot,
                source_kind="demo" if observation.simulated else self.policy.source_kind,
                camera_name=self.camera_name,
                observed_seconds=self._elapsed,
                triggered_at=_wall_iso(now),
                level=level,
                confidence=result.flame_confidence or 0.0,
            )
            self.event_id = event_id
            self._checkpoint = self._elapsed
            self.current_level = level
            if frame_jpeg:
                self._record_frame(level, snapshot, now)
            self._last_notify = now
            effects.update({"event_id": event_id, "action": "opened", "level": level})
            self._notify(result, now, repeat=0)
            return effects

        if self.event_id is None:
            if result.state is RiskState.FAULT and result.fault_kind != self._last_fault:
                self._last_fault = result.fault_kind
                effects["action"] = "fault"
            return effects

        if result.state is RiskState.FAULT:
            # The event stays open (an unusable stream cannot clear an alert), but
            # the outage itself is appended to the handling timeline.
            if result.fault_kind != self._last_fault:
                self._last_fault = result.fault_kind
                self.storage.add_event_action(
                    self.event_id,
                    action="fault",
                    detail=f"{result.fault_kind}: {result.fault_detail}",
                )
                effects["action"] = "fault"
            return effects

        if result.alert_cleared:
            effects.update({"event_id": self.event_id, "action": "cleared", "level": self.current_level,
                            "elapsed_seconds": self._elapsed})
            if frame_jpeg and observation.valid:
                self._record_frame("cleared", self._save_snapshot(frame_jpeg, now), now)
            self._finish(now, f"cleared: {result.reason}")
            return effects

        if result.state is RiskState.RISK_ALERT and result.level is not WarningLevel.NONE:
            changed = level != self.current_level
            if changed or self._elapsed - self._checkpoint >= 1.0:
                self.storage.checkpoint_event(self.event_id, self._elapsed)
                self._checkpoint = self._elapsed
            event = self.storage.get_event(self.event_id)
            if changed:
                self.storage.escalate_event(self.event_id, level=level, confidence=result.flame_confidence or 0.0)
                self.current_level = level
                effects.update({"action": "escalated", "level": level, "escalated": True})
                if frame_jpeg and observation.valid:
                    self._record_frame(level, self._save_snapshot(frame_jpeg, now), now)
            if suppression_reason(event, now):
                return effects
            if event and event.get("exempt_until") and self.storage.consume_expired_exemption(
                self.event_id, datetime.fromtimestamp(now, timezone.utc)
            ):
                self.storage.bump_repeat(self.event_id)
                repeat = int(event.get("repeat_count") or 0) + 1
                self._last_notify = now
                effects.update({"action": "exemption_expired", "level": level, "repeat": repeat})
                self._notify(result, now, repeat=repeat)
                return effects
            if changed:
                self._last_notify = now
                self._notify(result, now, repeat=int(event.get("repeat_count") or 0))
                return effects
            if now - self._last_notify >= self.policy.repeat_seconds:
                event = self.storage.get_event(self.event_id)
                if event and not suppression_reason(event, now):
                    self.storage.bump_repeat(self.event_id)
                    self._last_notify = now
                    repeat = int(event.get("repeat_count") or 0) + 1
                    effects.update({"action": "repeated", "level": level, "repeat": repeat})
                    self._notify(result, now, repeat=repeat)
                    return effects
        return effects

    def _reset_clock(self) -> None:
        self._episode_start = None
        self._elapsed = self._checkpoint = 0.0

    def _finish(self, now: float, reason: str, **action: str) -> None:
        if self.event_id is not None:
            self.storage.close_event(self.event_id, ended_at=_wall_iso(now), end_reason=reason,
                                     observed_seconds=self._elapsed if self._episode_start is not None else None,
                                     **action)
        self.event_id = None
        self.current_level = "none"
        self._reset_clock()

    def stop_observing(self, reason: str, *, action: str, detail: str, user: str = "") -> None:
        """End an observation without claiming the actual risk has cleared."""
        with self._lock:
            self._finish(self.clock(), reason, action=action, detail=detail, user=user)
            if self.policy.source_kind == "live":
                self._persist(self.clock())

    def _notify(self, result: RiskResult, now: float, repeat: int) -> None:
        if self.on_alert is None or suppression_reason(self.storage.get_event(int(self.event_id or 0)), now):
            return
        payload = AlertPayload(
            event_id=int(self.event_id or 0),
            camera_id=self.camera_id,
            camera_name=self.camera_name,
            level=LEVEL_BY_WARNING.get(result.level, "notice"),
            state=result.state.value,
            elapsed_seconds=result.elapsed_seconds,
            reason=result.reason,
            triggered_at=_wall_iso(now),
            repeat=repeat,
        )
        try:
            self.on_alert(payload)
        except Exception:  # noqa: BLE001 - a notification failure must not stop monitoring
            pass

    def _record_frame(self, stage: str, relative: str, now: float) -> None:
        """Link the frame to this incident only. A full disk must not delay a notification."""
        if self.policy.snapshot_dir is None or self.event_id is None:
            return
        try:
            if relative:
                data = {"stage": stage, "path": relative, "at": _wall_iso(now),
                        "elapsed": round(self._elapsed, 2)}
                self.storage.add_event_action(self.event_id, action="keyframe", detail=json.dumps(data))
            else:
                self.storage.add_event_action(self.event_id, action="snapshot_failed",
                                              detail="截图写入失败，请检查存储目录和剩余空间")
        except Exception:
            logging.exception("无法登记事件 %s 的关键帧", self.event_id)

    def _save_snapshot(self, jpeg: bytes, now: float) -> str:
        base = self.policy.snapshot_dir
        if base is None:
            return ""
        stamp = datetime.fromtimestamp(now)
        folder = base / f"{stamp:%Y}" / f"{stamp:%m}" / f"{stamp:%d}"
        name = f"{int(now * 1000)}_{uuid.uuid4().hex}.jpg"
        path = folder / name
        try:
            folder.mkdir(parents=True, exist_ok=True)
            path.write_bytes(jpeg)
        except OSError:
            return ""
        return path.relative_to(base).as_posix()

    # ------------------------------------------------------------------- acking
    def exempt(self, event_id: int, user: str, minutes: int = 30) -> dict[str, Any]:
        with self._lock:
            return self.storage.exempt_event(event_id, user=user, minutes=minutes,
                                            now=datetime.fromtimestamp(self.clock(), timezone.utc))

    def acknowledge(self, event_id: int, user: str, note: str = "", quiet_minutes: float = 0.0) -> dict[str, Any] | None:
        with self._lock:
            previous = self.storage.get_event(event_id)
            event = self.storage.ack_event(event_id, user=user, note=note, quiet_seconds=int(quiet_minutes * 60))
            if event and event_id == self.event_id and previous and not previous.get("acked_at"):
                self._last_notify = 0.0
            return event


def snapshot_path(storage_root: Path, relative: str) -> Path | None:
    if not relative:
        return None
    candidate = (storage_root / relative).resolve()
    try:
        candidate.relative_to(storage_root.resolve())
    except ValueError:
        return None
    return candidate
