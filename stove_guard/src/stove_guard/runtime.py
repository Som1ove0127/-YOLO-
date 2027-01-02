"""State owned by a camera and read-only projections for API consumers."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import threading
from typing import Any, Callable

from .evaluator import EpisodeRecorder
from .interfaces import Detector, FrameSource
from .sources import LatestFrame
from .state_machine import RiskStateMachine, Thresholds
from .temporal import TemporalFilter

DEMO_FPS = 15.0
# Seconds of unattended flame, measured on the simulation timeline.
SIMULATION_LIMITS = Thresholds(8, 16, 24)

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class CameraRuntime:
    camera_id: str
    name: str
    row: dict[str, Any]
    source: FrameSource | None = None
    detector: Detector | None = None
    temporal: TemporalFilter | None = None
    machine: RiskStateMachine | None = None
    recorder: EpisodeRecorder | None = None
    thread: threading.Thread | None = None
    stop: threading.Event = field(default_factory=threading.Event)
    latest: dict[str, Any] = field(default_factory=dict)
    preview: LatestFrame = field(default_factory=LatestFrame)
    error: str = ""
    started_at: float = 0.0
    frames: int = 0
    last_frame_ts: float = 0.0
    heartbeat: float = 0.0
    watchdog: threading.Thread | None = None
    startup_aborted: bool = False
    replay: bool = False
    compressed: bool = False
    start_seconds: float = 0.0
    reconnects: int = 0
    replay_lock: Any = field(default_factory=threading.RLock)
    replay_summary: dict[str, Any] = field(default_factory=dict)

    def is_running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()


def monitor_status(runtimes: list[CameraRuntime], configured: dict[str, Any], *,
                   stopped: bool, stopping: bool, compressed: bool,
                   clock: Callable[[], float]) -> dict[str, Any]:
    cameras = []
    for runtime in runtimes:
        detector = runtime.detector
        cameras.append(
            {
                **runtime.latest,
                "camera_id": runtime.camera_id,
                "name": runtime.name,
                "running": runtime.is_running(),
                "frames": runtime.frames,
                "thresholds": runtime.machine.thresholds.as_dict() if runtime.machine else {},
                "replay": runtime.replay, "reconnects": runtime.reconnects,
                "preview_ts": runtime.preview.get()[1],
                "error": runtime.error,
                "source": runtime.row.get("source"),
                "kitchen": runtime.row.get("kitchen"),
                "location": runtime.row.get("location"),
                "detector": detector.status() if detector else {},
            }
        )
        recorder = runtime.recorder
        outage_since = recorder.outage_since if recorder else None
        if outage_since is not None and not runtime.replay:
            view = cameras[-1]
            view.update(state="fault", state_label="监测不可用", decision="", flame=None, person=None, pot=None,
                        boxes=[], frame_flame=None, frame_person=None,
                        flame_confidence=None, person_confidence=None, pot_confidence=None,
                        outage_since=outage_since,
                        outage_seconds=max(0, int(clock() - outage_since)),
                        outage_alert=recorder.outage_warned,
                        fault_detail=view.get("fault_detail") or "等待视频源恢复")
    monitor_state = "stopping" if stopping else "stopped" if stopped else "running"
    replay = next((r for r in runtimes if r.replay), None)
    replay_state = "stopped"
    if replay:
        if replay.stop.is_set():
            replay_state = "stopping"
        elif replay.latest.get("playback_ended"):
            replay_state = "ended"
        elif replay.latest.get("state") == "fault" and not replay.is_running():
            replay_state = "fault"
        else:
            replay_state = "paused" if replay.latest.get("playback_paused") else "running"
    analysis = configured.copy()
    if replay and replay.machine:
        limits = replay.machine.thresholds
        analysis.update(notice_seconds=limits.notice_seconds, warning_seconds=limits.warning_seconds,
                        emergency_seconds=limits.emergency_seconds)
        if compressed:
            analysis.update(preview_fps=DEMO_FPS, inference_fps=DEMO_FPS)
    return {"cameras": cameras, "settings": analysis if stopped and replay else configured,
            "monitor_settings": configured, "replay_settings": analysis, "server_time": _now_iso(),
            "monitor": {"state": monitor_state, "enabled": not stopped, "replay_state": replay_state,
                        "mode": "replay" if replay else "monitor",
                        "camera_id": replay.camera_id if replay else None, "compressed": compressed}}
