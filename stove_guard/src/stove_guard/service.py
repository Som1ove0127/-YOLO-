"""Runtime orchestration: one worker thread per enabled camera.

Each worker loop is deliberately small and defensive: read → health/de-bounce →
state machine → episode recorder → cache for the UI.  Any exception inside a
worker is turned into an explicit ``fault`` observation, never into silence.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
import math
import logging
import gc
import sys
import threading
import time
from typing import Any, Iterable

import numpy as np

from .detector import DetectorConfig, StoveDetector, Zone, zones_from_camera
from .evaluator import EpisodePolicy, EpisodeRecorder
from .health import HealthConfig
from .notifier import AlertPayload, Notifier
from .profiles import FUSIONS, FUSION_LABELS, FUSION_THRESHOLDS, installed_fusions, replay_models
from .profiles import FLAME, HD_REPLAY_MODELS, IMAGE_BURNER, IMAGE_ORIENTED, IMAGE_OVERLAP, IMAGE_WARM, IMAGE_SECONDARY, IMAGE_TRIAL, POT, U2_RECOVER, default_cookware, default_flame, model_key, r18s_input_size
from .sources import FrameSource, LatestFrame, source_from_spec
from .state_machine import RiskResult, RiskState, RiskStateMachine, Thresholds, Tick, WarningLevel
from .storage import Storage, source_kind
from .temporal import Observation, TemporalConfig, TemporalFilter, overlay

DEMO_FPS = 15.0
# Seconds of unattended flame, measured on the simulation timeline.
SIMULATION_LIMITS = Thresholds(8, 16, 24)

SETTING_DEFAULTS: dict[str, Any] = {
    "notice_seconds": 60.0,
    "warning_seconds": 120.0,
    "emergency_seconds": 240.0,
    "recovery_healthy_seconds": 3.0,
    "flame_confidence": 0.45,
    "person_confidence": 0.40,
    "cookware_confidence": 0.35,
    "sound_volume": 60,
    "replay_voice": False,
    "repeat_seconds": 300.0,
    "quiet_minutes": 10.0,
    "retention_days": 30,
    "inference_fps": 5.0,
    "preview_fps": 5.0,
    "weights_path": "",
    "cookware_weights_path": "",
    "coco_model": "models/pretrained/yolo11n.pt",
    "device": "cpu",
    "imgsz": 640,
    "low_light": False,
    "stove_zoom": False,
    "flame_heuristic": True,
    "rule_version": "rules-v1",
    "model_version": "yolo11n-coco+heuristic-flame",
    "zone_version": "zones-v1",
}

SETTING_LABELS = {
    "notice_seconds": "轻提示时长（秒）",
    "warning_seconds": "警示时长（秒）",
    "emergency_seconds": "紧急时长（秒）",
    "recovery_healthy_seconds": "故障恢复确认时长（秒）",
    "flame_confidence": "火焰置信度阈值",
    "person_confidence": "人体置信度阈值",
    "cookware_confidence": "锅具置信度阈值",
    "sound_volume": "语音与备用蜂鸣音量（0-100）",
    "repeat_seconds": "重复提醒间隔（秒）",
    "quiet_minutes": "确认后静默时长（分钟）",
    "retention_days": "截图与健康日志保留天数",
    "inference_fps": "推理帧率",
    "preview_fps": "预览帧率",
    "weights_path": "自定义权重路径（可选）",
    "cookware_weights_path": "锅具模型路径（留空自动发现本地训练权重）",
    "coco_model": "COCO 人体模型路径",
    "device": "推理设备（cpu/0）",
    "imgsz": "推理分辨率",
    "low_light": "低照度火焰增强",
    "stove_zoom": "灶台局部复查",
    "flame_heuristic": "无火焰权重时启用颜色先验",
    "rule_version": "规则版本号",
    "model_version": "模型版本号",
    "zone_version": "区域版本号",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class CameraRuntime:
    camera_id: str
    name: str
    row: dict[str, Any]
    source: FrameSource | None = None
    detector: StoveDetector | None = None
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
    reconnects: int = 0
    replay_lock: Any = field(default_factory=threading.RLock)
    replay_summary: dict[str, Any] = field(default_factory=dict)

    def is_running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()


class MonitorService:
    """Owns camera workers, live preview, settings application and acknowledge."""

    def __init__(
        self,
        storage: Storage,
        notifier: Notifier,
        root: Path | str,
        clock: Any = time.time,
        sound: bool = True,
    ) -> None:
        self.storage = storage
        self.notifier = notifier
        self.root = Path(root).resolve()
        self.clock = clock
        self.sound = sound
        self.snapshot_root = self.root / "snapshots"
        self.snapshot_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._lifecycle_lock = threading.RLock()
        self._runtimes: dict[str, CameraRuntime] = {}
        self._stopped = True
        self._pausing = False
        self._closing = threading.Event()
        self._reaper: threading.Thread | None = None
        self._pending_stop = ()
        self._replay_compressed = False
        self._replay_camera_id: str | None = None
        self._replay_thresholds: Thresholds | None = None
        self._replay_start_seconds = 0.0
        self._settings = self.load_settings()
        self._last_retention = 0.0
        self._image_lock = threading.Lock()
        self._image_detector: StoveDetector | None = None
        self._image_config: DetectorConfig | None = None

    # ----------------------------------------------------------------- settings
    def load_settings(self) -> dict[str, Any]:
        stored = self.storage.get_settings()
        merged = dict(SETTING_DEFAULTS)
        merged.update(stored)
        return merged

    @property
    def settings(self) -> dict[str, Any]:
        return dict(self._settings)

    def thresholds(self) -> Thresholds:
        s = self._settings
        return Thresholds(
            notice_seconds=float(s["notice_seconds"]),
            warning_seconds=float(s["warning_seconds"]),
            emergency_seconds=float(s["emergency_seconds"]),
            recovery_healthy_seconds=float(s["recovery_healthy_seconds"]),
        )

    def monitor_limits(self, source: Any) -> Thresholds:
        if source_kind(source) == "demo":
            return SIMULATION_LIMITS
        return self.thresholds()

    def select_models(self, changes):
        with self._lifecycle_lock:
            if not self._stopped or self._pausing or any(r.is_running() for r in self._runtimes.values()):
                raise ValueError("请先停止监测或回放再切换模型")
            if not self._image_lock.acquire(blocking=False):
                raise ValueError("图片检测中，请稍后再切换")
            try:
                self.update_settings(changes)
                self._image_detector = None
                self._image_config = None
            finally:
                self._image_lock.release()

    def update_settings(self, changes: dict[str, Any]) -> dict[str, Any]:
        with self._lifecycle_lock:
            validated = validate_settings(changes)
            merged = {**self._settings, **validated}
            Thresholds(*(float(merged[name + "_seconds"]) for name in ("notice", "warning", "emergency")))
            changed = {k for k, v in validated.items() if self._settings.get(k) != v}
            model_keys = {"weights_path", "cookware_weights_path", "coco_model", "device", "imgsz", "low_light", "stove_zoom"}
            if changed & model_keys and any(r.is_running() for r in self._runtimes.values()):
                raise ValueError("请先停止监测和回放再切换推理设备或模型，避免中断正在记录的事件")
            self.storage.set_settings(validated)
            self._settings = self.load_settings()
            for runtime in self._runtimes.values():
                if runtime.replay:
                    continue  # A segment keeps its original thresholds and detector configuration.
                if runtime.machine is not None:
                    runtime.machine.thresholds = self.monitor_limits(runtime.row["source"])
                if runtime.recorder is not None:
                    runtime.recorder.policy = replace(runtime.recorder.policy, repeat_seconds=float(self._settings["repeat_seconds"]))
                detector = runtime.detector
                if detector is not None:
                    detector.config = self._detector_config(runtime.row)
            if changed & model_keys:
                self.reload_cameras(force=True)
            return self.settings

    # ---------------------------------------------------------------- lifecycle
    def prepare_console(self, autostart: bool = False) -> None:
        self.storage.prepare_restart("console_started" if autostart else "console_started_standby")
        if autostart:
            self.start()

    @staticmethod
    def _stopping_workers(workers: Iterable[CameraRuntime]) -> bool:
        return any(not r.replay and (r.is_running() or (r.watchdog and r.watchdog.is_alive()))
                   for r in workers)

    def _stopping(self) -> bool:
        with self._lock:
            return self._pausing or (self._stopped and self._stopping_workers(self._runtimes.values()))

    def start(self) -> None:
        with self._lifecycle_lock:
            if not self._stopped:
                return
            if self._stopping():
                raise RuntimeError("上次监测仍在停止中，请稍后重试")
            previous = self._runtimes.get(self._replay_camera_id)
            if previous and previous.latest.get("playback_ended") and previous.row.get("enabled"):
                self._drop_replay("")
            self._stopped = False
            try:
                self.reload_cameras()
            except BaseException:
                self._stopped = True
                workers = [r for r in self._runtimes.values() if not r.replay]
                for runtime in workers:
                    runtime.startup_aborted = True
                    runtime.stop.set()
                try:
                    self.pause_monitor()
                except Exception:
                    logging.getLogger(__name__).exception("等待启动回滚完成")
                raise

    def start_replay(self, camera_id: int, *, compressed: bool, user: str = "",
                     thresholds: Thresholds | None = None, start_seconds: float = 0) -> None:
        """Replace only the analysis segment. Never signal another camera's worker."""
        with self._lifecycle_lock:
            row = self.storage.get_camera(camera_id)
            if not row or not str(row.get("source", "")).startswith(("file:", "fileonce:", "synthetic")):
                raise ValueError("请选择登记的本地视频或明确标注的仿真源")
            if source_kind(row["source"]) == "video":
                choice = self.storage.get_setting(f"replay_flame_{row['id']}", "global")
                if choice not in replay_models(Path(__file__).resolve().parents[2]):
                    raise ValueError("本视频指定的模型不可用，请在视频库重新选择火焰模型")
                if choice != "global":
                    row["weights"] = "@" + choice if choice in FUSIONS else FLAME[choice]
            if not math.isfinite(start_seconds) or start_seconds < 0:
                raise ValueError("跳转时间无效")
            if self._stopping():
                raise RuntimeError("监测正在停止，请稍后重试")
            key = str(camera_id)
            old = self._runtimes.get(key)
            if old and not old.replay and source_kind(old.row.get("source")) == "live":
                raise RuntimeError("该编号正在实时监测，请检查设备设置")
            previous = self._replay_camera_id
            self._drop_replay(user)
            # A registered simulation/file has a single preview and event identity.
            # Reserve that ID for playback, never run two recorders for the same ID.
            if key in self._runtimes:
                self._retire([self._runtimes[key]], user)
            if source_kind(row.get("source")) == "demo":
                row["source"] = {"kind": "synthetic", "speed": 1.0, "loop": False}
            self._replay_camera_id = key
            self._replay_compressed = compressed
            self._replay_thresholds = thresholds or (SIMULATION_LIMITS if compressed else self.thresholds())
            self._replay_start_seconds = start_seconds
            try:
                self._launch(row)
            except Exception:
                self._drop_replay(user)
                self._restore_registered(previous)
                self._restore_registered(key)
                raise
            self._restore_registered(previous)
            self.storage.log("defense_replay", f"{user} 启动独立回放 {camera_id}，压缩计时={compressed}")

    def seek_replay(self, camera_id: int, seconds: float, user: str) -> None:
        with self._lifecycle_lock:
            if self._replay_camera_id != str(camera_id):
                raise ValueError("回放素材已切换，请刷新页面")
            self.start_replay(camera_id, compressed=self._replay_compressed, thresholds=self._replay_thresholds,
                              start_seconds=seconds, user=user)

    def control_replay(self, *, paused: bool | None = None, speed: float | None = None) -> None:
        with self._lifecycle_lock:
            runtime = self._runtimes.get(self._replay_camera_id or "")
            if not runtime or not runtime.is_running() or runtime.source is None or runtime.source.kind != "file":
                raise ValueError("请先启动本地视频，模拟流程不支持播放器控制")
            with runtime.replay_lock:
                source = runtime.source
                if source is None or source.ended:
                    raise ValueError("回放已经结束")
                source.control(paused=paused, speed=speed)
                runtime.latest["playback_paused"] = source.paused
                runtime.latest["source_meta"] = {"source": "file", **source.status()}

    @staticmethod
    def _release_idle_memory() -> None:
        # Do not import or initialise CUDA in a CPU-only or idle console.
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            gc.collect()
            torch.cuda.empty_cache()

    def _retire(self, runtimes: list[CameraRuntime], user: str = "") -> None:
        # Signal every worker first. The worker owns its capture until read() returns.
        for runtime in runtimes:
            runtime.stop.set()
        for runtime in runtimes:
            self._stop_runtime(runtime)
        pending = False
        for runtime in runtimes:
            if runtime.is_running() or (runtime.watchdog and runtime.watchdog.is_alive()):
                pending = True
                continue
            if runtime.startup_aborted:
                # A failed launch isn't an operator's decision to end a live incident.
                with self._lock:
                    self._runtimes.pop(runtime.camera_id, None)
                continue
            detail = ("停止回放，结束本段观察" if runtime.replay else "停止监测，重新启动后重新计时") + "，未证明现场风险解除"
            if runtime.recorder:
                runtime.recorder.stop_observing("monitor_stopped", action="monitor_stop", user=user, detail=detail)
            # Also retire a persisted event if its recorder did not survive.
            for event in self.storage.query("SELECT id FROM events WHERE camera_id=? AND ended_at IS NULL",
                                            (runtime.camera_id,)):
                self.storage.close_event(event["id"], ended_at=_now_iso(), end_reason="monitor_stopped",
                                         action="monitor_stop", user=user, detail=detail)
            with self._lock:
                self._runtimes.pop(runtime.camera_id, None)
        if pending:
            raise RuntimeError("正在等待视频源或推理任务退出，退出后将自动完成停止")

    def _drop_replay(self, user: str) -> None:
        runtime = self._runtimes.get(self._replay_camera_id)
        if runtime and runtime.replay:
            self._retire([runtime], user)
        self._replay_camera_id = None
        self._replay_compressed = False
        self._replay_thresholds = None
        self._replay_start_seconds = 0.0

    def _restore_registered(self, key: str | None) -> None:
        if self._stopped or not key or key in self._runtimes:
            return
        row = self.storage.get_camera(int(key))
        if row and row.get("enabled") and source_kind(row["source"]) in {"demo", "video"}:
            self._launch(row)

    def stop_replay(self, user: str = "") -> None:
        with self._lifecycle_lock:
            previous = self._replay_camera_id
            self._drop_replay(user)
            self._restore_registered(previous)
            if self._stopped:
                self._release_idle_memory()

    def _finish_pending_stop(self, pending: list[CameraRuntime], user: str) -> None:
        while not self._closing.wait(0.15):
            with self._lifecycle_lock:
                remaining = [r for r in pending if self._runtimes.get(r.camera_id) is r]
                if not remaining or not self._stopped:
                    return
                if self._stopping_workers(remaining):
                    continue
                try:
                    self.pause_monitor(user)
                except Exception:
                    logging.getLogger(__name__).exception("停止监测收尾失败")
                return

    def pause_monitor(self, user: str = "") -> None:
        with self._lifecycle_lock:
            self._stopped = self._pausing = True
            workers = [r for r in self._runtimes.values() if not r.replay]
            try:
                self._retire(workers, user)
            except Exception:
                if (not self._closing.is_set() and self._stopping_workers(workers)
                        and not (self._reaper and self._reaper.is_alive() and self._pending_stop == tuple(map(id, workers)))):
                    self._pending_stop = tuple(map(id, workers))
                    self._reaper = threading.Thread(target=self._finish_pending_stop, args=(workers, user),
                                                    daemon=True, name="monitor-cleanup")
                    self._reaper.start()
                raise
            finally:
                self._pausing = False
            if self._image_lock.acquire(blocking=False):
                try:
                    self._image_detector = self._image_config = None
                finally:
                    self._image_lock.release()
            if not self._runtimes:
                self._release_idle_memory()

    def pause(self, user: str = "") -> None:
        """Full shutdown for CLI/desktop only. Web controls stop their own group."""
        with self._lifecycle_lock:
            for runtime in self._runtimes.values():
                runtime.stop.set()
            try:
                self.pause_monitor(user)
            finally:
                had_replay = self._replay_camera_id is not None
                self._drop_replay(user)
                if had_replay and not self._runtimes:
                    self._release_idle_memory()

    def stop(self) -> None:
        self._closing.set()
        try:
            self.pause()
        finally:
            self.notifier.close()

    def _launch(self, row: dict[str, Any]) -> None:
        runtime = self._create_runtime(row)
        with self._lock:
            self._runtimes[runtime.camera_id] = runtime
        try:
            self._start_runtime(runtime)
        except BaseException:
            runtime.stop.set()
            if not runtime.is_running():
                with self._lock:
                    self._runtimes.pop(runtime.camera_id, None)
            raise

    def reload_cameras(self, *, force: bool = False) -> None:
        with self._lifecycle_lock:
            if self._stopped:
                return
            wanted = {str(row["id"]): row for row in self.storage.list_cameras()
                      if row.get("enabled") and str(row["id"]) != self._replay_camera_id}
            retired = []
            for key, runtime in self._runtimes.items():
                if runtime.replay:
                    continue
                row = wanted.get(key)
                unchanged = row and _same_source(runtime.row, row) and not force
                if unchanged and not runtime.stop.is_set() and (runtime.is_running() or runtime.latest.get("playback_ended")):
                    runtime.row = row
                    runtime.name = str(row.get("name") or key)
                    wanted.pop(key)
                else:
                    retired.append(runtime)
            self._retire(retired)
            for row in wanted.values():
                self._launch(row)

    def _create_runtime(self, row: dict[str, Any]) -> CameraRuntime:
        camera_id = str(row["id"])
        name = str(row.get("name") or camera_id)
        stove_zone, work_zone = zones_from_camera(row)
        detector = StoveDetector(self._detector_config(row), stove_zone=stove_zone, work_zone=work_zone)
        temporal = TemporalFilter(detector, self._temporal_config(), self._health_config())
        replay = camera_id == self._replay_camera_id
        source_type = source_kind(row.get("source"))
        limits = self._replay_thresholds if replay else self.monitor_limits(row.get("source"))
        machine = RiskStateMachine(limits, confirm_clear=0.6)
        rule = f"{self._settings['rule_version']}-frame-v1"
        if replay:
            rule += f"-replay-{limits.notice_seconds:g}-{limits.warning_seconds:g}-{limits.emergency_seconds:g}"
        elif source_type == "demo":
            rule += f"-demo-{limits.notice_seconds:g}-{limits.warning_seconds:g}-{limits.emergency_seconds:g}"
        flame_version = detector.config.flame_profile or model_key(detector.config.weights, FLAME)
        if detector.config.warm_weights:
            flame_version += f"-{detector.config.flame_imgsz}+warm-r13"
        elif flame_version.startswith("r19-u2-"):
            flame_version += f"-input{detector.config.flame_imgsz or detector.config.imgsz}"
        policy = EpisodePolicy(
            repeat_seconds=float(self._settings["repeat_seconds"]),
            snapshot_dir=self.snapshot_root,
            rule_version=rule,
            source_kind=source_kind(row.get("source")),
            model_version=("synthetic" if source_kind(row.get("source")) == "demo"
                           else f"flame-{flame_version}+pot-{model_key(detector.config.cookware_weights, POT)}+{Path(detector.config.coco_model).stem}"),
            zone_version=str(self._settings["zone_version"]),
        )
        recorder = EpisodeRecorder(
            self.storage,
            camera_id,
            name,
            policy,
            on_alert=lambda payload: self.notifier.dispatch(payload),
            clock=self.clock,
        )
        runtime = CameraRuntime(camera_id=camera_id, name=name, row=row, replay=replay)
        runtime.replay_summary = {"processed_frames": 0, "valid_frames": 0, "flame_frames": 0,
                                  "person_frames": 0, "pot_frames": 0, "max_away_seconds": 0,
                                  "event_ids": [], "milestones": {}, "simulated": False}
        runtime.detector = detector
        runtime.temporal = temporal
        runtime.machine = machine
        runtime.recorder = recorder
        runtime.latest = {
            "camera_id": camera_id,
            "name": name,
            "state": RiskState.INIT.value,
            "state_label": "初始化",
            "level": "none",
            "elapsed_seconds": 0.0,
            "reason": "等待首帧",
            "frame_flame": None, "frame_person": None, "clearance_pending": False,
            "updated_at": _now_iso(),
            "running": False,
            "threshold_mode": "replay" if replay else "simulation" if source_type == "demo" else "configured",
        }
        if source_type == "live" and not replay and recorder.resume_live(machine):
            snapshot = machine.snapshot()
            runtime.latest.update(state="fault", state_label="监测不可用", fault_kind="restart",
                                  fault_detail="监测曾中断，等待连续健康画面确认",
                                  level=snapshot["level"], elapsed_seconds=snapshot["elapsed_seconds"],
                                  event_id=recorder.event_id, alert_active=snapshot["alert_active"])
        return runtime

    def _start_runtime(self, runtime: CameraRuntime) -> None:
        runtime.stop.clear()
        runtime.thread = threading.Thread(
            target=self._worker,
            args=(runtime,),
            name=f"camera-{runtime.camera_id}",
            daemon=True,
        )
        runtime.started_at = self.clock()
        runtime.heartbeat = runtime.started_at
        runtime.thread.start()
        if not runtime.replay and source_kind(runtime.row.get("source")) == "live":
            runtime.watchdog = threading.Thread(target=self._watch_live, args=(runtime,),
                                                name=f"health-{runtime.camera_id}", daemon=True)
            runtime.watchdog.start()

    def _watch_live(self, runtime: CameraRuntime) -> None:
        # Independent of HTTP polling, camera.read(), and reconnect backoff.
        while not runtime.stop.wait(0.5):
            try:
                self._check_live(runtime, self.clock())
            except Exception:
                logging.getLogger(__name__).exception("监测中断检查失败")

    @staticmethod
    def _check_live(runtime: CameraRuntime, now: float) -> None:
        recorder = runtime.recorder
        if runtime.stop.is_set() or recorder is None or runtime.machine is None:
            return
        if now - runtime.heartbeat >= 10 and recorder.outage_since is None:
            recorder.begin_outage(runtime.heartbeat)
        if recorder.outage_since is not None:
            recorder.check_outage(now, runtime.machine.thresholds.notice_seconds)

    def _stop_runtime(self, runtime: CameraRuntime) -> None:
        runtime.stop.set()
        if runtime.watchdog is not None and runtime.watchdog.is_alive():
            runtime.watchdog.join(timeout=2.0)
        if runtime.is_running():
            runtime.thread.join(timeout=5.0)
        # Never release an OpenCV capture on the caller while read() is in flight.

    # ------------------------------------------------------------------- worker
    def _worker(self, runtime: CameraRuntime) -> None:
        live = source_kind(runtime.row.get("source")) == "live"
        delay = 1
        try:
            while not runtime.stop.is_set():
                before = runtime.frames
                try:
                    self._run_camera(runtime)
                except Exception as exc:
                    if not runtime.stop.is_set():
                        runtime.error = f"监测任务异常（{type(exc).__name__}）"
                        self._on_fault(runtime, "worker_error", runtime.error)
                finally:
                    source, runtime.source = runtime.source, None
                    if source is not None:
                        try:
                            source.close()
                        except Exception as exc:
                            self._log_health(runtime, "fault:close", type(exc).__name__)
                if not live or runtime.stop.is_set():
                    break
                if runtime.frames - before >= 5:
                    delay = 1
                runtime.reconnects += 1
                detail = runtime.error or "视频源中断"
                runtime.latest.update(fault_detail=f"{detail} · {delay} 秒后重连（第 {runtime.reconnects} 次）")
                if runtime.stop.wait(delay):
                    break
                delay = min(delay * 2, 30)
        finally:
            runtime.temporal = None
            runtime.detector = None
            self.storage.flush_health(runtime.camera_id)
            if runtime.replay and runtime.latest.get("playback_ended") and self._stopped:
                self._release_idle_memory()

    def _run_camera(self, runtime: CameraRuntime) -> None:
        demo = runtime.replay and self._replay_compressed
        live = source_kind(runtime.row.get("source")) == "live"
        simulation = not runtime.replay and source_kind(runtime.row.get("source")) == "demo"
        # Only auto-select GPU for a compressed local demo with no explicit device.
        if (demo and source_kind(runtime.row.get("source")) == "video" and runtime.detector and runtime.detector.config.weights
                and self.storage.get_setting("device") is None):
            try:
                import torch
                if torch.cuda.is_available():
                    runtime.detector.config.device = "0"
            except (ImportError, OSError, RuntimeError):
                pass  # Optional acceleration. The configured CPU backend remains usable.
        try:
            source = source_from_spec(runtime.row.get("source") or "0")
            if runtime.replay and source.kind == "file":
                source.start_seconds = self._replay_start_seconds
                source.loop = False
            runtime.source = source
            source.open()
            if runtime.stop.is_set():
                return
        except Exception as exc:
            runtime.error = f"视频源无法连接（{type(exc).__name__}）"
            self._on_fault(runtime, "source_unavailable", runtime.error)
            return

        model_failures = 0
        reload_after = 0.0
        last_preview = 0.0
        last_ts = 0.0
        consecutive_failures = 0
        next_sample = time.monotonic()

        while not runtime.stop.is_set():
            if getattr(source, "paused", False):
                runtime.stop.wait(.1)
                continue
            loop_start = time.time()
            fps = min(float(self._settings["inference_fps"]), float(runtime.row.get("inference_fps") or 30))
            if demo:
                fps = DEMO_FPS
            frame_interval = 1.0 / max(0.5, fps)
            preview_interval = 1.0 / max(0.2, float(self._settings["preview_fps"]))
            try:
                packet = source.read()
            except Exception as exc:  # noqa: BLE001 - source died
                packet = None
                runtime.error = f"读取画面失败（{type(exc).__name__}）"
            if runtime.stop.is_set():
                break
            if packet is None:
                if source.kind in {"file", "synthetic"} and getattr(source, "ended", False):
                    self._finish_video(runtime, source)
                    break
                consecutive_failures += 1
                if consecutive_failures == 1 and live:
                    self._on_fault(runtime, "no_frame", "未收到画面，暂停风险计时")
                if consecutive_failures >= 3:
                    runtime.error = "连续 3 次未收到画面"
                    self._on_fault(runtime, "no_frame", runtime.error)
                    break
                runtime.stop.wait(max(0.05, min(0.5, frame_interval)))
                continue
            consecutive_failures = 0
            if runtime.source is None:
                break
            if runtime.temporal is None:
                break

            if source.kind == "file" and runtime.replay and packet.meta:
                packet.meta["replay_clock"] = True
                packet.meta["speed"] = getattr(source, "speed", 1.0)
            if simulation:
                # Use the same time base for temporal voting and the state machine.
                packet.meta.update(replay_clock=True, speed=source.speed,
                                   position_seconds=max(0, packet.ts - runtime.started_at) * source.speed)
            packet.meta["sample_interval"] = frame_interval
            runtime.error = ""
            try:
                observation = runtime.temporal.process(packet, now=self.clock() if live else packet.ts)
            except Exception as exc:
                runtime.temporal.reset()
                observation = Observation(packet.ts, False, False, False, fault_kind="inference_error",
                                          fault_detail=f"画面分析失败（{type(exc).__name__}）")
            if live and observation.fault_kind in {"inference_error", "model_unavailable", "person_detector_missing"}:
                model_failures += 1
                if model_failures >= 3 and time.monotonic() >= reload_after:
                    stove, work = zones_from_camera(runtime.row)
                    runtime.detector = StoveDetector(self._detector_config(runtime.row), stove_zone=stove, work_zone=work)
                    runtime.temporal = TemporalFilter(runtime.detector, self._temporal_config(), self._health_config())
                    reload_after = time.monotonic() + 30
                    model_failures = 0
                    self._log_health(runtime, "model_retry", "连续推理异常，重新加载模型")
            else:
                model_failures = 0
            if runtime.frames == 0 and runtime.replay and hasattr(source, "sync_after_load"):
                source.sync_after_load()
            ts = max(observation.ts, last_ts + 1e-3)
            last_ts = ts
            # Scale only the registered simulation. Anchor at worker start so the
            # clock stays monotonic when the 51-second scene loops. Event timestamps
            # and notification cooldowns must stay on the wall clock.
            risk_ts = ts
            if runtime.replay and source.kind == "file":
                risk_ts = float(packet.meta.get("position_seconds", ts))
            elif simulation:
                risk_ts = packet.meta["position_seconds"]
            # Evidence always quotes the replay clock of the current material:
            # media time for recorded files, scripted timeline seconds for the
            # synthetic scene (its packet ts is wall time and would print epochs).
            replay_clock = runtime.replay and source.kind in {"file", "synthetic"}
            replay_position = (
                float((packet.meta or {}).get("position_seconds" if source.kind == "file" else "virtual_t") or 0.0)
                if replay_clock else 0.0
            )
            if live:
                now = self.clock()
                if now - runtime.heartbeat >= 10:
                    # A blocked read or inference may return a stale packet. The worker
                    # alone mutates the state machine. Discard this packet and re-confirm.
                    runtime.heartbeat = now
                    self._on_fault(runtime, "stalled", "画面处理超时，正在重新确认现场")
                    continue
                runtime.heartbeat = now
            tick = observation.to_tick(risk_ts)
            try:
                result = runtime.machine.update(tick)  # type: ignore[union-attr]
            except Exception as exc:  # noqa: BLE001 - never let the loop die
                runtime.error = f"state_machine: {type(exc).__name__}: {exc}"
                self._on_fault(runtime, "state_error", runtime.error)
                time.sleep(0.1)
                continue

            # Cache every analysed demo frame, including the last one. Comparing
            # two unsynchronised 15 Hz clocks otherwise discards alternate frames.
            preview_due = demo or time.time() - last_preview >= preview_interval
            jpeg = self._encode(packet.frame, observation, runtime) if preview_due or result.alert_triggered else b""
            if jpeg and preview_due:
                runtime.preview.set(jpeg, packet.ts)
                last_preview = time.time()
            if runtime.stop.is_set():
                break
            effects = runtime.recorder.apply(result, observation, jpeg, now=ts,
                                             clock_rate=source.speed if simulation else 1.0) if runtime.recorder else {}
            if simulation and effects.get("action") in {"opened", "escalated"}:
                limits = runtime.machine.thresholds
                self.storage.add_event_action(effects["event_id"], action="simulation_position",
                    detail=f"仿真压缩计时 {limits.label()} · {source.speed:g} 倍速 · "
                           f"{result.level_label} · 离人 {result.elapsed_seconds:.1f} 秒")
            if runtime.replay and effects.get("event_id") and (effects.get("action") in {"opened", "cleared"} or result.level_up):
                self.storage.add_event_action(effects["event_id"], action="replay_position",
                    detail=f"回放位置 {replay_position:.2f} 秒 · {result.level_label} · "
                           f"离人 {effects.get('elapsed_seconds', result.elapsed_seconds):.1f} 秒")
            latest = self._latest_state(runtime, result, observation, effects)
            latest["source_meta"] = dict(packet.meta or {})
            summary = runtime.replay_summary
            if runtime.replay:
                summary["processed_frames"] += 1
                summary["valid_frames"] += int(observation.valid)
                for label, present in (("flame", observation.flame), ("person", observation.person), ("pot", observation.pot)):
                    summary[label + "_frames"] += int(observation.valid and bool(present))
                summary["max_away_seconds"] = round(max(summary["max_away_seconds"], result.elapsed_seconds), 2)
                summary["simulated"] = observation.simulated
                if replay_clock and result.level.value != "none" and observation.valid:
                    summary["milestones"].setdefault(result.level.value, round(replay_position, 2))
                if effects.get("event_id") and effects["event_id"] not in summary["event_ids"]:
                    summary["event_ids"].append(effects["event_id"])
            with runtime.replay_lock:
                if source.kind == "file":
                    latest["playback_paused"] = source.paused
                    latest["source_meta"].update(paused=source.paused, speed=source.speed)
                if runtime.replay:
                    latest["replay_summary"] = {**summary, "event_ids": list(summary["event_ids"]),
                                                "milestones": dict(summary["milestones"])}
                runtime.latest = latest
            runtime.frames += 1
            runtime.last_frame_ts = packet.ts
            self._maybe_write_health(runtime, result, observation)

            elapsed = time.time() - loop_start
            if demo:
                now = time.monotonic()
                next_sample = max(now, next_sample + frame_interval)
                runtime.stop.wait(next_sample - now)
            else:
                runtime.stop.wait(max(0.01, frame_interval - elapsed))

    def _finish_video(self, runtime: CameraRuntime, source: FrameSource) -> None:
        """EOF stops observation and never claims that a stove became safe."""
        if runtime.recorder:
            runtime.recorder.stop_observing("video_ended", action="video_ended",
                                            detail="视频播放结束，停止观察；不代表现场风险解除")
        runtime.latest.update({"playback_ended": True, "running": False, "alert_active": False,
                               "event_id": None, "playback_paused": False, "clearance_pending": False,
                               "reason": "视频播放结束，停止检测；不代表风险解除，可重新开始",
                               "source_meta": {**(runtime.latest.get("source_meta") or {}), "source": source.kind,
                                               **source.status(), "ended": True}})

    def _encode(self, frame: Any, observation: Observation, runtime: CameraRuntime) -> bytes:
        import cv2

        try:
            canvas = overlay(frame, observation, runtime.detector.stove_zone if runtime.detector else None,
                             runtime.detector.work_zone if runtime.detector else None)
            ok, buffer = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
            return buffer.tobytes() if ok else b""
        except Exception:  # noqa: BLE001
            return b""

    def _latest_state(
        self,
        runtime: CameraRuntime,
        result: RiskResult,
        observation: Observation,
        effects: dict[str, Any],
    ) -> dict[str, Any]:
        state = dict(runtime.latest)
        state.update(
            {
                "camera_id": runtime.camera_id,
                "name": runtime.name,
                "state": result.state.value,
                "state_label": result.state_label,
                "level": result.level.value,
                "level_label": result.level_label,
                "elapsed_seconds": round(result.elapsed_seconds, 1),
                "reason": result.reason,
                "fault_kind": result.fault_kind,
                "fault_detail": result.fault_detail,
                "flame": observation.flame,
                "person": observation.person,
                "frame_flame": observation.frame_flame,
                "frame_person": observation.frame_person,
                "clearance_pending": result.clearance_pending,
                "pot": observation.pot,
                "pot_pending": observation.pot_pending,
                "flame_confidence": round(observation.flame_confidence, 3),
                "person_confidence": round(observation.person_confidence, 3),
                "pot_confidence": round(observation.pot_confidence, 3),
                "flame_source": observation.flame_source,
                "simulated": observation.simulated,
                "frame_width": observation.frame_width,
                "frame_height": observation.frame_height,
                "alert_active": result.alert_active,
                "event_id": None if result.alert_cleared else effects.get("event_id"),
                "mode": runtime.detector.mode if runtime.detector else "none",
                "updated_at": _now_iso(),
                "running": True,
                "boxes": [{"label": box.label, "confidence": round(box.confidence, 4), "xyxy": box.as_list()} for box in observation.boxes],
            }
        )
        return state

    def _maybe_write_health(self, runtime: CameraRuntime, result: RiskResult, observation: Observation) -> None:
        # During recovery the state machine still reports FAULT on valid
        # frames. Only log recovery once it actually returns to a healthy state.
        if observation.valid and result.state is RiskState.FAULT:
            return
        if observation.valid:
            kind = result.state.value
            detail = f"帧龄 {max(0.0, observation.frame_age):.2f}s"
        else:
            kind = f"fault:{result.fault_kind or 'unknown'}"
            detail = result.fault_detail or "画面不可用"
        if observation.simulated:
            detail += "（模拟画面）"
        self._log_health(runtime, kind, detail)

    def _log_health(self, runtime: CameraRuntime, kind: str, detail: str) -> None:
        try:
            self.storage.record_health(runtime.camera_id, kind, detail,
                                       retention_days=int(self._settings["retention_days"]))
        except Exception:  # noqa: BLE001 - health logging must never kill a worker
            pass

    def _on_fault(self, runtime: CameraRuntime, kind: str, detail: str) -> None:
        if runtime.temporal is not None:
            runtime.temporal.reset()
        if runtime.machine is not None:
            try:
                clock = runtime.heartbeat = self.clock()
                if runtime.replay and source_kind(runtime.row.get("source")) == "video":
                    clock = float((runtime.latest.get("source_meta") or {}).get("position_seconds", 0))
                elif not runtime.replay and source_kind(runtime.row.get("source")) == "demo":
                    clock = float((runtime.latest.get("source_meta") or {}).get("position_seconds", 0))
                result = runtime.machine.update(Tick(ts=clock, flame=False, person=False, healthy=False, fault_kind=kind, fault_detail=detail))
                if runtime.recorder:
                    runtime.recorder.apply(result, Observation(clock, False, False, False, fault_kind=kind, fault_detail=detail))
            except Exception as exc:
                self._log_health(runtime, "fault:record", type(exc).__name__)
        runtime.latest = {
            **runtime.latest,
            "state": RiskState.FAULT.value,
            "state_label": "监测不可用",
            "flame": None, "person": None, "pot": None, "boxes": [],
            "frame_flame": None, "frame_person": None, "clearance_pending": False,
            "flame_confidence": None, "person_confidence": None, "pot_confidence": None,
            "reason": detail,
            "fault_kind": kind,
            "fault_detail": detail,
            "updated_at": _now_iso(),
            "running": runtime.is_running(),
        }
        self._log_health(runtime, "fault:" + kind, detail)

    # ---------------------------------------------------------------- detectors
    def _detector_config(self, row: dict[str, Any], *, project_root: Path | None = None) -> DetectorConfig:
        s = self._settings
        project_root = project_root or Path(__file__).resolve().parents[2]

        def resolved_model_path(raw: Any) -> str:
            value = str(raw or "").strip()
            if not value:
                return ""
            model_path = Path(value).expanduser()
            return str(model_path if model_path.is_absolute() else project_root / model_path)

        requested = str(row.get("weights") or s.get("weights_path") or "").strip()
        profile = ""
        if not requested:
            profile = next(iter(installed_fusions(project_root)), "")
        elif requested.startswith("@") and requested[1:] in FUSIONS:
            profile = requested[1:]
        members = FUSIONS.get(profile, ())
        threshold = FUSION_THRESHOLDS.get(profile, float(s["flame_confidence"]))
        weights = resolved_model_path(members[0] if members else requested)
        if not weights:
            weights = str(default_flame(project_root) or "")
        cookware_weights = resolved_model_path(s.get("cookware_weights_path"))
        if not cookware_weights:
            cookware_weights = str(default_cookware(project_root) or "")
        blue = project_root / "models/runs/flame_v9_composite/weights/best.pt"
        hd_replay = (self._replay_camera_id is not None and str(row.get("id")) == self._replay_camera_id
                     and source_kind(row.get("source")) == "video" and int(row.get("width") or 0) >= 960)
        key = profile or model_key(weights, FLAME)
        r18s = key == "r18s"
        helper = project_root / FLAME["r13"]
        size = int(s["imgsz"])
        flame_size = r18s_input_size(int(row.get("width") or 0), size) if r18s else None
        # Small burners disappear at 640 on the HD regression clip. Only
        # override the base size for validated checkpoints and this source.
        if hd_replay and key in HD_REPLAY_MODELS and size == 640:
            flame_size = 960
        return DetectorConfig(
            flame_profile=profile,
            flame_views=profile == "quad_p",
            flame_equal=profile == "quad_p",
            flame_helpers=tuple(resolved_model_path(p) for p in members[1:]),
            flame_imgsz=640 if profile else flame_size,
            warm_weights=str(helper) if r18s and helper.is_file() else None,
            cookware_imgsz=max(960, int(s["imgsz"])) if hd_replay else None,
            blue_weights=str(blue) if blue.is_file() and key in {"r13", "v7"} else None,
            weights=weights or None,
            coco_model=resolved_model_path(s["coco_model"]),
            conf=min(threshold, float(s["person_confidence"])),
            flame_conf=threshold,
            person_conf=float(s["person_confidence"]),
            cookware_conf=float(s["cookware_confidence"]),
            cookware_weights=cookware_weights or None,
            imgsz=int(s["imgsz"]),
            device=str(s["device"]),
            stove_zoom=not profile and bool(s["stove_zoom"]),
            low_light=bool(s["low_light"]) and key == "v7" and size == 640,
            use_flame_heuristic=not profile and bool(s["flame_heuristic"]),
        )

    def _temporal_config(self) -> TemporalConfig:
        return TemporalConfig(sample_interval=1.0 / float(self._settings["inference_fps"]))

    def _health_config(self) -> HealthConfig:
        return HealthConfig()

    # --------------------------------------------------------------------- APIs
    def detect_image(self, frame: np.ndarray, *, trial: bool = False, review: bool = False,
                     joint: bool = False, triple: bool = False,
                     burner: bool = False, equal_k: bool = False, quad: bool = False,
                     overlap: bool = False, quad_p: bool = False, em_tta: bool = False) -> dict[str, Any]:
        """Stateless whole-image inference, isolated from camera/event state."""
        import cv2

        if not self._image_lock.acquire(blocking=False):
            raise RuntimeError("图片检测正在进行，请稍后重试")
        try:
            if sum((trial, review, joint, triple, burner, equal_k, quad, overlap, quad_p, em_tta)) > 1:
                raise ValueError("一次只能选择一种图片检测方案")
            review = review or joint or triple or burner or equal_k or quad or overlap or quad_p
            root = Path(__file__).resolve().parents[2]
            helpers = []
            primary, label = (IMAGE_BURNER, "K") if burner else (IMAGE_OVERLAP, "P") if overlap else (FLAME[U2_RECOVER], "E")
            if review and not (root / primary).is_file():
                raise RuntimeError(f"缺少 {label} 组火焰权重，请切换到当前监测配置")
            for enabled, name, path in ((joint or triple or equal_k or quad or quad_p, "I", IMAGE_SECONDARY),
                                        (triple, "J", IMAGE_WARM), (equal_k or quad, "K", IMAGE_BURNER),
                                        (quad_p, "P", IMAGE_OVERLAP), (quad or quad_p, "M", IMAGE_ORIENTED)):
                if enabled:
                    if not (root / path).is_file():
                        raise RuntimeError(f"缺少 {name} 组火焰权重，请切换到单模型复查")
                    helpers.append(str(root / path))
            if trial and not (Path(__file__).resolve().parents[2] / IMAGE_TRIAL).is_file():
                raise RuntimeError("本机未安装 V11 图片实验权重，请切回当前配置")
            if quad_p or em_tta:
                config = self._detector_config({"weights": "@quad_p" if quad_p else "@em_tta"})
            elif review:
                config = self._detector_config({"weights": primary}).copy(
                    flame_views=True, flame_imgsz=640, flame_conf=.30, use_flame_heuristic=False,
                    stove_zoom=False, flame_helpers=tuple(helpers), flame_equal=equal_k or quad)
            else:
                config = self._detector_config({"weights": IMAGE_TRIAL} if trial else {"width": frame.shape[1]})
            if config.flame_profile and any(not Path(p).is_file() for p in (config.weights, *config.flame_helpers)):
                raise RuntimeError("融合权重不完整，请在模型与数据中重新选择")
            if self._image_detector is None or self._image_config != config:
                self._image_detector = StoveDetector(config)
                self._image_config = config
            started = time.perf_counter()
            result = self._image_detector.detect(frame, self.clock())
            elapsed = (time.perf_counter() - started) * 1000
            status = self._image_detector.status()
            if config.flame_profile and (status["mode"] != "custom" or "flame" not in status["class_names"]
                                         or result.error.startswith("inference_failed")):
                raise RuntimeError("融合检测失败，请检查所选模型文件与推理设备")
            if review and not config.flame_profile and (
                status["mode"] != "custom" or "flame" not in status["class_names"]
                or result.error.startswith("inference_failed")
            ):
                raise RuntimeError("火焰多尺度复查失败，请检查模型与运行环境")
            if trial and (status["mode"] != "custom" or "flame" not in status["class_names"]):
                raise RuntimeError("V11 加载失败，未使用其他模型代替")
            from .visualization import draw_boxes
            canvas = draw_boxes(frame, result.boxes)
            boxes = []
            for box in result.boxes:
                boxes.append({"label": box.label, "confidence": round(box.confidence, 4), "xyxy": box.as_list()})
            ok, encoded = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if not ok:
                raise ValueError("检测结果图像编码失败")
            names = {str(name).casefold() for name in status["class_names"]}
            flame_model = model_key(config.weights, FLAME).upper()
            if config.flame_profile:
                flame_model = f"{FUSION_LABELS[config.flame_profile]} · 阈值 {config.flame_conf:.4f}"
            elif overlap:
                flame_model = "P 组 · 多尺度复查 · 4 次推理 · 阈值 0.30"
            elif quad:
                flame_model = "E + I + K + M · 等权四模型复查 · 16 次推理 · 阈值 0.30"
            elif equal_k:
                flame_model = "E + I + K · 等权三模型复查 · 12 次推理 · 阈值 0.30"
            elif burner:
                flame_model = "K 组 · 多尺度复查 · 4 次推理 · 阈值 0.30"
            elif triple:
                flame_model = "E + I + J · 三模型复查 · 12 次推理 · 阈值 0.30"
            elif joint:
                flame_model = "E + I · 双模型复查 · 8 次推理 · 阈值 0.30"
            elif review:
                flame_model = "E 组 · 多尺度复查 · 4 次推理 · 阈值 0.30"
            elif trial:
                flame_model = "V11 · 图片实验"
            elif status["mode"] != "custom":
                flame_model = "未加载火焰权重"
            elif config.warm_weights:
                flame_model += " + R13 暖色复查"
            return {
                "flame_model": flame_model,
                "cookware_model": (model_key(config.cookware_weights, POT).upper()
                                    if status["cookware_backend_loaded"] else "未加载锅具权重"),
                "jpeg": encoded.tobytes(), "boxes": boxes, "elapsed_ms": round(elapsed, 1),
                "width": frame.shape[1], "height": frame.shape[0],
                "flame": result.flame_present, "person": result.person_present, "pot": result.pot_present,
                "flame_source": result.source, "error": result.error,
                "capabilities": {
                    "flame": "模型已加载" if status["mode"] == "custom" and "flame" in names else "颜色先验兜底",
                    "person": "模型已加载" if status["person_backend_loaded"] or "person" in names else "不可用",
                    "cookware": "模型故障" if status["cookware_error"] else "模型已加载" if status["cookware_backend_loaded"] else "未配置",
                },
                "warnings": [str(value) for value in (result.error, status["error"], status["cookware_error"]) if value],
            }
        finally:
            self._image_lock.release()

    def status(self) -> dict[str, Any]:
        with self._lock:
            runtimes = list(self._runtimes.values())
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
                view.update(state="fault", state_label="监测不可用", flame=None, person=None, pot=None,
                            boxes=[], frame_flame=None, frame_person=None,
                            flame_confidence=None, person_confidence=None, pot_confidence=None,
                            outage_since=outage_since,
                            outage_seconds=max(0, int(self.clock() - outage_since)),
                            outage_alert=recorder.outage_warned,
                            fault_detail=view.get("fault_detail") or "等待视频源恢复")
        monitor_state = "stopping" if self._stopping() else "stopped" if self._stopped else "running"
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
        configured = self.settings
        analysis = configured.copy()
        if replay and replay.machine:
            limits = replay.machine.thresholds
            analysis.update(notice_seconds=limits.notice_seconds, warning_seconds=limits.warning_seconds,
                            emergency_seconds=limits.emergency_seconds)
            if self._replay_compressed:
                analysis.update(preview_fps=DEMO_FPS, inference_fps=DEMO_FPS)
        return {"cameras": cameras, "settings": analysis if self._stopped and replay else configured,
                "monitor_settings": configured, "replay_settings": analysis, "server_time": _now_iso(),
                "monitor": {"state": monitor_state, "enabled": not self._stopped, "replay_state": replay_state,
                            "mode": "replay" if replay else "monitor",
                            "camera_id": replay.camera_id if replay else None, "compressed": self._replay_compressed}}

    def live_jpeg(self, camera_id: str) -> bytes:
        return self.live_preview(camera_id)[0]

    def live_preview(self, camera_id: str) -> tuple[bytes, float]:
        """Read JPEG and acquisition timestamp from the same cached frame."""
        with self._lock:
            runtime = self._runtimes.get(camera_id)
        if runtime is None:
            return b"", 0.0
        return runtime.preview.get()

    def exempt(self, event_id: int, user: str, minutes: int = 30) -> dict[str, Any]:
        with self._lock:
            runtimes = list(self._runtimes.values())
        for runtime in runtimes:
            if runtime.recorder is not None and runtime.recorder.event_id == event_id:
                return runtime.recorder.exempt(event_id, user, minutes)
        return self.storage.exempt_event(event_id, user=user, minutes=minutes)

    def acknowledge(self, event_id: int, user: str, note: str = "", quiet_minutes: float | None = None) -> dict[str, Any] | None:
        quiet = self._settings["quiet_minutes"] if quiet_minutes is None else quiet_minutes
        for runtime in list(self._runtimes.values()):
            if runtime.recorder is not None and runtime.recorder.event_id == event_id:
                return runtime.recorder.acknowledge(event_id, user, note, float(quiet))
        return self.storage.ack_event(
            event_id,
            user=user,
            note=note,
            quiet_seconds=int(float(quiet) * 60),
        )

    def test_source(self, spec: Any, timeout: float = 10.0) -> dict[str, Any]:
        """Open a source and read one frame; used by the device management page."""
        started = time.time()
        try:
            source = source_from_spec(spec)
            source.open()
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "detail": f"{type(exc).__name__}: {exc}", "elapsed": round(time.time() - started, 2)}
        try:
            packet = source.read()
            if packet is None:
                return {"ok": False, "detail": "已连接但读不到画面", "elapsed": round(time.time() - started, 2)}
            return {
                "ok": True,
                "detail": f"读到画面 {packet.width}x{packet.height}",
                "width": packet.width,
                "height": packet.height,
                "elapsed": round(time.time() - started, 2),
            }
        finally:
            try:
                source.close()
            except Exception:  # noqa: BLE001
                pass

    def cleanup(self) -> dict[str, int]:
        """Delete expired snapshots and purge old sessions; returns counts."""
        days = int(self._settings["retention_days"])
        cutoff = time.time() - days * 86400
        removed = 0
        for path in self.snapshot_root.rglob("*.jpg"):
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink()
                    removed += 1
            except OSError:
                continue
        sessions = self.storage.purge_expired_sessions()
        self._last_retention = time.time()
        return {"snapshots_removed": removed, "sessions_removed": sessions,
                "health_removed": self.storage.prune_health(days)}


def _same_source(old: dict[str, Any], new: dict[str, Any]) -> bool:
    return (
        str(old.get("source")) == str(new.get("source"))
        and old.get("zone_stove") == new.get("zone_stove")
        and old.get("zone_work") == new.get("zone_work")
        and bool(old.get("enabled")) == bool(new.get("enabled"))
    )


def validate_settings(changes: dict[str, Any]) -> dict[str, Any]:
    """Coerce and sanity-check settings submitted from the web form."""
    out: dict[str, Any] = {}
    numeric = {
        "notice_seconds": (1.0, 86400.0),
        "warning_seconds": (1.0, 86400.0),
        "emergency_seconds": (1.0, 86400.0),
        "recovery_healthy_seconds": (0.0, 600.0),
        "flame_confidence": (0.0, 1.0),
        "person_confidence": (0.0, 1.0),
        "cookware_confidence": (0.0, 1.0),
        "repeat_seconds": (30.0, 86400.0),
        "quiet_minutes": (0.0, 1440.0),
        "inference_fps": (0.5, 30.0),
        "preview_fps": (0.2, 30.0),
    }
    for key, (low, high) in numeric.items():
        if key not in changes:
            continue
        try:
            value = float(changes[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{SETTING_LABELS.get(key, key)} 必须是数字") from exc
        if not math.isfinite(value) or value < low or value > high:
            raise ValueError(f"{SETTING_LABELS.get(key, key)} 超出范围 {low}–{high}")
        out[key] = value
    for key, (low, high) in {"sound_volume": (0, 100), "retention_days": (1, 3650), "imgsz": (160, 1920)}.items():
        if key in changes:
            try:
                value = int(float(changes[key]))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{SETTING_LABELS.get(key, key)} 必须是整数") from exc
            if value < low or value > high:
                raise ValueError(f"{SETTING_LABELS.get(key, key)} 超出范围 {low}–{high}")
            out[key] = value
    for key in ("weights_path", "cookware_weights_path", "coco_model", "device", "rule_version", "model_version", "zone_version"):
        if key in changes:
            out[key] = str(changes[key]).strip()
    if out.get("weights_path", "").startswith("@") and out["weights_path"][1:] not in FUSIONS:
        raise ValueError("未知的火焰融合方案")
    if "replay_voice" in changes:
        if str(changes["replay_voice"]).lower() not in {"0", "1", "true", "false"}:
            raise ValueError("录像与仿真语音设置无效")
        out["replay_voice"] = str(changes["replay_voice"]).lower() in {"1", "true"}
    if "stove_zoom" in changes:
        if not isinstance(changes["stove_zoom"], bool):
            raise ValueError("灶台局部复查设置无效")
        out["stove_zoom"] = changes["stove_zoom"]
    if "low_light" in changes:
        if not isinstance(changes["low_light"], bool):
            raise ValueError("低照度模式无效")
        out["low_light"] = changes["low_light"]
    if "flame_heuristic" in changes:
        raw = changes["flame_heuristic"]
        out["flame_heuristic"] = raw if isinstance(raw, bool) else str(raw).lower() in {"1", "true", "on", "yes"}
    merged_notice = float(changes.get("notice_seconds", 0) or 0)
    if merged_notice:
        notice = float(out.get("notice_seconds", merged_notice))
        warning = float(changes.get("warning_seconds", notice * 2) or notice * 2)
        emergency = float(changes.get("emergency_seconds", warning * 2) or warning * 2)
        if not 1 <= notice <= warning <= emergency:
            raise ValueError("阈值必须满足 1 ≤ 轻提示 ≤ 警示 ≤ 紧急")
    return out
