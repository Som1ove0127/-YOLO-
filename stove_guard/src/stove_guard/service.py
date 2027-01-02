"""Runtime orchestration: one worker thread per enabled camera.

Each worker loop is deliberately small and defensive: read → health/de-bounce →
state machine → episode recorder → cache for the UI.  Any exception inside a
worker is turned into an explicit ``fault`` observation, never into silence.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import math
import logging
import gc
import sys
import threading
import time
from typing import Any, Callable, Iterable

import numpy as np

from .detector import DetectorConfig, StoveDetector, zones_from_camera
from .evaluator import EpisodePolicy, EpisodeRecorder
from .filters import DEFAULT_VOTES
from .settings import SETTING_DEFAULTS, SETTING_LABELS, temporal_for, thresholds_for, validate_settings
from .health import HealthConfig
from .profiles import FLAME, FUSIONS, POT, model_key, replay_models
from .camera_worker import CameraWorker
from .runtime import CameraRuntime, SIMULATION_LIMITS, _now_iso, monitor_status
from .model_runtime import ImageAnalyzer, detector_config
from .interfaces import Detector, DetectorFactory, Notifier, SourceFactory, Store
from .sources import source_from_spec
from .state_machine import RiskState, RiskStateMachine, Thresholds
from .source_kind import source_kind
from .temporal import TemporalConfig, TemporalFilter


class MonitorService:
    """Owns camera workers, live preview, settings application and acknowledge."""

    def __init__(
        self,
        storage: Store,
        notifier: Notifier,
        root: Path | str,
        clock: Any = time.time,
        sound: bool = True,
        *,
        source_factory: SourceFactory = source_from_spec,
        detector_factory: DetectorFactory = StoveDetector,
        recorder_factory: Callable[..., EpisodeRecorder] = EpisodeRecorder,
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
        self.source_factory = source_factory
        self.detector_factory = detector_factory
        self.recorder_factory = recorder_factory
        self.images = ImageAnalyzer(detector_factory, self.detector_profile, lambda: self.clock())
        self.worker = CameraWorker(
            storage, lambda: self._settings, lambda: self.clock(),
            lambda spec: self.source_factory(spec), self._new_pipeline,
        )

    # ----------------------------------------------------------------- settings
    def load_settings(self) -> dict[str, Any]:
        stored = self.storage.get_settings()
        merged = dict(SETTING_DEFAULTS)
        merged.update(stored)
        # Ignore only exact field captions persisted by older configuration forms.
        for key in ("device", "coco_model", "rule_version", "model_version", "zone_version"):
            if stored.get(key) == SETTING_LABELS[key]:
                merged[key] = SETTING_DEFAULTS[key]
        return merged

    @property
    def settings(self) -> dict[str, Any]:
        return dict(self._settings)

    def thresholds(self) -> Thresholds:
        return thresholds_for(self._settings)

    def monitor_limits(self, source: Any) -> Thresholds:
        if source_kind(source) == "demo":
            return SIMULATION_LIMITS
        return self.thresholds()

    def maintain_database(self, selected: str | None = None) -> str:
        with self._lifecycle_lock:
            if not self._stopped or self._pausing or self._runtimes or self._closing.is_set():
                raise ValueError("请先停止监测和视频分析，结束的回放也请先退出。")
            if not self.images.lock.acquire(blocking=False):
                raise ValueError("正在检测图片，请稍后重试。")
            try:
                if not self.notifier.flush(1):
                    raise ValueError("还有通知正在处理，请稍后重试。")
                name = self.storage.maintain_database(selected)
                if selected is not None:
                    self.images.clear()
                    self._settings = self.load_settings()
                return name
            finally:
                self.images.lock.release()

    def select_models(self, changes):
        with self._lifecycle_lock:
            if not self._stopped or self._pausing or any(r.is_running() for r in self._runtimes.values()):
                raise ValueError("请先停止监测或回放再切换模型")
            if not self.images.lock.acquire(blocking=False):
                raise ValueError("图片检测中，请稍后再切换")
            try:
                self.update_settings(changes)
                self.images.clear()
            finally:
                self.images.lock.release()

    def update_settings(self, changes: dict[str, Any]) -> dict[str, Any]:
        with self._lifecycle_lock:
            validated = validate_settings(changes)
            merged = {**self._settings, **validated}
            thresholds_for(merged)
            changed = {k for k, v in validated.items() if self._settings.get(k) != v}
            if changed & DEFAULT_VOTES.keys() and any(r.is_running() for r in self._runtimes.values()):
                raise ValueError("请先停止监测和回放再修改投票参数，避免清空当前时间窗口")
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
                    detector.config = self.detector_profile(runtime.row)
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
            for event_id in self.storage.active_event_ids(runtime.camera_id):
                self.storage.close_event(event_id, ended_at=_now_iso(), end_reason="monitor_stopped",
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
            if self.images.lock.acquire(blocking=False):
                try:
                    self.images.clear()
                finally:
                    self.images.lock.release()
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

    def _new_pipeline(self, row: dict[str, Any]) -> tuple[Detector, TemporalFilter]:
        stove, work = zones_from_camera(row)
        detector = self.detector_factory(self.detector_profile(row), stove_zone=stove, work_zone=work)
        return detector, TemporalFilter(detector, self._temporal_config(), self._health_config())

    def _create_runtime(self, row: dict[str, Any]) -> CameraRuntime:
        camera_id = str(row["id"])
        name = str(row.get("name") or camera_id)
        detector, temporal = self._new_pipeline(row)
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
        recorder = self.recorder_factory(
            self.storage,
            camera_id,
            name,
            policy,
            on_alert=lambda payload: self.notifier.dispatch(payload),
            clock=self.clock,
        )
        runtime = CameraRuntime(camera_id=camera_id, name=name, row=row, replay=replay,
                                compressed=replay and self._replay_compressed,
                                start_seconds=self._replay_start_seconds if replay else 0.0)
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
        try:
            self.worker.run(runtime)
        finally:
            if runtime.replay and runtime.latest.get("playback_ended") and self._stopped:
                self._release_idle_memory()

    # ---------------------------------------------------------------- detectors
    def detector_profile(self, row: dict[str, Any], *, project_root: Path | None = None) -> DetectorConfig:
        """Inspect a profile without loading its weights or starting a worker."""
        return detector_config(self._settings, row, self._replay_camera_id, project_root=project_root)

    _detector_config = detector_profile  # Compatibility for earlier experiment scripts.

    def _temporal_config(self) -> TemporalConfig:
        return temporal_for(self._settings)

    def _health_config(self) -> HealthConfig:
        return HealthConfig()

    # --------------------------------------------------------------------- APIs
    def detect_image(self, frame: np.ndarray, *, trial: bool = False, review: bool = False,
                     joint: bool = False, triple: bool = False,
                     burner: bool = False, equal_k: bool = False, quad: bool = False,
                     overlap: bool = False, quad_p: bool = False, em_tta: bool = False) -> dict[str, Any]:
        return self.images.detect_image(
            frame, trial=trial, review=review, joint=joint, triple=triple, burner=burner,
            equal_k=equal_k, quad=quad, overlap=overlap, quad_p=quad_p, em_tta=em_tta,
        )

    def status(self) -> dict[str, Any]:
        with self._lock:
            runtimes = list(self._runtimes.values())
        return monitor_status(runtimes, self.settings, stopped=self._stopped, stopping=self._stopping(),
                              compressed=self._replay_compressed, clock=self.clock)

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
            source = self.source_factory(spec)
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
