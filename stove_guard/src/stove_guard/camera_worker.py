"""Camera acquisition, reconnection, frame processing and health reporting."""
from __future__ import annotations

import logging
import time
from typing import Any, Callable

from .interfaces import Detector, FrameSource, SourceFactory, Store
from .runtime import CameraRuntime, DEMO_FPS, _now_iso
from .state_machine import RiskResult, RiskState, Tick
from .source_kind import source_kind
from .temporal import Observation, TemporalFilter, overlay
from .event_reporting import decision_note


class CameraWorker:
    """All per-camera mutable state lives on the supplied runtime."""

    def __init__(self, storage: Store, settings: Callable[[], dict[str, Any]],
                 clock: Callable[[], float], source_factory: SourceFactory,
                 new_pipeline: Callable[[dict[str, Any]], tuple[Detector, TemporalFilter]]) -> None:
        self.storage = storage
        self.settings = settings
        self.clock = clock
        self.source_factory = source_factory
        self.new_pipeline = new_pipeline

    def run(self, runtime: CameraRuntime) -> None:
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

    def _run_camera(self, runtime: CameraRuntime) -> None:
        demo = runtime.compressed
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
            source = self.source_factory(runtime.row.get("source") or "0")
            if runtime.replay and source.kind == "file":
                source.start_seconds = runtime.start_seconds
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
            fps = min(float(self.settings()["inference_fps"]), float(runtime.row.get("inference_fps") or 30))
            if demo:
                fps = DEMO_FPS
            frame_interval = 1.0 / max(0.5, fps)
            preview_interval = 1.0 / max(0.2, float(self.settings()["preview_fps"]))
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
                    self._on_fault(runtime, "no_frame", "未收到画面，监测不可用")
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
                    runtime.detector, runtime.temporal = self.new_pipeline(runtime.row)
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
            limits = runtime.machine.thresholds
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
            jpeg = self._encode(packet.frame, observation, runtime) if (preview_due or result.alert_triggered
                    or result.level_up or result.alert_cleared) else b""
            if jpeg and preview_due:
                runtime.preview.set(jpeg, packet.ts)
                last_preview = time.time()
            if runtime.stop.is_set():
                break
            effects = runtime.recorder.apply(result, observation, jpeg, now=ts,
                                             clock_rate=source.speed if simulation else 1.0) if runtime.recorder else {}
            graded = effects.get("action") in {"opened", "escalated"} or effects.get("escalated")
            decision = ""
            if (result.state is RiskState.RISK_ALERT and observation.valid and not result.clearance_pending
                    and result.level.value != "none"):
                decision = decision_note(result, observation, limits)
                if not observation.simulated and graded:
                    try:
                        self.storage.add_event_action(effects["event_id"], action="decision", detail=decision)
                    except Exception:
                        # The alert was committed. A lost note should not stop the camera.
                        logging.exception("无法保存事件 %s 的分级依据", effects["event_id"])
            if simulation and graded:
                self.storage.add_event_action(effects["event_id"], action="simulation_position",
                    detail=f"仿真压缩计时 {limits.label()} · {source.speed:g} 倍速 · "
                           f"{result.level_label} · 离人 {result.elapsed_seconds:.1f} 秒")
            if runtime.replay and effects.get("event_id") and (effects.get("action") in {"opened", "cleared"} or result.level_up):
                self.storage.add_event_action(effects["event_id"], action="replay_position",
                    detail=f"回放位置 {replay_position:.2f} 秒 · {result.level_label} · "
                           f"离人 {effects.get('elapsed_seconds', result.elapsed_seconds):.1f} 秒")
            latest = self._latest_state(runtime, result, observation, effects)
            latest["decision"] = decision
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
                                       retention_days=int(self.settings()["retention_days"]))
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
            "flame": None, "person": None, "pot": None, "boxes": [], "decision": "",
            "frame_flame": None, "frame_person": None, "clearance_pending": False,
            "flame_confidence": None, "person_confidence": None, "pot_confidence": None,
            "reason": detail,
            "fault_kind": kind,
            "fault_detail": detail,
            "updated_at": _now_iso(),
            "running": runtime.is_running(),
        }
        self._log_health(runtime, "fault:" + kind, detail)
