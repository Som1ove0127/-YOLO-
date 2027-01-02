"""Per-frame pipeline: health check → detection → temporal de-bouncing.

The output :class:`Observation` is what the risk state machine consumes.  A frame
that cannot be trusted (black, frozen, stale, model failure) becomes
``valid=False`` with a fault kind; it must never be reported as "no flame".
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .detector import Box, FrameDetection, StoveDetector
from .filters import DEFAULT_VOTES, VoteWindow
from .health import FrameHealthMonitor, HealthConfig
from .sources import FramePacket
from .state_machine import Tick


@dataclass(frozen=True)
class TemporalConfig:
    flame_window: float = DEFAULT_VOTES["flame_vote_window_seconds"]
    flame_ratio: float = DEFAULT_VOTES["flame_vote_ratio"]
    person_window: float = DEFAULT_VOTES["person_vote_window_seconds"]
    person_ratio: float = DEFAULT_VOTES["person_vote_ratio"]
    min_samples: int = DEFAULT_VOTES["min_vote_samples"]
    max_frame_age: float = 5.0
    sample_interval: float = 0.2

    def copy(self, **overrides: Any) -> "TemporalConfig":
        data = {
            "flame_window": self.flame_window,
            "flame_ratio": self.flame_ratio,
            "person_window": self.person_window,
            "person_ratio": self.person_ratio,
            "min_samples": self.min_samples,
            "max_frame_age": self.max_frame_age,
            "sample_interval": self.sample_interval,
        }
        data.update(overrides)
        return TemporalConfig(**data)


@dataclass(frozen=True)
class Observation:
    ts: float
    valid: bool
    flame: bool
    person: bool
    pot: bool | None = None
    flame_confidence: float = 0.0
    person_confidence: float = 0.0
    pot_confidence: float = 0.0
    flame_source: str = "none"
    persons: int = 0
    fault_kind: str = ""
    fault_detail: str = ""
    frame_age: float = 0.0
    frame_width: int = 0
    frame_height: int = 0
    boxes: tuple[Box, ...] = ()
    simulated: bool = False
    pot_pending: bool = False
    # Zone-filtered evidence before window voting, including confirmed zoom.
    frame_flame: bool | None = None
    frame_person: bool | None = None

    def to_tick(self, ts: float) -> Tick:
        return Tick(
            ts=ts, flame=self.flame, person=self.person, pot=self.pot,
            healthy=self.valid, fault_kind=self.fault_kind, fault_detail=self.fault_detail,
            flame_confidence=self.flame_confidence,
            frame_flame=self.frame_flame, frame_person=self.frame_person,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "ts": round(self.ts, 3),
            "valid": self.valid,
            "flame": self.flame,
            "person": self.person,
            "frame_flame": self.frame_flame,
            "frame_person": self.frame_person,
            "pot": self.pot,
            "pot_pending": self.pot_pending,
            "flame_confidence": round(self.flame_confidence, 3),
            "person_confidence": round(self.person_confidence, 3),
            "flame_source": self.flame_source,
            "persons": self.persons,
            "fault_kind": self.fault_kind,
            "fault_detail": self.fault_detail,
            "frame_age": round(self.frame_age, 3),
            "simulated": self.simulated,
        }


class TemporalFilter:
    """Turn raw packets into de-bounced, health-checked observations."""

    def __init__(
        self,
        detector: StoveDetector | None = None,
        config: TemporalConfig | None = None,
        health_config: HealthConfig | None = None,
    ) -> None:
        self.detector = detector
        self.config = config or TemporalConfig()
        self.health = FrameHealthMonitor(health_config)
        self._flame_vote = VoteWindow(self.config.flame_window, self.config.flame_ratio, self.config.min_samples)
        self._person_vote = VoteWindow(self.config.person_window, self.config.person_ratio, self.config.min_samples)
        self._pending: tuple[Box, float, int] | None = None
        self._streak_start = 0.0
        self._pot_tracks: list[tuple[Box, float, int]] = []
        self._trim = 0.04  # ignore the border band when measuring brightness
        self._video_sequence: tuple[int, float] | None = None
        self._script_sequence: tuple[int, float] | None = None

    def reset(self) -> None:
        self._reset_votes()
        self.health.reset()
        self._script_sequence = None
        self._video_sequence = None

    def _reset_votes(self) -> None:
        """Drop pending votes but keep the health counters (freeze detection)."""
        self._pending = None
        self._pot_tracks.clear()
        self._flame_vote.reset()
        self._person_vote.reset()

    @staticmethod
    def _overlap(a: Box, b: Box) -> float:
        width = max(0, min(a.x2, b.x2) - max(a.x1, b.x1))
        height = max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
        intersection = width * height
        union = a.area + b.area - intersection
        return intersection / union if union > 0 else 0.

    def _stable_cookware(self, raw: FrameDetection, ts: float, gap: float) -> FrameDetection:
        """Only draw currently visible, confirmed pots in calibrated video."""
        previous, self._pot_tracks = self._pot_tracks, []
        if (not isinstance(self.detector, StoveDetector) or not self.detector.stove_zone
                or raw.pot_present is None):
            return raw
        pots = [b for b in raw.boxes if b.label.casefold() == "cookware"]
        if not pots:
            return raw
        remaining = [(b, n) for b, last, n in previous if 0 < ts - last <= gap]
        confirmed = []
        for box in sorted(pots, key=lambda b: -b.confidence):
            if not self.detector._flame_in_stove_zone(box, raw.frame_width, raw.frame_height):
                continue
            match = max(remaining, key=lambda old: self._overlap(old[0], box), default=None)
            streak = 1
            if match is not None and self._overlap(match[0], box) >= .25:
                remaining.remove(match)
                streak = min(3, match[1] + 1)
            self._pot_tracks.append((box, ts, streak))
            if streak == 3:
                confirmed.append(box)
        boxes = tuple(b for b in raw.boxes if b.label.casefold() != "cookware")
        state = True if confirmed else None if self._pot_tracks else False
        return replace(raw, boxes=boxes + tuple(confirmed), pot_present=state,
                       pot_confidence=max((b.confidence for b in confirmed), default=0.))

    def _confirm_local(self, box: Box | None, ts: float, gap: float = 0.6) -> bool:
        previous, self._pending = self._pending, None
        if box is None:
            return False
        count = 1
        if previous:
            old, last, streak = previous
            if 0 < ts - last <= gap and self._overlap(old, box) >= .25:
                count = streak + 1
        if count == 1:
            self._streak_start = ts
        self._pending = box, ts, count
        return count >= 3

    def process(self, packet: FramePacket, now: float | None = None) -> Observation:
        import time

        now = time.time() if now is None else now
        frame = packet.frame
        if frame is None or getattr(frame, "size", 0) == 0:
            self.reset()
            return Observation(ts=now, valid=False, flame=False, person=False, fault_kind="empty_frame", fault_detail="未取到画面")

        age = max(0.0, now - packet.ts)
        height, width = frame.shape[:2]
        if age > self.config.max_frame_age:
            self.reset()
            return Observation(
                ts=now,
                valid=False,
                flame=False,
                person=False,
                fault_kind="stale_frame",
                fault_detail=f"画面已过期 {age:.1f}s（可能是旧帧或断流）",
                frame_age=age,
                frame_width=width,
                frame_height=height,
            )

        # A paused-looking scripted room can legitimately be pixel-identical.
        # Only our annotated synthetic source may use advancing sequence/time
        # as its heartbeat. Real cameras always retain pixel freeze detection.
        script_live = False
        if packet.annotations is not None and (packet.meta or {}).get("source") == "synthetic":
            previous = self._script_sequence
            script_live = previous is None or (packet.seq > previous[0] and packet.ts > previous[1])
            self._script_sequence = (packet.seq, packet.ts)
        meta = packet.meta or {}
        advancing = False
        if meta.get("source") == "file" and meta.get("replay_clock"):
            position = float(meta.get("position_seconds", 0))
            last = self._video_sequence
            advancing = last is not None and packet.seq > last[0] and position > last[1]
            self._video_sequence = (packet.seq, position)
        verdict = self.health.check(frame, check_motion=not script_live, advancing_video=advancing)
        if not verdict.ok:
            self.reset()
            return Observation(
                ts=now,
                valid=False,
                flame=False,
                person=False,
                fault_kind=verdict.kind,
                fault_detail=verdict.detail,
                simulated=packet.annotations is not None,
                flame_source="simulated" if packet.annotations is not None else "none",
                frame_age=age,
                frame_width=width,
                frame_height=height,
            )

        simulated = packet.annotations is not None
        if simulated:
            ann = packet.annotations
            raw = FrameDetection(
                ts=now,
                flame_present=bool(ann.flame),
                flame_confidence=1.0 if ann.flame else 0.0,
                person_present=bool(ann.person),
                person_confidence=1.0 if ann.person else 0.0,
                persons_in_work_zone=len(ann.person_boxes) if ann.person else 0,
                pot_present=bool(ann.pot),
                pot_confidence=1.0 if ann.pot else 0.0,
                boxes=(
                    tuple(Box(*box, 1.0, "person") for box in ann.person_boxes if ann.person)
                    + ((Box(*ann.flame_box, 1.0, "flame"),) if ann.flame and ann.flame_box else ())
                    + ((Box(*ann.pot_box, 1.0, "cookware"),) if ann.pot and ann.pot_box else ())
                ),
                source="synthetic",
                frame_width=width,
                frame_height=height,
            )
            flame_source = "simulated"
        else:
            if self.detector is None:
                raw = FrameDetection(ts=now, source="none", error="detector_missing", frame_width=width, frame_height=height)
            else:
                raw = self.detector.detect(frame, now)
            flame_source = raw.source

        if not raw.valid:
            self._reset_votes()
            return Observation(
                ts=now,
                valid=False,
                flame=False,
                person=False,
                fault_kind="model_unavailable" if raw.source in {"none", "heuristic"} else "inference_error",
                fault_detail=raw.error or "检测模型不可用",
                frame_age=age,
                frame_width=width,
                frame_height=height,
                flame_source=flame_source,
                simulated=simulated,
            )

        if self.detector is not None and not simulated and self.detector.mode == "heuristic":
            # No person model at all: attendance cannot be judged, so监测不可用.
            self.reset()
            return Observation(
                ts=now,
                valid=False,
                flame=False,
                person=False,
                fault_kind="person_detector_missing",
                fault_detail="未加载人体检测权重，无法判定是否有人看火",
                frame_age=age,
                frame_width=width,
                frame_height=height,
                flame_source=flame_source,
                simulated=simulated,
            )

        meta = packet.meta or {}
        vote_time = meta.get("position_seconds", now) if meta.get("replay_clock") else now
        speed = float(meta.get("speed", 1)) if meta.get("replay_clock") else 1
        interval = float(meta.get("sample_interval", self.config.sample_interval)) * speed
        gap = max(1.0, interval * 1.25)
        if simulated:
            self._pot_tracks.clear()
        else:
            raw = self._stable_cookware(raw, vote_time, max(.6, interval * 1.25))
        candidate = raw.local_candidate
        # A strong in-zone detection between two secondary detections is
        # positive evidence at that location, not a break in the streak.
        evidence = candidate
        if not simulated and raw.flame_present and isinstance(self.detector, StoveDetector) and self.detector.config.stove_zoom:
            evidence = max(
                (b for b in raw.boxes if b.label.casefold() in {"flame", "gas-stove-flame", "flame-under-pot"}
                 and self.detector._flame_in_stove_zone(b, width, height)),
                key=lambda b: b.confidence, default=None,
            )
        confirmed = self._confirm_local(evidence, vote_time, max(0.6, interval * 1.25))
        if confirmed and raw.flame_present:
            # The primary model corroborates the same uninterrupted run.
            # Do not backdate alerts, fill missing frames or redraw old boxes.
            self._flame_vote.confirm_since(self._streak_start)
        if candidate is not None and confirmed:
            raw = replace(raw, flame_present=True, flame_confidence=candidate.confidence, boxes=raw.boxes + (candidate,))
            flame_source = "stove_zoom"
        flame = self._flame_vote.update(raw.flame_present, vote_time, sparse_gap=gap)
        person = self._person_vote.update(raw.person_present, vote_time, sparse_gap=gap)
        return Observation(
            ts=now,
            valid=True,
            flame=flame,
            person=person,
            frame_flame=raw.flame_present,
            frame_person=raw.person_present,
            pot=raw.pot_present,
            pot_pending=raw.pot_present is None and bool(self._pot_tracks),
            flame_confidence=raw.flame_confidence if flame else 0.0,
            person_confidence=raw.person_confidence if person else 0.0,
            pot_confidence=raw.pot_confidence if raw.pot_present is True else 0.0,
            flame_source=flame_source,
            persons=raw.persons_in_work_zone,
            frame_age=age,
            frame_width=width,
            frame_height=height,
            boxes=raw.boxes,
            simulated=simulated,
        )

def overlay(frame: np.ndarray, observation: Observation, stove_zone: Any = None, work_zone: Any = None, *, show_zones: bool = False) -> np.ndarray:
    """Draw current-frame boxes. Calibration polygons are opt-in guides."""
    import cv2
    from .visualization import draw_boxes

    canvas = draw_boxes(frame, observation.boxes if observation.valid else (), simulated=observation.simulated)
    height, width = canvas.shape[:2]
    for zone, colour in ((stove_zone, (160, 170, 180)), (work_zone, (160, 170, 180))):
        if not show_zones:
            break
        if zone is None:
            continue
        pts = np.array([(int(x * width), int(y * height)) for x, y in zone.points], dtype=np.int32)
        cv2.polylines(canvas, [pts], True, colour, 2)
    return canvas
