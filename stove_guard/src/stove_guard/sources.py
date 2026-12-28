"""Frame sources: USB camera, video file, HTTP MJPEG stream, synthetic scene.

All sources return :class:`FramePacket` objects.  The synthetic source carries
injected annotations so the full pipeline (state machine, events, alerts, UI) can
be exercised without a camera or real footage; packets are labelled
``source="synthetic"`` and the UI shows that provenance instead of pretending the
frames are real.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
from typing import Any, Iterable, Sequence

import numpy as np

from .camera import open_video_capture


@dataclass(frozen=True)
class Annotation:
    """Ground truth for a simulated frame (pixel coordinates)."""

    flame: bool = False
    person: bool = False
    pot: bool = False
    flame_box: tuple[float, float, float, float] | None = None
    person_boxes: tuple[tuple[float, float, float, float], ...] = ()
    pot_box: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class FramePacket:
    frame: np.ndarray
    ts: float
    seq: int
    annotations: Annotation | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def height(self) -> int:
        return int(self.frame.shape[0]) if self.frame is not None and self.frame.size else 0

    @property
    def width(self) -> int:
        return int(self.frame.shape[1]) if self.frame is not None and self.frame.size else 0


class FrameSource:
    """Common source interface (also used by tests through fakes)."""

    kind = "unknown"
    label = ""

    def open(self) -> None:  # pragma: no cover - trivial
        return None

    def read(self) -> FramePacket | None:  # pragma: no cover - abstract
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover - trivial
        return None

    def status(self) -> dict[str, Any]:
        return {"kind": self.kind, "label": self.label}


class UsbSource(FrameSource):
    """USB/UVC camera opened through the existing fallback helper."""

    kind = "usb"

    def __init__(self, index: int = 0, width: int = 640, height: int = 480, fps: float = 15.0) -> None:
        self.index = int(index)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self._cap: Any | None = None
        self._seq = 0
        self.label = f"USB 摄像头 {self.index}"

    def open(self) -> None:
        cap = open_video_capture(self.index)
        if cap is None:
            raise RuntimeError(f"无法打开摄像头 {self.index}")
        try:
            cap.set(3, self.width)
            cap.set(4, self.height)
        except Exception:  # noqa: BLE001 - some backends reject set()
            pass
        self._cap = cap

    def read(self) -> FramePacket | None:
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        self._seq += 1
        return FramePacket(frame=frame, ts=time.time(), seq=self._seq, meta={"source": "usb"})

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

    def status(self) -> dict[str, Any]:
        return {"kind": self.kind, "label": self.label, "opened": self._cap is not None, "index": self.index}


class FileSource(FrameSource):
    """Video file, replayed frame by frame, optionally looping."""

    kind = "file"

    def __init__(self, path: str | Path, fps: float | None = None, loop: bool = True) -> None:
        self.path = Path(path)
        self.fps = float(fps or 0.0)
        self.loop = bool(loop)
        self._cap: Any | None = None
        self._seq = 0
        self.label = f"视频文件 {self.path.name}"

    def open(self) -> None:
        if not self.path.exists():
            raise FileNotFoundError(f"视频文件不存在：{self.path}")
        cap = open_video_capture(str(self.path))
        if cap is None:
            raise RuntimeError(f"无法打开视频文件：{self.path}")
        if not self.fps:
            detected = cap.get(5) or 0.0
            self.fps = float(detected) if detected and detected > 0 else 25.0
        self._cap = cap

    def read(self) -> FramePacket | None:
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            if not self.loop:
                return None
            self._cap.set(1, 0)  # CAP_PROP_POS_FRAMES
            ok, frame = self._cap.read()
            if not ok or frame is None:
                return None
        self._seq += 1
        return FramePacket(frame=frame, ts=time.time(), seq=self._seq, meta={"source": "file", "path": str(self.path)})

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

    def status(self) -> dict[str, Any]:
        return {"kind": self.kind, "label": self.label, "opened": self._cap is not None, "fps": self.fps}


class MjpegSource(FrameSource):
    """HTTP camera or MJPEG-over-HTTP publisher (``http://.../live.mjpg``)."""

    kind = "mjpeg"

    def __init__(self, url: str) -> None:
        self.url = str(url)
        self._cap: Any | None = None
        self._seq = 0
        self.label = f"网络视频流 {self.url}"

    def open(self) -> None:
        cap = open_video_capture(self.url)
        if cap is None:
            raise RuntimeError(f"无法打开视频流：{self.url}")
        self._cap = cap

    def read(self) -> FramePacket | None:
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        self._seq += 1
        return FramePacket(frame=frame, ts=time.time(), seq=self._seq, meta={"source": "mjpeg", "url": self.url})

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

    def status(self) -> dict[str, Any]:
        return {"kind": self.kind, "label": self.label, "opened": self._cap is not None, "url": self.url}


@dataclass(frozen=True)
class SceneSegment:
    """One scripted interval of the synthetic kitchen scene."""

    t: float
    flame: bool = False
    person: bool = True
    pot: bool = False
    note: str = ""

    @classmethod
    def parse(cls, raw: dict[str, Any]) -> "SceneSegment":
        return cls(
            t=max(0.0, float(raw.get("t", 0.0))),
            flame=bool(raw.get("flame", False)),
            person=bool(raw.get("person", True)),
            pot=bool(raw.get("pot", False)),
            note=str(raw.get("note", "")),
        )


DEFAULT_TIMELINE: tuple[SceneSegment, ...] = (
    SceneSegment(t=0.0, flame=True, person=True, note="有人用火"),
    SceneSegment(t=3.0, flame=True, person=False, note="人离开作业区，火焰持续"),
    SceneSegment(t=45.0, flame=False, person=False, note="关火，无人"),
    SceneSegment(t=48.0, flame=True, person=True, note="人返回并重新开火"),
)


class SyntheticSource(FrameSource):
    """Procedurally rendered kitchen scene with a scripted timeline.

    ``speed`` > 1 compresses the virtual timeline so a 45 s scenario plays in a
    few wall seconds during a demo.  Frames carry annotations, so detection is
    bypassed for this source and the UI marks the data as simulated.
    """

    kind = "synthetic"

    def __init__(
        self,
        timeline: Iterable[SceneSegment] | None = None,
        width: int = 640,
        height: int = 480,
        fps: float = 25.0,
        speed: float = 1.0,
        loop: bool = True,
        label: str = "模拟灶台画面",
    ) -> None:
        segments = sorted(list(timeline or DEFAULT_TIMELINE), key=lambda s: s.t)
        if not segments:
            raise ValueError("模拟时间线不能为空")
        if segments[0].t != 0.0:
            segments.insert(0, SceneSegment(t=0.0))
        self.segments = tuple(segments)
        self.width = int(width) if int(width) % 2 == 0 else int(width) + 1
        self.height = int(height) if int(height) % 2 == 0 else int(height) + 1
        self.fps = float(fps)
        self.speed = max(0.01, float(speed))
        self.loop = bool(loop)
        self.label = label
        self._seq = 0
        self._started_at = 0.0
        self._closed = False
        self.duration = self._duration()

    @staticmethod
    def from_script(script: Sequence[dict[str, Any]], **kwargs: Any) -> "SyntheticSource":
        return SyntheticSource([SceneSegment.parse(s) for s in script], **kwargs)

    def _duration(self) -> float:
        return max(self.segments[-1].t + 3.0, 10.0)

    def open(self) -> None:
        self._started_at = time.time()
        self._closed = False

    def close(self) -> None:
        self._closed = True

    def segment_at(self, virtual_t: float) -> SceneSegment:
        current = self.segments[0]
        for seg in self.segments:
            if seg.t <= virtual_t:
                current = seg
            else:
                break
        return current

    def read(self) -> FramePacket | None:
        if self._closed:
            return None
        if not self._started_at:
            self.open()
        elapsed = max(0.0, (time.time() - self._started_at) * self.speed)
        if elapsed > self.duration:
            if not self.loop:
                return None
            self._started_at = time.time()
            elapsed = 0.0
        seg = self.segment_at(elapsed)
        frame, ann = self.render(seg, elapsed, self._seq)
        self._seq += 1
        return FramePacket(
            frame=frame,
            ts=time.time(),
            seq=self._seq,
            annotations=ann,
            meta={"source": "synthetic", "virtual_t": round(elapsed, 2), "note": seg.note, "timeline_end": self.duration},
        )

    # ------------------------------------------------------------------ render
    def render(self, seg: SceneSegment, virtual_t: float, seq: int) -> tuple[np.ndarray, Annotation]:
        import cv2

        w, h = self.width, self.height
        rng = np.random.default_rng(seed=1000 + seq)
        base = np.linspace(70, 110, h, dtype=np.float32)[:, None].repeat(w, axis=1)
        frame = np.dstack([base * 0.92, base * 0.94, base]).astype(np.uint8)
        # counter top
        cv2.rectangle(frame, (int(w * 0.06), int(h * 0.62)), (int(w * 0.94), int(h * 0.96)), (48, 60, 72), -1)
        # stove plate
        cx, cy = int(w * 0.5), int(h * 0.76)
        cv2.ellipse(frame, (cx, cy), (int(w * 0.24), int(h * 0.075)), 0, 0, 360, (26, 30, 36), -1)
        cv2.ellipse(frame, (cx, cy), (int(w * 0.10), int(h * 0.030)), 0, 0, 360, (16, 18, 22), -1)

        flame_box = None
        pot_box = None
        if seg.pot:
            pw, ph = int(w * 0.20), int(h * 0.10)
            pot_box = (cx - pw / 2, cy - ph * 1.45, cx + pw / 2, cy - ph * 0.25)
            cv2.rectangle(
                frame,
                (int(pot_box[0]), int(pot_box[1])),
                (int(pot_box[2]), int(pot_box[3])),
                (120, 120, 126),
                -1,
            )
            cv2.ellipse(frame, (cx, int(pot_box[1])), (pw // 2, max(4, ph // 5)), 0, 0, 360, (150, 152, 160), -1)
        if seg.flame:
            flicker = 0.75 + 0.25 * abs(np.sin(seq * 0.45))
            fw, fh = int(w * 0.20 * flicker), int(h * 0.11 * flicker)
            flame_box = (cx - fw / 2, cy - fh * 0.9, cx + fw / 2, cy + fh * 0.3)
            for i in range(3):
                colour = [(0, 90, 255), (0, 140, 255), (30, 200, 255)][i]
                dx = int(rng.integers(-fw // 6, fw // 6 + 1))
                dy = int(rng.integers(-fh // 8, fh // 8 + 1))
                cv2.ellipse(
                    frame,
                    (cx + dx, cy + dy),
                    (max(3, fw // 2 - i * fw // 6), max(3, fh // 2 - i * fh // 7)),
                    0,
                    0,
                    360,
                    colour,
                    -1,
                )
        person_boxes: list[tuple[float, float, float, float]] = []
        if seg.person:
            # walk in from the left edge during the first second of the segment
            px = int(w * (0.30 + 0.20 * min(1.0, virtual_t / max(0.1, seg.t + 1.0))))
            py = int(h * 0.50)
            body_w, body_h = int(w * 0.16), int(h * 0.42)
            x1, y1 = px - body_w // 2, py - body_h
            x2, y2 = px + body_w // 2, py + int(h * 0.10)
            cv2.rectangle(frame, (x1, y1 + body_h // 4), (x2, y2), (96, 72, 58), -1)
            head_r = max(8, int(w * 0.045))
            cv2.circle(frame, (px, y1 + head_r), head_r, (150, 130, 118), -1)
            person_boxes.append((float(x1), float(y1), float(x2), float(y2)))

        noise = rng.integers(-3, 4, size=(h, w, 1), dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        ann = Annotation(
            flame=bool(seg.flame),
            person=bool(seg.person),
            pot=bool(seg.pot),
            flame_box=tuple(round(v, 1) for v in flame_box) if flame_box else None,
            person_boxes=tuple(tuple(round(v, 1) for v in box) for box in person_boxes),
            pot_box=tuple(round(v, 1) for v in pot_box) if pot_box else None,
        )
        return frame, ann

    def status(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "label": self.label,
            "speed": self.speed,
            "fps": self.fps,
            "duration": self.duration,
            "segments": [{"t": s.t, "flame": s.flame, "person": s.person, "note": s.note} for s in self.segments],
        }


def source_from_spec(spec: dict[str, Any] | str) -> FrameSource:
    """Build a source from a config spec: ``0`` / ``"file.mp4"`` / ``"http://..."`` / dict."""
    if isinstance(spec, (int,)) or (isinstance(spec, str) and spec.strip().isdigit()):
        return UsbSource(int(str(spec).strip()))
    if isinstance(spec, dict):
        kind = str(spec.get("kind") or "").lower()
        if kind in {"usb", "camera"}:
            return UsbSource(int(spec.get("index", 0)), int(spec.get("width", 640)), int(spec.get("height", 480)))
        if kind == "file":
            return FileSource(spec["path"], fps=spec.get("fps"), loop=bool(spec.get("loop", True)))
        if kind in {"mjpeg", "http", "url"}:
            return MjpegSource(str(spec["url"]))
        if kind in {"synthetic", "simulated", "sim"}:
            return SyntheticSource.from_script(
                list(spec.get("timeline") or []),
                width=int(spec.get("width", 640)),
                height=int(spec.get("height", 480)),
                fps=float(spec.get("fps", 25)),
                speed=float(spec.get("speed", 1.0)),
                loop=bool(spec.get("loop", True)),
                label=str(spec.get("label", "模拟画面")),
            )
        raise ValueError(f"未知的视频源类型：{kind}")
    text = str(spec).strip()
    if text.lower().startswith(("http://", "https://", "rtsp://")):
        return MjpegSource(text)
    if text.lower().startswith("synthetic"):
        # ``synthetic`` plays at real speed; ``synthetic:6`` compresses time for demos.
        speed = 1.0
        if ":" in text:
            try:
                speed = float(text.split(":", 1)[1])
            except ValueError:
                speed = 1.0
        return SyntheticSource(speed=max(0.01, speed))
    return FileSource(text)


class LatestFrame:
    """Thread-safe holder for the newest JPEG preview of one camera."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jpeg = b""
        self._ts = 0.0

    def set(self, jpeg: bytes, ts: float) -> None:
        with self._lock:
            self._jpeg = jpeg
            self._ts = ts

    def get(self) -> tuple[bytes, float]:
        with self._lock:
            return self._jpeg, self._ts
