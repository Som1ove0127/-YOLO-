"""Frame health checks: black frames, frozen frames and resolution surprises.

A camera that keeps delivering the same picture, or a lens that is covered, must
be reported as "monitoring unavailable" instead of being treated as a safe
kitchen.  These checks are deliberately cheap (grayscale downscale + absdiff).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

THUMB_SIZE = (64, 48)


@dataclass(frozen=True)
class HealthVerdict:
    ok: bool
    kind: str = ""
    detail: str = ""


@dataclass(frozen=True)
class HealthConfig:
    black_mean: float = 25.0
    black_std: float = 6.0
    frozen_diff: float = 0.5
    frozen_frames: int = 10
    min_width: int = 64
    min_height: int = 48

    def __post_init__(self) -> None:
        for name, value in (
            ("black_mean", self.black_mean),
            ("black_std", self.black_std),
            ("frozen_diff", self.frozen_diff),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} 必须是 ≥0 的有限数字")
        if self.frozen_frames < 0:
            raise ValueError("frozen_frames 必须 ≥ 0")
        if self.min_width < 1 or self.min_height < 1:
            raise ValueError("最小分辨率必须为正数")


class FrameHealthMonitor:
    """Stateful checker: keeps the previous thumbnail and a frozen-frame counter."""

    def __init__(self, config: HealthConfig | None = None) -> None:
        self.config = config or HealthConfig()
        self._previous: np.ndarray | None = None
        self._frozen_run = 0
        self._last_shape: tuple[int, int] | None = None

    def reset(self) -> None:
        self._previous = None
        self._frozen_run = 0
        self._last_shape = None

    def check(self, frame: np.ndarray | None, *, check_motion: bool = True, advancing_video: bool = False) -> HealthVerdict:
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return HealthVerdict(False, "invalid", "空帧")
        if frame.ndim < 2:
            return HealthVerdict(False, "invalid", "帧维度异常")
        height, width = frame.shape[:2]
        if width < self.config.min_width or height < self.config.min_height:
            return HealthVerdict(False, "resolution", f"分辨率过低 {width}x{height}")
        shape = (width, height)
        if self._last_shape is not None and shape != self._last_shape:
            previous_shape = self._last_shape
            self._last_shape = shape
            self._previous = None
            self._frozen_run = 0
            return HealthVerdict(False, "resolution", f"分辨率变化 {previous_shape} → {shape}")
        self._last_shape = shape

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        thumb = cv2.resize(gray, THUMB_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
        mean = float(thumb.mean())
        std = float(thumb.std())
        if mean < self.config.black_mean and std < self.config.black_std:
            self._previous = thumb
            return HealthVerdict(False, "black", f"黑帧 亮度均值={mean:.1f} 标准差={std:.1f}")

        if not check_motion:
            self._frozen_run = 0
        if check_motion and self._previous is not None and self.config.frozen_frames > 0:
            delta = np.abs(thumb - self._previous)
            difference = float(delta.mean())
            # In fixed-view recordings a moving flame occupies very few pixels.
            # Require actual local motion as well as an advancing decoder clock.
            local_motion = advancing_video and np.count_nonzero(delta >= 4) >= 4
            if difference < self.config.frozen_diff and not local_motion:
                self._frozen_run += 1
                if self._frozen_run >= self.config.frozen_frames:
                    self._previous = thumb
                    return HealthVerdict(
                        False,
                        "frozen",
                        f"连续 {self._frozen_run} 帧画面无变化（帧差 {difference:.3f}）",
                    )
            else:
                self._frozen_run = 0
        self._previous = thumb
        return HealthVerdict(True)
