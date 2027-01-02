"""Temporal de-bouncing: a detection only counts when it persists.

A single mis-detected frame must not change the risk state, and a person who
briefly bends out of frame must not be treated as gone.  Both cases are handled
by a sliding-window ratio vote instead of a single-frame decision.
"""

from __future__ import annotations

from collections import deque
import math


# Shared by YAML validation, SQLite settings and the per-frame pipeline.
DEFAULT_VOTES = {
    "flame_vote_window_seconds": 1.0,
    "flame_vote_ratio": 0.6,
    "person_vote_window_seconds": 2.0,
    "person_vote_ratio": 0.5,
    "min_vote_samples": 3,
}


class VoteWindow:
    """Sliding-window majority vote over boolean detections.

    ``update(hit, ts)`` returns True when at least ``min_samples`` frames fall
    inside the window and the fraction of hits reaches ``ratio``.
    """

    def __init__(self, window_seconds: float, ratio: float, min_samples: int = 3) -> None:
        if not math.isfinite(window_seconds) or window_seconds < 0:
            raise ValueError("窗口长度必须是 ≥ 0 的有限秒数")
        if not math.isfinite(ratio) or not 0 <= ratio <= 1:
            raise ValueError("命中比例必须在 [0, 1] 区间")
        if min_samples < 1:
            raise ValueError("min_samples 必须 ≥ 1")
        self.window_seconds = float(window_seconds)
        self.ratio = float(ratio)
        self.min_samples = int(min_samples)
        self._samples: deque[tuple[float, bool]] = deque()
        self._last_ts: float | None = None

    def reset(self) -> None:
        self._samples.clear()
        self._last_ts = None

    def update(self, hit: bool, ts: float, *, sparse_gap: float = 0.0) -> bool:
        if not math.isfinite(ts):
            raise ValueError("时间戳必须是有限数字")
        if self._last_ts is not None and ts < self._last_ts:
            raise ValueError("时间戳必须单调不减")
        if sparse_gap and self._last_ts is not None:
            if ts - self._last_ts > sparse_gap:
                self.reset()
            elif ts == self._last_ts:
                self._samples.pop()
        self._last_ts = ts
        if self.window_seconds == 0:
            self._samples.clear()
            self._samples.append((ts, bool(hit)))
            return bool(hit)
        self._samples.append((ts, bool(hit)))
        cutoff = ts - self.window_seconds
        # At low FPS keep the most recent quorum only while samples are contiguous.
        minimum = self.min_samples if sparse_gap else 0
        while len(self._samples) > minimum and self._samples[0][0] < cutoff:
            self._samples.popleft()
        if len(self._samples) < self.min_samples:
            return False
        hits = sum(1 for _, value in self._samples if value)
        return hits / len(self._samples) >= self.ratio

    def confirm_since(self, first_ts: float) -> None:
        """Promote only observed samples in a verified contiguous candidate run."""
        for index in range(len(self._samples) - 1, -1, -1):
            ts, hit = self._samples[index]
            if ts < first_ts:
                break
            if not hit:
                self._samples[index] = (ts, True)

    @property
    def sample_count(self) -> int:
        return len(self._samples)
