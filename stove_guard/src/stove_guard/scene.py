"""Frame-level scene interpretation for the stove work zone."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable


@dataclass(frozen=True)
class Detection:
    """One detector result with pixel coordinates in xyxy order."""

    class_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        if not self.class_name.strip():
            raise ValueError("class_name must not be empty")
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be finite and between 0 and 1")
        if len(self.xyxy) != 4 or not all(math.isfinite(value) for value in self.xyxy):
            raise ValueError("xyxy must contain four finite coordinates")
        x1, y1, x2, y2 = self.xyxy
        if x2 < x1 or y2 < y1:
            raise ValueError("xyxy coordinates must be ordered as x1, y1, x2, y2")


@dataclass(frozen=True)
class StoveZone:
    """A normalized polygon covering the stove and the nearby work area."""

    points: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        if len(self.points) < 3:
            raise ValueError("a stove zone needs at least three polygon points")
        for x, y in self.points:
            if not math.isfinite(x) or not math.isfinite(y) or not 0.0 <= x <= 1.0 or not 0.0 <= y <= 1.0:
                raise ValueError("stove-zone points must be finite normalized coordinates")

    def contains_normalized(self, point: tuple[float, float]) -> bool:
        """Return whether a point lies inside or on the polygon boundary."""
        x, y = point
        inside = False
        points = self.points
        for index, (x1, y1) in enumerate(points):
            x2, y2 = points[(index + 1) % len(points)]
            cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
            if abs(cross) <= 1e-9 and min(x1, x2) - 1e-9 <= x <= max(x1, x2) + 1e-9 and min(y1, y2) - 1e-9 <= y <= max(y1, y2) + 1e-9:
                return True
            if (y1 > y) != (y2 > y):
                crossing_x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                if x < crossing_x:
                    inside = not inside
        return inside

    def contains_pixel(self, point: tuple[float, float], frame_size: tuple[int, int]) -> bool:
        width, height = frame_size
        if width <= 0 or height <= 0:
            raise ValueError("frame width and height must be positive")
        return self.contains_normalized((point[0] / width, point[1] / height))


@dataclass(frozen=True)
class SceneObservation:
    """Whether a valid frame shows flame in the stove zone and a nearby person."""

    valid: bool
    flame_present: bool = False
    person_present: bool = False

    @classmethod
    def unavailable(cls) -> "SceneObservation":
        return cls(valid=False)


class SceneAnalyzer:
    """Convert detections into a stove-zone observation.

    Flame boxes use their center point. Person boxes use their bottom-center
    point, which approximates where a standing person occupies the work area.
    """

    def __init__(
        self,
        zone: StoveZone,
        confidence_threshold: float = 0.25,
        flame_class: str = "flame",
        person_class: str = "person",
    ) -> None:
        if not math.isfinite(confidence_threshold) or not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        self.zone = zone
        self.confidence_threshold = confidence_threshold
        self.flame_class = flame_class
        self.person_class = person_class

    def analyze(self, detections: Iterable[Detection], frame_size: tuple[int, int]) -> SceneObservation:
        width, height = frame_size
        if width <= 0 or height <= 0:
            raise ValueError("frame width and height must be positive")
        flame_present = False
        person_present = False

        for detection in detections:
            if detection.confidence < self.confidence_threshold:
                continue
            x1, y1, x2, y2 = detection.xyxy
            if detection.class_name == self.flame_class:
                point = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
                flame_present |= self.zone.contains_pixel(point, frame_size)
            elif detection.class_name == self.person_class:
                point = ((x1 + x2) / 2.0, y2)
                person_present |= self.zone.contains_pixel(point, frame_size)
            if flame_present and person_present:
                break

        return SceneObservation(valid=True, flame_present=flame_present, person_present=person_present)
