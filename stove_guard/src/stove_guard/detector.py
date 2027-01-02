"""Independent flame, person, and cookware detectors for one camera frame.

Two backends share one interface:

* **custom weights** – a fine-tuned YOLOv8 model whose class ids are configured
  via ``flame_class_ids`` / ``person_class_ids`` (the training script produces
  exactly that layout);
* **COCO fallback** – stock ``yolo11n`` for the ``person`` class plus a warm-colour
  prior inside the stove zone for the flame.  The prior is explicitly a fallback:
  it exists so the system can run end-to-end before a dedicated flame dataset is
  trained, and the UI labels it as such.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any, Iterable, Sequence

import numpy as np

Point = tuple[float, float]


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else high if value > high else value


@dataclass(frozen=True)
class Box:
    """Axis-aligned box in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 0.0
    label: str = ""

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def foot_point(self) -> Point:
        return ((self.x1 + self.x2) / 2.0, self.y2)

    def as_list(self) -> list[float]:
        return [round(self.x1, 1), round(self.y1, 1), round(self.x2, 1), round(self.y2, 1)]


@dataclass(frozen=True)
class Zone:
    """Normalised polygon (0..1) drawn once per camera in the calibration page."""

    points: tuple[Point, ...]
    name: str = "zone"

    @classmethod
    def from_dict(cls, raw: Any, name: str = "zone") -> "Zone | None":
        if not raw:
            return None
        if isinstance(raw, dict):
            raw_points = raw.get("points") or []
            name = str(raw.get("name") or name)
        else:
            raw_points = raw
        points: list[Point] = []
        for item in raw_points:
            try:
                x, y = float(item[0]), float(item[1])
            except (TypeError, ValueError, IndexError):
                return None
            points.append((_clamp(x, 0.0, 1.0), _clamp(y, 0.0, 1.0)))
        if len(points) < 3:
            return None
        return cls(tuple(points), name)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "points": [[round(x, 4), round(y, 4)] for x, y in self.points]}

    def pixel_points(self, width: int, height: int) -> list[Point]:
        return [(x * width, y * height) for x, y in self.points]

    def contains(self, x: float, y: float) -> bool:
        """Ray casting; points are normalised coordinates."""
        inside = False
        pts = self.points
        n = len(pts)
        j = n - 1
        for i in range(n):
            xi, yi = pts[i]
            xj, yj = pts[j]
            if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
                inside = not inside
            j = i
        return inside

    def contains_pixel(self, x: float, y: float, width: int, height: int) -> bool:
        if width <= 0 or height <= 0:
            return False
        return self.contains(x / width, y / height)

    def bounds_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        xs = [x * width for x, _ in self.points]
        ys = [y * height for _, y in self.points]
        return (
            max(0, int(min(xs))),
            max(0, int(min(ys))),
            min(width, int(max(xs) + 0.999)),
            min(height, int(max(ys) + 0.999)),
        )

    def overlap_ratio(self, box: Box, width: int, height: int) -> float:
        """Share of the box area that falls inside the polygon (approximate grid)."""
        if box.area <= 0 or width <= 0 or height <= 0:
            return 0.0
        steps = 6
        hits = 0
        for ix in range(steps):
            for iy in range(steps):
                px = box.x1 + box.width * (ix + 0.5) / steps
                py = box.y1 + box.height * (iy + 0.5) / steps
                if self.contains_pixel(px, py, width, height):
                    hits += 1
        return hits / float(steps * steps)

    def is_valid(self) -> bool:
        return len(self.points) >= 3 and len({p for p in self.points}) >= 3


@dataclass(frozen=True)
class FrameDetection:
    """Detection result for a single frame, already mapped to the configured zones."""

    ts: float
    flame_present: bool = False
    flame_confidence: float = 0.0
    person_present: bool = False
    person_confidence: float = 0.0
    persons_in_work_zone: int = 0
    # None means this backend cannot observe cookware. False is reserved for a
    # backend that has an explicit cookware class and found no matching object.
    pot_present: bool | None = None
    pot_confidence: float = 0.0
    boxes: tuple[Box, ...] = ()
    source: str = "none"
    frame_width: int = 0
    frame_height: int = 0
    error: str = ""
    local_candidate: Box | None = None

    @property
    def valid(self) -> bool:
        return not self.error

    def as_dict(self) -> dict[str, Any]:
        return {
            "ts": round(self.ts, 3),
            "flame_present": self.flame_present,
            "flame_confidence": round(self.flame_confidence, 3),
            "person_present": self.person_present,
            "person_confidence": round(self.person_confidence, 3),
            "persons_in_work_zone": self.persons_in_work_zone,
            "pot_present": self.pot_present,
            "pot_confidence": round(self.pot_confidence, 3),
            "source": self.source,
            "boxes": [b.as_list() for b in self.boxes],
            "error": self.error,
        }


@dataclass
class DetectorConfig:
    """Model and zone configuration for one camera."""

    weights: str | None = None
    coco_model: str = "models/pretrained/yolo11n.pt"
    conf: float = 0.35
    flame_conf: float = 0.45
    person_conf: float = 0.40
    cookware_conf: float = 0.35
    imgsz: int = 640
    device: str = "cpu"
    flame_class_ids: tuple[int, ...] = (1,)
    person_class_ids: tuple[int, ...] = (0,)
    pot_class_ids: tuple[int, ...] = (2,)
    cookware_weights: str | None = None
    use_flame_heuristic: bool = True
    heuristic_saturation: int = 110
    heuristic_value: int = 150
    heuristic_min_ratio: float = 0.02
    threads: int = 2
    low_light: bool = False
    stove_zoom: bool = False
    blue_weights: str | None = None
    cookware_imgsz: int | None = None
    flame_imgsz: int | None = None
    warm_weights: str | None = None
    flame_views: bool = False
    flame_helpers: tuple[str, ...] = ()
    flame_equal: bool = False
    flame_profile: str = ""

    def copy(self, **overrides: Any) -> "DetectorConfig":
        data = {
            "weights": self.weights,
            "coco_model": self.coco_model,
            "conf": self.conf,
            "flame_conf": self.flame_conf,
            "person_conf": self.person_conf,
            "cookware_conf": self.cookware_conf,
            "imgsz": self.imgsz,
            "device": self.device,
            "flame_class_ids": self.flame_class_ids,
            "person_class_ids": self.person_class_ids,
            "pot_class_ids": self.pot_class_ids,
            "cookware_weights": self.cookware_weights,
            "low_light": self.low_light,
            "stove_zoom": self.stove_zoom,
            "blue_weights": self.blue_weights,
            "cookware_imgsz": self.cookware_imgsz,
            "flame_imgsz": self.flame_imgsz,
            "warm_weights": self.warm_weights,
            "flame_views": self.flame_views,
            "flame_helpers": self.flame_helpers,
            "flame_equal": self.flame_equal,
            "flame_profile": self.flame_profile,
            "use_flame_heuristic": self.use_flame_heuristic,
            "heuristic_saturation": self.heuristic_saturation,
            "heuristic_value": self.heuristic_value,
            "heuristic_min_ratio": self.heuristic_min_ratio,
            "threads": self.threads,
        }
        data.update(overrides)
        return DetectorConfig(**data)


def warm_flame_ratio(frame: np.ndarray, saturation: int, value: int) -> float:
    """Share of clearly warm, bright pixels (BGR input, HSV test)."""
    if frame is None or frame.size == 0:
        return 0.0
    import cv2

    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    warm = ((hue <= 25) | (hue >= 335)) & (sat >= saturation) & (val >= value)
    total = warm.size
    return float(np.count_nonzero(warm)) / float(total) if total else 0.0


def flame_input_size(frame: np.ndarray, size: int, low_light: bool) -> int:
    """Only increase the default flame resolution for very dark BGR images."""
    if not low_light or size != 640:
        return size
    import cv2

    gray = cv2.cvtColor(frame[::8, ::8], cv2.COLOR_BGR2GRAY)
    return 832 if gray.mean() < 50 else size


class _YoloBackend:
    """Thin wrapper around ultralytics so the heavy import stays lazy."""

    def __init__(self, weights: str, imgsz: int, device: str, half: bool = False, *, iou: float | None = None) -> None:
        from ultralytics import YOLO  # imported here: ~2s and optional dependency

        self._model = YOLO(weights)
        self._imgsz = imgsz
        self.low_light = False
        self.last_size = imgsz
        self._device = device
        self._half = half
        self._iou = iou
        self.flame_views = False
        self.flame_helpers = ()
        self.flame_equal = False
        self.em_models = None
        self._view_predictor = None
        names = self._model.names
        self._names = {int(k): str(v) for k, v in (names.items() if isinstance(names, dict) else enumerate(names))}
        # The R19 single-class exports use different names. Normalize at the
        # adapter boundary so loading, secondary passes and overlays agree.
        if len(self._names) == 1 and 0 in self._names:
            label = self._names[0]
            self._names[0] = {"fire": "flame", "pot": "cookware"}.get(label.casefold(), label)

    def class_name(self, index: int) -> str:
        return self._names.get(int(index), str(index))

    @property
    def class_names(self) -> dict[int, str]:
        return dict(self._names)

    def predict(self, frame: np.ndarray, conf: float) -> list[tuple[int, float, tuple[float, float, float, float]]]:
        self.last_size = flame_input_size(frame, self._imgsz, self.low_light)
        if self.em_models is not None:
            from .flame_wbf import predict_em
            return predict_em(frame, self.em_models, self._device, conf)
        extra = {}
        if self.flame_views:
            from .flame_views import image_predictor
            # Ultralytics recreates the predictor and reloads helpers on class changes.
            if self._view_predictor is None:
                self._view_predictor = image_predictor(self.flame_helpers, equal=self.flame_equal)
            extra["predictor"] = self._view_predictor
        result = self._model.predict(
            source=frame,
            **extra,
            imgsz=self.last_size,
            conf=conf,
            device=self._device,
            half=self._half,
            **({"iou": self._iou} if self._iou is not None else {}),
            verbose=False,
        )[0]
        rows: list[tuple[int, float, tuple[float, float, float, float]]] = []
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return rows
        for box in boxes:
            cls_id = int(box.cls[0]) if hasattr(box, "cls") else -1
            score = float(box.conf[0]) if hasattr(box, "conf") else 0.0
            coords = box.xyxy[0].tolist() if hasattr(box, "xyxy") else [0, 0, 0, 0]
            x1, y1, x2, y2 = (float(v) for v in coords)
            rows.append((cls_id, score, (x1, y1, x2, y2)))
        return rows


class StoveDetector:
    """Detect flame presence inside the stove zone and people inside the work zone."""

    def __init__(
        self,
        config: DetectorConfig | None = None,
        stove_zone: Zone | None = None,
        work_zone: Zone | None = None,
        backend: Any | None = None,
        person_backend: Any | None = None,
        pot_backend: Any | None = None,
    ) -> None:
        self.config = config or DetectorConfig()
        self.stove_zone = stove_zone
        self.work_zone = work_zone
        self._backend = backend
        self._person_backend = person_backend
        self._pot_backend = pot_backend
        self._pot_error = ""
        self._lock = Lock()
        self._loaded = backend is not None
        self._load_error = ""
        self._mode = "injected" if backend is not None else "unloaded"
        self._call_count = 0
        self._flame_hits = 0
        self._blue_backend = None
        self._warm_backend = None
        self._warm_calls = self._warm_hits = 0
        self._warm_error = ""
        self._blue_failed = False
        self._blue_calls = 0
        self._zoom_calls = 0
        self._zoom_errors = 0
        self._full_size = None

    # ------------------------------------------------------------------ loading
    def load(self) -> bool:
        with self._lock:
            if self._loaded:
                return True
            self._loaded = True
            cookware_weights = str(self.config.cookware_weights or "").strip()
            if cookware_weights:
                try:
                    # Suppress duplicate rim/body boxes in both 640 and HD cookware passes.
                    candidate = _YoloBackend(
                        cookware_weights, self.config.cookware_imgsz or self.config.imgsz,
                        self.config.device, iou=0.35,
                    )
                    names = self._class_names(candidate)
                    if any(name.casefold() == "cookware" for name in names.values()):
                        self._pot_backend = candidate
                        self._pot_error = ""
                    else:
                        self._pot_error = "cookware_model_missing_class"
                except Exception as exc:  # noqa: BLE001 - cookware is optional to the flame/person pipeline
                    self._pot_error = f"{type(exc).__name__}: {exc}"
            weights = self.config.weights
            if weights:
                try:
                    if self.config.flame_profile and not all(
                        Path(p).is_file() for p in (weights, *self.config.flame_helpers)
                    ):
                        raise FileNotFoundError("火焰融合权重不完整，请在模型与数据中重新选择")
                    opts = {"iou": .50} if self.config.warm_weights else {}
                    self._backend = _YoloBackend(weights, self.config.flame_imgsz or self.config.imgsz,
                                                 self.config.device, **opts)
                    self._backend.low_light = self.config.low_light
                    if self.config.flame_profile == "em_tta":
                        other, = self.config.flame_helpers
                        second = _YoloBackend(other, 640, self.config.device)
                        pair = (self._backend, second)
                        if any(m.class_names != {0: "flame"} for m in pair):
                            raise ValueError("E + M 需要两份单类火焰权重")
                        self._backend.em_models = tuple(m._model for m in pair)
                    elif self.config.flame_views:
                        self._backend.flame_views = True
                        self._backend.flame_helpers = self.config.flame_helpers
                        self._backend.flame_equal = self.config.flame_equal
                    self._mode = "custom"
                    names = self._class_names(self._backend)
                    labels = {name.casefold() for name in names.values()}
                    if not labels.intersection({"flame", "gas-stove-flame", "flame-under-pot"}):
                        self._load_error = "所选模型没有火焰类别，无法判断用火状态"
                    elif "person" not in labels:
                        coco = Path(self.config.coco_model)
                        if coco.exists():
                            try:
                                person = _YoloBackend(str(coco), self.config.imgsz, self.config.device)
                                if "person" in {n.casefold() for n in self._class_names(person).values()}:
                                    self._person_backend = person
                                else:
                                    self._load_error = "人体模型未包含 person 类别"
                            except Exception as exc:  # noqa: BLE001 - preserve flame inference but surface missing person capability
                                self._load_error = f"person_model_load_failed: {type(exc).__name__}: {exc}"
                        else:
                            self._load_error = "人体模型缺失，无法判断人员在位"
                    return True
                except Exception as exc:  # noqa: BLE001 - degrade, never crash the stream
                    self._load_error = f"{type(exc).__name__}: {exc}"
                    self._backend = None
            coco = Path(self.config.coco_model)
            if coco.exists():
                try:
                    self._backend = _YoloBackend(str(coco), self.config.imgsz, self.config.device)
                    self._mode = "coco"
                    return True
                except Exception as exc:  # noqa: BLE001
                    self._load_error = f"{type(exc).__name__}: {exc}"
                    self._backend = None
            self._mode = "heuristic"
            return self._backend is not None

    @property
    def mode(self) -> str:
        return self._mode

    def status(self) -> dict[str, Any]:
        return {
            "mode": self._mode,
            "loaded": self._loaded,
            "device": self.config.device,
            "error": self._load_error,
            "weights": self.config.weights,
            "flame_profile": self.config.flame_profile,
            "flame_threshold": self.config.flame_conf,
            "warm_weights": bool(self.config.warm_weights),
            "coco_model": self.config.coco_model,
            "person_backend_loaded": self._person_backend is not None,
            "cookware_weights": self.config.cookware_weights,
            "cookware_imgsz": self.config.cookware_imgsz or self.config.imgsz,
            "cookware_backend_loaded": self._pot_backend is not None,
            "cookware_class_names": list(self._class_names(self._pot_backend).values()) if self._pot_backend is not None else [],
            "cookware_error": self._pot_error,
            "class_names": list(self._class_names(self._backend).values()) if self._backend is not None else [],
            "flame_input_size": self._full_size,
            "warm_calls": self._warm_calls,
            "warm_hits": self._warm_hits,
            "warm_error": self._warm_error,
            "stove_zoom": self.config.stove_zoom,
            "blue_calls": self._blue_calls,
            "blue_failed": self._blue_failed,
            "zoom_calls": self._zoom_calls,
            "zoom_errors": self._zoom_errors,
            "frames": self._call_count,
            "flame_hits": self._flame_hits,
            "stove_zone": self.stove_zone.to_dict() if self.stove_zone else None,
            "work_zone": self.work_zone.to_dict() if self.work_zone else None,
        }

    def set_zones(self, stove_zone: Zone | None, work_zone: Zone | None) -> None:
        self.stove_zone = stove_zone
        self.work_zone = work_zone

    # ---------------------------------------------------------------- detection
    def detect(self, frame: np.ndarray, ts: float) -> FrameDetection:
        if frame is None or getattr(frame, "size", 0) == 0:
            return FrameDetection(ts=ts, source=self._mode, error="empty_frame")
        height, width = frame.shape[:2]
        if not self._loaded:
            self.load()

        flame_present = False
        flame_conf = 0.0
        persons = 0
        person_conf = 0.0
        pot_present: bool | None = False if self._valid_cookware_backend(self._pot_backend) else None
        pot_conf = 0.0
        boxes: list[Box] = []
        error = self._load_error
        if not error and self._mode == "coco" and not self.config.use_flame_heuristic:
            error = "火焰模型不可用且未启用颜色辅助检测"

        candidate = None
        backend = self._backend
        if backend is not None:
            try:
                minimum = min(self.config.conf, self.config.flame_conf, self.config.person_conf, self.config.cookware_conf)
                if self.config.stove_zoom and self.config.blue_weights and self.stove_zone:
                    minimum = min(minimum, 0.10)
                rows = backend.predict(frame, minimum)
            except Exception as exc:  # noqa: BLE001 - a bad frame must not kill the thread
                rows = []
                error = f"inference_failed: {type(exc).__name__}: {exc}"
            self._full_size = getattr(backend, "last_size", None) if self._mode == "custom" else None
            names = self._class_names(backend)
            name_by_id = {int(key): value for key, value in names.items()}
            if self._mode == "custom" and names:
                flame_ids = {class_id for class_id, name in name_by_id.items() if name.casefold() in {"flame", "gas-stove-flame", "flame-under-pot"}}
                person_ids = {class_id for class_id, name in name_by_id.items() if name.casefold() == "person"}
            else:
                person_ids = set(self.config.person_class_ids)
                flame_ids = set(self.config.flame_class_ids) if self._mode == "custom" else set()
            pot_ids = set(self.config.pot_class_ids) if self._mode == "custom" else set()
            if pot_ids and self._backend_has_pot_class(backend, pot_ids):
                if pot_present is None:
                    pot_present = False
            else:
                # A class index alone does not prove cookware capability. COCO
                # class id 2 is a bird, so unsupported backends remain unknown.
                pot_ids = set()
                if self._pot_backend is None:
                    pot_present = None
            for cls_id, score, (x1, y1, x2, y2) in rows:
                box = Box(x1, y1, x2, y2, score, name_by_id.get(cls_id, str(cls_id)))
                # Display thresholds must match class decisions. COCO's other
                # 79 classes are not stove detections and must not clutter video.
                if cls_id in flame_ids:
                    threshold = self.config.flame_conf
                elif cls_id in person_ids:
                    threshold = self.config.person_conf
                elif cls_id in pot_ids:
                    threshold = self.config.cookware_conf
                elif self._mode == "custom" and box.label.casefold() in {"flame-reflection", "no-flame"}:
                    threshold = self.config.conf
                else:
                    continue
                if score < threshold:
                    continue
                boxes.append(box)
                if cls_id in person_ids and score >= self.config.person_conf:
                    if self._person_in_work_zone(box, width, height):
                        persons += 1
                        person_conf = max(person_conf, score)
                if cls_id in flame_ids and score >= self.config.flame_conf:
                    if self._flame_in_stove_zone(box, width, height):
                        flame_present = True
                        flame_conf = max(flame_conf, score)
                if cls_id in pot_ids and score >= self.config.cookware_conf:
                    if self._flame_in_stove_zone(box, width, height):
                        pot_present = True
                        pot_conf = max(pot_conf, score)

            if self.config.warm_weights and flame_ids and not flame_present and not error:
                try:
                    extra = self._warm_candidates(frame)
                    if extra:
                        boxes.extend(extra)
                        flame_present = True
                        flame_conf = max(b.confidence for b in extra)
                        self._warm_hits += 1
                except Exception as exc:
                    self._warm_error = f"{type(exc).__name__}: {exc}"
                    error = "暖色火焰复查失败：" + self._warm_error

            if self.config.stove_zoom and flame_ids and not flame_present and not error:
                candidate = self._local_candidate(frame, flame_ids, rows)

            if self._person_backend is not None:
                try:
                    person_rows = self._person_backend.predict(frame, self.config.person_conf)
                except Exception as exc:  # noqa: BLE001 - missing person observation must not become a safe result
                    person_rows = []
                    error = f"person_inference_failed: {type(exc).__name__}: {exc}"
                person_names = self._class_names(self._person_backend)
                person_name_by_id = {int(key): value for key, value in person_names.items()}
                for cls_id, score, (x1, y1, x2, y2) in person_rows:
                    if person_name_by_id and person_name_by_id.get(cls_id, "").casefold() != "person":
                        continue
                    if not person_name_by_id and cls_id not in self.config.person_class_ids:
                        continue
                    if score < self.config.person_conf:
                        continue
                    box = Box(x1, y1, x2, y2, score, "person")
                    boxes.append(box)
                    if score >= self.config.person_conf and self._person_in_work_zone(box, width, height):
                        persons += 1
                        person_conf = max(person_conf, score)

        if self._valid_cookware_backend(self._pot_backend):
            try:
                pot_rows = self._pot_backend.predict(frame, self.config.cookware_conf)
                pot_present = False
                names = self._class_names(self._pot_backend)
                name_by_id = {int(key): value for key, value in names.items()}
                cookware_ids = {class_id for class_id, name in name_by_id.items() if name.casefold() == "cookware"}
                for cls_id, score, (x1, y1, x2, y2) in pot_rows:
                    if cls_id not in cookware_ids or score < self.config.cookware_conf:
                        continue
                    box = Box(x1, y1, x2, y2, score, "cookware")
                    boxes.append(box)
                    if self._flame_in_stove_zone(box, width, height):
                        pot_present = True
                        pot_conf = max(pot_conf, score)
                self._pot_error = ""
            except Exception as exc:  # noqa: BLE001 - a cookware fault must remain visible and unknown
                pot_present = None
                pot_conf = 0.0
                self._pot_error = f"{type(exc).__name__}: {exc}"
        if not flame_present and self.config.use_flame_heuristic and self._mode != "custom":
            ratio, conf = self._heuristic_flame(frame, width, height)
            if ratio >= self.config.heuristic_min_ratio:
                flame_present = True
                flame_conf = max(flame_conf, conf)

        self._call_count += 1
        if flame_present:
            self._flame_hits += 1
        return FrameDetection(
            ts=ts,
            flame_present=flame_present,
            flame_confidence=round(flame_conf, 3),
            person_present=persons > 0,
            person_confidence=round(person_conf, 3),
            persons_in_work_zone=persons,
            pot_present=pot_present,
            pot_confidence=round(pot_conf, 3),
            boxes=tuple(boxes),
            source=self._mode,
            frame_width=width,
            frame_height=height,
            error=error,
            local_candidate=candidate,
        )

    @staticmethod
    def _class_names(backend: Any) -> dict[int, str]:
        names = getattr(backend, "class_names", None)
        if callable(names):
            names = names()
        if isinstance(names, dict):
            return {int(key): str(value) for key, value in names.items()}
        return {}

    @staticmethod
    def _backend_has_pot_class(backend: Any, class_ids: set[int]) -> bool:
        class_name = getattr(backend, "class_name", None)
        if not callable(class_name):
            return False
        aliases = ("pot", "pan", "cookware", "锅", "煎锅", "炒锅")
        for class_id in class_ids:
            try:
                label = str(class_name(class_id)).strip().casefold()
            except Exception:  # noqa: BLE001 - unknown label means unknown capability
                continue
            if label in aliases:
                return True
        return False

    @classmethod
    def _valid_cookware_backend(cls, backend: Any | None) -> bool:
        if backend is None:
            return False
        names = cls._class_names(backend)
        return any(name.casefold() == "cookware" for name in names.values())

    # ----------------------------------------------------------------- helpers
    def _warm_candidates(self, frame: np.ndarray) -> list[Box]:
        """Accept only in-zone detections by a second model with visible warm pixels."""
        if self._warm_backend is None:
            self._warm_backend = _YoloBackend(self.config.warm_weights, 640, self.config.device, iou=.50)
            if "flame" not in {v.casefold() for v in self._warm_backend.class_names.values()}:
                self._warm_backend = None
                raise ValueError("辅助权重缺少 flame 类别")
        self._warm_calls += 1
        h, w = frame.shape[:2]
        found = []
        for cls, score, coords in self._warm_backend.predict(frame, self.config.flame_conf):
            if self._warm_backend.class_name(cls).casefold() != "flame" or score < self.config.flame_conf:
                continue
            box = Box(*coords, score, "flame")
            if not self._flame_in_stove_zone(box, w, h):
                continue
            x, y, r, b = map(int, coords)
            if warm_flame_ratio(frame[max(0, y):b, max(0, x):r], 110, 150) >= .10:
                found.append(box)
        self._warm_error = ""
        return found

    def _blue_candidate(self, frame, weak: list[Box]) -> Box | None:
        """Require agreement with a weak primary box. Colour alone never triggers."""
        import cv2

        threshold = max(0.45, self.config.flame_conf)
        self._blue_calls += 1
        try:
            if self._blue_backend is None:
                self._blue_backend = _YoloBackend(
                    self.config.blue_weights, 640, self.config.device
                )
            rows = self._blue_backend.predict(frame, threshold)
        except Exception:
            self._blue_failed = True
            self._zoom_errors += 1
            return None
        h, w = frame.shape[:2]
        for cls, score, coords in sorted(rows, key=lambda row: -row[1]):
            if (
                self._blue_backend.class_name(cls).casefold() != "flame"
                or score < threshold
            ):
                continue
            box = Box(*coords, score, "flame")
            cx, cy = (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2
            if not self.stove_zone.contains_pixel(cx, cy, w, h):
                continue
            if not any(p.x1 <= cx <= p.x2 and p.y1 <= cy <= p.y2 for p in weak):
                continue
            patch = frame[
                max(0, int(box.y1)) : int(box.y2), max(0, int(box.x1)) : int(box.x2)
            ]
            if patch.size:
                mask = cv2.inRange(
                    cv2.cvtColor(patch, cv2.COLOR_BGR2HSV),
                    (90, 70, 55),
                    (135, 255, 255),
                )
                if np.count_nonzero(mask) >= 0.1 * mask.size:
                    return box
        return None

    def _local_candidate(
        self, frame: np.ndarray, flame_ids: set[int], primary
    ) -> Box | None:
        zone = self.stove_zone
        if zone is None or not zone.is_valid():
            return None
        h, w = frame.shape[:2]
        x, y, r, b = zone.bounds_pixels(w, h)
        dx, dy = r - x, b - y
        if min(dx, dy) < 32 or dx * dy > w * h * 0.60:
            return None
        x, y = max(0, x - dx // 5), max(0, y - dy // 5)
        r, b = min(w, r + dx // 5), min(h, b + dy // 5)
        if max(r - x, b - y) >= 0.95 * max(w, h):
            return None
        self._zoom_calls += 1
        if self.config.blue_weights and not self._blue_failed:
            weak = [
                Box(*coords)
                for cls, score, coords in primary
                if cls in flame_ids
                and 0.10 <= score < self.config.flame_conf
                and self._flame_in_stove_zone(Box(*coords), w, h)
            ]
            if weak:
                return self._blue_candidate(frame, weak)
        threshold = max(0.55, self.config.flame_conf)
        try:
            rows = self._backend.predict(
                np.ascontiguousarray(frame[y:b, x:r]), threshold
            )
        except Exception:
            self._zoom_errors += 1
            return None
        best = None
        for cls, score, (left, top, right, bottom) in rows:
            if cls not in flame_ids or score < threshold:
                continue
            box = Box(
                max(x, x + left),
                max(y, y + top),
                min(r, x + right),
                min(b, y + bottom),
                score,
                "flame",
            )
            if box.area > 0 and zone.contains_pixel(
                (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2, w, h
            ):
                if best is None or score > best.confidence:
                    best = box
        return best

    def _person_in_work_zone(self, box: Box, width: int, height: int) -> bool:
        zone = self.work_zone
        if zone is None:
            return True  # no calibration yet: count every person as attended
        foot_x, foot_y = box.foot_point
        return zone.contains_pixel(foot_x, foot_y, width, height)

    def _flame_in_stove_zone(self, box: Box, width: int, height: int) -> bool:
        zone = self.stove_zone
        if zone is None:
            return True
        cx = (box.x1 + box.x2) / 2.0
        cy = (box.y1 + box.y2) / 2.0
        return zone.contains_pixel(cx, cy, width, height) or zone.overlap_ratio(box, width, height) >= 0.25

    def _heuristic_flame(self, frame: np.ndarray, width: int, height: int) -> tuple[float, float]:
        """Warm-pixel share inside the stove zone; returns (ratio, confidence)."""
        region = frame
        if self.stove_zone is not None:
            x1, y1, x2, y2 = self.stove_zone.bounds_pixels(width, height)
            if x2 - x1 < 4 or y2 - y1 < 4:
                return 0.0, 0.0
            region = frame[y1:y2, x1:x2]
        ratio = warm_flame_ratio(region, self.config.heuristic_saturation, self.config.heuristic_value)
        # 2 % warm pixels is already conspicuous on a kitchen stove; saturate at 10 %.
        conf = float(_clamp(ratio / 0.10, 0.0, 1.0))
        return ratio, round(0.4 + 0.6 * conf, 3)


def zones_from_camera(row: dict[str, Any]) -> tuple[Zone | None, Zone | None]:
    """Build zones from a storage camera row (``zone_stove`` / ``zone_work``)."""
    return Zone.from_dict(row.get("zone_stove"), "stove"), Zone.from_dict(row.get("zone_work"), "work")


def default_zones(width: int = 1280, height: int = 720) -> tuple[Zone, Zone]:
    """Sensible starting zones for a front-facing kitchen camera (normalised)."""
    stove = Zone(((0.20, 0.55), (0.80, 0.55), (0.86, 0.95), (0.14, 0.95)), "stove")
    work = Zone(((0.05, 0.30), (0.95, 0.30), (0.98, 1.0), (0.02, 1.0)), "work")
    return stove, work


def box_rows(boxes: Iterable[Box]) -> list[list[float]]:
    return [b.as_list() for b in boxes]


def person_count(detections: Sequence[FrameDetection]) -> int:
    return sum(1 for d in detections if d.person_present)
