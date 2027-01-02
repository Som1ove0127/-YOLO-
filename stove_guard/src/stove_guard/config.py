"""Typed configuration loading and validation for the stove-guard prototype.

The YAML file stays human-editable, but every field is validated here so a
typo produces one clear message instead of a crash deep inside the monitor.
Chinese messages are used on purpose: the file is edited by the project owner.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from .filters import DEFAULT_VOTES
from .state_machine import Thresholds

DEFAULT_CLASSES: tuple[str, ...] = ("flame", "person")
VALID_BACKENDS = ("pt", "onnx")


class ConfigError(ValueError):
    """Raised when the project configuration is missing or inconsistent."""


def _require_mapping(value: Any, where: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ConfigError(f"{where} 必须是键值表（YAML mapping），当前是 {type(value).__name__}")
    return value


def _number(value: Any, where: str, *, minimum: float | None = None, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where} 必须是数字，当前是 {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ConfigError(f"{where} 必须是有限数字，当前是 {value!r}")
    if minimum is not None and result < minimum:
        raise ConfigError(f"{where} 必须 ≥ {minimum}，当前是 {result}")
    if maximum is not None and result > maximum:
        raise ConfigError(f"{where} 必须 ≤ {maximum}，当前是 {result}")
    return result


def _positive_int(value: Any, where: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where} 必须是整数，当前是 {value!r}")
    if value < minimum:
        raise ConfigError(f"{where} 必须 ≥ {minimum}，当前是 {value}")
    return value


def _boolean(value: Any, where: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ConfigError(f"{where} 必须是 true 或 false，当前是 {value!r}")


def _text(value: Any, where: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{where} 必须是字符串，当前是 {value!r}")
    text = value.strip()
    if not text and not allow_empty:
        raise ConfigError(f"{where} 不能为空")
    return text


def _parse_points(raw: Any, where: str, *, allow_empty: bool = False) -> tuple[tuple[float, float], ...]:
    if raw is None:
        raw = []
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ConfigError(f"{where} 必须是坐标点列表")
    points: list[tuple[float, float]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, Sequence) or isinstance(item, (str, bytes)) or len(item) != 2:
            raise ConfigError(f"{where}[{index}] 必须是 [x, y] 两个数字")
        x = _number(item[0], f"{where}[{index}].x", minimum=0.0, maximum=1.0)
        y = _number(item[1], f"{where}[{index}].y", minimum=0.0, maximum=1.0)
        points.append((x, y))
    if not points and not allow_empty:
        raise ConfigError(f"{where} 尚未标定（坐标为空），请先运行 scripts/calibrate_zone.py")
    if points and len(points) < 3:
        raise ConfigError(f"{where} 至少需要 3 个点，当前 {len(points)} 个")
    return tuple(points)


def _parse_source(value: Any, where: str) -> int | str:
    if isinstance(value, bool):
        raise ConfigError(f"{where} 不能是布尔值")
    if isinstance(value, int):
        if value < 0:
            raise ConfigError(f"{where} 摄像头索引必须 ≥ 0")
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ConfigError(f"{where} 不能为空")
        return int(text) if text.isdigit() else text
    raise ConfigError(f"{where} 必须是摄像头索引(整数)或视频路径/流地址(字符串)")


@dataclass(frozen=True)
class CameraConfig:
    """One registered video source inside one kitchen."""

    name: str
    source: int | str
    kitchen: str = "default"
    location: str = ""
    width: int = 1280
    height: int = 720
    reconnect_seconds: float = 2.0
    inference_fps: float = 8.0
    enabled: bool = True

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kitchen": self.kitchen,
            "location": self.location,
            "source": self.source,
            "width": self.width,
            "height": self.height,
            "enabled": self.enabled,
        }


@dataclass(frozen=True)
class DetectionConfig:
    model: str = "models/pretrained/yolo11n.pt"
    confidence: float = 0.25
    image_size: int = 640
    classes: tuple[str, ...] = DEFAULT_CLASSES
    backend: str = "pt"
    device: str = "auto"


@dataclass(frozen=True)
class ZoneConfig:
    """Stove (burner) polygon A and work-area polygon B, normalized coordinates."""

    stove: tuple[tuple[float, float], ...] = ()
    work: tuple[tuple[float, float], ...] = ()

    def effective_work(self) -> tuple[tuple[float, float], ...]:
        """Fall back to the stove polygon when no separate work area is set."""
        return self.work or self.stove


@dataclass(frozen=True)
class WarningConfig:
    unattended_seconds: float = Thresholds.notice_seconds
    warning_seconds: float = Thresholds.warning_seconds
    emergency_seconds: float = Thresholds.emergency_seconds
    quiet_seconds: float = 300.0
    repeat_cooldown_seconds: float = 60.0
    flame_vote_window_seconds: float = DEFAULT_VOTES["flame_vote_window_seconds"]
    flame_vote_ratio: float = DEFAULT_VOTES["flame_vote_ratio"]
    person_vote_window_seconds: float = DEFAULT_VOTES["person_vote_window_seconds"]
    person_vote_ratio: float = DEFAULT_VOTES["person_vote_ratio"]
    min_vote_samples: int = DEFAULT_VOTES["min_vote_samples"]
    min_person_height_ratio: float = 0.08
    sound_enabled: bool = True


@dataclass(frozen=True)
class PrivacyConfig:
    retain_video: bool = False
    retain_event_snapshots: bool = True


@dataclass(frozen=True)
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8765


@dataclass(frozen=True)
class PathsConfig:
    database: str = "outputs/stove_guard.db"
    events_csv: str = "outputs/events.csv"
    snapshots: str = "outputs/snapshots"
    logs: str = "outputs/logs"
    scenarios: str = "scenarios"


@dataclass(frozen=True)
class AppConfig:
    path: Path
    title: str
    cameras: tuple[CameraConfig, ...]
    detection: DetectionConfig
    zones: ZoneConfig
    warning: WarningConfig
    privacy: PrivacyConfig
    server: ServerConfig
    paths: PathsConfig
    repeat_cooldown_seconds: float = 60.0
    raw: dict[str, Any] = field(default_factory=dict, compare=False)

    @property
    def root(self) -> Path:
        """Directory that relative model/output paths are resolved against."""
        return self.path.parent.parent

    def resolve(self, value: str | Path) -> Path:
        candidate = Path(value)
        return candidate if candidate.is_absolute() else self.root / candidate

    def analysis_zone(self):
        """Return the zone polygon used for both flame center and person anchor."""
        return self.zones.stove

    def with_warning(self, **changes: Any) -> "AppConfig":
        return replace(self, warning=replace(self.warning, **changes))

    def summary(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "cameras": [camera.describe() for camera in self.cameras],
            "detection": {
                "model": self.detection.model,
                "confidence": self.detection.confidence,
                "image_size": self.detection.image_size,
                "classes": list(self.detection.classes),
                "backend": self.detection.backend,
                "device": self.detection.device,
            },
            "zones": {
                "stove": [list(point) for point in self.zones.stove],
                "work": [list(point) for point in self.zones.effective_work()],
            },
            "warning": {
                "unattended_seconds": self.warning.unattended_seconds,
                "warning_seconds": self.warning.warning_seconds,
                "emergency_seconds": self.warning.emergency_seconds,
                "quiet_seconds": self.warning.quiet_seconds,
                "repeat_cooldown_seconds": self.warning.repeat_cooldown_seconds,
                "sound_enabled": self.warning.sound_enabled,
                "flame_vote_window_seconds": self.warning.flame_vote_window_seconds,
                "flame_vote_ratio": self.warning.flame_vote_ratio,
                "person_vote_window_seconds": self.warning.person_vote_window_seconds,
                "person_vote_ratio": self.warning.person_vote_ratio,
                "min_person_height_ratio": self.warning.min_person_height_ratio,
            },
            "server": {"host": self.server.host, "port": self.server.port},
            "privacy": {
                "retain_video": self.privacy.retain_video,
                "retain_event_snapshots": self.privacy.retain_event_snapshots,
            },
        }


def _parse_cameras(raw: Mapping[str, Any], path: Path) -> tuple[CameraConfig, ...]:
    cameras_raw = raw.get("cameras")
    if cameras_raw is None:
        camera_section = _require_mapping(raw.get("camera"), "camera")
        source = _parse_source(camera_section.get("source", 0), "camera.source")
        cameras = [
            CameraConfig(
                name="cam-1",
                source=source,
                kitchen="default",
                location=_text(camera_section.get("location", ""), "camera.location", allow_empty=True),
                width=_positive_int(camera_section.get("width", 1280), "camera.width"),
                height=_positive_int(camera_section.get("height", 720), "camera.height"),
                reconnect_seconds=_number(camera_section.get("reconnect_seconds", 2), "camera.reconnect_seconds", minimum=0.1),
                inference_fps=_number(camera_section.get("inference_fps", 8), "camera.inference_fps", minimum=0.1, maximum=60),
            )
        ]
        return tuple(cameras)
    if not isinstance(cameras_raw, Sequence) or isinstance(cameras_raw, (str, bytes)) or not cameras_raw:
        raise ConfigError("cameras 必须是非空列表")
    cameras = []
    seen: set[str] = set()
    for index, item in enumerate(cameras_raw):
        where = f"cameras[{index}]"
        entry = _require_mapping(item, where)
        name = _text(entry.get("name", f"cam-{index + 1}"), f"{where}.name")
        if name in seen:
            raise ConfigError(f"{where}.name 重复：{name}")
        seen.add(name)
        cameras.append(
            CameraConfig(
                name=name,
                source=_parse_source(entry.get("source", 0), f"{where}.source"),
                kitchen=_text(entry.get("kitchen", "default"), f"{where}.kitchen"),
                location=_text(entry.get("location", ""), f"{where}.location", allow_empty=True),
                width=_positive_int(entry.get("width", 1280), f"{where}.width"),
                height=_positive_int(entry.get("height", 720), f"{where}.height"),
                reconnect_seconds=_number(entry.get("reconnect_seconds", 2), f"{where}.reconnect_seconds", minimum=0.1),
                inference_fps=_number(entry.get("inference_fps", 8), f"{where}.inference_fps", minimum=0.1, maximum=60),
                enabled=_boolean(entry.get("enabled", True), f"{where}.enabled"),
            )
        )
    return tuple(cameras)


def _parse_zones(raw: Mapping[str, Any]) -> ZoneConfig:
    zones_raw = _require_mapping(raw.get("zones"), "zones")
    legacy = _require_mapping(raw.get("stove_zone"), "stove_zone")
    stove_points = zones_raw.get("stove", legacy.get("points"))
    work_points = zones_raw.get("work", legacy.get("work_points"))
    stove = _parse_points(stove_points, "zones.stove", allow_empty=True)
    work = _parse_points(work_points, "zones.work", allow_empty=True)
    return ZoneConfig(stove=stove, work=work)


def _parse_warning(raw: Mapping[str, Any], repeat_cooldown: float) -> WarningConfig:
    section = _require_mapping(raw.get("warning"), "warning")
    unattended = _number(section.get("unattended_seconds", Thresholds.notice_seconds), "warning.unattended_seconds", minimum=1, maximum=7200)
    warning_seconds = _number(section.get("warning_seconds", max(unattended, unattended * 2)), "warning.warning_seconds", minimum=unattended)
    emergency_seconds = _number(
        section.get("emergency_seconds", max(warning_seconds, unattended * 4)),
        "warning.emergency_seconds",
        minimum=warning_seconds,
    )
    return WarningConfig(
        unattended_seconds=unattended,
        warning_seconds=warning_seconds,
        emergency_seconds=emergency_seconds,
        quiet_seconds=_number(section.get("quiet_seconds", 300), "warning.quiet_seconds", minimum=0),
        repeat_cooldown_seconds=_number(section.get("repeat_cooldown_seconds", repeat_cooldown), "warning.repeat_cooldown_seconds", minimum=0),
        flame_vote_window_seconds=_number(section.get("flame_vote_window_seconds", DEFAULT_VOTES["flame_vote_window_seconds"]), "warning.flame_vote_window_seconds", minimum=0),
        flame_vote_ratio=_number(section.get("flame_vote_ratio", DEFAULT_VOTES["flame_vote_ratio"]), "warning.flame_vote_ratio", minimum=0, maximum=1),
        person_vote_window_seconds=_number(section.get("person_vote_window_seconds", DEFAULT_VOTES["person_vote_window_seconds"]), "warning.person_vote_window_seconds", minimum=0),
        person_vote_ratio=_number(section.get("person_vote_ratio", DEFAULT_VOTES["person_vote_ratio"]), "warning.person_vote_ratio", minimum=0, maximum=1),
        min_vote_samples=_positive_int(section.get("min_vote_samples", DEFAULT_VOTES["min_vote_samples"]), "warning.min_vote_samples", minimum=1),
        min_person_height_ratio=_number(
            section.get("min_person_height_ratio", 0.08), "warning.min_person_height_ratio", minimum=0, maximum=1
        ),
        sound_enabled=_boolean(section.get("sound_enabled", True), "warning.sound_enabled"),
    )


def _read_yaml(path: str | Path) -> Mapping[str, Any]:
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"配置文件不存在：{config_path}")
    try:
        raw_data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        raise ConfigError(f"配置文件不是 UTF-8 编码：{config_path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"配置文件 YAML 语法错误：{exc}") from exc
    return _require_mapping(raw_data, "根节点")


def read_warning_settings(path: str | Path) -> dict[str, float | int]:
    """Translate only explicitly supplied warning keys, never inferred YAML defaults."""
    section = _require_mapping(_read_yaml(path).get("warning"), "warning")
    aliases = {"unattended_seconds": "notice_seconds", "repeat_cooldown_seconds": "repeat_seconds",
               "quiet_seconds": "quiet_minutes"}
    keys = (*DEFAULT_VOTES, *aliases, "warning_seconds", "emergency_seconds", "recovery_healthy_seconds")
    values = {}
    for key in keys:
        if key not in section:
            continue
        value = (_positive_int if key == "min_vote_samples" else _number)(section[key], "warning." + key)
        values[aliases.get(key, key)] = value / 60 if key == "quiet_seconds" else value
    if not values:
        raise ConfigError("warning 中没有可导入的预警或投票参数")
    return values


def load_config(path: str | Path) -> AppConfig:
    """Read and validate a project YAML file. Raises ConfigError with Chinese text."""
    config_path = Path(path)
    raw = _read_yaml(path)

    project = _require_mapping(raw.get("project"), "project")
    detection_raw = _require_mapping(raw.get("detection"), "detection")
    privacy_raw = _require_mapping(raw.get("privacy"), "privacy")
    server_raw = _require_mapping(raw.get("server"), "server")
    paths_raw = _require_mapping(raw.get("paths"), "paths")

    classes_raw = detection_raw.get("classes", list(DEFAULT_CLASSES))
    if not isinstance(classes_raw, Sequence) or isinstance(classes_raw, (str, bytes)) or not classes_raw:
        raise ConfigError("detection.classes 必须是非空列表")
    classes = tuple(_text(item, "detection.classes[]") for item in classes_raw)
    if "flame" not in (name.casefold() for name in classes) or "person" not in (name.casefold() for name in classes):
        raise ConfigError("detection.classes 必须同时包含 flame 和 person（大小写不敏感）")
    backend = _text(detection_raw.get("backend", "pt"), "detection.backend").lower()
    if backend not in VALID_BACKENDS:
        raise ConfigError(f"detection.backend 只能是 {'/'.join(VALID_BACKENDS)}，当前是 {backend!r}")

    repeat_cooldown = _number(raw.get("warning", {}).get("repeat_cooldown_seconds", 60) if isinstance(raw.get("warning"), Mapping) else 60, "warning.repeat_cooldown_seconds", minimum=0)

    cameras = tuple(camera for camera in _parse_cameras(raw, config_path) if camera.enabled)
    if not cameras:
        raise ConfigError("没有启用的摄像头：请检查 cameras[].enabled")

    return AppConfig(
        path=config_path,
        title=_text(project.get("title", "灶台离人用火风险预警系统"), "project.title"),
        cameras=cameras,
        detection=DetectionConfig(
            model=_text(detection_raw.get("model", "models/pretrained/yolo11n.pt"), "detection.model"),
            confidence=_number(detection_raw.get("confidence", 0.25), "detection.confidence", minimum=0, maximum=1),
            image_size=_positive_int(detection_raw.get("image_size", 640), "detection.image_size", minimum=64),
            classes=classes,
            backend=backend,
            device=_text(detection_raw.get("device", "auto"), "detection.device"),
        ),
        zones=_parse_zones(raw),
        warning=_parse_warning(raw, repeat_cooldown),
        privacy=PrivacyConfig(
            retain_video=_boolean(privacy_raw.get("retain_video", False), "privacy.retain_video"),
            retain_event_snapshots=_boolean(privacy_raw.get("retain_event_snapshots", True), "privacy.retain_event_snapshots"),
        ),
        server=ServerConfig(
            host=_text(server_raw.get("host", "127.0.0.1"), "server.host"),
            port=_positive_int(server_raw.get("port", 8765), "server.port", minimum=1),
        ),
        paths=PathsConfig(
            database=_text(paths_raw.get("database", "outputs/stove_guard.db"), "paths.database"),
            events_csv=_text(paths_raw.get("events_csv", "outputs/events.csv"), "paths.events_csv"),
            snapshots=_text(paths_raw.get("snapshots", "outputs/snapshots"), "paths.snapshots"),
            logs=_text(paths_raw.get("logs", "outputs/logs"), "paths.logs"),
            scenarios=_text(paths_raw.get("scenarios", "scenarios"), "paths.scenarios"),
        ),
        repeat_cooldown_seconds=repeat_cooldown,
        raw=dict(raw),
    )


def read_zone_points(path: str | Path) -> dict[str, list[list[float]]]:
    """Read raw normalized zones for the calibration tool and the settings page."""
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"配置文件不存在：{config_path}")
    raw = _require_mapping(yaml.safe_load(config_path.read_text(encoding="utf-8")), "根节点")
    zones = _parse_zones(raw)
    return {
        "stove": [list(point) for point in zones.stove],
        "work": [list(point) for point in zones.work],
    }
