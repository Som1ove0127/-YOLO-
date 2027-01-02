"""Runtime settings shared by the local server, desktop and CLI."""

from __future__ import annotations

import math
from typing import Any

from .filters import DEFAULT_VOTES
from .profiles import FUSIONS
from .state_machine import Thresholds
from .temporal import TemporalConfig


SETTING_DEFAULTS: dict[str, Any] = {
    **DEFAULT_VOTES,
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
    "flame_vote_window_seconds": "火焰投票窗口（秒）",
    "flame_vote_ratio": "火焰命中比例（0–1）",
    "person_vote_window_seconds": "人体投票窗口（秒）",
    "person_vote_ratio": "人体命中比例（0–1）",
    "min_vote_samples": "最少投票帧数",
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


def validate_settings(changes: dict[str, Any]) -> dict[str, Any]:
    """Coerce and sanity-check settings submitted from the web form."""
    out: dict[str, Any] = {}
    numeric = {
        "flame_vote_window_seconds": (0.0, 60.0),
        "person_vote_window_seconds": (0.0, 60.0),
        "flame_vote_ratio": (0.001, 1.0),
        "person_vote_ratio": (0.001, 1.0),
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
    for key, (low, high) in {"min_vote_samples": (1, 120), "sound_volume": (0, 100), "retention_days": (1, 3650), "imgsz": (160, 1920)}.items():
        if key in changes:
            try:
                number = float(changes[key])
                if not number.is_integer():
                    raise ValueError
                value = int(number)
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
    return out


def thresholds_for(settings: dict[str, Any]) -> Thresholds:
    return Thresholds(
        notice_seconds=float(settings["notice_seconds"]),
        warning_seconds=float(settings["warning_seconds"]),
        emergency_seconds=float(settings["emergency_seconds"]),
        recovery_healthy_seconds=float(settings["recovery_healthy_seconds"]),
    )


def temporal_for(settings: dict[str, Any]) -> TemporalConfig:
    return TemporalConfig(
        flame_window=settings["flame_vote_window_seconds"],
        flame_ratio=settings["flame_vote_ratio"],
        person_window=settings["person_vote_window_seconds"],
        person_ratio=settings["person_vote_ratio"],
        min_samples=settings["min_vote_samples"],
        sample_interval=1.0 / float(settings["inference_fps"]),
    )
