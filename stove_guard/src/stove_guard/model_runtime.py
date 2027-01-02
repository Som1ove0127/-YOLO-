"""Resolve a detector profile and cache one isolated still-image detector."""
from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any, Callable

import numpy as np

from .detector import DetectorConfig
from .interfaces import Detector, DetectorFactory
from .source_kind import source_kind
from .profiles import FUSIONS, FUSION_LABELS, FUSION_THRESHOLDS, installed_fusions
from .profiles import FLAME, HD_REPLAY_MODELS, IMAGE_BURNER, IMAGE_ORIENTED, IMAGE_OVERLAP, IMAGE_WARM, IMAGE_SECONDARY, IMAGE_TRIAL, POT, U2_RECOVER, default_cookware, default_flame, model_key, r18s_input_size


def detector_config(s: dict[str, Any], row: dict[str, Any], replay_camera_id: str | None,
                    *, project_root: Path | None = None) -> DetectorConfig:
    project_root = project_root or Path(__file__).resolve().parents[2]

    def resolved_model_path(raw: Any) -> str:
        value = str(raw or "").strip()
        if not value:
            return ""
        model_path = Path(value).expanduser()
        return str(model_path if model_path.is_absolute() else project_root / model_path)

    requested = str(row.get("weights") or s.get("weights_path") or "").strip()
    profile = ""
    if not requested:
        profile = next(iter(installed_fusions(project_root)), "")
    elif requested.startswith("@") and requested[1:] in FUSIONS:
        profile = requested[1:]
    members = FUSIONS.get(profile, ())
    threshold = FUSION_THRESHOLDS.get(profile, float(s["flame_confidence"]))
    weights = resolved_model_path(members[0] if members else requested)
    if not weights:
        weights = str(default_flame(project_root) or "")
    cookware_weights = resolved_model_path(s.get("cookware_weights_path"))
    if not cookware_weights:
        cookware_weights = str(default_cookware(project_root) or "")
    blue = project_root / "models/runs/flame_v9_composite/weights/best.pt"
    hd_replay = (replay_camera_id is not None and str(row.get("id")) == replay_camera_id
                 and source_kind(row.get("source")) == "video" and int(row.get("width") or 0) >= 960)
    key = profile or model_key(weights, FLAME)
    r18s = key == "r18s"
    helper = project_root / FLAME["r13"]
    size = int(s["imgsz"])
    flame_size = r18s_input_size(int(row.get("width") or 0), size) if r18s else None
    # Small burners disappear at 640 on the HD regression clip. Only
    # override the base size for validated checkpoints and this source.
    if hd_replay and key in HD_REPLAY_MODELS and size == 640:
        flame_size = 960
    return DetectorConfig(
        flame_profile=profile,
        flame_views=profile == "quad_p",
        flame_equal=profile == "quad_p",
        flame_helpers=tuple(resolved_model_path(p) for p in members[1:]),
        flame_imgsz=640 if profile else flame_size,
        warm_weights=str(helper) if r18s and helper.is_file() else None,
        cookware_imgsz=max(960, int(s["imgsz"])) if hd_replay else None,
        blue_weights=str(blue) if blue.is_file() and key in {"r13", "v7"} else None,
        weights=weights or None,
        coco_model=resolved_model_path(s["coco_model"]),
        conf=min(threshold, float(s["person_confidence"])),
        flame_conf=threshold,
        person_conf=float(s["person_confidence"]),
        cookware_conf=float(s["cookware_confidence"]),
        cookware_weights=cookware_weights or None,
        imgsz=int(s["imgsz"]),
        device=str(s["device"]),
        stove_zoom=not profile and bool(s["stove_zoom"]),
        low_light=bool(s["low_light"]) and key == "v7" and size == 640,
        use_flame_heuristic=not profile and bool(s["flame_heuristic"]),
    )

class ImageAnalyzer:
    def __init__(self, factory: DetectorFactory, config: Callable[[dict[str, Any]], DetectorConfig],
                 clock: Callable[[], float]) -> None:
        self._factory = factory
        self._detector_config = config
        self.clock = clock
        self.lock = threading.Lock()
        self.clear()

    def clear(self) -> None:
        self._image_detector: Detector | None = None
        self._image_config: DetectorConfig | None = None

    def activity(self) -> dict:
        """A read-only snapshot for the desktop. Never wait on an inference."""
        detector = self._image_detector
        return {"busy": self.lock.locked(), "detector": detector.status() if detector else {}}

    def detect_image(self, frame: np.ndarray, *, trial: bool = False, review: bool = False,
                     joint: bool = False, triple: bool = False,
                     burner: bool = False, equal_k: bool = False, quad: bool = False,
                     overlap: bool = False, quad_p: bool = False, em_tta: bool = False) -> dict[str, Any]:
        """Stateless whole-image inference, isolated from camera/event state."""
        import cv2

        if not self.lock.acquire(blocking=False):
            raise RuntimeError("图片检测正在进行，请稍后重试")
        try:
            if sum((trial, review, joint, triple, burner, equal_k, quad, overlap, quad_p, em_tta)) > 1:
                raise ValueError("一次只能选择一种图片检测方案")
            review = review or joint or triple or burner or equal_k or quad or overlap or quad_p
            root = Path(__file__).resolve().parents[2]
            helpers = []
            primary, label = (IMAGE_BURNER, "K") if burner else (IMAGE_OVERLAP, "P") if overlap else (FLAME[U2_RECOVER], "E")
            if review and not (root / primary).is_file():
                raise RuntimeError(f"缺少 {label} 组火焰权重，请切换到当前监测配置")
            for enabled, name, path in ((joint or triple or equal_k or quad or quad_p, "I", IMAGE_SECONDARY),
                                        (triple, "J", IMAGE_WARM), (equal_k or quad, "K", IMAGE_BURNER),
                                        (quad_p, "P", IMAGE_OVERLAP), (quad or quad_p, "M", IMAGE_ORIENTED)):
                if enabled:
                    if not (root / path).is_file():
                        raise RuntimeError(f"缺少 {name} 组火焰权重，请切换到单模型复查")
                    helpers.append(str(root / path))
            if trial and not (Path(__file__).resolve().parents[2] / IMAGE_TRIAL).is_file():
                raise RuntimeError("本机未安装 V11 图片实验权重，请切回当前配置")
            if quad_p or em_tta:
                config = self._detector_config({"weights": "@quad_p" if quad_p else "@em_tta"})
            elif review:
                config = self._detector_config({"weights": primary}).copy(
                    flame_views=True, flame_imgsz=640, flame_conf=.30, use_flame_heuristic=False,
                    stove_zoom=False, flame_helpers=tuple(helpers), flame_equal=equal_k or quad)
            else:
                config = self._detector_config({"weights": IMAGE_TRIAL} if trial else {"width": frame.shape[1]})
            if config.flame_profile and any(not Path(p).is_file() for p in (config.weights, *config.flame_helpers)):
                raise RuntimeError("融合权重不完整，请在模型与数据中重新选择")
            if self._image_detector is None or self._image_config != config:
                self.clear()
                self._image_detector = self._factory(config)
                self._image_config = config
            started = time.perf_counter()
            try:
                result = self._image_detector.detect(frame, self.clock())
            except Exception:
                self.clear()
                raise
            elapsed = (time.perf_counter() - started) * 1000
            status = self._image_detector.status()
            if status.get("error") or status.get("cookware_error") or result.error.startswith("inference_failed"):
                self.clear()  # Re-open on the next request after a failed load/inference.
            if config.flame_profile and (status["mode"] != "custom" or "flame" not in status["class_names"]
                                         or result.error.startswith("inference_failed")):
                raise RuntimeError("融合检测失败，请检查所选模型文件与推理设备")
            if review and not config.flame_profile and (
                status["mode"] != "custom" or "flame" not in status["class_names"]
                or result.error.startswith("inference_failed")
            ):
                raise RuntimeError("火焰多尺度复查失败，请检查模型与运行环境")
            if trial and (status["mode"] != "custom" or "flame" not in status["class_names"]):
                raise RuntimeError("V11 加载失败，未使用其他模型代替")
            from .visualization import draw_boxes
            canvas = draw_boxes(frame, result.boxes)
            boxes = []
            for box in result.boxes:
                boxes.append({"label": box.label, "confidence": round(box.confidence, 4), "xyxy": box.as_list()})
            ok, encoded = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if not ok:
                raise ValueError("检测结果图像编码失败")
            names = {str(name).casefold() for name in status["class_names"]}
            flame_model = model_key(config.weights, FLAME).upper()
            if config.flame_profile:
                flame_model = f"{FUSION_LABELS[config.flame_profile]} · 阈值 {config.flame_conf:.4f}"
            elif overlap:
                flame_model = "P 组 · 多尺度复查 · 4 次推理 · 阈值 0.30"
            elif quad:
                flame_model = "E + I + K + M · 等权四模型复查 · 16 次推理 · 阈值 0.30"
            elif equal_k:
                flame_model = "E + I + K · 等权三模型复查 · 12 次推理 · 阈值 0.30"
            elif burner:
                flame_model = "K 组 · 多尺度复查 · 4 次推理 · 阈值 0.30"
            elif triple:
                flame_model = "E + I + J · 三模型复查 · 12 次推理 · 阈值 0.30"
            elif joint:
                flame_model = "E + I · 双模型复查 · 8 次推理 · 阈值 0.30"
            elif review:
                flame_model = "E 组 · 多尺度复查 · 4 次推理 · 阈值 0.30"
            elif trial:
                flame_model = "V11 · 图片实验"
            elif status["mode"] != "custom":
                flame_model = "未加载火焰权重"
            elif config.warm_weights:
                flame_model += " + R13 暖色复查"
            return {
                "flame_model": flame_model,
                "cookware_model": (model_key(config.cookware_weights, POT).upper()
                                    if status["cookware_backend_loaded"] else "未加载锅具权重"),
                "jpeg": encoded.tobytes(), "boxes": boxes, "elapsed_ms": round(elapsed, 1),
                "width": frame.shape[1], "height": frame.shape[0],
                "flame": result.flame_present, "person": result.person_present, "pot": result.pot_present,
                "flame_source": result.source, "error": result.error,
                "capabilities": {
                    "flame": "模型已加载" if status["mode"] == "custom" and "flame" in names else "颜色先验兜底",
                    "person": "模型已加载" if status["person_backend_loaded"] or "person" in names else "不可用",
                    "cookware": "模型故障" if status["cookware_error"] else "模型已加载" if status["cookware_backend_loaded"] else "未配置",
                },
                "warnings": [str(value) for value in (result.error, status["error"], status["cookware_error"]) if value],
            }
        finally:
            self.lock.release()
