"""Local readiness checks and a redacted, portable troubleshooting report."""
from datetime import datetime
from pathlib import Path
import platform
import shutil

from . import __version__
from .profiles import FLAME, FUSION_NAMES, model_key
from .telemetry import resources


def readiness(service):
    config = service.detector_profile({})
    files = (config.weights, *config.flame_helpers, config.coco_model, config.cookware_weights)
    files += tuple(f for f in (config.warm_weights, config.blue_weights) if f)
    found = sum(bool(f and Path(f).is_file()) for f in files)
    try:
        free = round(shutil.disk_usage(service.root).free / 2**30, 2)
    except OSError:
        free = None
    notes = []
    if found != len(files):
        notes.append("检测文件不齐，请在模型与数据核对火焰、人体及锅具权重。")
    if free is not None and free < 1:
        notes.append("磁盘空间不足 1 GiB，请检查截图保留期和本机备份。")
    return dict(found=found, required=len(files), free_gib=free, notes=notes)


def report(service):
    """Whitelist diagnostic fields. Never include camera URLs, names, file paths or log text."""
    usage = resources()
    result = {"version": __version__, "system": platform.system(), "python": platform.python_version(),
              "at": datetime.now().astimezone().isoformat(timespec="seconds"),
              "resources": usage, "managed": service is not None, "suggestions": []}
    if service is None:
        result["suggestions"].append("客户端连接独立服务，请在管理页导出完整诊断。")
        return result
    state = service.status()
    config = service.detector_profile({})
    info = readiness(service)
    notes = result["suggestions"]
    notes.extend(info["notes"])
    if config.device == "0" and not usage.get("total"):
        notes.append("无法读取 GPU 0 负载，请核对驱动和推理设备。")
    if usage.get("total") and usage["used"] / usage["total"] >= .9:
        notes.append("整机显存使用超过 90%，可停止并行分析或改用均衡、高性能模式。")
    result.update(profile=FUSION_NAMES.get(config.flame_profile, model_key(config.weights, FLAME)),
                  inference="CPU" if config.device.lower() == "cpu" else "GPU" if config.device.isdigit() else "自定义",
                  free_gib=info["free_gib"], weights=[info["found"], info["required"]],
                  monitor=state["monitor"]["state"], replay=state["monitor"]["replay_state"],
                  thresholds=service.thresholds().label(), sources=[])
    for index, camera in enumerate(state["cameras"], 1):
        detector = camera.get("detector") or {}
        fault = camera.get("state") == "fault" or bool(camera.get("error"))
        errors = " ".join(str(e or "") for e in (camera.get("error"), detector.get("error"),
                                                  detector.get("cookware_error"))).lower()
        if "out of memory" in errors:
            notes.append(f"第 {index} 路内存或显存分配失败，请停止其他任务后重试。")
        elif fault or errors.strip():
            notes.append(f"第 {index} 路异常，请检查视频源、模型文件和推理设备。")
        result["sources"].append(dict(index=index, replay=bool(camera.get("replay")), fault=fault,
                                       frames=camera.get("frames", 0), running=bool(camera.get("running"))))
    return result
