"""Desktop lifecycle checks without cameras, Qt windows, sound or external calls."""
from pathlib import Path
import runpy
import socket
import sys

import pytest

from stove_guard.auth import AuthService
from stove_guard.storage import Storage


@pytest.fixture
def desktop(tmp_path, monkeypatch):
    pytest.importorskip("PySide6.QtWebEngineWidgets")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    return runpy.run_path(str(Path(__file__).resolve().parents[1] / "desktop/desktop.pyw"),
                          run_name="desktop_test")


def test_desktop_reuses_service_and_only_stops_own_server(desktop, tmp_path):
    root = tmp_path / "厨房"
    storage = Storage(root / "outputs/stove_guard.db")
    AuthService(storage).ensure_default_admin()
    storage.close()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    owner, guest = desktop["Console"](), desktop["Console"]()
    try:
        assert owner.open(root, port)
        assert owner.service.status()["monitor"]["state"] == "stopped"
        assert guest.open(tmp_path / "unused", port)
        assert guest.server is guest.storage is guest.service is None
        guest.close()
        assert desktop["existing_console"](port)
        assert not (tmp_path / "unused").exists()
    finally:
        owner.close()
    assert not desktop["existing_console"](port)


def test_desktop_never_silently_replaces_missing_workspace(desktop, tmp_path):
    root = tmp_path / "原有视频库"
    pointer = desktop["USER"] / "workspace.txt"
    pointer.write_text(str(root), encoding="utf8")
    with pytest.raises(RuntimeError, match="原工作目录不可用"):
        desktop["workspace"]()
    (root / "outputs").mkdir(parents=True)
    (root / "outputs/stove_guard.db").touch()
    assert desktop["workspace"]() == root


def test_desktop_alerts_only_new_live_revisions_and_expired_suppression(desktop):
    alerts = desktop["new_alerts"]
    live = dict(id=7, current_level="notice", repeat_count=0, source_kind="live")
    previous, pending = alerts([live, dict(live, id=8, source_kind="video"),
                                dict(live, id=9, source_kind="demo")], {})
    assert pending == [(7, "轻提示")]
    assert alerts([live], previous)[1] == []
    live.update(current_level="warning")
    previous, pending = alerts([live], previous)
    assert pending == [(7, "警示")]
    for field in ("quiet_until", "exempt_until"):
        silenced = dict(live, **{field: "2026-01-01T00:00:00+00:00"})
        previous, pending = alerts([silenced], previous, now=1767225599)
        assert previous == {} and not pending
        previous, pending = alerts([silenced], previous, now=1767225601)
        assert pending == [(7, "警示")]
    assert alerts([dict(live, repeat_count=1)], previous)[1] == [(7, "警示")]
    assert alerts([dict(live, ended_at="closed")], previous) == ({}, [])


def test_desktop_never_reports_partial_loading_as_ready(desktop):
    summary = desktop["monitor_summary"]
    detector = {"loaded": True}
    camera = {"source": "0", "running": True, "frames": 0, "detector": detector}
    status = {"monitor": {"state": "running"}, "cameras": [camera]}
    assert "0/3" in summary(status)[1]
    detector.update(class_names=["flame"], cookware_backend_loaded=True)
    assert "2/3" in summary(status)[1]
    detector.update(person_backend_loaded=True)
    assert "等待首帧" in summary(status)[1]
    camera.update(frames=2)
    assert "就绪 3/3" in summary(status)[1]
    detector.update(person_backend_loaded=False)
    assert "人体模型不可用" in summary(status)[1]
    detector.update(error="load failed")
    assert "模型异常" in summary(status)[1]
    camera.update(source="synthetic:1")
    assert "无模型推理" in summary(status)[1]
    camera.update(playback_ended=True, running=False)
    status["monitor"].update(mode="replay", state="stopped")
    assert summary(status)[0] == "分析结束"


def test_desktop_preferences_are_per_port_and_opt_in(desktop, tmp_path):
    preferences = desktop["Preferences"]
    prefs = preferences(tmp_path, 19345)
    assert not prefs.can_start and not prefs.autostart()
    assert prefs.close_mode() == "ask" and prefs.notify()
    prefs.save("tray", False, False)
    other = preferences(tmp_path, 19346)
    assert other.close_mode() == "ask" and other.notify()
    restored = preferences(tmp_path, 19345)
    assert restored.close_mode() == "tray" and not restored.notify()
    restored.store.setValue("close", "invalid")
    assert restored.close_mode() == "ask"


def test_desktop_displays_both_tasks_and_keeps_live_fault_visible(desktop):
    summary = desktop["monitor_summary"]
    camera = {"source": "0", "running": True, "state": "monitoring"}
    replay = {"source": "synthetic:1", "running": False, "replay": True, "playback_ended": True}
    monitor = {"state": "running", "mode": "replay", "replay_state": "ended"}
    status = {"monitor": monitor, "cameras": [camera, replay]}
    assert summary(status)[0] == "监测中 · 分析结束"
    camera.update(state="fault")
    assert summary(status)[0] == "视频源异常 · 分析结束"
    monitor.update(state="stopped")
    assert summary(status)[0] == "分析结束"


def test_progress_tracks_capabilities_before_first_frame(desktop):
    progress = desktop["loading_progress"]
    idle = {"busy": False, "detector": {}}
    demo = dict(source="synthetic:scenario", running=True)
    camera = dict(source="0", running=True, detector={"class_names": ["flame"]})
    status = {"cameras": [demo, camera]}
    assert progress(status, idle) == (1, 3)
    assert progress(status, dict(busy=True, detector={"class_names": ["person"]})) == (2, 6)
    camera["state"] = "fault"
    assert progress(status, idle) == (0, 0)
    camera.update(state="monitoring", frames=1)
    assert progress(status, idle) == (0, 0)
    assert progress(status, dict(busy=True, detector={"error":"missing"})) == (0, 0)


def test_new_install_default_profile(tmp_path):
    from stove_guard.settings import SETTING_DEFAULTS
    from stove_guard.model_runtime import detector_config
    config = detector_config(SETTING_DEFAULTS, {}, None, project_root=tmp_path)
    assert config.device == "cpu"
    assert Path(config.coco_model) == tmp_path / "models/pretrained/yolo11n.pt"
    assert not config.weights
    assert SETTING_DEFAULTS["rule_version"] == "rules-v1"


def test_legacy_labels_do_not_override_real_settings():
    from unittest.mock import Mock
    from stove_guard.service import MonitorService
    service = Mock()
    saved = {"device": "0", "model_version": "现场模型", "coco_model": "人体模型路径",
             "rule_version": "规则版本", "zone_version": "区域版本"}
    service.storage.get_settings.return_value = saved
    config = MonitorService.load_settings(service)
    assert config["device"] == "0" and config["model_version"] == "现场模型"
    assert config["coco_model"] == "models/pretrained/yolo11n.pt"
    assert config["zone_version"] == "zones-v1" and config["rule_version"] == "rules-v1"
    assert saved["zone_version"] == "区域版本"


def test_image_inference_retry_after_backend_failure(tmp_path):
    from unittest.mock import Mock
    import numpy as np
    from stove_guard.detector import FrameDetection
    from stove_guard.model_runtime import ImageAnalyzer, detector_config
    from stove_guard.settings import SETTING_DEFAULTS
    broken, good = Mock(), Mock()
    broken.detect.side_effect = RuntimeError("backend unavailable")
    good.detect.return_value = FrameDetection(ts=1, source="custom")
    good.status.return_value = dict(mode="custom", class_names=["flame"], error="", cookware_error="",
                                    person_backend_loaded=True, cookware_backend_loaded=False)
    factory = Mock(side_effect=[broken, good])
    config = detector_config(SETTING_DEFAULTS, {}, None, project_root=tmp_path)
    analyzer = ImageAnalyzer(factory, lambda row: config, lambda: 1)
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="backend unavailable"):
        analyzer.detect_image(image)
    assert analyzer.activity() == {"busy": False, "detector": {}}
    assert analyzer.detect_image(image)["jpeg"]
    assert factory.call_count == 2


def test_event_explanation_separates_sources():
    from dataclasses import replace
    from stove_guard.event_reporting import decision_note
    from stove_guard.state_machine import RiskResult, RiskState, WarningLevel, Thresholds
    from stove_guard.temporal import Observation
    result = RiskResult(RiskState.RISK_ALERT, 8.2, WarningLevel.NOTICE)
    limits = Thresholds(8, 16, 24)
    obs = Observation(1, True, True, False, flame_confidence=.65, frame_flame=True, flame_source="custom")
    note = decision_note(result, obs, limits)
    assert "8 秒阈值" in note and "65.0%" in note and "锅具状态未知" in note
    assert "颜色辅助" in decision_note(result, replace(obs, flame_source="coco"), limits)
    assert "时间窗口" in decision_note(result, replace(obs, frame_flame=False), limits)
    assert "仿真脚本" in decision_note(result, replace(obs, simulated=True), limits)
