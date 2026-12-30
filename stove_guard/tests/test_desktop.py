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
