"""CLI 辅助函数的回归测试：演示摄像头必须带可用的归一化区域。"""

from stove_guard import cli
from stove_guard.detector import zones_from_camera
from stove_guard.storage import Storage


def test_demo_camera_zones_are_parseable(tmp_path):
    storage = Storage(tmp_path / "cli.db")
    try:
        camera_id = cli._ensure_synthetic_camera(storage, speed=6.0)
        row = storage.get_camera(int(camera_id))
        assert row is not None
        stove, work = zones_from_camera(row)
        assert stove is not None and work is not None, "演示摄像头区域必须能反序列化为多边形"
        assert len(stove.points) >= 3 and stove.is_valid
        assert stove.contains(0.5, 0.55), "灶台中心点应落在演示炉区"
        assert work.contains(0.5, 0.55)
        # 再次调用不应重复建摄像头
        assert cli._ensure_synthetic_camera(storage, speed=6.0) == camera_id
        assert len(storage.list_cameras()) == 1
    finally:
        storage.close()


def test_default_target_is_local_channel(tmp_path):
    storage = Storage(tmp_path / "target.db")
    try:
        cli._ensure_default_target(storage)
        targets = storage.list_targets()
        assert len(targets) == 1
        assert targets[0]["channel"] == "local"
        assert targets[0]["min_level"] == "notice"
        cli._ensure_default_target(storage)
        assert len(storage.list_targets()) == 1
    finally:
        storage.close()


def test_demo_startup_preserves_custom_settings(tmp_path, monkeypatch):
    import argparse
    import signal

    monkeypatch.setattr(signal, "signal", lambda *args: None)
    monkeypatch.setattr(cli, "_print_admin", lambda *args: None)
    args = argparse.Namespace(root=tmp_path, host="127.0.0.1", port=0, no_sound=True, no_open=True,
                              seconds=.01, autostart=True)
    path = tmp_path / "outputs" / "stove_guard.db"
    settings = dict(notice_seconds=50, warning_seconds=110, emergency_seconds=220, preview_fps=4)
    db = Storage(path)
    db.set_settings(settings)
    event = db.open_event(camera_id="8", started_at="2026-01-01T00:00:00+00:00")
    db.close()
    assert cli.cmd_demo(args) == 0
    db = Storage(path)
    try:
        assert all(db.get_setting(k) == v for k, v in settings.items())
        assert db.get_event(event)["end_reason"] == "console_started"
    finally:
        db.close()
