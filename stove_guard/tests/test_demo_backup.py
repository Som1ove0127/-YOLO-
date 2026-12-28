"""演示备份脚本的种子数据自检（不启动服务器）。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "demo_backup.py"


@pytest.fixture()
def demo_backup():
    spec = importlib.util.spec_from_file_location("demo_backup_for_test", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_seed_builds_labelled_demo_history(demo_backup, tmp_path, capsys):
    root = tmp_path / "backup"
    assert demo_backup.main(["--root", str(root)]) == 0
    capsys.readouterr()

    assert (root / "stove_guard.db").is_file()
    storage = demo_backup.Storage(root / "stove_guard.db")
    try:
        events = storage.list_events(limit=50)
        assert len(events) == len(demo_backup.SEEDS) == 14
        assert {event["peak_level"] for event in events} == {"notice", "warning", "emergency"}
        assert all(event["ended_at"] for event in events)
        assert sum(1 for event in events if event["acked_at"]) >= 7

        first = min(events, key=lambda row: int(row["id"]))
        assert first["snapshot_path"], "演示事件应带占位截图"
        snapshot = root / "snapshots" / str(first["snapshot_path"])
        assert snapshot.is_file()
        assert (root / "snapshots").resolve() in snapshot.resolve().parents

        actions = storage.event_actions(int(first["id"]))
        assert [row["action"] for row in actions][:2] == ["opened", "triggered"]
        assert any("演示种子" in (row["detail"] or "") for row in actions)
        assert storage.count_events() == 14
        deliveries = storage.deliveries(limit=100)
        assert len(deliveries) == 29
        assert any(row["status"] == "failed" for row in deliveries)

        cameras = storage.list_cameras()
        assert len(cameras) == 2
        assert sum(1 for camera in cameras if not camera["enabled"]) == 1
        assert cameras[0]["zone_stove"], "演示摄像头应带可解析的区域"
    finally:
        storage.close()


def test_seed_is_idempotent(demo_backup, tmp_path, capsys):
    root = tmp_path / "backup"
    demo_backup.main(["--root", str(root)])
    demo_backup.main(["--root", str(root)])
    capsys.readouterr()
    storage = demo_backup.Storage(root / "stove_guard.db")
    try:
        assert storage.count_events() == 14
        assert len(storage.list_cameras()) == 2
    finally:
        storage.close()


def test_backup_admin_can_login(demo_backup, tmp_path):
    root = tmp_path / "backup"
    demo_backup.main(["--root", str(root)])
    storage = demo_backup.Storage(root / "stove_guard.db")
    try:
        auth = demo_backup.AuthService(storage)
        user, token = auth.login(demo_backup.ADMIN_USER, demo_backup.ADMIN_PASSWORD)
        assert user and user["role"] == "admin" and token
    finally:
        storage.close()
