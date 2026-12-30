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
