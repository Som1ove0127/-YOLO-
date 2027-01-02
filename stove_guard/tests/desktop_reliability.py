"""Qt smoke check for a packaged app, on a temporary database without hardware."""
import os
from pathlib import Path
import runpy
import socket
import sys
import tempfile
import time
from unittest.mock import Mock, patch


def main(target):
    root = Path(tempfile.mkdtemp(prefix="stove-recovery-"))
    os.environ["LOCALAPPDATA"] = str(root)
    ui = runpy.run_path(str(target / "desktop.pyw"), run_name="test_desktop")
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication
    from stove_guard.storage import Storage, iso
    from stove_guard.auth import AuthService
    from stove_guard import service

    print("loaded", service.__file__)
    app = QApplication([sys.argv[0]])
    app.setQuitOnLastWindowClosed(False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    db = Storage(root / "outputs/stove_guard.db")
    AuthService(db).create_user(username="admin", password="TestOnly12345", role="admin",
                                must_change_password=False)
    key = str(db.add_camera(name="厨房 A & B", source="0"))
    event = db.open_event(camera_id=key, camera_name="厨房 A & B", source_kind="live",
                          started_at=iso(), level="warning", observed_seconds=180)
    db.close()
    owner = ui["Console"]()
    assert owner.open(root, port)
    win = ui["Window"](owner, port)
    win.resize(1280, 840)
    win.show()

    def wait(fn, label):
        end = time.monotonic() + 15
        while not fn():
            app.processEvents()
            if time.monotonic() > end:
                raise AssertionError((label, win.web.url().path(), win.readout.text()))
            time.sleep(.03)

    def js(script):
        result = []
        win.web.page().runJavaScript(script, result.append)
        wait(lambda: result, "JS")
        return result[0]

    try:
        wait(lambda: js("!!document.querySelector('[data-login]')"), "login")
        js("""(() => {const f=document.querySelector('[data-login]');
            f.elements.username.value='admin';f.elements.password.value='TestOnly12345';
            f.requestSubmit()})()""")
        wait(lambda: win.signed_in and js("document.querySelector('#alert-detail')?.textContent.includes('保留上次计时')"), "standby")
        assert js("document.querySelector('[data-clock]').textContent === '03:00'")
        source = Mock()
        source.open.side_effect = OSError("offline")
        owner.service.clock = lambda: time.time() + 65
        with patch.object(owner.service, "source_factory", return_value=source):
            owner.service.start()
            wait(lambda: js("document.querySelector('#alert-title')?.textContent.includes('监测中断')"), "alert")
            wait(lambda: js("document.querySelector('[data-reason]')?.textContent.includes('180 秒')"), "clock")
            wait(lambda: "监测中断" in win.readout.toolTip(), "desktop")
            assert js("document.querySelectorAll('#sg-toasts .emergency').length") == 1
            assert owner.storage.get_event(event)["peak_level"] == "warning"
            owner.service.pause_monitor()
            wait(lambda: js("document.querySelector('#alert-title')?.textContent.includes('待机')"), "stopped")
        wait(lambda: js("!document.querySelector('[data-outage-key]')"), "clear stale fault toast")
        assert not owner.storage.live_checkpoint(key)
        assert owner.storage.get_event(event)["ended_at"]
        for route, selector in (("events", "table a"), ("users", "table form"),
                                ("settings", "form"), ("models", "table")):
            win.web.setUrl(ui["QUrl"](owner.url + route))
            wait(lambda: js(f"location.pathname==='/{route}' && !!document.querySelector('{selector}')"), route)
            assert js("!document.body.innerText.includes('<span class=') && !document.body.innerText.includes('<form method=')")
        print("PASS Qt login, interrupted incident, outage banner, timer, toast, desktop, stop and tables")
    finally:
        win.timer.stop()
        win.tray.hide()
        win.web.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        win.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        owner.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
