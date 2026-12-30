"""Interactive Qt smoke test. Use only a fresh temporary account and simulated source."""
import os
from pathlib import Path
import runpy
import socket
import sys
import tempfile
import time
from unittest.mock import patch


def run():
    base = Path(__file__).resolve().parents[1]
    target = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else base / "desktop"
    out = base / "outputs" / "desktop-check"
    out.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=out))
    os.environ["LOCALAPPDATA"] = str(root)
    ui = runpy.run_path(str(target / "desktop.pyw"), run_name="smoke")
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication, QMessageBox
    from stove_guard.auth import AuthService
    from stove_guard.storage import Storage

    app = QApplication([sys.argv[0]])
    app.setWindowIcon(ui["QIcon"](str(target / "stove.ico")))
    app.setQuitOnLastWindowClosed(False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    db = Storage(root / "outputs/stove_guard.db")
    for name, role in [("admin", "admin"), ("viewer", "user")]:
        AuthService(db).create_user(username=name, password="Temporary12345", role=role,
                                    must_change_password=False)
    db.add_camera(name="测试厨房", source="synthetic:1", kitchen="仿真", location="测试")
    db.close()
    splash = ui["Startup"]()
    splash.step(2, "正在打开本机工作目录和监测数据库")
    splash.grab().save(str(out / "startup.png"))
    splash.hide()
    owner = ui["Console"]()
    assert owner.open(root, port)
    win = ui["Window"](owner, port)
    win.resize(1130, 740)
    win.show()

    def wait(check, label):
        end = time.monotonic() + 12
        while not check():
            if time.monotonic() >= end:
                raise AssertionError(f"{label}: {win.web.url().path()} {win.readout.text()}")
            app.processEvents()
            time.sleep(.02)

    def js(script):
        result = []
        win.web.page().runJavaScript(script, result.append)
        wait(lambda: result, "JavaScript")
        return result[0]

    def capture(name, widget=win):
        until = time.monotonic() + 1.5
        wait(lambda: time.monotonic() > until, "paint")
        if widget is win:
            print(name, js("document.readyState + ' ' + document.body.innerText.slice(0,35)"))
        assert widget.grab().save(str(out / (name + ".png")))

    def login(name):
        js(f"""(() => {{
          const form = document.querySelector('[data-login]');
          form.elements.username.value = '{name}';
          form.elements.password.value = 'Temporary12345';
          form.requestSubmit();
        }})()""")
        wait(lambda: win.signed_in, f"login {name}")

    try:
        wait(lambda: win.web.url().path() == "/login" and win.switch.isEnabled(), "login")
        capture("login")
        js("""(() => {
            const form = document.querySelector('[data-login]');
            form.elements.username.value = 'viewer';
            form.elements.password.value = 'Wrong12345';
            form.requestSubmit();
        })()""")
        wait(lambda: js("!!document.querySelector('.login-error')"), "invalid password")
        assert js("document.querySelector('[name=password]').value") == ""
        assert js("document.querySelector('[data-reveal]').click(); document.querySelector('[name=password]').type") == "text"
        js("document.querySelector('[data-remember]').click()")
        login("viewer")
        assert not win.admin and win.command is None
        assert js("localStorage.getItem('sg-login-name')") == "viewer"
        js("document.querySelector('.logout-form').requestSubmit()")
        wait(lambda: win.web.url().path() == "/login" and win.switch.isEnabled(), "logout")
        assert js("document.querySelector('[name=username]').value") == "viewer"
        assert js("document.querySelector('[name=password]').value") == ""
        js("document.querySelector('[data-remember]').click()")
        assert js("!localStorage.getItem('sg-login-name')")
        login("admin")
        assert win.command == "start"
        capture("console")
        dialog = ui["SettingsDialog"](win)
        dialog.show()
        capture("settings", dialog)
        dialog.mode.setCurrentIndex(dialog.mode.findData("tray"))
        dialog.accept()
        assert win.prefs.close_mode() == "tray"
        if win.tray.isVisible():
            win.close()
            assert not win.isVisible()
            win.restore()
            assert win.isVisible()
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            win.switch.trigger()
            wait(lambda: win.command == "stop" and win.web.url().path() == "/monitor", "start")
            assert owner.service.status()["monitor"]["state"] == "running"
            capture("monitor")
            win.switch.trigger()
            wait(lambda: win.command == "start", "stop")
            assert owner.service.status()["monitor"]["state"] == "stopped"
        if win.tray.isVisible():
            from datetime import datetime, timezone
            win.hide()
            with patch.object(win.tray, "showMessage") as message:
                event = owner.storage.open_event(camera_id="1", source_kind="live",
                                                 started_at=datetime.now(timezone.utc).isoformat())
                win.check_alerts()
                win.check_alerts()
                assert message.call_count == 1
                win.tray.messageClicked.emit()
                wait(lambda: win.web.url().path() == f"/events/{event}" and win.signed_in, "notification detail")
                assert win.isVisible()
        print("PASS login/logout, roles, remember/forget, settings, tray available =", win.tray.isVisible(),
              "monitor start/stop, output =", out)
    finally:
        win.timer.stop()
        win.tray.hide()
        win.web.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        win.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        owner.close()


if __name__ == "__main__":
    run()
