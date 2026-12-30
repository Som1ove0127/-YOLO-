"""Windows desktop entry. The embedded browser uses the same login and CSRF as the Web UI."""
from __future__ import annotations

import argparse
import http.client
import os
from pathlib import Path
import sys
import traceback

HERE = Path(__file__).resolve().parent
BASE = HERE if (HERE / "src").is_dir() else HERE.parent
sys.path.insert(0, str(BASE / "src"))
USER = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "StoveGuard"
USER.mkdir(exist_ok=True, parents=True)
# pythonw.exe has no console. WSGI, logging and inference libraries expect streams.
if sys.stdout is None or sys.stderr is None:
    sys.stdout = sys.stderr = open(os.devnull, "w", encoding="utf8")
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_CONFIG_DIR", str(USER / "inference"))
os.environ.setdefault("MPLCONFIGDIR", str(USER / "plot-cache"))

from PySide6.QtCore import QEvent, QTimer, QUrl, QLockFile, QStandardPaths
from PySide6.QtGui import QAction, QIcon
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
                               QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox, QSystemTrayIcon)
from PySide6.QtWebEngineCore import QWebEngineUrlRequestInterceptor
from PySide6.QtWebEngineWidgets import QWebEngineView

HOST = "127.0.0.1"
NAME = "灶安 StoveGuard"


def workspace():
    # The local installation uses the operator's existing database; no media is bundled.
    pointer = USER / "workspace.txt"
    if pointer.is_file():
        linked = Path(pointer.read_text(encoding="utf-8-sig").strip())
        if linked.is_absolute() and (linked / "outputs/stove_guard.db").is_file():
            return linked
        raise RuntimeError("原工作目录不可用，请恢复该目录或检查 " + str(pointer))
    for parent in (BASE, *BASE.parents):
        existing = parent / "outputs/handoff-preview"
        if (existing / "outputs/stove_guard.db").is_file():
            return existing
    return USER / "data"


def existing_console(port):
    connection = http.client.HTTPConnection(HOST, port, timeout=3)
    try:
        connection.request("GET", "/login")
        response = connection.getresponse()
        data = response.read(200000).decode("utf8", "replace")
        if response.status != 200 or "灶台守护" not in data or 'action="/login"' not in data:
            raise RuntimeError(f"本机端口 {port} 已被其他服务占用，请检查端口后重试。")
        return True
    except ConnectionRefusedError:
        return False
    finally:
        connection.close()


def initialize_user(auth):
    from stove_guard.auth import AuthError
    dialog = QDialog()
    dialog.setWindowTitle("灶安 · 首次使用")
    layout = QFormLayout(dialog)
    layout.addRow(QLabel("设置本机管理员 admin 的登录密码。请使用至少 10 位字母和数字。"))
    entries = []
    for prompt in ["新密码", "确认密码"]:
        field = QLineEdit()
        field.setEchoMode(QLineEdit.EchoMode.Password)
        entries.append(field)
        layout.addRow(prompt, field)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addRow(buttons)
    while dialog.exec():
        if entries[0].text() != entries[1].text():
            QMessageBox.warning(dialog, NAME, "两次输入的密码不一致。")
            continue
        try:
            auth.create_user(username="admin", password=entries[0].text(), role="admin",
                             display_name="管理员", must_change_password=False)
            return True
        except AuthError as error:
            QMessageBox.warning(dialog, NAME, str(error))
    return False


class Console:
    server = service = storage = None

    def open(self, root, port):
        self.url = f"http://{HOST}:{port}/"
        if existing_console(port):
            return True
        from stove_guard.cli import _build, _ensure_default_target, _ensure_synthetic_camera
        from stove_guard.web import create_app, run_server
        root, self.storage, auth, notifier, self.service = _build(argparse.Namespace(root=root))
        if self.storage.count_users() == 0:
            if not initialize_user(auth):
                return False
            _ensure_default_target(self.storage)
            _ensure_synthetic_camera(self.storage, speed=1)
        self.storage.close_orphan_events(reason="console_started_standby")
        site = create_app(storage=self.storage, service=self.service, auth=auth, notifier=notifier, root=root)
        self.server = run_server(site, HOST, port)
        return True

    def close(self):
        if self.server:
            self.server.shutdown()
            self.server.server_close()
        if self.service:
            self.service.stop()
            self.service.notifier.flush(3)
        if self.storage:
            self.storage.close()


class OnlyLocal(QWebEngineUrlRequestInterceptor):
    def __init__(self, port, parent):
        super().__init__(parent)
        self.port = port

    def interceptRequest(self, info):
        url = info.requestUrl()
        if url.scheme() in ("blob", "data", "about", "qrc"):
            return
        if url.scheme() != "http" or url.host() != HOST or url.port() != self.port:
            info.block(True)


class Window(QMainWindow):
    def __init__(self, console, port):
        super().__init__()
        self.console = console
        self.notified = {}
        self.setWindowTitle(NAME)
        self.setMinimumSize(780, 560)
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1440, int(screen.width()*.92)), min(940, int(screen.height()*.9)))
        self.web = QWebEngineView(self)
        self.setCentralWidget(self.web)
        profile = self.web.page().profile()
        self.guard = OnlyLocal(port, self)
        profile.setUrlRequestInterceptor(self.guard)
        profile.downloadRequested.connect(self.download)
        self.web.titleChanged.connect(self.on_title)
        self.web.loadFinished.connect(self.loaded)
        self.web.settings().setAttribute(self.web.settings().WebAttribute.FullScreenSupportEnabled, True)
        self.web.page().fullScreenRequested.connect(self.fullscreen)
        self.web.page().renderProcessTerminated.connect(lambda *_: self.statusBar().showMessage("画面进程已退出，按 F5 重载"))
        self.tray = QSystemTrayIcon(QApplication.windowIcon(), self)
        self.tray.setToolTip(NAME)
        self.menu = QMenu(self)
        for label, slot, key in [("打开灶安", self.restore, ""), ("刷新页面", self.web.reload, "F5"),
                                 ("返回总览", self.home, "Alt+Home"), ("退出灶安", self.close, "Ctrl+Q")]:
            action = QAction(label, self)
            action.triggered.connect(slot)
            if key:
                action.setShortcut(key)
            self.menu.addAction(action)
            self.addAction(action)
        self.tray.setContextMenu(self.menu)
        self.tray.messageClicked.connect(self.restore)
        self.tray.activated.connect(self.tray_clicked)
        if self.tray.isSystemTrayAvailable():
            self.tray.show()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.check_alerts)
        if console.storage:
            self.timer.start(1500)
        self.home()

    def fullscreen(self, request):
        request.accept()
        if request.toggleOn():
            self.was_maximized = self.isMaximized()
            self.showFullScreen()
        elif getattr(self, "was_maximized", False):
            self.showMaximized()
        else:
            self.showNormal()

    def home(self):
        self.web.setUrl(QUrl(self.console.url))

    def loaded(self, ok):
        if not ok:
            self.statusBar().showMessage("页面未加载完成，请确认本机服务可用，按 F5 重试", 7000)
        elif not self.console.server:
            self.statusBar().showMessage("已连接现有本机服务，退出窗口后该服务仍会运行。", 5000)

    def download(self, request):
        folder = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DownloadLocation)
        path, _ = QFileDialog.getSaveFileName(self, "保存导出文件", str(Path(folder) / Path(request.suggestedFileName()).name))
        if path:
            request.setDownloadDirectory(str(Path(path).parent))
            request.setDownloadFileName(Path(path).name)
            request.accept()
        else:
            request.cancel()

    def on_title(self, title):
        self.setWindowTitle(f"{NAME}   —   {title.split(' · ')[0]}")

    def check_alerts(self):
        from stove_guard.notifier import suppression_reason
        import time
        rows = self.console.storage.query(
            "SELECT id,current_level,repeat_count,quiet_until,exempt_until FROM events "
            "WHERE source_kind='live' AND ended_at IS NULL")
        current = {}
        for row in rows:
            key = (row["current_level"], row["repeat_count"])
            current[row["id"]] = key
            if suppression_reason(row, time.time()):
                current.pop(row["id"])
                continue
            if self.notified.get(row["id"]) == key:
                continue
            level = {"notice": "轻提示", "warning": "警示", "emergency": "紧急"}.get(key[0])
            if level and not self.isActiveWindow():
                self.tray.showMessage("灶安 · " + level, "检测到灶台离人用火风险，请及时核查。",
                                      QSystemTrayIcon.MessageIcon.Warning)
        self.notified = current

    def tray_clicked(self, reason):
        if reason in (QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick):
            self.restore()

    def restore(self):
        if self.isMinimized() or not self.isVisible():
            self.showNormal()
        self.raise_()
        self.activateWindow()

    def changeEvent(self, event):
        super().changeEvent(event)
        if (event.type() == QEvent.Type.WindowStateChange and self.isMinimized()
                and hasattr(self, "tray") and self.tray.isVisible()):
            QTimer.singleShot(0, self.hide_if_minimized)

    def hide_if_minimized(self):
        if self.isMinimized():
            self.hide()
            self.tray.setToolTip("灶安 · 单击返回控制台")

    def closeEvent(self, event):
        if self.console.service and self.console.service.status()["monitor"]["state"] != "stopped":
            if QMessageBox.question(self, "停止监测并退出？", "退出将停止监测和本机提醒。需要后台值守请最小化到托盘。",
                                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        self.timer.stop()
        self.tray.hide()
        event.accept()
        QApplication.quit()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    app = QApplication([sys.argv[0]])
    app.setApplicationName("StoveGuard")
    app.setWindowIcon(QIcon(str(HERE / "stove.ico")))
    app.setQuitOnLastWindowClosed(False)
    name = f"StoveGuard.window.{args.port}"
    ipc = QLocalServer(app)
    ipc.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
    lock = QLockFile(str(USER / (name + ".lock")))
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        client = QLocalSocket()
        client.connectToServer(name)
        if client.waitForConnected(2000):
            client.disconnectFromServer()
            return 0
        QMessageBox.critical(None, NAME, "无法唤起已有窗口，请稍后重试。")
        return 1
    if not ipc.listen(name):
        QMessageBox.critical(None, NAME, "无法创建窗口通信通道。")
        return 1
    console = Console()
    try:
        root = args.root or workspace()
        if args.smoke_test and not existing_console(args.port) and not (root / "outputs/stove_guard.db").exists():
            return 4
        if not console.open(root, args.port):
            return 0
        window = Window(console, args.port)
        def activate():
            while ipc.hasPendingConnections():
                ipc.nextPendingConnection().deleteLater()
            window.restore()
        ipc.newConnection.connect(activate)
        if args.smoke_test:
            window.web.loadFinished.connect(lambda ok: app.exit(0 if ok else 2))
            QTimer.singleShot(25000, lambda: app.exit(3))
        else:
            window.show()
        return app.exec()
    except Exception as exc:
        (USER / "startup-error.log").write_text(traceback.format_exc(), encoding="utf8")
        if not args.smoke_test:
            QMessageBox.critical(None, NAME, f"启动失败，{exc}")
        return 1
    finally:
        ipc.close()
        console.close()


if __name__ == "__main__":
    raise SystemExit(main())
