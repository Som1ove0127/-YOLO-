"""Windows desktop entry. The embedded browser uses the same login and CSRF as the Web UI."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import logging
import http.client
import os
from pathlib import Path
import sys
import traceback

HERE = Path(__file__).resolve().parent
BASE = HERE if (HERE / "src").is_dir() else HERE.parent
sys.path.insert(0, str(BASE / "src"))
sys.path.insert(0, str(HERE))
USER = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "StoveGuard"
USER.mkdir(exist_ok=True, parents=True)
# pythonw.exe has no console. WSGI, logging and inference libraries expect streams.
if sys.stdout is None or sys.stderr is None:
    sys.stdout = sys.stderr = open(os.devnull, "w", encoding="utf8")
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_CONFIG_DIR", str(USER / "inference"))
os.environ.setdefault("MPLCONFIGDIR", str(USER / "plot-cache"))

from PySide6.QtCore import QEvent, QTimer, QUrl, QLockFile, QStandardPaths, Qt
from PySide6.QtGui import QAction, QIcon
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
                               QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox, QSystemTrayIcon,
                               QPushButton, QProgressBar, QSizePolicy)
from PySide6.QtWebEngineCore import QWebEngineUrlRequestInterceptor, QWebEngineProfile, QWebEnginePage
from PySide6.QtWebEngineWidgets import QWebEngineView

HOST = "127.0.0.1"
from client_status import StatusDialog, NOTES, loading_progress
from client_ui import NAME, Preferences, SettingsDialog, Startup, close_question, monitor_summary, new_alerts


def workspace():
    # The local installation uses the operator's existing database; no media is bundled.
    pointer = USER / "workspace.txt"
    missing = ""
    if pointer.is_file():
        linked = Path(pointer.read_text(encoding="utf-8-sig").strip())
        if linked.is_absolute() and (linked / "outputs/stove_guard.db").is_file():
            return linked
        missing = str(linked)
    # A pointer that names a workspace must never be silently replaced by another
    # database; only a fresh install without a pointer may auto-discover one.
    if missing:
        raise RuntimeError("原工作目录不可用，请恢复该目录或检查 " + str(pointer) + "（指向 " + missing + "）")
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

    def __init__(self):
        self.jobs = ThreadPoolExecutor(max_workers=2, thread_name_prefix="desktop")

    def open(self, root, port, splash=None):
        self.url = f"http://{HOST}:{port}/"
        if existing_console(port):
            return True
        if splash:
            splash.step(2, "正在打开本机工作目录和监测数据库")
        from stove_guard.cli import _build, _ensure_default_target, _ensure_synthetic_camera
        from stove_guard.web import create_app, run_server
        root, self.storage, auth, notifier, self.service = _build(argparse.Namespace(root=root))
        if self.storage.count_users() == 0:
            if splash:
                splash.hide()
            if not initialize_user(auth):
                return False
            _ensure_default_target(self.storage)
            _ensure_synthetic_camera(self.storage, speed=1)
        if splash:
            from stove_guard.diagnostics import readiness
            info = readiness(self.service)
            space = f" · 可用 {info['free_gib']:.1f} GiB" if info["free_gib"] is not None else ""
            splash.step(3, f"本地权重文件 {info['found']}/{info['required']}{space} · 按需加载")
        site = create_app(storage=self.storage, service=self.service, auth=auth, notifier=notifier, root=root)
        self.server = run_server(site, HOST, port, before_start=self.service.prepare_console)
        return True

    def close(self):
        from contextlib import ExitStack

        self.jobs.shutdown(wait=True, cancel_futures=True)
        with ExitStack() as cleanup:
            if self.storage:
                cleanup.callback(self.storage.close)
            if self.service:
                cleanup.callback(self.service.notifier.flush, 5)
                cleanup.callback(self.service.stop)
            if self.server:
                cleanup.callback(self.server.server_close)
                cleanup.callback(self.server.shutdown)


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
        self.outages = set()
        self.last_event = None
        self.prefs = Preferences(USER, port)
        self.force_exit = self.admin = False
        self.command = None
        self.signed_in = False
        self.setWindowTitle(NAME)
        self.setMinimumSize(640, 440)
        self.alert_job = None
        self.sync_lost = self.page_error = False
        self.retry_count = 0
        self.page_generation = 0
        self.recovery = QTimer(self)
        self.recovery.setSingleShot(True)
        self.recovery.timeout.connect(self.home)
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1440, int(screen.width()*.92)), min(940, int(screen.height()*.9)))
        geometry = self.prefs.store.value("geometry")
        if geometry:
            self.restoreGeometry(geometry)
        if not self.isMaximized():
            available = self.screen().availableGeometry()
            self.resize(self.size().boundedTo(available.size()))
            rect = self.frameGeometry()
            if not available.contains(rect.center()):
                self.move(available.center() - self.rect().center())
        # A named profile preserves local display choices and the optional username only.
        # Session cookies live in memory. Never persist credentials across launches.
        profile = QWebEngineProfile(f"StoveGuard-{port}", self)
        profile.setPersistentStoragePath(str(USER / f"web-{port}"))
        profile.setPersistentCookiesPolicy(QWebEngineProfile.PersistentCookiesPolicy.NoPersistentCookies)
        profile.setHttpCacheType(QWebEngineProfile.HttpCacheType.MemoryHttpCache)
        self.web = QWebEngineView(self)
        self.web.setPage(QWebEnginePage(profile, self.web))
        self.profile = profile
        self.setCentralWidget(self.web)
        self.guard = OnlyLocal(port, self)
        profile.setUrlRequestInterceptor(self.guard)
        profile.downloadRequested.connect(self.download)
        self.web.titleChanged.connect(self.on_title)
        self.web.loadStarted.connect(self.loading)
        self.web.loadFinished.connect(self.loaded)
        self.statusBar().setSizeGripEnabled(False)
        self.readout = QLabel()
        self.readout.setStyleSheet("padding: 4px 10px;")
        self.readout.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.statusBar().addWidget(self.readout, 1)
        self.progress = QProgressBar()
        self.progress.setFixedSize(92, 12)
        self.progress.setAccessibleName("检测能力加载进度")
        self.progress.setTextVisible(False)
        self.progress.hide()
        self.statusBar().addPermanentWidget(self.progress)
        self.retry = QPushButton("重新连接")
        self.retry.clicked.connect(self.reconnect)
        self.retry.hide()
        self.statusBar().addPermanentWidget(self.retry)
        self.health_button = QPushButton("运行状态")
        self.health_button.setEnabled(False)
        self.health_button.clicked.connect(self.show_status)
        self.health_button.setToolTip("查看当前模型、处理帧数与整机负载")
        self.statusBar().addPermanentWidget(self.health_button)
        self.statusBar().setStyleSheet("""
            QStatusBar {background:#f5f8f5;border-top:1px solid #d5e1d8}
            QStatusBar::item {border:0}
            QLabel {color:#254436}
            QPushButton {color:#204938;border:1px solid transparent;border-radius:5px;padding:4px 8px}
            QPushButton:hover,QPushButton:focus {background:#e2eee6;border-color:#669983}
            QPushButton:disabled {color:#64736b}
            QProgressBar {background:#dde6e0;border:0;border-radius:4px}
            QProgressBar::chunk {background:#397653;border-radius:4px}
        """)
        for title, slot in [("客户端设置", self.settings_dialog), ("关于灶安", self.about)]:
            button = QPushButton(title)
            button.setFlat(True)
            button.clicked.connect(slot)
            self.statusBar().addPermanentWidget(button)
        self.web.settings().setAttribute(self.web.settings().WebAttribute.FullScreenSupportEnabled, True)
        self.web.page().fullScreenRequested.connect(self.fullscreen)
        self.web.page().renderProcessTerminated.connect(self.renderer_exited)
        self.tray = QSystemTrayIcon(QApplication.windowIcon(), self)
        self.tray.setToolTip(NAME)
        self.menu = QMenu(self)
        self.tray_state = self.menu.addAction("正在连接")
        self.tray_state.setEnabled(False)
        self.menu.addSeparator()
        self.menu.addAction("打开灶安", self.restore)
        self.switch = self.menu.addAction("监测开关", self.monitor_action)
        self.menu.addSeparator()
        for label, slot, key in [("刷新页面", self.web.reload, "F5"), ("返回总览", self.home, "Alt+Home"),
                                 ("客户端设置", self.settings_dialog, "Ctrl+,"),
                                 ("关于灶安", self.about, ""), ("退出灶安", self.quit_client, "Ctrl+Q")]:
            action = QAction(label, self)
            action.triggered.connect(slot)
            if key:
                action.setShortcut(key)
            self.menu.addAction(action)
            self.addAction(action)
        self.tray.setContextMenu(self.menu)
        self.tray.messageClicked.connect(self.open_alert)
        self.tray.activated.connect(self.tray_clicked)
        if self.tray.isSystemTrayAvailable():
            self.tray.show()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(1500)
        self.poll()
        self.home()

    def fullscreen(self, request):
        request.accept()
        self.statusBar().setVisible(not request.toggleOn())
        if request.toggleOn():
            self.was_maximized = self.isMaximized()
            self.showFullScreen()
        elif getattr(self, "was_maximized", False):
            self.showMaximized()
        else:
            self.showNormal()

    def home(self):
        self.web.setUrl(QUrl(self.console.url))

    def reconnect(self):
        if self.sync_lost and not self.page_error:
            self.web.page().runJavaScript("document.getElementById('sync-retry')?.click()")
        else:
            self.home()

    def renderer_exited(self, *args):
        if not self.timer.isActive():
            return
        if self.isFullScreen():
            self.statusBar().show()
            self.showMaximized() if getattr(self, "was_maximized", False) else self.showNormal()
        self.loading()
        self.page_error = True
        self.retry.show()
        # Never replay a POST or resubmit a user action after renderer loss.
        if self.retry_count:
            self.statusBar().showMessage("页面进程再次退出，请点击重新连接", 8000)
            return
        self.retry_count = 1
        self.statusBar().showMessage("页面进程中断，正在恢复总览…", 4500)
        self.recovery.start(750)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "readout"):
            QTimer.singleShot(0, self, self.fit_status)

    def fit_status(self):
        self.readout.setText(self.readout.fontMetrics().elidedText(
            self.readout.toolTip(), Qt.TextElideMode.ElideRight, max(60, self.readout.width()-22)))

    def show_status(self):
        if self.signed_in:
            dialog = StatusDialog(self)
            dialog.exec()
            dialog.deleteLater()

    def loading(self):
        self.recovery.stop()
        self.page_generation += 1
        self.sync_lost = self.page_error = False
        self.retry.hide()
        self.health_button.setEnabled(False)
        self.admin = self.signed_in = False
        self.switch.setEnabled(False)

    def loaded(self, ok):
        # An HTTP 401 after a bad password still has a usable login form.
        self.page_error = not ok
        self.retry.setVisible(self.page_error)
        if ok:
            self.retry_count = 0
        if not ok and self.web.url().path() != "/login":
            self.statusBar().showMessage("页面未加载完成，请检查本机服务，按 F5 重试", 7000)
        generation = self.page_generation
        self.web.page().runJavaScript("""
            document.querySelector('form[data-login]') ? 'login' :
              document.body?.dataset.authenticated === 'true'
                ? (document.body.dataset.admin === 'true' ? 'admin' : 'user') : 'guest'
        """, lambda role: self.session_state(role) if generation == self.page_generation else None)

    def session_state(self, role):
        if role == "login":
            self.page_error = False
        self.retry.setVisible(self.page_error or self.sync_lost)
        self.admin = role == "admin"
        self.signed_in = role in ("admin", "user")
        self.health_button.setEnabled(self.signed_in)
        self.switch.setEnabled(not self.page_error and not self.sync_lost)
        self.update_status()

    def settings_dialog(self):
        self.restore()
        try:
            SettingsDialog(self).exec()
        except OSError as exc:
            QMessageBox.warning(self, NAME, f"无法读取启动选项，{exc}")

    def about(self):
        from stove_guard import __version__
        self.restore()
        mode = "客户端管理本机服务" if self.console.server else "连接已有服务，退出客户端不会停止该服务"
        QMessageBox.about(self, "关于灶安", f"<b>{NAME}　{__version__}</b><p>基于YOLO的灶台离人干烧预警系统的设计与实现</p>"
                          f"<p>{mode}<br>{self.console.url}</p><b>本版更新</b><p>{NOTES.replace(chr(10), '<br>')}</p>系统提示离人用火风险，不能确认锅内是否已干烧。")

    def monitor_action(self):
        self.restore()
        command = self.command
        self.update_status()
        if not command or command != self.command:
            self.web.setUrl(QUrl(self.console.url + "monitor"))
            return
        start = command == "start"
        text = ("将启动全部已启用的视频源，可能使用摄像头。" if start else
                "停止将释放监测设备并结束对应计时，视频回放不受影响。")
        if QMessageBox.question(self, "开始监测？" if start else "停止监测？", text + " 确认后打开监测开关页。",
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        self.update_status()
        if command != self.command:
            self.statusBar().showMessage("状态已变化，请重新检查监测开关", 5000)
            return
        # Post with the current view's login and CSRF. Server-side checks remain authoritative.
        self.web.page().runJavaScript("""
            (() => {
              const csrf = document.querySelector('meta[name=csrf]')?.content;
              if (!csrf || document.body.dataset.admin !== 'true') return false;
              const form = document.createElement('form'), token = document.createElement('input');
              form.method = 'post'; form.action = '/monitor/%s';
              token.name = 'csrf'; token.type = 'hidden'; token.value = csrf;
              form.append(token); document.body.append(form); form.submit(); return true;
            })()
        """ % command, lambda ok: None if ok else self.statusBar().showMessage("请重新登录并检查监测开关", 5000))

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
        lost = title.startswith("【连接中断】")
        if self.sync_lost != lost:
            self.sync_lost = lost
            self.retry.setVisible(lost or self.page_error)
            self.switch.setEnabled(not lost and not self.page_error)
            self.update_status()
        self.setWindowTitle(f"{NAME}   —   {title.split(' · ')[0]}")

    def update_status(self):
        self.command = None
        label = "打开监测开关"
        show_progress = False
        if self.page_error or self.sync_lost:
            title = "页面加载失败" if self.page_error else "状态同步中断"
            detail = "请核查现场，点击重新连接"
        elif not self.console.service:
            title, detail = "连接已有服务", "由独立服务管理监测"
        else:
            status = self.console.service.status()
            title, detail = monitor_summary(status)
            monitor = status["monitor"]
            if self.admin:
                self.command = "start" if monitor["state"] == "stopped" else "stop"
                label = "开始监测…" if self.command == "start" else "停止监测…"
            if self.signed_in:
                image = self.console.service.images.activity()
                ready, total = loading_progress(status, image)
                if total:
                    self.progress.setRange(0, total)
                    self.progress.setValue(ready)
                    self.progress.setToolTip(f"检测能力 {ready}/{total} · 每路包含火焰、人体和锅具")
                    show_progress = True
                if image["busy"]:
                    detail = f"图片检测中 · {detail}"
                for key, group in (("monitor_settings", "正式监测"), ("replay_settings", "分析")):
                    if key == "replay_settings" and monitor["mode"] != "replay":
                        continue
                    limits = "/".join(f"{float(status[key][k + '_seconds']):g}"
                                      for k in ("notice", "warning", "emergency"))
                    detail += f"   ·   {group} {limits} 秒"
                sim = next((c for c in status["cameras"] if c.get("threshold_mode") == "simulation"), None)
                if sim:
                    limits = "/".join(f"{sim['thresholds'][k + '_seconds']:g}" for k in ("notice", "warning", "emergency"))
                    detail += f"   ·   仿真压缩计时 {limits} 秒"
            else:
                detail = "请登录查看详情"
        self.progress.setVisible(show_progress)
        self.switch.setText(label)
        self.tray_state.setText(title)
        self.tray.setToolTip(f"{NAME} · {title}")
        message = f"{title}    ·    {detail}"
        self.readout.setToolTip(message)
        self.fit_status()

    def poll(self):
        self.update_status()
        if self.console.storage and self.alert_job is None:
            self.alert_job = self.console.jobs.submit(self.read_alerts, self.console.storage)
            QTimer.singleShot(60, self, self.consume_alerts)

    def consume_alerts(self):
        if not self.timer.isActive() or self.alert_job is None:
            return
        if not self.alert_job.done():
            QTimer.singleShot(100, self, self.consume_alerts)
            return
        job, self.alert_job = self.alert_job, None
        try:
            rows, faults = job.result()
        except Exception:
            logging.exception("无法读取桌面提醒")
            self.statusBar().showMessage("提醒状态读取失败，稍后自动重试", 3000)
            return
        self.check_alerts(rows, faults)

    @staticmethod
    def read_alerts(storage):
        rows = storage.query(
            "SELECT id,source_kind,current_level,repeat_count,quiet_until,exempt_until FROM events "
            "WHERE source_kind='live' AND ended_at IS NULL")
        faults = storage.query(
            "SELECT camera_id,outage_since,event_id FROM live_checkpoints WHERE warned=1 AND outage_since IS NOT NULL")
        return rows, faults

    def check_alerts(self, rows, interrupted):
        self.notified, pending = new_alerts(rows, self.notified)
        faults = {(r["camera_id"], r["outage_since"]): r["event_id"] for r in interrupted
                  if not r["event_id"] or r["event_id"] in self.notified}
        fresh = faults.keys() - self.outages
        self.outages = set(faults)
        if self.isActiveWindow() or not self.prefs.notify() or not self.tray.isVisible():
            return
        for event, level in pending:
            self.last_event = event
            self.tray.showMessage("灶安 · " + level, "检测到灶台离人用火风险，请及时核查。",
                                  QSystemTrayIcon.MessageIcon.Warning)

        for key in fresh:
            self.last_event = faults[key]
            self.tray.showMessage("灶安 · 监测中断", "灶台用火风险尚未解除，请立即核查现场。",
                                  QSystemTrayIcon.MessageIcon.Critical)

    def open_alert(self):
        self.restore()
        if self.last_event:
            self.web.setUrl(QUrl(self.console.url + f"events/{int(self.last_event)}"))

    def tray_clicked(self, reason):
        if reason in (QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick):
            self.restore()

    def restore(self):
        if self.isMinimized() or not self.isVisible():
            self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
            self.show()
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

    def quit_client(self):
        self.restore()
        self.force_exit = True
        self.close()

    def closeEvent(self, event):
        mode = "quit" if self.force_exit or not self.tray.isVisible() else self.prefs.close_mode()
        self.force_exit = False
        remember = False
        if mode == "ask":
            mode, remember = close_question(self)
        monitor = self.console.service.status()["monitor"] if self.console.service else {}
        if mode == "quit" and (monitor.get("enabled") or monitor.get("state") == "stopping"
                               or monitor.get("replay_state") in {"running", "paused", "stopping"}):
            if QMessageBox.question(self, "停止任务并退出？", "将停止监测或视频分析及本机提醒。需要后台值守请收进托盘。",
                                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        if remember and mode != "cancel":
            self.prefs.store.setValue("close", mode)
        if mode != "quit":
            event.ignore()
            if mode == "tray":
                self.hide()
            return
        if not self.isFullScreen():
            self.prefs.store.setValue("geometry", self.saveGeometry())
        self.prefs.store.sync()
        self.timer.stop()
        self.recovery.stop()
        self.web.stop()
        self.tray.hide()
        event.accept()
        QApplication.quit()


def main():
    import logging
    from logging.handlers import RotatingFileHandler
    logging.basicConfig(level=logging.WARNING, handlers=[
        RotatingFileHandler(USER / "runtime.log", maxBytes=1_000_000, backupCount=2, encoding="utf8")
    ])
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
    splash = None if args.smoke_test else Startup()
    window = None
    try:
        if splash:
            splash.step(1, "正在检查本机服务与工作目录")
        root = args.root or workspace()
        if args.smoke_test and not existing_console(args.port) and not (root / "outputs/stove_guard.db").exists():
            return 4
        if not console.open(root, args.port, splash):
            return 0
        if splash:
            splash.step(4, "正在打开监测控制台")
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
            def show_window():
                if splash.isVisible():
                    splash.hide()
                    window.show()
            window.web.loadFinished.connect(show_window)
            QTimer.singleShot(6000, show_window)
        return app.exec()
    except Exception as exc:
        (USER / "startup-error.log").write_text(traceback.format_exc(), encoding="utf8")
        if splash:
            splash.hide()
            QMessageBox.critical(None, NAME, f"启动失败，{exc}\n请查看 {USER / 'startup-error.log'}")
        return 1
    finally:
        ipc.close()
        if window:
            window.timer.stop()
            window.recovery.stop()
            window.tray.hide()
            window.web.stop()
            window.web.deleteLater()
            app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        console.close()


if __name__ == "__main__":
    raise SystemExit(main())
