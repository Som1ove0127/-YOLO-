"""Local Windows preferences and presentation. No session or password is stored here."""
from __future__ import annotations

import os
from pathlib import Path
import time

from PySide6.QtCore import Qt, QSettings
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QFrame, QHBoxLayout, QLabel, QMessageBox, QProgressBar, QVBoxLayout)

from stove_guard import __version__
from stove_guard.storage import source_kind

NAME = "灶安 StoveGuard"
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
RUN_NAME = "StoveGuard"
CLOSE_CHOICES = {"ask": "每次询问", "tray": "收进系统托盘", "quit": "退出客户端"}


class Preferences:
    def __init__(self, directory, port):
        self.store = QSettings(str(directory / f"desktop-{port}.ini"), QSettings.Format.IniFormat)
        self.exe = Path(__file__).resolve().with_name("StoveGuard.exe")
        installed = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/StoveGuard/StoveGuard.exe"
        self.can_start = os.name == "nt" and port == 8765 and self.exe == installed and self.exe.is_file()

    def close_mode(self):
        mode = self.store.value("close", "ask")
        return mode if mode in CLOSE_CHOICES else "ask"

    def notify(self):
        return self.store.value("notifications", True, type=bool)

    def autostart(self):
        if not self.can_start:
            return False
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
                return winreg.QueryValueEx(key, RUN_NAME)[0] == f'"{self.exe}"'
        except FileNotFoundError:
            return False

    def set_autostart(self, enabled):
        if not self.can_start or enabled == self.autostart():
            return
        import winreg
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
            if enabled:
                winreg.SetValueEx(key, RUN_NAME, 0, winreg.REG_SZ, f'"{self.exe}"')
            else:
                winreg.DeleteValue(key, RUN_NAME)

    def save(self, mode, notify, startup):
        self.set_autostart(startup)
        self.store.setValue("close", mode)
        self.store.setValue("notifications", notify)
        self.store.sync()


def monitor_summary(status):
    """Use actual runtime capabilities, not detector.loaded (set before loading)."""
    monitor = status["monitor"]
    state = monitor["state"]
    replay = monitor.get("mode") == "replay"
    cameras = status["cameras"]
    if replay and "replay_state" in monitor:
        analysis = {"running": "分析中", "paused": "分析暂停", "ended": "分析结束",
                    "stopping": "分析停止中", "fault": "分析异常"}.get(monitor["replay_state"], "分析待机")
        if state != "stopped":
            live = [c for c in cameras if not c.get("replay")]
            title, detail = monitor_summary({"monitor": {"state": state}, "cameras": live})
            return f"{title} · {analysis}", detail
        cameras = [c for c in cameras if c.get("replay")]
        state = "running"
        if monitor["replay_state"] in {"fault", "stopping"}:
            return analysis, "设备监测待机"
    if state == "stopping":
        return "正在停止", "等待视频源释放"
    if replay and any(c.get("playback_ended") for c in cameras):
        return "分析结束", "已停止检测"
    if state == "stopped":
        return "监测待机", "监测模型按需加载"
    outage = next((c for c in cameras if c.get("outage_alert")), None)
    if outage:
        return "监测中断 · 请立即核查", f"中断 {outage['outage_seconds']} 秒，之前的用火风险未解除"
    title = "视频分析" if replay else "监测中"
    if any(c.get("playback_paused") for c in cameras):
        title = "分析暂停"
    if not cameras:
        return "未接入视频源", "请检查设备设置"
    if any(c.get("error") or c.get("state") == "fault" or not c.get("running") for c in cameras):
        title = "视频源异常"
    real = [c for c in cameras if source_kind(c.get("source")) != "demo"]
    if not real:
        return title, "仿真源 · 无模型推理"
    ready, missing = 0, set()
    for camera in real:
        d = camera.get("detector") or {}
        names = {str(n).lower() for n in d.get("class_names", [])}
        if d.get("error") or d.get("cookware_error"):
            return title, "模型异常 · 请检查模型配置"
        flags = {"火焰": "flame" in names, "人体": "person" in names or d.get("person_backend_loaded"),
                 "锅具": d.get("cookware_backend_loaded")}
        ready += sum(bool(v) for v in flags.values())
        if camera.get("frames"):
            missing.update(key for key, valid in flags.items() if not valid)
    total = len(real) * 3
    if missing:
        return title, "、".join(sorted(missing)) + "模型不可用"
    if ready < total:
        return title, f"模型加载 {ready}/{total}" if title != "视频源异常" else "模型状态待核查"
    if not all(c.get("frames") for c in real):
        return title, "模型已加载 · 等待首帧"
    return title, f"模型就绪 {ready}/{total}"


def new_alerts(rows, previous, now=None):
    from stove_guard.notifier import suppression_reason
    now = time.time() if now is None else now
    levels = {"notice": "轻提示", "warning": "警示", "emergency": "紧急"}
    current, pending = {}, []
    for row in rows:
        level, event = row["current_level"], row["id"]
        if row.get("source_kind") != "live" or level not in levels or suppression_reason(row, now):
            continue
        key = (level, row["repeat_count"])
        current[event] = key
        if previous.get(event) != key:
            pending.append((event, levels[level]))
    return current, pending


class Startup(QFrame):
    def __init__(self):
        super().__init__(None, Qt.WindowType.SplashScreen)
        self.setFixedWidth(436)
        self.setStyleSheet("""
            QFrame {background:#f8faf7;color:#284a3d;border:0}
            QLabel {font:14px 'Microsoft YaHei UI';color:#45584d}
            QLabel#brand {font:bold 23px 'Microsoft YaHei UI';color:#203d32}
            QProgressBar {background:#dbe6df;border:0;border-radius:3px}
            QProgressBar::chunk {background:#346450;border-radius:3px}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(32, 30, 32, 28)
        row = QHBoxLayout()
        mark = QLabel()
        mark.setPixmap(QApplication.windowIcon().pixmap(48, 48))
        row.addWidget(mark)
        brand = QLabel(NAME)
        brand.setObjectName("brand")
        row.addWidget(brand, 1)
        layout.addLayout(row)
        layout.addSpacing(22)
        self.detail = QLabel()
        layout.addWidget(self.detail)
        self.bar = QProgressBar()
        self.bar.setRange(0, 4)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        layout.addSpacing(5)
        layout.addWidget(self.bar)

    def step(self, number, description):
        self.detail.setText(description)
        self.bar.setValue(number)
        if not self.isVisible():
            self.adjustSize()
            self.move(QApplication.primaryScreen().availableGeometry().center() - self.rect().center())
            self.show()
        QApplication.processEvents()


class SettingsDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.prefs = parent.prefs
        self.setWindowTitle("客户端设置")
        self.setMinimumWidth(420)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(14)
        title = QLabel(f"<b>{NAME}</b>　版本 {__version__}")
        layout.addWidget(title)
        self.startup = QCheckBox("登录 Windows 时打开灶安")
        self.startup.setEnabled(self.prefs.can_start)
        self.startup.setChecked(self.prefs.autostart())
        layout.addWidget(self.startup)
        layout.addWidget(QLabel("启动后仍需登录，监测由管理员手动开启。" if self.prefs.can_start
                                 else "开机启动仅适用于已安装的 Windows 客户端。"))
        self.notify = QCheckBox("后台收到实时预警时显示桌面通知")
        self.notify.setEnabled(bool(parent.console.storage and parent.tray.isVisible()))
        self.notify.setChecked(self.prefs.notify())
        layout.addWidget(self.notify)
        if not self.notify.isEnabled():
            layout.addWidget(QLabel("当前未接管本机服务或系统托盘不可用。"))
        row = QHBoxLayout()
        row.addWidget(QLabel("点击窗口关闭按钮时"))
        self.mode = QComboBox()
        for key, label in CLOSE_CHOICES.items():
            self.mode.addItem(label, key)
        self.mode.setCurrentIndex(self.mode.findData(self.prefs.close_mode()))
        row.addWidget(self.mode)
        layout.addLayout(row)
        layout.addWidget(QLabel("完全退出请按 Ctrl+Q。停止正在运行的监测前会再次确认。"))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("保存")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def accept(self):
        try:
            self.prefs.save(self.mode.currentData(), self.notify.isChecked(), self.startup.isChecked())
        except OSError as exc:
            QMessageBox.warning(self, NAME, f"无法保存启动选项，{exc}")
            return
        super().accept()


def close_question(parent):
    box = QMessageBox(parent)
    box.setWindowTitle(NAME)
    box.setText("关闭窗口后，是否继续在后台运行？")
    box.setInformativeText("收进托盘会保留当前登录和监测状态。可在客户端设置中修改。")
    remember = QCheckBox("记住我的选择")
    box.setCheckBox(remember)
    tray = box.addButton("收进托盘", QMessageBox.ButtonRole.AcceptRole)
    quit_button = box.addButton("退出客户端", QMessageBox.ButtonRole.DestructiveRole)
    box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(tray)
    box.exec()
    mode = {tray: "tray", quit_button: "quit"}.get(box.clickedButton(), "cancel")
    return mode, remember.isChecked()
