"""On-demand native diagnostics. Keep hardware sampling off the GUI thread."""
from __future__ import annotations

from datetime import datetime

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtWidgets import (QDialog, QGridLayout, QHBoxLayout, QLabel, QPushButton,
                               QProgressBar, QVBoxLayout)

from stove_guard import __version__
from stove_guard.profiles import FLAME, FUSION_NAMES, model_key
from stove_guard.diagnostics import report
from stove_guard.source_kind import source_kind

NOTES = ("事件详情支持分阶段查看关键帧，统计页增加分时分布。\n"
         "运行状态增加模型文件、磁盘与异常提示，可导出诊断。\n"
         "管理员可在设置中备份及恢复本机数据库。")


def detector_name(detector):
    name = FUSION_NAMES.get(detector.get("flame_profile"))
    if name:
        return name
    if detector.get("warm_weights"):
        return "R18S + R13"
    if not detector.get("weights"):
        return "未配置专用火焰模型"
    return model_key(detector["weights"], FLAME).upper()


def capabilities(detector):
    names = {str(name).lower() for name in detector.get("class_names", ())}
    return {"火焰": bool(names & {"flame", "gas-stove-flame", "flame-under-pot"}),
            "人体": bool("person" in names or detector.get("person_backend_loaded")),
            "锅具": bool(detector.get("cookware_backend_loaded"))}


def loading_progress(status, image):
    """Count detection capabilities, never extrapolate file loading percentages."""
    detectors = [c.get("detector") or {} for c in status["cameras"]
                 if c.get("running") and not c.get("frames") and c.get("state") != "fault"
                 and source_kind(c.get("source")) != "demo"]
    if image["busy"]:
        detectors.append(image["detector"])
    if not detectors or any(d.get("error") or d.get("cookware_error") for d in detectors):
        return 0, 0
    return sum(sum(capabilities(d).values()) for d in detectors), 3*len(detectors)


def runtime_lines(service):
    if service is None:
        return "独立网页服务管理检测任务。请在控制台查看设备与模型。"
    state = service.status()
    config = service.detector_profile({})
    model = detector_name(vars(config))
    where = "GPU 0" if config.device == "0" else config.device.upper()
    lines = [f"全局配置    {model}    ·    {where}",
             f"实时阈值    {service.thresholds().label()}"]
    for camera in state["cameras"]:
        d = camera.get("detector") or {}
        title = camera.get("name") or "视频源"
        if camera.get("state") == "fault" or camera.get("error"):
            info = "监测不可用，请检查视频源与模型"
        elif camera.get("playback_ended"):
            info = "回放已结束"
        elif source_kind(camera.get("source")) == "demo":
            info = "仿真脚本 · 不调用模型"
        elif d.get("error") or d.get("cookware_error"):
            info = "加载失败，请检查模型文件与推理设备"
        else:
            loaded = sum(capabilities(d).values())
            phase = "已暂停" if camera.get("playback_paused") else f"已处理 {camera.get('frames',0)} 帧"
            info = f"{detector_name(d)} · 检测能力 {loaded}/3 · {phase}"
        lines.append(f"{title}    {info}")
    image = service.images.activity()
    if image["busy"] or image["detector"]:
        operation = "正在检测" if image["busy"] else "模型缓存"
        lines.append(f"图片{operation}    {detector_name(image['detector'])}")
    if len(lines) == 2:
        lines.append("待机中 · 开始检测后按需加载模型")
    return "\n".join(lines)


class StatusDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.owner = parent
        self.setWindowTitle("运行状态 · 灶安")
        self.setMinimumWidth(450)
        self.resize(570, 504)
        self.setStyleSheet("""
            QDialog {background:#f6f8f5}
            QLabel {color:#254036;font:14px 'Microsoft YaHei UI'}
            QLabel#title {font:bold 21px 'Microsoft YaHei UI'}
            QLabel#muted {color:#52665e;font-size:13px}
            QProgressBar {background:#dce6df;border:0;border-radius:4px}
            QProgressBar::chunk {background:#297052;border-radius:4px}
            QPushButton {background:#214e3d;color:#fff;padding:8px 18px;border-radius:8px}
            QPushButton:hover,QPushButton:focus {background:#336950}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24,22,24,22)
        layout.setSpacing(14)
        header = QHBoxLayout()
        title = QLabel("运行状态")
        title.setObjectName("title")
        header.addWidget(title, 1)
        header.addWidget(QLabel(f"灶安   v{__version__}"))
        layout.addLayout(header)
        from PySide6.QtWidgets import QScrollArea
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumHeight(92)
        scroll.setStyleSheet("QScrollArea {background:white;border:1px solid #dce6df;border-radius:10px}")
        self.details = QLabel()
        self.details.setStyleSheet("background:white;padding:10px")
        self.details.setWordWrap(True)
        self.details.setTextFormat(Qt.PlainText)
        self.details.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        scroll.setWidget(self.details)
        layout.addWidget(scroll, 1)
        layout.addWidget(QLabel("整机负载    ·    显卡 0"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(10)
        self.values = {}
        for index, (key, name) in enumerate((("cpu","CPU"),("ram","内存"),("gpu","GPU"),("vram","显存"))):
            bar, value = QProgressBar(), QLabel("采样中")
            bar.setAccessibleName(name)
            bar.setTextVisible(False)
            bar.setFixedHeight(8)
            value.setMinimumWidth(140)
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            grid.addWidget(QLabel(name), index, 0)
            grid.addWidget(bar, index, 1)
            grid.addWidget(value, index, 2)
            self.values[key] = bar, value
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)
        self.summary = QLabel()
        self.summary.setTextFormat(Qt.PlainText)
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        if self.owner.admin:
            actions = QHBoxLayout()
            self.maintenance = QPushButton("数据库备份与恢复")
            self.maintenance.clicked.connect(self.open_maintenance)
            self.export = QPushButton("导出诊断报告")
            self.export.clicked.connect(self.export_diagnostics)
            actions.addWidget(self.maintenance)
            actions.addWidget(self.export)
            layout.addLayout(actions)
        footer = QHBoxLayout()
        self.timestamp = QLabel("正在读取本机信息")
        self.timestamp.setObjectName("muted")
        footer.addWidget(self.timestamp, 1)
        close = QPushButton("完成")
        close.clicked.connect(self.accept)
        footer.addWidget(close)
        layout.addLayout(footer)
        self.future = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(500)
        self.finished.connect(lambda _: self.timer.stop())
        self.next_sample = 0
        self.tick()

    def open_maintenance(self):
        self.accept()
        self.owner.web.setUrl(QUrl(self.owner.console.url + "settings#maintenance"))

    def export_diagnostics(self):
        self.accept()
        self.owner.web.page().download(QUrl(self.owner.console.url + "api/export/diagnostics.json"),
                                      "stoveguard-diagnostics.json")

    def tick(self):
        import time
        if not self.owner.signed_in:
            self.reject()
            return
        lines = runtime_lines(self.owner.console.service)
        if self.details.text() != lines:
            self.details.setText(lines)
        if self.future is None and time.monotonic() >= self.next_sample:
            self.future = self.owner.console.jobs.submit(report, self.owner.console.service)
            self.next_sample = time.monotonic()+5
        if not self.future or not self.future.done():
            return
        try:
            result = self.future.result()
            data = result["resources"]
            details = []
            if result.get("managed"):
                found, required = result["weights"]
                free = result["free_gib"]
                space = f"可用空间 {free:.1f} GiB" if free is not None else "可用空间未知"
                details.append(f"全局权重文件 {found}/{required}    ·    {space}")
            details.extend(result["suggestions"][:2])
            self.summary.setText("\n".join(details))
        except Exception:
            self.summary.setText("诊断采样未完成，稍后自动重试。")
            data = {}
        self.future = None
        for key, (bar, label) in self.values.items():
            n = data.get(key)
            if key == "vram" and data.get("total"):
                n = data["used"]*100/data["total"]
                value = f"{data['used'] / 1024:.1f} / {data['total'] / 1024:.1f} GiB"
            else:
                value = f"{n:g}%" if n is not None else "不可用"
            label.setText(value)
            bar.setEnabled(n is not None)
            bar.setValue(round(n or 0))
        self.timestamp.setText(datetime.now().strftime("%H:%M:%S 更新 · 每 5 秒采样"))
