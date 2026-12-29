"""Alert fan-out: local sound, page popup, webhook and optional e-mail.

Delivery happens on a daemon worker thread so a slow webhook can never stall the
monitoring loop.  Every attempt is written to ``notification_deliveries`` with its
status and error, which is what the UI's "通知记录" and the statistics page read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
import base64
import subprocess
import queue
import smtplib
import ssl
import threading
import time
import urllib.error
import urllib.request
from email.message import EmailMessage
from email.utils import formatdate
from typing import Any, Callable, Mapping

from .storage import LEVELS, Storage, iso, parse_iso

LEVEL_LABELS = {"notice": "轻提示", "warning": "警示", "emergency": "紧急"}
LEVEL_RANK = {level: index for index, level in enumerate(LEVELS)}

SOUND_PATTERN = {
    "notice": ((880, 120),),
    "warning": ((960, 160), (760, 160), (960, 160)),
    "emergency": ((1040, 200), (700, 200), (1040, 200), (700, 200), (1200, 400)),
}


@dataclass(frozen=True)
class AlertPayload:
    event_id: int
    camera_id: str
    camera_name: str
    level: str
    state: str
    elapsed_seconds: float
    reason: str
    triggered_at: str
    snapshot_path: str = ""
    repeat: int = 0

    @property
    def title(self) -> str:
        return f"【{LEVEL_LABELS.get(self.level, self.level)}】{self.camera_name} 灶台离人预警"

    def text(self) -> str:
        lines = [
            self.title,
            f"发生时间：{self.triggered_at}",
            f"持续时长：{self.elapsed_seconds:.1f} 秒",
            f"判定依据：{self.reason}",
            f"设备：{self.camera_name}（{self.camera_id}）",
            f"事件编号：#{self.event_id}",
        ]
        if self.repeat:
            lines.append(f"重复提醒第 {self.repeat} 次（上一级已提醒，仍未处置）")
        return "\n".join(lines)

    def as_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "camera_id": self.camera_id,
            "camera_name": self.camera_name,
            "level": self.level,
            "level_label": LEVEL_LABELS.get(self.level, self.level),
            "state": self.state,
            "elapsed_seconds": round(self.elapsed_seconds, 1),
            "reason": self.reason,
            "triggered_at": self.triggered_at,
            "repeat": self.repeat,
        }


def play_local_sound(level: str, volume: int = 60) -> None:
    """Play PCM audio with real software amplitude control on Windows."""
    import io
    import math
    import struct
    import wave

    volume = max(0, min(100, volume))
    if volume == 0:
        return
    pattern = SOUND_PATTERN.get(level, SOUND_PATTERN["notice"])
    try:
        import winsound
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setparams((1, 2, 22050, 0, "NONE", "not compressed"))
            for frequency, duration in pattern:
                count = int(22050 * duration / 1000)
                samples = [int(12000 * volume / 100 * min(1, i / 110, (count-i) / 110)
                               * math.sin(2 * math.pi * frequency * i / 22050)) for i in range(count)]
                wav.writeframes(struct.pack(f"<{count}h", *samples))
        winsound.PlaySound(buffer.getvalue(), winsound.SND_MEMORY)
    except ImportError as exc:
        raise RuntimeError("本机声音需要 Windows 音频支持") from exc


def suppression_reason(event: Mapping[str, Any] | None, now: float) -> str:
    if not event:
        return ""
    if event.get("ended_at"):
        return "事件已结束"
    moment = datetime.fromtimestamp(now, timezone.utc)
    for field, label in (("exempt_until", "限时豁免"), ("quiet_until", "确认静默")):
        try:
            until = parse_iso(event.get(field))
            if until and until > moment:
                return label
        except (ValueError, TypeError):
            continue
    return ""


def speak_local_warning(volume: int) -> tuple[bool, str]:
    """Windows offline SAPI speech. Fixed script, JSON stdin, bounded runtime."""
    if os.name != "nt":
        return False, "离线语音需要 Windows System.Speech"
    if volume <= 0:
        return False, "音量为 0，语音已静音"
    script = r'''
$ErrorActionPreference = 'Stop'
try {
    Add-Type -AssemblyName System.Speech
    $s = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $voice = $s.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -like 'zh-*' } | Select-Object -First 1
    if (-not $voice) { throw 'NO_OFFLINE_CHINESE_VOICE' }
    $s.SelectVoice($voice.VoiceInfo.Name)
    $v = [int][Console]::In.ReadToEnd()
    $text = [System.Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('5qGj5Y+w5qOA5rWL5Yiw54Gr54Sw5LiU5peg5Lq65YC85a6I77yM6K+35Y+K5pe25Zue5Yiw5Y6o5oi/5qOA5p+l44CC'))
    $s.Volume = [Math]::Max(1, [int]($v * 0.5))
    $s.Speak($text)
    $s.Volume = $v
    $s.Speak($text)
    $s.Dispose()
    exit 0
} catch { [Console]::Error.WriteLine($_.Exception.Message); exit 1 }
'''
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
            input=str(max(0, min(100, volume))), text=True, capture_output=True,
            timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode:
            return False, "离线中文语音失败，请检查本机中文语音包和音频输出"
        return True, "离线中文喊话已执行，音量由设定值的 50% 渐升至设定值"
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"离线语音执行失败：{type(exc).__name__}"


def post_json(url: str, payload: Mapping[str, Any], timeout: float = 5.0) -> tuple[bool, str]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8", "User-Agent": "stove-guard/1.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - user-supplied URL by design
            if 200 <= response.status < 300:
                return True, f"HTTP {response.status}"
            return False, f"HTTP {response.status}"
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code}: {exc.reason}"
    except Exception as exc:  # noqa: BLE001 - report, never propagate
        return False, f"{type(exc).__name__}: {exc}"


class Notifier:
    """Select targets by level/order, respect quiet periods, deliver, record."""

    def __init__(
        self,
        storage: Storage,
        senders: Mapping[str, Callable[[dict[str, Any], AlertPayload], tuple[bool, str]]] | None = None,
        clock: Callable[[], float] = time.time,
        sound: bool = True,
        smtp_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.storage = storage
        self.clock = clock
        self.sound_enabled = sound
        self._senders = dict(senders or {})
        self._senders.setdefault("webhook", self._send_webhook)
        self._senders.setdefault("email", self._send_email)
        self._senders.setdefault("web", self._send_page)
        self._senders.setdefault("local", self._send_local)
        self._queue: queue.Queue[tuple[AlertPayload, list[dict[str, Any]]] | None] = queue.Queue(maxsize=256)
        self._worker: threading.Thread | None = None
        self._lock = threading.Lock()
        self._smtp_factory = smtp_factory
        self._sent_keys: set[tuple[int, str, int, int]] = set()
        self._start_worker()

    # ------------------------------------------------------------------ worker
    def _start_worker(self) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._worker = threading.Thread(target=self._run, name="notifier", daemon=True)
            self._worker.start()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                payload, targets = item
                for target in targets:
                    self._deliver(payload, target)
            finally:
                self._queue.task_done()

    def flush(self, timeout: float = 10.0) -> bool:
        """Wait until queued deliveries are processed (used by tests and shutdown)."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._queue.unfinished_tasks == 0:
                return True
            time.sleep(0.01)
        return self._queue.unfinished_tasks == 0

    def close(self) -> None:
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass

    # ---------------------------------------------------------------- dispatch
    def select_targets(self, payload: AlertPayload) -> list[dict[str, Any]]:
        targets = self.storage.list_targets(enabled_only=True)
        rank = LEVEL_RANK.get(payload.level, 0)
        selected = [t for t in targets if LEVEL_RANK.get(str(t.get("min_level")), 0) <= rank]
        return selected

    def dispatch(self, payload: AlertPayload, quiet_until: str | None = None) -> int:
        """Queue one notification round; returns how many targets were selected."""
        if suppression_reason(self.storage.get_event(payload.event_id), self.clock()):
            return 0
        if quiet_until:
            try:
                if parse_iso(quiet_until) > datetime.fromtimestamp(self.clock(), timezone.utc):
                    return 0
            except ValueError:
                pass
        targets = self.select_targets(payload)
        fresh = []
        for target in targets:
            if payload.event_id < 0:
                # Manual tests have unique IDs and never repeat as an episode.
                fresh.append(target)
                continue
            key = (payload.event_id, payload.level, int(target["id"]), payload.repeat)
            with self._lock:
                if key in self._sent_keys:
                    continue
                self._sent_keys.add(key)
            fresh.append(target)
        if not fresh:
            return 0
        try:
            self._queue.put_nowait((payload, fresh))
        except queue.Full:
            for target in fresh:
                self.storage.record_delivery(
                    event_id=payload.event_id,
                    target_id=int(target["id"]),
                    channel=str(target.get("channel", "")),
                    level=payload.level,
                    status="failed",
                    error="通知队列已满",
                )
            return 0
        return len(fresh)

    def _deliver(self, payload: AlertPayload, target: dict[str, Any]) -> None:
        channel = str(target.get("channel") or "")
        reason = suppression_reason(self.storage.get_event(payload.event_id), self.clock())
        if not reason:
            current = self.storage.query_one(
                "SELECT enabled, channel, contact, min_level FROM notification_targets WHERE id=?",
                (int(target["id"]),),
            )
            if not current or not current["enabled"]:
                reason = "通知对象已停用或删除"
            elif any(current[k] != target.get(k) for k in ("channel", "contact", "min_level")):
                reason = "通知对象已修改，跳过旧配置"
        if reason:
            self.storage.record_delivery(event_id=payload.event_id, target_id=int(target["id"]),
                                         channel=channel, level=payload.level, status="skipped", error=reason)
            return
        sender = self._senders.get(channel)
        if sender is None:
            self.storage.record_delivery(
                event_id=payload.event_id,
                target_id=int(target["id"]),
                channel=channel,
                level=payload.level,
                status="skipped",
                error=f"未知通道 {channel}",
            )
            return
        try:
            ok, detail = sender(target, payload)
        except Exception as exc:  # noqa: BLE001 - always record, never crash
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        self.storage.record_delivery(
            event_id=payload.event_id,
            target_id=int(target["id"]),
            channel=channel,
            level=payload.level,
            status="sent" if ok else "failed",
            error="" if ok else detail,
        )

    # ----------------------------------------------------------------- senders
    def _send_webhook(self, target: dict[str, Any], payload: AlertPayload) -> tuple[bool, str]:
        url = str(target.get("contact") or "").strip()
        if not url.lower().startswith(("http://", "https://")):
            return False, "webhook 地址无效"
        return post_json(url, {"msgtype": "text", "text": {"content": payload.text()}, "payload": payload.as_dict()})

    def _send_email(self, target: dict[str, Any], payload: AlertPayload) -> tuple[bool, str]:
        recipient = str(target.get("contact") or "").strip()
        if "@" not in recipient:
            return False, "邮箱地址无效"
        host = os.environ.get("STOVE_GUARD_SMTP_HOST", "")
        if not host:
            return False, "未配置 SMTP（STOVE_GUARD_SMTP_HOST）"
        port = int(os.environ.get("STOVE_GUARD_SMTP_PORT", "587"))
        mode = os.environ.get("STOVE_GUARD_SMTP_SECURITY", "ssl" if port == 465 else "starttls").lower()
        if mode not in {"ssl", "starttls", "none"}:
            return False, "SMTP_SECURITY 只能是 ssl、starttls、none"
        if mode == "none" and host.lower() not in {"127.0.0.1", "localhost", "::1"}:
            return False, "明文 SMTP 仅允许本机回环地址用于联调"
        user = os.environ.get("STOVE_GUARD_SMTP_USER", "")
        password = os.environ.get("STOVE_GUARD_SMTP_PASSWORD", "")
        sender = os.environ.get("STOVE_GUARD_SMTP_FROM", user or "stove-guard@localhost")
        message = EmailMessage()
        message["Subject"] = payload.title
        message["From"] = sender
        message["To"] = recipient
        message["Date"] = formatdate(localtime=True)
        message.set_content(payload.text())
        try:
            factory = self._smtp_factory or (smtplib.SMTP_SSL if mode == "ssl" else smtplib.SMTP)
            options = {"context": ssl.create_default_context()} if mode == "ssl" else {}
            with factory(host, port, timeout=8, **options) as client:
                client.ehlo()
                if mode == "starttls":
                    client.starttls(context=ssl.create_default_context())
                    client.ehlo()
                if user:
                    client.login(user, password)
                client.send_message(message)
            return True, f"已发送至 {recipient}"
        except Exception as exc:  # noqa: BLE001 - surface as delivery failure
            return False, f"{type(exc).__name__}: {exc}"

    def _send_page(self, target: dict[str, Any], payload: AlertPayload) -> tuple[bool, str]:
        """The page picks alerts up by polling; nothing to push from the server."""
        return True, "页面轮询可见"

    def _send_local(self, target: dict[str, Any], payload: AlertPayload) -> tuple[bool, str]:
        if not self.sound_enabled:
            return False, "本地声音已关闭"
        volume = int(self.storage.get_setting("sound_volume", 60))
        if volume <= 0:
            return False, "音量为 0，本机声音已静音"
        play_local_sound(payload.level, volume)
        if payload.elapsed_seconds >= 60:
            return speak_local_warning(volume)
        return True, f"本机提示音已播放（音量 {volume}）"
