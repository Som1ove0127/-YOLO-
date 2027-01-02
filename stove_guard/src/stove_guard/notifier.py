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
import io
import tempfile
import wave
from pathlib import Path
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
    outage_since: float | None = None

    @property
    def title(self) -> str:
        if self.state == "fault":
            return f"【紧急核查】{self.camera_name} 监测中断"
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
    import math
    import struct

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


# Short offline speech leaves a pause before the next 2/5/8-second replay milestone.
_REPLAY_LINES = {
    ("video", "notice"): ("视频提醒，", "人已离开。"),
    ("video", "warning"): ("视频警告，", "发现明火。"),
    ("video", "emergency"): ("紧急提醒，", "视频中有干烧风险。"),
    ("demo", "notice"): ("仿真提醒，", "人已离开。"),
    ("demo", "warning"): ("仿真警告，", "发现明火。"),
    ("demo", "emergency"): ("仿真警报，", "存在干烧风险。"),
}
_CLIPS = {words: Path(__file__).with_name("voice_assets") / f"{source}_{level}.wav"
          for (source, level), words in _REPLAY_LINES.items()}


def _clip_audio(path: Path, volume: int) -> bytes:
    """Apply the user's output gain to mastered mono PCM, never amplify past full scale."""
    import numpy as np

    with wave.open(str(path), "rb") as reader:
        if reader.getnchannels() != 1 or reader.getsampwidth() != 2 or reader.getframerate() != 24000:
            raise ValueError("预录语音格式不匹配")
        samples = np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2")
        if not len(samples) or len(samples) != reader.getnframes():
            raise ValueError("预录语音不完整")
    gain = min(100, max(0, volume)) / 100
    result = io.BytesIO()
    with wave.open(result, "wb") as writer:
        writer.setparams((1, 2, 24000, 0, "NONE", "NONE"))
        writer.writeframes((samples * gain).astype("<i2").tobytes())
    return result.getvalue()


def voice_text(level: str, elapsed: float, source: str = "live") -> tuple[str, str]:
    """Speak observations and risk, never assert that a pan has boiled dry."""
    if (source, level) in _REPLAY_LINES:
        return _REPLAY_LINES[source, level]
    prefix = "语音测试。" if source == "test" else ""
    seconds = max(0, int(elapsed))
    duration = f"{seconds}秒" if seconds % 60 or seconds < 60 else f"{seconds // 60}分钟"
    lead = {"notice": "用火提醒", "warning": "用火警示", "emergency": "紧急提醒"}[level]
    action = {
        "notice": "灶台仍有火，请留意用火情况。",
        "warning": "明火仍在，请尽快返回厨房查看。",
        "emergency": "仍有明火，存在干烧风险，请立即核查。",
    }[level]
    return f"{prefix}{lead}，灶台已无人值守{duration}。", action


def synthesize_warning(volume: int, phrases: tuple[str, str]) -> bytes:
    """Use local clips for replay and SAPI for dynamic live speech or missing assets."""
    clip = _CLIPS.get(phrases)
    if clip:
        try:
            return _clip_audio(clip, volume)
        except (OSError, ValueError, wave.Error, EOFError):
            pass
    if os.name != "nt":
        raise RuntimeError("离线语音需要 Windows 中文语音包")
    script = r'''
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$stream = New-Object System.IO.MemoryStream
try {
    $voice = $s.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -like 'zh-*' } | Select-Object -First 1
    if (-not $voice) { throw 'NO_OFFLINE_CHINESE_VOICE' }
    $argsIn = [Console]::In.ReadToEnd() | ConvertFrom-Json
    $s.SelectVoice($voice.VoiceInfo.Name)
    $s.Rate = 2
    $s.SetOutputToWaveStream($stream)
    $s.Volume = [Math]::Max(1, [int]($argsIn.volume * 0.7))
    $s.Speak($argsIn.lead)
    $s.Volume = [int]$argsIn.volume
    $s.Speak($argsIn.action)
    $s.SetOutputToNull()
    [Console]::Out.Write([Convert]::ToBase64String($stream.ToArray()))
} finally { $s.Dispose(); $stream.Dispose() }
'''
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand",
         base64.b64encode(script.encode("utf-16-le")).decode("ascii")],
        input=json.dumps({"volume": max(1, min(100, volume)), "lead": phrases[0], "action": phrases[1]}),
        text=True, encoding="ascii", errors="replace", capture_output=True, timeout=12,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode:
        raise RuntimeError("中文语音合成失败，请检查 Windows 中文语音包")
    data = base64.b64decode(result.stdout.strip(), validate=True)
    if not data.startswith(b"RIFF") or len(data) <= 44:
        raise RuntimeError("语音未生成有效音频")
    return data


def speak_local_warning(volume: int, phrases: tuple[str, str], allowed: Callable[[], bool]) -> tuple[bool, str]:
    try:
        data = synthesize_warning(volume, phrases)
        if not allowed():
            return False, "预警状态已更新"
        import winsound
        with wave.open(io.BytesIO(data)) as wav:
            duration = wav.getnframes() / wav.getframerate()
        # Windows async playback needs a file. Cancel stale speech on ack, stop or escalation.
        with tempfile.TemporaryDirectory(prefix="sg-voice-") as temp:
            filename = Path(temp) / "speech.wav"
            filename.write_bytes(data)
            winsound.PlaySound(str(filename), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
            deadline = time.monotonic() + duration + .04
            try:
                while time.monotonic() < deadline:
                    if not allowed():
                        return False, "预警状态已更新"
                    time.sleep(min(.08, max(0, deadline - time.monotonic())))
            finally:
                winsound.PlaySound(None, 0)
        return True, "已播报"
    except (OSError, ImportError, ValueError, RuntimeError, wave.Error, EOFError, subprocess.TimeoutExpired) as exc:
        return False, str(exc) if isinstance(exc, RuntimeError) else "本机语音不可用"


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
        self._speaker = threading.Lock()
        self._closing = threading.Event()
        self._senders = dict(senders or {})
        self._senders.setdefault("webhook", self._send_webhook)
        self._senders.setdefault("email", self._send_email)
        self._senders.setdefault("web", self._send_page)
        self._senders.setdefault("local", self._send_local)
        self._queue: queue.Queue[tuple[AlertPayload, list[dict[str, Any]]] | None] = queue.Queue(maxsize=256)
        # Speech and network deliveries must not wait for one another.
        self._local_queue: queue.Queue[tuple[AlertPayload, list[dict[str, Any]]] | None] = queue.Queue(maxsize=256)
        self._worker: threading.Thread | None = None
        self._lock = threading.Lock()
        self._smtp_factory = smtp_factory
        self._sent_keys: set[tuple[int, str, int, int, str, float | None]] = set()
        self._start_worker()

    # ------------------------------------------------------------------ worker
    def _start_worker(self) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._worker = threading.Thread(target=self._run, args=(self._queue,), name="notifier", daemon=True)
            self._voice_worker = threading.Thread(target=self._run, args=(self._local_queue,),
                                                  name="speech", daemon=True)
            self._worker.start()
            self._voice_worker.start()

    def _run(self, deliveries) -> None:
        while True:
            item = deliveries.get()
            try:
                if item is None:
                    return
                payload, targets = item
                for target in targets:
                    self._deliver(payload, target)
            finally:
                deliveries.task_done()

    def flush(self, timeout: float = 10.0) -> bool:
        """Wait until queued deliveries are processed (used by tests and shutdown)."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._queue.unfinished_tasks == self._local_queue.unfinished_tasks == 0:
                return True
            time.sleep(0.01)
        return self._queue.unfinished_tasks == self._local_queue.unfinished_tasks == 0

    def close(self) -> None:
        self._closing.set()
        for deliveries in (self._queue, self._local_queue):
            try:
                deliveries.put_nowait(None)
            except queue.Full:
                threading.Thread(target=deliveries.put, args=(None,), daemon=True).start()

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
        local_selected = False
        for target in targets:
            if payload.state == "fault" and target.get("channel") not in {"local", "web"}:
                continue
            if target.get("channel") == "local":
                if local_selected:
                    continue
                local_selected = True
            if payload.event_id < 0:
                # Manual tests have unique IDs and never repeat as an episode.
                fresh.append(target)
                continue
            key = (payload.event_id, payload.level, int(target["id"]), payload.repeat,
                   payload.camera_id, payload.outage_since)
            with self._lock:
                if key in self._sent_keys:
                    continue
                self._sent_keys.add(key)
            fresh.append(target)
        queued = 0
        for local, deliveries in ((True, self._local_queue), (False, self._queue)):
            batch = [t for t in fresh if (t.get("channel") == "local") == local]
            if not batch:
                continue
            try:
                deliveries.put_nowait((payload, batch))
                queued += len(batch)
            except queue.Full:
                for target in batch:
                    self.storage.record_delivery(
                        event_id=payload.event_id, target_id=int(target["id"]),
                        channel=str(target.get("channel", "")), level=payload.level,
                        status="failed", error="通知队列已满",
                    )
        return queued

    def _fault_current(self, payload: AlertPayload) -> bool:
        if payload.state != "fault":
            return True
        checkpoint = self.storage.live_checkpoint(payload.camera_id)
        return bool(checkpoint and checkpoint["outage_since"] == payload.outage_since)

    def _deliver(self, payload: AlertPayload, target: dict[str, Any]) -> None:
        channel = str(target.get("channel") or "")
        event = self.storage.get_event(payload.event_id) or {}
        reason = suppression_reason(event, self.clock())
        if not self._fault_current(payload):
            reason = "监测中断状态已更新"
        if not reason and event.get("source_kind") in {"video", "demo"} and channel not in {"web", "local"}:
            reason = "录像和仿真仅作本机提醒，不向外部发送"
        if not reason and channel == "local" and payload.event_id >= 0:
            if event.get("source_kind") in {"video", "demo"} and not self.storage.get_setting("replay_voice", False):
                reason = "录像与仿真语音未开启"
            elif event.get("source_kind") in {"video", "demo"} and self._live_alert_active():
                reason = "实时预警未结束，暂停录像和仿真语音"
            elif not self.sound_enabled or not int(self.storage.get_setting("sound_volume", 60)):
                reason = "本机已静音"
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
            status="sent" if ok else "skipped" if channel == "local" and "状态已更新" in detail else "failed",
            error=detail if not ok or (channel == "local" and detail.startswith("已改用蜂鸣")) else "",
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

    def preview_voice(self, level: str, seconds: float, source: str = "test") -> tuple[bool, str]:
        """Audition only the local output. Do not dispatch or log a fake incident."""
        volume = int(self.storage.get_setting("sound_volume", 60))
        if not self.sound_enabled or volume <= 0:
            return False, "本机已静音，请检查已保存的音量和启动参数"
        if not self._speaker.acquire(blocking=False):
            return False, "正在播报，请稍后试听"
        try:
            return speak_local_warning(volume, voice_text(level, seconds, source),
                                       lambda: not self._closing.is_set() and int(self.storage.get_setting("sound_volume", 60)) > 0)
        finally:
            self._speaker.release()

    def _live_alert_active(self) -> bool:
        return self.storage.query_one(
            "SELECT id FROM events WHERE ended_at IS NULL AND source_kind='live' LIMIT 1"
        ) is not None

    def _send_local(self, target: dict[str, Any], payload: AlertPayload) -> tuple[bool, str]:
        if not self.sound_enabled:
            return False, "本地声音已关闭"
        volume = int(self.storage.get_setting("sound_volume", 60))
        if volume <= 0:
            return False, "音量为 0，本机声音已静音"
        event = self.storage.get_event(payload.event_id)
        source = "test" if payload.event_id < 0 else (event or {}).get("source_kind", "unknown")

        def allowed():
            if source in {"video", "demo"} and self._live_alert_active():
                return False  # Leave the speaker available for real incidents.
            latest = self.storage.get_event(payload.event_id)
            return (self.sound_enabled and not self._closing.is_set() and self._fault_current(payload)
                    and int(self.storage.get_setting("sound_volume", 60)) > 0
                    and (source not in {"video", "demo"} or self.storage.get_setting("replay_voice", False))
                    and not suppression_reason(latest, self.clock())
                    and (not latest or LEVEL_RANK.get(latest.get("current_level"), 0) <= LEVEL_RANK[payload.level]))

        with self._speaker:
            if not allowed():
                return False, "当前来源已静音或预警状态已更新"
            phrases = (("紧急提醒，灶台用火风险尚未解除。", "摄像头监测中断，请立即检查厨房。")
                       if payload.state == "fault" else voice_text(payload.level, payload.elapsed_seconds, source))
            ok, reason = speak_local_warning(volume, phrases, allowed)
            if ok or not allowed():
                return ok, reason
            play_local_sound(payload.level, volume)
            return True, f"已改用蜂鸣，{reason}"
