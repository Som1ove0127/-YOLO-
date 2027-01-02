"""Timed exemption, notification suppression, offline audio and localhost transports."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socketserver
import sqlite3
import threading
from unittest.mock import Mock

import pytest

from stove_guard.evaluator import EpisodeRecorder
from stove_guard.notifier import AlertPayload, Notifier, suppression_reason
from stove_guard import notifier as audio
from stove_guard.state_machine import RiskResult, RiskState, RiskStateMachine, Tick, WarningLevel
from stove_guard.storage import Storage, StorageError, _SCHEMA, iso, utc_now
from stove_guard.temporal import Observation


@pytest.fixture
def db(tmp_path):
    storage = Storage(tmp_path / "notifications.db")
    yield storage
    storage.close()


def opened(db):
    return db.open_event(camera_id="1", started_at=iso(), rule_version="test",
                         model_version="test", zone_version="test")


def payload(event_id):
    return AlertPayload(event_id, "1", "测试厨房", "notice", "risk_alert", 60, "测试", iso())


def alert(level=WarningLevel.NOTICE, elapsed=60, trigger=False):
    return RiskResult(state=RiskState.RISK_ALERT, level=level, elapsed_seconds=elapsed,
                      alert_active=True, alert_triggered=trigger, reason="测试")


def test_v1_upgrade_preserves_data(tmp_path):
    path = tmp_path / "v1.db"
    with sqlite3.connect(path) as conn:
        conn.executescript(_SCHEMA)
        conn.execute("PRAGMA user_version=1")
        conn.execute("INSERT INTO events(camera_id,started_at) VALUES('old','2026-01-01T00:00:00+00:00')")
    db = Storage(path)
    try:
        assert db.get_event(1)["camera_id"] == "old"
        assert db.get_event(1)["exempt_until"] is None
        assert db.query_one("PRAGMA user_version")["user_version"] == 5
        assert db.get_event(1)["observed_seconds"] is None
        assert db.get_event(1)["source_kind"] == "unknown"
        assert db.count_events(source_kind="live") == 0
    finally:
        db.close()


@pytest.mark.parametrize("minutes", [10, 20, 30])
def test_exemption_allowed_durations(db, minutes):
    event_id = opened(db)
    now = utc_now().replace(microsecond=0)
    event = db.exempt_event(event_id, user="alice", minutes=minutes, now=now)
    assert event["exempt_until"] == iso(now + timedelta(minutes=minutes))
    assert not event["acked_at"]
    assert db.event_actions(event_id)[-1]["action"] == "exempt"


@pytest.mark.parametrize("minutes", [0, 9, 31, -10])
def test_invalid_exemption_rejected(db, minutes):
    with pytest.raises(ValueError):
        db.exempt_event(opened(db), user="alice", minutes=minutes)


def test_exemption_rejects_closed_event(db):
    event_id = opened(db)
    db.close_event(event_id, ended_at=iso(), end_reason="clear")
    with pytest.raises(StorageError):
        db.exempt_event(event_id, user="alice")


def test_exemption_continues_escalation_and_catches_up_once(db):
    now = utc_now().timestamp()
    sent = []
    recorder = EpisodeRecorder(db, "1", "厨房", on_alert=sent.append, clock=lambda: now)
    observation = Observation(ts=0, valid=True, flame=True, person=False)
    event_id = recorder.apply(alert(trigger=True), observation)["event_id"]
    recorder.exempt(event_id, "alice", 10)
    recorder.apply(alert(WarningLevel.EMERGENCY, 300), observation, now=now + 240)
    assert db.get_event(event_id)["peak_level"] == "emergency"
    assert len(sent) == 1
    result = recorder.apply(alert(WarningLevel.EMERGENCY, 661), observation, now=now + 601)
    assert result["action"] == "exemption_expired"
    assert sent[-1].level == "emergency" and sent[-1].repeat == 1
    recorder.apply(alert(WarningLevel.EMERGENCY, 662), observation, now=now + 602)
    assert len(sent) == 2
    assert len(db.list_events()) == 1
    assert not db.get_event(event_id)["exempt_until"]


def test_fault_delays_catchup_until_valid_observation(db):
    now = utc_now().timestamp()
    sent = []
    recorder = EpisodeRecorder(db, "1", "厨房", on_alert=sent.append, clock=lambda: now)
    observation = Observation(ts=0, valid=True, flame=True, person=False)
    event_id = recorder.apply(alert(trigger=True), observation)["event_id"]
    recorder.exempt(event_id, "alice", 10)
    fault = RiskResult(state=RiskState.FAULT, fault_kind="offline")
    recorder.apply(fault, Observation(ts=0, valid=False, flame=False, person=False), now=now + 601)
    assert len(sent) == 1 and db.get_event(event_id)["exempt_until"]
    recorder.apply(alert(WarningLevel.EMERGENCY, 700), observation, now=now + 650)
    assert len(sent) == 2


def test_recovery_before_expiry_does_not_catch_up(db):
    now = utc_now().timestamp()
    sent = []
    recorder = EpisodeRecorder(db, "1", "厨房", on_alert=sent.append, clock=lambda: now)
    observation = Observation(ts=0, valid=True, flame=True, person=False)
    event_id = recorder.apply(alert(trigger=True), observation)["event_id"]
    recorder.exempt(event_id, "alice", 10)
    recorder.apply(RiskResult(state=RiskState.MONITORING, alert_cleared=True), observation, now=now + 40)
    recorder.apply(RiskResult(state=RiskState.MONITORING), observation, now=now + 601)
    assert len(sent) == 1
    assert db.get_event(event_id)["ended_at"]


def test_acknowledgement_quiet_does_not_freeze_peak_level(db):
    sent = []
    recorder = EpisodeRecorder(db, "1", "厨房", on_alert=sent.append)
    obs = Observation(ts=0, valid=True, flame=True, person=False)
    event_id = recorder.apply(alert(trigger=True), obs)["event_id"]
    recorder.acknowledge(event_id, "alice", quiet_minutes=10)
    recorder.apply(alert(WarningLevel.EMERGENCY, 240), obs)
    assert db.get_event(event_id)["peak_level"] == "emergency"
    assert len(sent) == 1


def test_repeat_revision_is_delivered_but_duplicate_is_not(db):
    event_id = opened(db)
    db.add_target(name="local", channel="local")
    sender = Mock(return_value=(True, "ok"))
    notifier = Notifier(db, senders={"local": sender})
    try:
        assert notifier.dispatch(payload(event_id)) == 1
        assert notifier.dispatch(payload(event_id)) == 0
        assert notifier.dispatch(replace(payload(event_id), repeat=1)) == 1
        assert notifier.flush()
        assert sender.call_count == 2
    finally:
        notifier.close()


def test_delivery_rechecks_exemption_and_quiet_including_emergency(db):
    event_id = opened(db)
    target_id = db.add_target(name="local", channel="local")
    sender = Mock(return_value=(True, "ok"))
    notifier = Notifier(db, senders={"local": sender})
    try:
        db.exempt_event(event_id, user="alice")
        emergency = replace(payload(event_id), level="emergency")
        assert notifier.dispatch(emergency) == 0
        notifier._deliver(emergency, {"id": target_id, "channel": "local"})
        assert not sender.called
        assert db.deliveries(event_id=event_id)[0]["status"] == "skipped"
        db.execute("UPDATE events SET exempt_until=NULL WHERE id=?", (event_id,))
        db.ack_event(event_id, user="alice", quiet_seconds=600)
        assert notifier.dispatch(emergency) == 0
    finally:
        notifier.close()


def test_zero_volume_does_not_play_sound_or_speech(db, monkeypatch):
    beep, speech = Mock(), Mock()
    monkeypatch.setattr(audio, "play_local_sound", beep)
    monkeypatch.setattr(audio, "speak_local_warning", speech)
    db.set_setting("sound_volume", 0)
    notifier = Notifier(db)
    try:
        ok, detail = notifier._send_local({}, payload(1))
        assert not ok and "0" in detail
        assert not beep.called and not speech.called
    finally:
        notifier.close()


def test_speech_follows_the_actual_threshold_and_falls_back(db, monkeypatch):
    beep, speech = Mock(), Mock(return_value=(True, "已播报"))
    monkeypatch.setattr(audio, "play_local_sound", beep)
    monkeypatch.setattr(audio, "speak_local_warning", speech)
    notifier = Notifier(db)
    try:
        assert notifier._send_local({}, replace(payload(1), elapsed_seconds=8))[0]
        assert "8秒" in speech.call_args.args[1][0] and not beep.called
        speech.return_value = False, "无中文语音包"
        ok, detail = notifier._send_local({}, payload(1))
        assert ok and "无中文语音包" in detail
        beep.assert_called_once_with("notice", 60)
    finally:
        notifier.close()


def test_replay_voice_opt_in_and_stop_on_end(db, monkeypatch):
    speech = Mock(return_value=(True, "已播报"))
    monkeypatch.setattr(audio, "speak_local_warning", speech)
    event = db.open_event(camera_id="1", started_at=iso(), rule_version="test", source_kind="video",
                          model_version="test", zone_version="test")
    notifier = Notifier(db)
    try:
        assert not notifier._send_local({}, payload(event))[0]
        assert not speech.called
        db.set_setting("replay_voice", True)
        assert notifier._send_local({}, payload(event))[0]
        _, words, allowed = speech.call_args.args
        assert "视频" in words[0] and allowed()
        db.close_event(event, ended_at=utc_now(), end_reason="video_ended")
        assert not allowed()
    finally:
        notifier.close()


def test_spoken_levels_describe_risk_and_time():
    assert "1分钟" in audio.voice_text("notice", 60)[0]
    assert "警示" in audio.voice_text("warning", 100)[0]
    assert "干烧风险" in audio.voice_text("emergency", 240)[1]
    assert "仿真" in audio.voice_text("warning", 3, "demo")[0]


def test_local_webhook_and_smtp_end_to_end(db, monkeypatch):
    """Real sockets on loopback. This does not prove any external gateway delivery."""
    received_http, received_mail = [], []

    class Webhook(BaseHTTPRequestHandler):
        def do_POST(self):
            received_http.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *args):
            pass

    class SMTP(socketserver.StreamRequestHandler):
        def handle(self):
            self.wfile.write(b"220 localhost test SMTP\r\n")
            while line := self.rfile.readline():
                command = line.upper()
                if command.startswith(b"DATA"):
                    self.wfile.write(b"354 End with dot\r\n")
                    body = []
                    while (line := self.rfile.readline()) not in (b".\r\n", b""):
                        body.append(line)
                    received_mail.append(b"".join(body))
                    self.wfile.write(b"250 accepted\r\n")
                elif command.startswith(b"QUIT"):
                    self.wfile.write(b"221 bye\r\n")
                    break
                else:
                    self.wfile.write(b"250 localhost\r\n")

    http = ThreadingHTTPServer(("127.0.0.1", 0), Webhook)
    smtp = socketserver.ThreadingTCPServer(("127.0.0.1", 0), SMTP)
    for server in (http, smtp):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    for key in ("USER", "PASSWORD"):
        monkeypatch.delenv("STOVE_GUARD_SMTP_" + key, raising=False)
    monkeypatch.setenv("STOVE_GUARD_SMTP_HOST", "127.0.0.1")
    monkeypatch.setenv("STOVE_GUARD_SMTP_PORT", str(smtp.server_address[1]))
    monkeypatch.setenv("STOVE_GUARD_SMTP_SECURITY", "none")
    monkeypatch.setenv("STOVE_GUARD_SMTP_FROM", "sender@example.test")
    db.add_target(name="local webhook", channel="webhook", contact=f"http://127.0.0.1:{http.server_port}/")
    db.add_target(name="local smtp", channel="email", contact="receiver@example.test")
    notifier = Notifier(db, sound=False)
    try:
        event_id = opened(db)
        original = payload(event_id)
        assert notifier.dispatch(original) == 2
        assert notifier.flush()
        assert received_http[0]["payload"]["event_id"] == event_id
        assert b"receiver@example.test" in received_mail[0]
        from email import policy
        from email.parser import BytesParser

        message = BytesParser(policy=policy.default).parsebytes(received_mail[0])
        assert message["Subject"] == payload(event_id).title
        assert f"事件编号：#{event_id}" in message.get_content()
        assert received_http[0]["text"]["content"] == original.text()
        assert len(db.deliveries(event_id=event_id)) == 2
        assert all(row["status"] == "sent" for row in db.deliveries(event_id=event_id))
        recorder = EpisodeRecorder(db, "1", "联调厨房", on_alert=notifier.dispatch)
        machine = RiskStateMachine()
        for ts in (0, 60, 120, 240):
            state = machine.update(Tick(ts, True, False))
            recorder.apply(state, Observation(ts, True, True, False))
            assert notifier.flush()
        assert [row["payload"]["level"] for row in received_http[1:]] == ["notice", "warning", "emergency"]
        assert len(received_mail) == 4
        assert len(db.deliveries(event_id=recorder.event_id)) == 6
        assert all(row["status"] == "sent" for row in db.deliveries(event_id=recorder.event_id))
    finally:
        notifier.close()
        for server in (http, smtp):
            server.shutdown()
            server.server_close()


def test_smtp_plaintext_rejected_for_external_host(db, monkeypatch):
    monkeypatch.setenv("STOVE_GUARD_SMTP_HOST", "mail.example.test")
    monkeypatch.setenv("STOVE_GUARD_SMTP_SECURITY", "none")
    notifier = Notifier(db, sound=False)
    try:
        ok, detail = notifier._send_email({"contact": "user@example.test"}, payload(1))
        assert not ok and "回环" in detail
    finally:
        notifier.close()


@pytest.mark.parametrize("change", ["disabled", "deleted", "modified"])
def test_queued_target_revalidated_before_delivery(db, change):
    tid = db.add_target(name="target", channel="local")
    stale = db.list_targets()[0]
    sender = Mock(return_value=(True, "ok"))
    notifier = Notifier(db, senders={"local": sender})
    try:
        if change == "disabled":
            db.update_target(tid, enabled=False)
        elif change == "deleted":
            db.delete_target(tid)
        else:
            db.update_target(tid, min_level="emergency")
        notifier._deliver(payload(opened(db)), stale)
        assert not sender.called
        assert db.last_delivery(tid)["status"] == "skipped"
    finally:
        notifier.close()


def test_voice_does_not_wait_for_slow_webhook(db):
    event_id = opened(db)
    db.add_target(name="webhook", channel="webhook", contact="http://localhost")
    db.add_target(name="local", channel="local")
    speaking, release = threading.Event(), threading.Event()

    def webhook(*args):
        release.wait(5)
        return True, "ok"

    def voice(*args):
        speaking.set()
        return True, "ok"

    notifier = Notifier(db, senders={"webhook": webhook, "local": voice})
    try:
        assert notifier.dispatch(payload(event_id)) == 2
        assert speaking.wait(2)
        assert not notifier.flush(.02)
    finally:
        release.set()
        notifier.flush()
        notifier.close()


@pytest.mark.parametrize("source", ["video", "demo"])
@pytest.mark.parametrize("level", ["notice", "warning", "emergency"])
def test_premade_speech_fits_replay_spacing_and_respects_volume(monkeypatch, source, level):
    import io
    import wave
    import numpy as np

    def forbid_synthesis(*args, **kwargs):
        pytest.fail("replay must start without a synthesizer subprocess")

    monkeypatch.setattr(audio.subprocess, "run", forbid_synthesis)
    words = audio.voice_text(level, 8, source)
    assert ("视频" if source == "video" else "仿真") in "".join(words)
    def samples(volume):
        with wave.open(io.BytesIO(audio.synthesize_warning(volume, words))) as clip:
            assert clip.getframerate() == 24000 and clip.getnchannels() == 1
            assert 1 < clip.getnframes() / 24000 < (2.85 if level == "emergency" else 2.35)
            return np.frombuffer(clip.readframes(clip.getnframes()), "<i2").astype(float)

    full = samples(100)
    assert 12000 < np.max(np.abs(full)) < 32767
    medium = samples(60)
    np.testing.assert_allclose(medium, full * .6, atol=1)
    assert not samples(0).any()
    assert np.sqrt(np.mean(medium[:12000] ** 2)) > 900


@pytest.mark.parametrize("kind", ["video", "demo"])
def test_recordings_stay_local_and_yield_to_live_alerts(db, monkeypatch, kind):
    speaker = Mock(return_value=(True, "ok"))
    monkeypatch.setattr(audio, "speak_local_warning", speaker)
    sender = Mock(return_value=(True, "ok"))
    db.set_setting("replay_voice", True)
    db.add_target(name="测试", channel="webhook", contact="https://example.invalid")
    replay = db.open_event(camera_id="1", started_at=iso(), source_kind=kind)
    live = db.open_event(camera_id="2", started_at=iso(), source_kind="live")
    notifier = Notifier(db, sound=True, senders={"webhook": sender})
    try:
        assert notifier.dispatch(payload(replay)) == 1
        assert notifier.flush()
        sender.assert_not_called()
        assert not notifier._send_local({}, payload(replay))[0]
        speaker.assert_not_called()
        assert notifier.dispatch(payload(live)) == 1 and notifier.flush()
        sender.assert_called_once()
        db.close_event(live, ended_at=iso(), end_reason="clear")
        assert notifier._send_local({}, payload(replay))[0]
        speaker.assert_called_once()
    finally:
        notifier.close()
