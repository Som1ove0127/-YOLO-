"""Offline checks: transient workers, restart and outages without real camera I/O."""
from argparse import Namespace
from datetime import datetime, timezone
from io import BytesIO
import json
import socket
import threading
from unittest.mock import Mock

import pytest

from stove_guard import cli
from stove_guard.evaluator import EpisodePolicy, EpisodeRecorder
from stove_guard.notifier import Notifier
from stove_guard.service import CameraRuntime, MonitorService
from stove_guard.state_machine import RiskStateMachine, Tick
from stove_guard.storage import Storage, iso
from stove_guard.temporal import Observation
from stove_guard.web import html
from stove_guard.web.http import App, HTTPError, Router, run_server


def sample(runtime, t, flame=True, person=False):
    obs = Observation(t, True, flame, person, frame_flame=flame, frame_person=person)
    result = runtime.machine.update(obs.to_tick(t))
    runtime.recorder.apply(result, obs, now=t)
    return result


def live(db, key, now, alerts):
    machine = RiskStateMachine()
    rec = EpisodeRecorder(db, key, "A", EpisodePolicy(source_kind="live"),
                          clock=lambda: now, on_alert=alerts.append)
    rec.resume_live(machine)
    return CameraRuntime(key, "A", {"source": "0"}, machine=machine, recorder=rec, heartbeat=now)


@pytest.mark.parametrize("elapsed", [59, 180, 245])
def test_restart_keeps_observed_time_and_event(tmp_path, elapsed):
    path = tmp_path / "restart.db"
    db = Storage(path)
    key = str(db.add_camera(name="A", source="0"))
    alerts = []
    r = live(db, key, 100, alerts)
    sample(r, 100)
    sample(r, 100 + elapsed)
    event = r.recorder.event_id
    if event:
        db.ack_event(event, user="owner", quiet_seconds=600)
        db.exempt_event(event, user="owner", minutes=10)
    old = db.get_event(event) if event else None
    db.close()  # deliberately omit stop_observing, like loss of process
    db = Storage(path)
    try:
        db.prepare_restart("console_started_standby")
        db.prepare_restart("console_started")
        recovered = live(db, key, 1000, alerts)
        assert recovered.recorder.event_id == event
        assert sample(recovered, 1000).state.value == "fault"
        assert sample(recovered, 1003).elapsed_seconds == elapsed
        result = sample(recovered, 1004 if elapsed == 59 else 1063)
        assert result.level.value == ("notice" if elapsed == 59 else "emergency")
        assert db.count_events() == 1
        if event:
            current = db.get_event(event)
            assert not current["ended_at"]
            for name in ("acked_by", "exempt_until", "quiet_until", "started_at"):
                assert current[name] == old[name]
            assert len(alerts) == 1
        assert sample(recovered, 1080, person=True).alert_cleared
        assert not db.live_checkpoint(key)
    finally:
        db.close()


@pytest.mark.parametrize("action", ["stop", "disable", "replace", "remove", "clear"])
def test_abandoned_timer_never_transfers(tmp_path, action):
    db = Storage(tmp_path / "stop.db")
    try:
        key = str(db.add_camera(name="A", source="0"))
        r = live(db, key, 100, [])
        sample(r, 100)
        sample(r, 142)
        assert db.live_checkpoint(key)["elapsed"] == 42
        if action == "stop":
            r.recorder.stop_observing("monitor_stopped", action="monitor_stop", detail="stop")
        elif action == "disable":
            db.update_camera(int(key), enabled=False)
        elif action == "replace":
            db.update_camera(int(key), source="1")
        elif action == "remove":
            db.delete_camera(int(key))
        else:
            sample(r, 143, flame=False)
        db.prepare_restart("restart")
        assert not db.live_checkpoint(key)
        assert not db.count_events()
    finally:
        db.close()


def test_no_replay_resurrection_or_duplicate_live_events(tmp_path):
    db = Storage(tmp_path / "legacy.db")
    try:
        key = str(db.add_camera(name="A", source="0"))
        ids = [db.open_event(camera_id=key, source_kind=k, started_at=iso(), observed_seconds=73)
               for k in ("demo", "video", "live", "live")]
        db.prepare_restart("restart")
        assert all(db.get_event(e)["ended_at"] for e in ids[:-1])
        assert db.live_checkpoint(key)["event_id"] == ids[-1]
    finally:
        db.close()


@pytest.mark.parametrize("elapsed", [25, 180])
def test_outage_uses_separate_clock_survives_restart(tmp_path, elapsed):
    db = Storage(tmp_path / "outage.db")
    try:
        key = str(db.add_camera(name="A", source="0"))
        alerts = []
        r = live(db, key, 100, alerts)
        sample(r, 100)
        sample(r, 100 + elapsed)
        r.heartbeat = 100 + elapsed
        alerts.clear()
        for dt in (10, 59):
            MonitorService._check_live(r, r.heartbeat + dt)
        assert not alerts
        for dt in (60, 61, 130):
            MonitorService._check_live(r, r.heartbeat + dt)
        assert len(alerts) == 1 and alerts[0].state == "fault"
        assert alerts[0].elapsed_seconds == elapsed
        assert db.count_events() == int(elapsed >= 60)
        if r.recorder.event_id:
            assert db.get_event(r.recorder.event_id)["peak_level"] == "warning"
        db.prepare_restart("restart")
        r = live(db, key, 800, alerts)
        MonitorService._check_live(r, 805)
        assert len(alerts) == 1
        sample(r, 806)
        assert sample(r, 809).elapsed_seconds == elapsed
        assert r.recorder.outage_since is None
        assert not r.recorder.outage_warned
    finally:
        db.close()


def test_outage_local_only_suppressed_and_cancelled_when_recovered(tmp_path):
    db = Storage(tmp_path / "local.db")
    now = datetime.now(timezone.utc).timestamp()
    key = str(db.add_camera(name="A", source="0"))
    db.add_target(name="speaker", channel="local", contact="speaker")
    db.add_target(name="remote", channel="webhook", contact="offline")
    sent = []
    def fake(target, payload):
        sent.append(target["channel"])
        return True, ""
    n = Notifier(db, senders={"local": fake, "webhook": fake}, clock=lambda: now)
    try:
        alerts = []
        r = live(db, key, now, alerts)
        sample(r, now - 180)
        sample(r, now)
        alerts.clear()
        db.ack_event(r.recorder.event_id, user="a", quiet_seconds=300)
        r.recorder.begin_outage(now)
        r.recorder.check_outage(now + 60, 60)
        assert not alerts
        db.execute("UPDATE events SET quiet_until=NULL")
        r.recorder.check_outage(now + 301, 60)
        assert n.dispatch(alerts[0]) == 1 and n.flush()
        assert sent == ["local"]
        r.recorder.stop_observing("monitor_stopped", action="monitor_stop", detail="stop")
        assert not n._fault_current(alerts[0])
    finally:
        n.close()
        n.flush()
        db.close()


def test_timeout_automatically_retires_worker(tmp_path, monkeypatch):
    db = Storage(tmp_path / "stop.db")
    svc = MonitorService(db, Mock(), tmp_path)
    monkeypatch.setattr(svc, "_release_idle_memory", lambda: None)
    monkeypatch.setattr(svc, "_stop_runtime", lambda r: r.stop.set())
    release = threading.Event()
    r = CameraRuntime("1", "slow", {}, thread=threading.Thread(target=release.wait, daemon=True))
    r.thread.start()
    svc._runtimes["1"] = r
    try:
        with pytest.raises(RuntimeError):
            svc.pause_monitor()
        assert not svc._pausing
        with pytest.raises(RuntimeError):
            svc.start()
        release.set()
        svc._reaper.join(3)
        assert not svc._runtimes
        svc.start()
        assert svc.status()["monitor"]["state"] == "running"
    finally:
        release.set()
        svc.stop()
        db.close()


def test_boot_failure_releases_port_and_dependencies(tmp_path, monkeypatch):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = Namespace(root=tmp_path, host="127.0.0.1", port=port, autostart=True)
    db, auth, notifier, service = [Mock() for _ in range(4)]
    auth.ensure_default_admin.return_value = ("admin", None)
    service.prepare_console.side_effect = RuntimeError("startup")
    monkeypatch.setattr(cli, "_build", lambda args: (tmp_path, db, auth, notifier, service))
    with pytest.raises(RuntimeError, match="startup"):
        cli._run_console(args, demo=False)
    service.stop.assert_called_once()
    notifier.flush.assert_called_once()
    db.close.assert_called_once()
    server = run_server(Mock(), args.host, port)
    try:
        with pytest.raises(OSError):
            cli._run_console(args, demo=False)
        assert db.close.call_count == service.stop.call_count == 2
        service.prepare_console.assert_called_once()
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("status", [401, 403, 404, 405, 413, 500])
def test_api_error_contract(status, tmp_path):
    router = Router()
    def handler(req):
        if status == 403:
            raise HTTPError(403, "需要管理员权限")
        raise RuntimeError("diagnostic-only")
    if status != 404:
        router.add("GET", "/api/test", handler, public=status != 401)
    app = App(router, tmp_path, lambda token: None)
    headers = []
    env = {"PATH_INFO": "/api/test", "wsgi.input": BytesIO(), "REQUEST_METHOD": "POST" if status == 405 else "GET",
           "CONTENT_LENGTH": str(17 * 1024 * 1024 if status == 413 else 0)}
    data = b"".join(app(env, lambda code, values: headers.extend([code, dict(values)])))
    assert headers[0].startswith(str(status))
    assert headers[1]["Content-Type"].startswith("application/json")
    assert json.loads(data)["error"] and json.loads(data)["status"] == status
    assert b"diagnostic-only" not in data and b"RuntimeError" not in data


def test_table_only_renders_explicit_components():
    body = html.table(["名称", "状态", "详情"], [["<A & B>", html.pill("A & B"), html.link("详情", "/")]])
    assert "&lt;A &amp; B&gt;" in body
    assert '<span class="pill' in body and '<a class="link"' in body
    assert "A &amp;amp; B" not in body


def test_partial_start_rolls_back_without_closing_recovered_incident(tmp_path, monkeypatch):
    db = Storage(tmp_path / "rollback.db")
    key = str(db.add_camera(name="A", source="0"))
    db.add_camera(name="B", source="1")
    event = db.open_event(camera_id=key, source_kind="live", started_at=iso(), observed_seconds=100)
    svc = MonitorService(db, Mock(), tmp_path)

    def launch(runtime):
        if runtime.camera_id != key:
            raise RuntimeError("no device")
        runtime.thread = threading.Thread(target=runtime.stop.wait, daemon=True)
        runtime.thread.start()

    monkeypatch.setattr(svc, "_start_runtime", launch)
    monkeypatch.setattr(svc, "_release_idle_memory", lambda: None)
    try:
        with pytest.raises(RuntimeError, match="no device"):
            svc.prepare_console(True)
        assert not svc._runtimes
        assert svc.status()["monitor"]["state"] == "stopped"
        assert db.live_checkpoint(key)["event_id"] == event
        assert not db.get_event(event)["ended_at"]
    finally:
        svc.stop()
        db.close()
