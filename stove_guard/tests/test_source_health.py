from datetime import timedelta
import sqlite3
from types import SimpleNamespace

import pytest

from scripts.compact_health import compact
from stove_guard import storage
from stove_guard.service import CameraRuntime, MonitorService
from stove_guard.state_machine import RiskState
from stove_guard.storage import Storage, iso, source_kind, utc_now


@pytest.mark.parametrize("spec, expected", [
    ("0", "live"), (0, "live"), ("rtsp://example", "live"),
    ("fileonce:test.mp4", "video"), ("test.mp4", "video"),
    ({"kind": "file"}, "video"), ({"kind": "usb"}, "live"),
    ("synthetic:6", "demo"), ({"kind": "sim"}, "demo"), ("", "unknown"),
])
def test_input_source(spec, expected):
    assert source_kind(spec) == expected


def test_legacy_migration_is_conservative_and_frozen(tmp_path):
    path = tmp_path / "legacy.db"
    with sqlite3.connect(path) as conn:
        conn.executescript(storage._SCHEMA)
        conn.execute("ALTER TABLE events ADD COLUMN exempt_until TEXT")
        conn.execute("PRAGMA user_version=2")
        for i, spec in enumerate(["0", "file:a.mp4", "synthetic", "0", "0"], 1):
            conn.execute("INSERT INTO cameras(id, name, source, created_at, updated_at) VALUES(?,?,?,?,?)",
                         (i, str(i), spec, "2021", "2024" if i == 4 else "2022"))
        for cid in range(1, 8):
            conn.execute("INSERT INTO events(camera_id, started_at, model_version, rule_version) VALUES(?,?,?,?)",
                         (str(cid), "2023", "synthetic" if cid == 6 else "old", "v1-replay-8" if cid == 5 else ""))
    db = Storage(path)
    db.delete_camera(1)
    db.update_camera(2, source="0")
    db.close()
    db = Storage(path)
    try:
        assert [db.get_event(i)["source_kind"] for i in range(1,8)] == [
            "live", "video", "demo", "unknown", "unknown", "demo", "unknown"]
        assert db.count_events(source_kind="live") == 1
    finally:
        db.close()


def test_fault_batches_transitions_and_expiry(tmp_path, monkeypatch):
    db = Storage(tmp_path / "health.db")
    now = utc_now()
    monkeypatch.setattr(storage, "utc_now", lambda: now)
    for i in range(1000):
        db.record_health("1", "fault:black", str(i))
    assert db.health_logs()[0]["occurrences"] == 1  # no per-frame database writes
    now += timedelta(seconds=15)
    db.record_health("1", "fault:black", "new")
    assert db.health_logs()[0]["occurrences"] == 1001
    db.record_health("2", "fault:black")
    db.record_health("1", "fault:frozen")
    db.record_health("1", "fault:frozen")
    db.record_health("1", "monitoring")
    assert [r["occurrences"] for r in db.health_logs(camera_id="1")] == [1,2,1001]
    now += timedelta(seconds=60)
    db.record_health("1", "monitoring")
    db.record_health("1", "monitoring")
    db.flush_health("1")
    assert db.health_logs()[0]["occurrences"] == 2
    now += timedelta(days=31)
    db.record_health("1", "monitoring")
    assert len(db.health_logs()) == 1
    db.close()


def test_health_compaction_preserves_breaks_and_totals(tmp_path):
    db = Storage(tmp_path / "health.db")
    now = utc_now()
    for cam, kind, delay in [("a","fault:black",0),("b","ok",0),("a","fault:black",2),
                             ("a","ok",3),("a","fault:black",4),("a","fault:black",90)]:
        db.execute("INSERT INTO camera_health(camera_id,kind,ts,detail) VALUES(?,?,?,?)",
                   (cam, kind, iso(now + timedelta(seconds=delay)),str(delay)))
    result = compact(db)
    assert result["after"] == {"rows":5,"observations":6}
    assert db.health_logs(camera_id="a")[-1]["detail"] == "2"
    assert compact(db)["after"] == result["after"]
    db.close()


def test_recovering_frame_does_not_write_false_transition(tmp_path):
    db = Storage(tmp_path / "health.db")
    svc = SimpleNamespace(storage=db, _settings={"retention_days":30})
    svc._log_health = lambda *args: MonitorService._log_health(svc, *args)
    runtime = CameraRuntime("a", "test", {})
    MonitorService._on_fault(svc, runtime, "black", "dark")
    assert runtime.latest["state"] == "fault"
    obs = SimpleNamespace(valid=True, simulated=False, frame_age=0)
    for state in [RiskState.FAULT, RiskState.MONITORING]:
        MonitorService._maybe_write_health(svc, runtime, SimpleNamespace(state=state), obs)
    assert [r["kind"] for r in db.health_logs()] == ["monitoring", "fault:black"]
    db.close()
