"""持久层与认证：建表、账号/会话、摄像头、事件生命周期与统计口径。"""

from datetime import timedelta

import pytest

from stove_guard.auth import AuthError, AuthService, hash_password, verify_password
from stove_guard.storage import Storage, StorageError, iso, utc_now


@pytest.fixture()
def storage(tmp_path):
    db = Storage(tmp_path / "test.db")
    yield db
    db.close()


def test_schema_is_created_and_writable(storage):
    counts = storage.table_counts()
    for table in ("users", "sessions", "cameras", "events", "notification_targets", "camera_health"):
        assert table in counts
    assert counts["users"] == 0


def test_password_hashing_roundtrip():
    digest = hash_password("Secret123")
    assert digest.startswith("pbkdf2_sha256$")
    assert verify_password("Secret123", digest)
    assert not verify_password("secret123", digest)
    assert hash_password("Secret123") != digest, "盐必须随机"


def test_auth_login_logout_and_duplicate_username(storage):
    auth = AuthService(storage)
    user_id = auth.create_user(username="alice", password="Alice12345", role="admin", must_change_password=False)
    assert storage.get_user(user_id)["role"] == "admin"

    user, token = auth.login("alice", "Alice12345")
    assert user["username"] == "alice" and token
    assert "password_hash" not in user
    assert auth.user_for_token(token)["username"] == "alice"

    auth.logout(token)
    assert auth.user_for_token(token) is None

    with pytest.raises(AuthError):
        auth.login("alice", "Wrong12345")
    with pytest.raises(AuthError):
        auth.create_user(username="alice", password="Alice12345")


def test_default_admin_bootstrap_generates_password_that_passes_policy(storage, monkeypatch):
    monkeypatch.delenv("STOVE_GUARD_ADMIN_PASSWORD", raising=False)
    auth = AuthService(storage)
    username, password = auth.ensure_default_admin()

    assert username == "admin"
    assert password is not None and len(password) >= 10
    assert any(char.isalpha() for char in password)
    assert any(char.isdigit() for char in password)
    assert auth.login(username, password)[0]["must_change_password"] is True


def test_password_strength_and_admin_floor(storage):
    auth = AuthService(storage)
    with pytest.raises(AuthError):
        auth.create_user(username="weak", password="short")
    with pytest.raises(AuthError):
        auth.create_user(username="weak2", password="onlyletters")

    admin_id = auth.create_user(username="root", password="Root123456", role="admin")
    other_id = auth.create_user(username="bob", password="Bob1234567", role="user")
    with pytest.raises(AuthError):
        auth.set_role(admin_id, "user")
    auth.set_role(other_id, "admin")
    auth.set_role(admin_id, "user")
    assert storage.count_admins() == 1


def test_camera_crud_keeps_zones_normalised(storage):
    zone = [[0.2, 0.3], [0.8, 0.3], [0.8, 0.9], [0.2, 0.9]]
    camera_id = storage.add_camera(name="厨房 1", source="0", kitchen="home", zone_stove=zone)
    camera = storage.get_camera(camera_id)
    assert camera["name"] == "厨房 1" and camera["enabled"] is True
    assert camera["zone_stove"] == zone

    storage.update_camera(camera_id, enabled=False, zone_stove=[[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]])
    updated = storage.get_camera(camera_id)
    assert updated["enabled"] is False
    assert updated["zone_stove"][2] == [0.5, 0.9]

    storage.delete_camera(camera_id)
    assert storage.get_camera(camera_id) is None


def test_event_lifecycle_and_ack(storage):
    cam = storage.add_camera(name="c1", source="0")
    event_id = storage.open_event(
        camera_id=str(cam),
        started_at=iso(utc_now() - timedelta(seconds=10)),
        rule_version="rules-test",
        model_version="model-test",
        zone_version="zone-test",
        snapshot_path="2026/01/01/c1.jpg",
    )
    storage.mark_event_triggered(event_id, triggered_at=iso(), level="notice", confidence=0.71)
    storage.escalate_event(event_id, level="warning", confidence=0.82)
    storage.bump_repeat(event_id)

    event = storage.get_event(event_id)
    assert event["peak_level"] == "warning"
    assert event["current_level"] == "warning"
    assert event["repeat_count"] == 1
    assert event["snapshot_path"].endswith("c1.jpg")

    storage.ack_event(event_id, user="alice", note="已回厨房", quiet_seconds=600)
    acked = storage.get_event(event_id)
    assert acked["acked_by"] == "alice"
    assert acked["quiet_until"] is not None
    actions = storage.event_actions(event_id)
    assert [row["action"] for row in actions] == ["ack"]

    storage.close_event(event_id, ended_at=iso(), end_reason="cleared: person back")
    closed = storage.get_event(event_id)
    assert closed["ended_at"] is not None
    assert closed["end_reason"].startswith("cleared")


def test_event_filters_and_summary(storage):
    now = utc_now()
    day_one = iso(now - timedelta(days=1))
    for level, offset in (("notice", 1), ("warning", 2), ("emergency", 3)):
        event_id = storage.open_event(camera_id="1", started_at=day_one, rule_version="r1")
        storage.mark_event_triggered(event_id, triggered_at=day_one, level=level, confidence=0.6)
        storage.close_event(event_id, ended_at=iso(now - timedelta(days=1) + timedelta(minutes=offset)), end_reason="cleared")

    assert len(storage.list_events()) == 3
    assert len(storage.list_events(level="emergency")) == 1
    assert storage.count_events(level="notice") == 1

    summary = storage.summarize_events(bucket="day")
    assert summary["bucket"] == "day"
    assert summary["totals"]["events"] == 3
    assert summary["totals"]["notice"] == 1
    assert summary["totals"]["warning"] == 1
    assert summary["totals"]["emergency"] == 1
    assert summary["totals"]["ack_rate"] == 0.0
    assert summary["buckets"], "应至少产生一个时间桶"

    with pytest.raises(StorageError):
        storage.summarize_events(bucket="hour")


def test_targets_deliveries_and_settings(storage):
    target_id = storage.add_target(name="值班手机", channel="local", contact="本机", min_level="warning", priority=5)
    targets = storage.list_targets()
    assert targets[0]["name"] == "值班手机"
    storage.record_delivery(event_id=1, target_id=target_id, channel="local", level="warning", status="failed", error="boom")
    storage.record_delivery(event_id=1, target_id=target_id, channel="local", level="warning", status="sent")
    rows = storage.deliveries(event_id=1)
    assert len(rows) == 2
    assert storage.last_delivery(target_id)["status"] == "sent"
    with pytest.raises(StorageError):
        storage.add_target(name="bad", channel="telegram")

    storage.set_setting("notice_seconds", 45)
    assert storage.get_setting("notice_seconds") == 45
    assert storage.get_settings()["notice_seconds"] == 45
