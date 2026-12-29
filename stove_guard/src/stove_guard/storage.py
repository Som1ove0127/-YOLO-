"""SQLite persistence for users, cameras, events, notifications and settings.

One connection guarded by a re-entrant lock is enough for this single-machine
prototype and keeps every write transactional.  All timestamps are stored as
ISO-8601 strings in UTC so they sort correctly inside SQLite.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterable, Iterator, Mapping, Sequence

SCHEMA_VERSION = 2
LEVELS = ("notice", "warning", "emergency")
ROLES = ("admin", "user")
CHANNELS = ("local", "webhook", "email")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL DEFAULT '',
    role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('admin', 'user')),
    email TEXT NOT NULL DEFAULT '',
    phone TEXT NOT NULL DEFAULT '',
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    last_login_at TEXT,
    disabled INTEGER NOT NULL DEFAULT 0,
    must_change_password INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cameras (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    kitchen TEXT NOT NULL DEFAULT 'default',
    location TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL,
    width INTEGER NOT NULL DEFAULT 1280,
    height INTEGER NOT NULL DEFAULT 720,
    inference_fps REAL NOT NULL DEFAULT 8.0,
    enabled INTEGER NOT NULL DEFAULT 1,
    zone_stove TEXT NOT NULL DEFAULT '[]',
    zone_work TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id TEXT NOT NULL,
    event_kind TEXT NOT NULL DEFAULT 'unattended_flame',
    started_at TEXT NOT NULL,
    triggered_at TEXT,
    ended_at TEXT,
    current_level TEXT NOT NULL DEFAULT 'notice',
    peak_level TEXT NOT NULL DEFAULT 'notice',
    end_reason TEXT,
    peak_flame_confidence REAL,
    snapshot_path TEXT,
    acked_at TEXT,
    acked_by TEXT,
    ack_note TEXT,
    quiet_until TEXT,
    repeat_count INTEGER NOT NULL DEFAULT 0,
    rule_version TEXT NOT NULL DEFAULT '',
    model_version TEXT NOT NULL DEFAULT '',
    zone_version TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS event_actions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    ts TEXT NOT NULL,
    action TEXT NOT NULL,
    user_id TEXT,
    detail TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS notification_targets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    relation TEXT NOT NULL DEFAULT '',
    channel TEXT NOT NULL CHECK (channel IN ('local', 'webhook', 'email')),
    contact TEXT NOT NULL DEFAULT '',
    min_level TEXT NOT NULL DEFAULT 'notice' CHECK (min_level IN ('notice', 'warning', 'emergency')),
    priority INTEGER NOT NULL DEFAULT 100,
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS notification_deliveries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id INTEGER,
    target_id INTEGER,
    channel TEXT NOT NULL,
    level TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    error TEXT NOT NULL DEFAULT '',
    attempts INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS camera_health (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    kind TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS system_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    level TEXT NOT NULL DEFAULT 'info',
    kind TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_started ON events(started_at);
CREATE INDEX IF NOT EXISTS idx_events_camera ON events(camera_id);
CREATE INDEX IF NOT EXISTS idx_events_level ON events(peak_level);
CREATE INDEX IF NOT EXISTS idx_actions_event ON event_actions(event_id);
CREATE INDEX IF NOT EXISTS idx_health_ts ON camera_health(ts);
CREATE INDEX IF NOT EXISTS idx_logs_ts ON system_logs(ts);
CREATE INDEX IF NOT EXISTS idx_deliveries_event ON notification_deliveries(event_id);
"""


class StorageError(RuntimeError):
    """Raised when the SQLite database cannot be opened or upgraded."""


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso(moment: datetime | None = None) -> str:
    value = moment or utc_now()
    return value.astimezone(timezone.utc).isoformat(timespec="seconds")


def parse_iso(text: str | None) -> datetime | None:
    if not text:
        return None
    raw = text.replace("Z", "+00:00")
    parsed = datetime.fromisoformat(raw)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def stamp(value: str | datetime | None) -> str | None:
    """Accept either an ISO string or a datetime and store a stable ISO string."""
    if isinstance(value, datetime):
        return iso(value)
    return value


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


def _rows_to_dicts(rows: Iterable[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(row) for row in rows]


class Storage:
    """Thin data-access layer; every public method is safe to call from any thread."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=10)
        except sqlite3.Error as exc:  # pragma: no cover - depends on filesystem
            raise StorageError(f"无法打开数据库 {self.path}：{exc}") from exc
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._lock = __import__("threading").RLock()
        self._migrate()

    # ------------------------------------------------------------------ plumbing
    def _migrate(self) -> None:
        with self._lock:
            try:
                version = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
                if version > SCHEMA_VERSION:
                    raise StorageError(
                        f"数据库版本 {version} 高于程序支持的 {SCHEMA_VERSION}，请升级程序而不是降级数据"
                    )
                if version < 1:
                    self._conn.executescript(_SCHEMA)
                if version < 2:
                    self._conn.execute("ALTER TABLE events ADD COLUMN exempt_until TEXT")
                self._conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                self._conn.commit()
            except sqlite3.Error as exc:
                raise StorageError(f"数据库初始化失败：{exc}") from exc

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def execute(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            cursor = self._conn.execute(sql, params)
            self._conn.commit()
            return cursor

    def query(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        with self._lock:
            return _rows_to_dicts(self._conn.execute(sql, params).fetchall())

    def query_one(self, sql: str, params: Sequence[Any] = ()) -> dict[str, Any] | None:
        with self._lock:
            return _row_to_dict(self._conn.execute(sql, params).fetchone())

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --------------------------------------------------------------------- users
    def count_users(self) -> int:
        row = self.query_one("SELECT COUNT(*) AS n FROM users")
        return int(row["n"]) if row else 0

    def count_admins(self, *, enabled_only: bool = True) -> int:
        sql = "SELECT COUNT(*) AS n FROM users WHERE role='admin'"
        if enabled_only:
            sql += " AND disabled=0"
        row = self.query_one(sql)
        return int(row["n"]) if row else 0

    def create_user(
        self,
        *,
        username: str,
        password_hash: str,
        role: str = "user",
        display_name: str = "",
        email: str = "",
        phone: str = "",
        must_change_password: bool = False,
    ) -> int:
        if role not in ROLES:
            raise StorageError(f"角色只能是 {'/'.join(ROLES)}")
        now = iso()
        with self.transaction() as conn:
            try:
                cursor = conn.execute(
                    "INSERT INTO users(username, display_name, role, email, phone, password_hash, created_at,"
                    " must_change_password) VALUES(?,?,?,?,?,?,?,?)",
                    (username, display_name, role, email, phone, password_hash, now, int(must_change_password)),
                )
            except sqlite3.IntegrityError as exc:
                raise StorageError(f"用户名已存在：{username}") from exc
            return int(cursor.lastrowid)

    def get_user(self, user_id: int) -> dict[str, Any] | None:
        return self.query_one("SELECT * FROM users WHERE id=?", (user_id,))

    def get_user_by_username(self, username: str) -> dict[str, Any] | None:
        return self.query_one("SELECT * FROM users WHERE username=?", (username,))

    def list_users(self) -> list[dict[str, Any]]:
        return self.query("SELECT * FROM users ORDER BY role='admin' DESC, id ASC")

    def update_user(self, user_id: int, **fields: Any) -> None:
        allowed = {"display_name", "role", "email", "phone", "password_hash", "disabled", "must_change_password"}
        changes = {key: value for key, value in fields.items() if key in allowed}
        if not changes:
            return
        if "role" in changes and changes["role"] not in ROLES:
            raise StorageError(f"角色只能是 {'/'.join(ROLES)}")
        assignments = ", ".join(f"{key}=?" for key in changes)
        with self.transaction() as conn:
            conn.execute(f"UPDATE users SET {assignments} WHERE id=?", (*changes.values(), user_id))

    def delete_user(self, user_id: int) -> None:
        self.execute("DELETE FROM users WHERE id=?", (user_id,))

    def touch_login(self, user_id: int) -> None:
        self.execute("UPDATE users SET last_login_at=? WHERE id=?", (iso(), user_id))

    # ------------------------------------------------------------------ sessions
    def create_session(self, *, token_hash: str, user_id: int, ttl_seconds: float) -> str:
        now = utc_now()
        expires = iso(now + timedelta(seconds=ttl_seconds))
        self.execute(
            "INSERT OR REPLACE INTO sessions(token_hash, user_id, created_at, expires_at, last_seen_at)"
            " VALUES(?,?,?,?,?)",
            (token_hash, user_id, iso(now), expires, iso(now)),
        )
        return expires

    def session_user(self, token_hash: str) -> dict[str, Any] | None:
        now = iso()
        row = self.query_one(
            "SELECT s.expires_at, u.* FROM sessions s JOIN users u ON u.id=s.user_id"
            " WHERE s.token_hash=? AND s.expires_at>?",
            (token_hash, now),
        )
        if row is None:
            return None
        if int(row.get("disabled", 0)):
            return None
        self.execute("UPDATE sessions SET last_seen_at=? WHERE token_hash=?", (now, token_hash))
        return row

    def delete_session(self, token_hash: str) -> None:
        self.execute("DELETE FROM sessions WHERE token_hash=?", (token_hash,))

    def purge_expired_sessions(self) -> int:
        cursor = self.execute("DELETE FROM sessions WHERE expires_at<=?", (iso(),))
        return int(cursor.rowcount or 0)

    # ------------------------------------------------------------------- cameras
    def list_cameras(self) -> list[dict[str, Any]]:
        cameras = self.query("SELECT * FROM cameras ORDER BY id")
        for camera in cameras:
            camera["zone_stove"] = json.loads(camera["zone_stove"] or "[]")
            camera["zone_work"] = json.loads(camera["zone_work"] or "[]")
            camera["enabled"] = bool(camera["enabled"])
        return cameras

    def get_camera(self, camera_id: int) -> dict[str, Any] | None:
        row = self.query_one("SELECT * FROM cameras WHERE id=?", (camera_id,))
        if row is None:
            return None
        row["zone_stove"] = json.loads(row["zone_stove"] or "[]")
        row["zone_work"] = json.loads(row["zone_work"] or "[]")
        row["enabled"] = bool(row["enabled"])
        return row

    def add_camera(
        self,
        *,
        name: str,
        source: str,
        kitchen: str = "default",
        location: str = "",
        width: int = 1280,
        height: int = 720,
        inference_fps: float = 8.0,
        zone_stove: Sequence[Sequence[float]] | None = None,
        zone_work: Sequence[Sequence[float]] | None = None,
    ) -> int:
        now = iso()
        with self.transaction() as conn:
            try:
                cursor = conn.execute(
                    "INSERT INTO cameras(name, kitchen, location, source, width, height, inference_fps,"
                    " zone_stove, zone_work, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        name,
                        kitchen,
                        location,
                        source,
                        width,
                        height,
                        inference_fps,
                        json.dumps(list(zone_stove or []), ensure_ascii=False),
                        json.dumps(list(zone_work or []), ensure_ascii=False),
                        now,
                        now,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise StorageError(f"摄像头名称已存在：{name}") from exc
            return int(cursor.lastrowid)

    def update_camera(self, camera_id: int, **fields: Any) -> None:
        allowed = {
            "name",
            "kitchen",
            "location",
            "source",
            "width",
            "height",
            "inference_fps",
            "enabled",
            "zone_stove",
            "zone_work",
        }
        changes: dict[str, Any] = {}
        for key, value in fields.items():
            if key not in allowed:
                continue
            if key.startswith("zone_"):
                changes[key] = json.dumps(list(value or []), ensure_ascii=False)
            elif key == "enabled":
                changes[key] = int(bool(value))
            else:
                changes[key] = value
        if not changes:
            return
        changes["updated_at"] = iso()
        assignments = ", ".join(f"{key}=?" for key in changes)
        with self.transaction() as conn:
            conn.execute(f"UPDATE cameras SET {assignments} WHERE id=?", (*changes.values(), camera_id))

    def delete_camera(self, camera_id: int) -> None:
        self.execute("DELETE FROM cameras WHERE id=?", (camera_id,))

    # -------------------------------------------------------------------- events
    def open_event(
        self,
        *,
        camera_id: str,
        started_at: str,
        rule_version: str = "",
        model_version: str = "",
        zone_version: str = "",
        snapshot_path: str | None = None,
    ) -> int:
        with self.transaction() as conn:
            cursor = conn.execute(
                "INSERT INTO events(camera_id, started_at, current_level, peak_level, rule_version,"
                " model_version, zone_version, snapshot_path) VALUES(?,?,?,?,?,?,?,?)",
                (camera_id, stamp(started_at), "notice", "notice", rule_version, model_version, zone_version, snapshot_path),
            )
            return int(cursor.lastrowid)

    def mark_event_triggered(self, event_id: int, *, triggered_at: str, level: str, confidence: float | None) -> None:
        self.execute(
            "UPDATE events SET triggered_at=?, current_level=?, peak_level=?,"
            " peak_flame_confidence=COALESCE(?, peak_flame_confidence) WHERE id=?",
            (stamp(triggered_at), level, level, confidence, event_id),
        )

    def escalate_event(self, event_id: int, *, level: str, confidence: float | None = None) -> None:
        self.execute(
            "UPDATE events SET current_level=?, peak_level=?, peak_flame_confidence=COALESCE(?, peak_flame_confidence)"
            " WHERE id=?",
            (level, level, confidence, event_id),
        )

    def bump_repeat(self, event_id: int) -> None:
        self.execute("UPDATE events SET repeat_count=repeat_count+1 WHERE id=?", (event_id,))

    def close_event(self, event_id: int, *, ended_at: str, end_reason: str) -> None:
        self.execute(
            "UPDATE events SET ended_at=?, end_reason=? WHERE id=? AND ended_at IS NULL",
            (stamp(ended_at), end_reason, event_id),
        )

    def close_orphan_events(self, reason: str = "restart") -> int:
        cursor = self.execute(
            "UPDATE events SET ended_at=?, end_reason=? WHERE ended_at IS NULL",
            (iso(), reason),
        )
        return int(cursor.rowcount or 0)

    def ack_event(
        self,
        event_id: int,
        *,
        user: str,
        note: str = "",
        quiet_seconds: float = 0,
    ) -> dict[str, Any] | None:
        """Record an acknowledgement; returns the updated event row."""
        event = self.get_event(event_id)
        if event is None:
            raise StorageError(f"事件不存在：{event_id}")
        now = utc_now()
        quiet_until = iso(now + timedelta(seconds=quiet_seconds)) if quiet_seconds > 0 else None
        with self.transaction() as conn:
            conn.execute(
                "UPDATE events SET acked_at=?, acked_by=?, ack_note=?, quiet_until=? WHERE id=?",
                (iso(now), user, note, quiet_until, event_id),
            )
            conn.execute(
                "INSERT INTO event_actions(event_id, ts, action, user_id, detail) VALUES(?,?,?,?,?)",
                (event_id, iso(now), "ack", user, note),
            )
        return self.get_event(event_id)

    def exempt_event(self, event_id: int, *, user: str, minutes: int = 30,
                     now: datetime | None = None) -> dict[str, Any]:
        if minutes not in (10, 20, 30):
            raise ValueError("豁免时长只能选择 10、20、30 分钟")
        moment = now or utc_now()
        until = iso(moment + timedelta(minutes=minutes))
        with self.transaction() as conn:
            cursor = conn.execute(
                "UPDATE events SET exempt_until=? WHERE id=? AND ended_at IS NULL", (until, event_id)
            )
            if cursor.rowcount != 1:
                raise StorageError("只能豁免尚未结束的事件")
            conn.execute(
                "INSERT INTO event_actions(event_id,ts,action,user_id,detail) VALUES(?,?,?,?,?)",
                (event_id, iso(moment), "exempt", user, f"豁免 {minutes} 分钟，至 {until}；继续计时与分级"),
            )
        return self.get_event(event_id)

    def consume_expired_exemption(self, event_id: int, now: datetime) -> bool:
        """Consume once, only when a valid observation still confirms an active risk."""
        with self.transaction() as conn:
            cursor = conn.execute(
                "UPDATE events SET exempt_until=NULL WHERE id=? AND ended_at IS NULL "
                "AND exempt_until IS NOT NULL AND exempt_until<=?", (event_id, iso(now)),
            )
            if cursor.rowcount != 1:
                return False
            conn.execute(
                "INSERT INTO event_actions(event_id,ts,action,detail) VALUES(?,?,?,?)",
                (event_id, iso(now), "exemption_expired", "豁免到期且风险持续，补报当前等级"),
            )
            return True

    def add_event_action(self, event_id: int, *, action: str, user: str = "", detail: str = "") -> None:
        self.execute(
            "INSERT INTO event_actions(event_id, ts, action, user_id, detail) VALUES(?,?,?,?,?)",
            (event_id, iso(), action, user, detail),
        )

    def event_actions(self, event_id: int) -> list[dict[str, Any]]:
        return self.query("SELECT * FROM event_actions WHERE event_id=? ORDER BY id", (event_id,))

    def get_event(self, event_id: int) -> dict[str, Any] | None:
        return self.query_one("SELECT * FROM events WHERE id=?", (event_id,))

    @staticmethod
    def _event_filters(
        *,
        start: str | None = None,
        end: str | None = None,
        level: str | None = None,
        camera_id: str | None = None,
        acked: bool | None = None,
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if start:
            clauses.append("started_at>=?")
            params.append(start)
        if end:
            clauses.append("started_at<=?")
            params.append(end)
        if level:
            if level not in LEVELS:
                raise StorageError(f"等级只能是 {'/'.join(LEVELS)}")
            clauses.append("peak_level=?")
            params.append(level)
        if camera_id:
            clauses.append("camera_id=?")
            params.append(camera_id)
        if acked is True:
            clauses.append("acked_at IS NOT NULL")
        elif acked is False:
            clauses.append("acked_at IS NULL")
        return (f"WHERE {' AND '.join(clauses)}" if clauses else ""), params

    def list_events(
        self,
        *,
        start: str | None = None,
        end: str | None = None,
        level: str | None = None,
        camera_id: str | None = None,
        acked: bool | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        where, params = self._event_filters(start=start, end=end, level=level, camera_id=camera_id, acked=acked)
        limit = max(1, min(int(limit), 500))
        offset = max(0, int(offset))
        return self.query(
            f"SELECT * FROM events {where} ORDER BY started_at DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        )

    def count_events(
        self,
        *,
        start: str | None = None,
        end: str | None = None,
        level: str | None = None,
        camera_id: str | None = None,
        acked: bool | None = None,
    ) -> int:
        where, params = self._event_filters(start=start, end=end, level=level, camera_id=camera_id, acked=acked)
        row = self.query_one(f"SELECT COUNT(*) AS n FROM events {where}", tuple(params))
        return int(row["n"]) if row else 0

    def all_events_in_range(self, *, start: str | None = None, end: str | None = None) -> list[dict[str, Any]]:
        where, params = self._event_filters(start=start, end=end)
        return self.query(f"SELECT * FROM events {where} ORDER BY started_at ASC", tuple(params))

    def summarize_events(self, *, start: str | None = None, end: str | None = None, bucket: str = "day") -> dict[str, Any]:
        """Aggregate events per time bucket; durations and ack rates are computed here."""
        if bucket not in {"day", "week", "month"}:
            raise StorageError("bucket 只能是 day/week/month")
        events = self.all_events_in_range(start=start, end=end)
        now = utc_now()
        begin = parse_iso(start) or (now - timedelta(days=7))
        finish = parse_iso(end) or now
        buckets: dict[str, dict[str, Any]] = {}

        def bucket_key(moment: datetime) -> str:
            local = moment.astimezone()
            if bucket == "day":
                return local.date().isoformat()
            if bucket == "week":
                monday = local.date() - timedelta(days=local.weekday())
                return f"{monday.isoformat()} (周)"
            return f"{local.year:04d}-{local.month:02d}"

        cursor = begin.astimezone()
        while cursor <= finish.astimezone():
            key = bucket_key(cursor)
            buckets.setdefault(
                key,
                {"bucket": key, "events": 0, "notice": 0, "warning": 0, "emergency": 0, "acked": 0},
            )
            cursor += timedelta(days=1)

        totals = {"events": 0, "notice": 0, "warning": 0, "emergency": 0, "acked": 0, "durations": []}
        for event in events:
            started = parse_iso(event["started_at"])
            if started is None:
                continue
            if started.astimezone() < begin.astimezone() or started.astimezone() > finish.astimezone():
                continue
            key = bucket_key(started)
            bucket_row = buckets.setdefault(
                key,
                {"bucket": key, "events": 0, "notice": 0, "warning": 0, "emergency": 0, "acked": 0},
            )
            level = event["peak_level"] if event["peak_level"] in LEVELS else "notice"
            acked = 1 if event.get("acked_at") else 0
            for row in (bucket_row, totals):
                row["events"] += 1
                row[level] += 1
                row["acked"] += acked
            ended = parse_iso(event["ended_at"])
            if ended is not None:
                totals["durations"].append(max(0.0, (ended - started).total_seconds()))

        ordered = [buckets[key] for key in sorted(buckets)]
        hours = max((finish - begin).total_seconds() / 3600.0, 1e-9)
        durations: list[float] = totals.pop("durations")
        totals["ack_rate"] = round(totals["acked"] / totals["events"], 4) if totals["events"] else None
        totals["avg_duration_seconds"] = round(sum(durations) / len(durations), 1) if durations else None
        totals["events_per_hour"] = round(totals["events"] / hours, 3)
        for row in ordered:
            row["ack_rate"] = round(row["acked"] / row["events"], 4) if row["events"] else None
        return {
            "bucket": bucket,
            "start": iso(begin),
            "end": iso(finish),
            "buckets": ordered,
            "totals": totals,
        }

    # ------------------------------------------------------------------ settings
    def get_settings(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for row in self.query("SELECT key, value FROM settings"):
            try:
                result[row["key"]] = json.loads(row["value"])
            except json.JSONDecodeError:
                result[row["key"]] = row["value"]
        return result

    def get_setting(self, key: str, default: Any = None) -> Any:
        row = self.query_one("SELECT value FROM settings WHERE key=?", (key,))
        if row is None:
            return default
        try:
            return json.loads(row["value"])
        except json.JSONDecodeError:
            return row["value"]

    def set_setting(self, key: str, value: Any) -> None:
        self.execute(
            "INSERT INTO settings(key, value, updated_at) VALUES(?,?,?)"
            " ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
            (key, json.dumps(value, ensure_ascii=False), iso()),
        )

    # ---------------------------------------------------------- notifications
    def list_targets(self, *, enabled_only: bool = False) -> list[dict[str, Any]]:
        sql = "SELECT * FROM notification_targets"
        if enabled_only:
            sql += " WHERE enabled=1"
        sql += " ORDER BY priority ASC, id ASC"
        targets = self.query(sql)
        for target in targets:
            target["enabled"] = bool(target["enabled"])
        return targets

    def add_target(
        self,
        *,
        name: str,
        channel: str,
        contact: str = "",
        relation: str = "",
        min_level: str = "notice",
        priority: int = 100,
        enabled: bool = True,
    ) -> int:
        if channel not in CHANNELS:
            raise StorageError(f"通知通道只能是 {'/'.join(CHANNELS)}")
        if min_level not in LEVELS:
            raise StorageError(f"通知等级只能是 {'/'.join(LEVELS)}")
        with self.transaction() as conn:
            cursor = conn.execute(
                "INSERT INTO notification_targets(name, relation, channel, contact, min_level, priority, enabled,"
                " created_at) VALUES(?,?,?,?,?,?,?,?)",
                (name, relation, channel, contact, min_level, int(priority), int(enabled), iso()),
            )
            return int(cursor.lastrowid)

    def update_target(self, target_id: int, **fields: Any) -> None:
        allowed = {"name", "relation", "channel", "contact", "min_level", "priority", "enabled"}
        changes: dict[str, Any] = {}
        for key, value in fields.items():
            if key not in allowed:
                continue
            if key == "channel" and value not in CHANNELS:
                raise StorageError(f"通知通道只能是 {'/'.join(CHANNELS)}")
            if key == "min_level" and value not in LEVELS:
                raise StorageError(f"通知等级只能是 {'/'.join(LEVELS)}")
            if key == "enabled":
                value = int(bool(value))
            changes[key] = value
        if not changes:
            return
        assignments = ", ".join(f"{key}=?" for key in changes)
        with self.transaction() as conn:
            conn.execute(f"UPDATE notification_targets SET {assignments} WHERE id=?", (*changes.values(), target_id))

    def delete_target(self, target_id: int) -> None:
        self.execute("DELETE FROM notification_targets WHERE id=?", (target_id,))

    def record_delivery(
        self,
        *,
        event_id: int | None,
        target_id: int | None,
        channel: str,
        level: str,
        status: str,
        error: str = "",
        attempts: int = 1,
    ) -> int:
        with self.transaction() as conn:
            cursor = conn.execute(
                "INSERT INTO notification_deliveries(event_id, target_id, channel, level, status, error, attempts,"
                " created_at) VALUES(?,?,?,?,?,?,?,?)",
                (event_id, target_id, channel, level, status, error, attempts, iso()),
            )
            return int(cursor.lastrowid)

    def deliveries(self, *, event_id: int | None = None, limit: int = 50) -> list[dict[str, Any]]:
        if event_id is None:
            return self.query("SELECT * FROM notification_deliveries ORDER BY id DESC LIMIT ?", (limit,))
        return self.query(
            "SELECT * FROM notification_deliveries WHERE event_id=? ORDER BY id DESC LIMIT ?", (event_id, limit)
        )

    def last_delivery(self, target_id: int) -> dict[str, Any] | None:
        return self.query_one(
            "SELECT * FROM notification_deliveries WHERE target_id=? ORDER BY id DESC LIMIT 1", (target_id,)
        )

    # -------------------------------------------------------------- health/logs
    def record_health(self, camera_id: str, kind: str, detail: str = "") -> None:
        self.execute(
            "INSERT INTO camera_health(camera_id, ts, kind, detail) VALUES(?,?,?,?)",
            (camera_id, iso(), kind, detail),
        )

    def health_logs(self, *, camera_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        if camera_id:
            return self.query(
                "SELECT * FROM camera_health WHERE camera_id=? ORDER BY id DESC LIMIT ?", (camera_id, limit)
            )
        return self.query("SELECT * FROM camera_health ORDER BY id DESC LIMIT ?", (limit,))

    def log(self, kind: str, detail: str = "", level: str = "info") -> None:
        self.execute("INSERT INTO system_logs(ts, level, kind, detail) VALUES(?,?,?,?)", (iso(), level, kind, detail))

    def logs(self, *, limit: int = 100) -> list[dict[str, Any]]:
        return self.query("SELECT * FROM system_logs ORDER BY id DESC LIMIT ?", (limit,))

    # ------------------------------------------------------------------- misc
    def table_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for table in ("users", "sessions", "cameras", "events", "notification_targets", "camera_health"):
            row = self.query_one(f"SELECT COUNT(*) AS n FROM {table}")
            counts[table] = int(row["n"]) if row else 0
        return counts
