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

from .event_reporting import duration_seconds

SCHEMA_VERSION = 5
EVENT_SOURCES = {"live": "实时摄像头", "video": "本地视频", "demo": "场景仿真", "unknown": "来源待核实"}
HEALTH_GAP = 45
HEALTH_FLUSH = 15


def source_kind(spec: Any) -> str:
    """Classify the captured source, never the display name or model label."""
    if isinstance(spec, dict):
        kind = str(spec.get("kind", "")).lower()
        if kind in {"sim", "synthetic", "simulated"}:
            return "demo"
        if kind in {"camera", "usb", "http", "mjpeg", "url"}:
            return "live"
        return "video" if kind == "file" else "unknown"
    text = str(spec if spec is not None else "").strip().casefold()
    if text.startswith("synthetic"):
        return "demo"
    if text.isdigit() or text.startswith(("http://", "https://", "rtsp://")):
        return "live"
    if text.startswith(("file:", "fileonce:")) or "/" in text or chr(92) in text or "." in text:
        return "video"
    return "unknown"


def _legacy_source(event: sqlite3.Row) -> str:
    if event["model_version"] in {"synthetic", "selftest"} or event["rule_version"].startswith("demo-rules-"):
        return "demo"
    # A later camera edit could have changed the input. Never assume it was live.
    if not event["updated_at"] or event["updated_at"] > event["started_at"]:
        return "unknown"
    kind = source_kind(event["source"])
    if "-replay-" in event["rule_version"] and kind == "live":
        return "unknown"
    return kind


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
        self._health: dict[str, dict[str, Any]] = {}
        self._next_prune = 0.0
        try:
            self._migrate()
        except BaseException:
            self._conn.close()
            raise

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
                self._conn.execute("BEGIN IMMEDIATE")
                if version < 2:
                    self._conn.execute("ALTER TABLE events ADD COLUMN exempt_until TEXT")
                if version < 3:
                    self._conn.execute("ALTER TABLE events ADD COLUMN source_kind TEXT NOT NULL DEFAULT 'unknown' "
                                       "CHECK (source_kind IN ('live','video','demo','unknown'))")
                    rows = self._conn.execute(
                        "SELECT e.id, e.started_at, e.rule_version, e.model_version, c.source, c.updated_at "
                        "FROM events e LEFT JOIN cameras c ON CAST(c.id AS TEXT)=e.camera_id"
                    ).fetchall()
                    self._conn.executemany("UPDATE events SET source_kind=? WHERE id=?",
                                           [(_legacy_source(r), r["id"]) for r in rows])
                    self._conn.execute("CREATE INDEX idx_events_source ON events(source_kind, started_at)")
                    self._conn.execute("ALTER TABLE camera_health ADD COLUMN last_seen TEXT")
                    self._conn.execute("ALTER TABLE camera_health ADD COLUMN occurrences INTEGER NOT NULL DEFAULT 1")
                    self._conn.execute("CREATE INDEX idx_health_device ON camera_health(camera_id,COALESCE(last_seen,ts),id)")
                    self._conn.execute("CREATE INDEX idx_health_last ON camera_health(COALESCE(last_seen,ts))")
                if version < 4:
                    # NULL identifies pre-upgrade rows. Never invent source time or original device names.
                    self._conn.execute("ALTER TABLE events ADD COLUMN observed_seconds REAL CHECK(observed_seconds>=0)")
                    self._conn.execute("ALTER TABLE events ADD COLUMN camera_name TEXT")
                    self._conn.execute("CREATE INDEX idx_open_events ON events(camera_id) WHERE ended_at IS NULL")
                if version < 5:
                    self._conn.execute(
                        "CREATE TABLE live_checkpoints (camera_id TEXT PRIMARY KEY, started REAL NOT NULL, "
                        "saved REAL NOT NULL, elapsed REAL NOT NULL CHECK(elapsed>=0), "
                        "event_id INTEGER REFERENCES events(id) ON DELETE CASCADE, "
                        "last_notify REAL NOT NULL, outage_since REAL, warned INTEGER NOT NULL DEFAULT 0)"
                    )
                    self._conn.execute(
                        "CREATE TRIGGER end_live_checkpoint AFTER UPDATE OF ended_at ON events "
                        "WHEN NEW.ended_at IS NOT NULL BEGIN DELETE FROM live_checkpoints "
                        "WHERE event_id=NEW.id; END"
                    )
                self._conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                self._conn.commit()
            except sqlite3.Error as exc:
                self._conn.rollback()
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
            try:
                self.flush_health()
            finally:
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
    @staticmethod
    def _camera_fields(camera):
        # Map only legacy built-in labels, without renaming a user's device in the database.
        kind = source_kind(camera.get("source"))
        if kind == "demo":
            if camera.get("name") == "演示灶台":
                camera["name"] = "仿真灶台"
            if camera.get("location") == "演示位置":
                camera["location"] = "仿真环境"
            if camera.get("kitchen") == "demo":
                camera["kitchen"] = "仿真厨房"
        elif kind == "video" and camera.get("kitchen") == "答辩回放":
            camera["kitchen"] = "本地录像"
        camera["zone_stove"] = json.loads(camera["zone_stove"] or "[]")
        camera["zone_work"] = json.loads(camera["zone_work"] or "[]")
        camera["enabled"] = bool(camera["enabled"])
        return camera

    def list_cameras(self) -> list[dict[str, Any]]:
        cameras = self.query("SELECT * FROM cameras ORDER BY id")
        return [self._camera_fields(camera) for camera in cameras]

    def get_camera(self, camera_id: int) -> dict[str, Any] | None:
        row = self.query_one("SELECT * FROM cameras WHERE id=?", (camera_id,))
        return self._camera_fields(row) if row else None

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
            previous = conn.execute("SELECT * FROM cameras WHERE id=?", (camera_id,)).fetchone()
            if previous and (changes.get("enabled") == 0 or any(
                    key in changes and changes[key] != previous[key] for key in ("source", "zone_stove", "zone_work"))):
                self._forget_camera(conn, camera_id)
            conn.execute(f"UPDATE cameras SET {assignments} WHERE id=?", (*changes.values(), camera_id))

    def delete_camera(self, camera_id: int) -> None:
        with self.transaction() as conn:
            self._forget_camera(conn, camera_id)
            conn.execute("DELETE FROM cameras WHERE id=?", (camera_id,))

    @staticmethod
    def _forget_camera(conn, camera_id):
        # A replacement source or a different work area cannot inherit the old observation.
        key = str(camera_id)
        conn.execute("UPDATE events SET ended_at=?,end_reason='camera_changed' WHERE camera_id=? "
                     "AND source_kind='live' AND ended_at IS NULL", (iso(), key))
        conn.execute("DELETE FROM live_checkpoints WHERE camera_id=?", (key,))

    def clear_live_checkpoint(self, camera_id: str) -> None:
        self.execute("DELETE FROM live_checkpoints WHERE camera_id=?", (camera_id,))

    def active_event_ids(self, camera_id: str) -> list[int]:
        rows = self.query("SELECT id FROM events WHERE camera_id=? AND ended_at IS NULL", (camera_id,))
        return [row["id"] for row in rows]

    def save_live(self, camera_id, started, now, elapsed, event_id, last_notify, outage_since, warned):
        self.execute("INSERT OR REPLACE INTO live_checkpoints "
                     "(camera_id,started,saved,elapsed,event_id,last_notify,outage_since,warned) VALUES(?,?,?,?,?,?,?,?)",
                     (camera_id, started, now, elapsed, event_id, last_notify, outage_since, int(warned)))

    def live_checkpoint(self, camera_id: str):
        return self.query_one(
            "SELECT p.*, e.current_level, e.observed_seconds FROM live_checkpoints p "
            "LEFT JOIN events e ON p.event_id=e.id WHERE p.camera_id=? AND "
            "(p.event_id IS NULL OR (e.ended_at IS NULL AND e.source_kind='live' AND e.camera_id=p.camera_id))",
            (camera_id,))

    def prepare_restart(self, reason: str) -> None:
        """Keep one recoverable live incident per enabled camera, never resume file/demo time."""
        now = utc_now()
        with self.transaction() as conn:
            enabled = {str(c["id"]) for c in conn.execute("SELECT id,source FROM cameras WHERE enabled=1")
                       if source_kind(c["source"]) == "live"}
            for row in conn.execute("SELECT camera_id FROM live_checkpoints").fetchall():
                if row["camera_id"] not in enabled:
                    conn.execute("DELETE FROM live_checkpoints WHERE camera_id=?", (row["camera_id"],))
            kept = set()
            for row in conn.execute("SELECT * FROM events WHERE ended_at IS NULL ORDER BY id DESC").fetchall():
                key = row["camera_id"]
                keep = (key in enabled and key not in kept and row["source_kind"] == "live"
                        and row["observed_seconds"] is not None)
                if keep:
                    kept.add(key)
                    # Older databases, or an exit between event creation and checkpoint.
                    saved = conn.execute("SELECT event_id FROM live_checkpoints WHERE camera_id=?", (key,)).fetchone()
                    if not saved or saved["event_id"] != row["id"]:
                        started = parse_iso(row["started_at"]) or now
                        conn.execute("INSERT OR REPLACE INTO live_checkpoints "
                                     "(camera_id,started,saved,elapsed,event_id,last_notify) VALUES(?,?,?,?,?,?)",
                                     (key, started.timestamp(), now.timestamp(), row["observed_seconds"],
                                      row["id"], now.timestamp()))
                    detail = "监测中断，保留已观测时长和预警等级，等待恢复画面"
                else:
                    conn.execute("UPDATE events SET ended_at=?, end_reason=? WHERE id=?", (iso(now), reason, row["id"]))
                    detail = "监测中断，未确认风险解除"
                conn.execute("INSERT INTO event_actions(event_id,ts,action,user_id,detail) VALUES(?,?,'restart','',?)",
                             (row["id"], iso(now), detail))
            conn.execute("UPDATE live_checkpoints SET outage_since=saved WHERE outage_since IS NULL")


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
        source_kind: str = "unknown",
        camera_name: str | None = None,
        observed_seconds: float | None = None,
        triggered_at: str | None = None,
        level: str = "notice",
        confidence: float | None = None,
    ) -> int:
        if level not in LEVELS:
            raise StorageError("预警等级无效")
        with self.transaction() as conn:
            cursor = conn.execute(
                "INSERT INTO events(camera_id, started_at, current_level, peak_level, rule_version,"
                " model_version, zone_version, snapshot_path, source_kind, camera_name, observed_seconds,"
                " triggered_at, peak_flame_confidence) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (camera_id, stamp(started_at), level, level, rule_version, model_version, zone_version,
                 snapshot_path, source_kind, camera_name, observed_seconds, stamp(triggered_at), confidence),
            )
            return int(cursor.lastrowid)

    def mark_event_triggered(self, event_id: int, *, triggered_at: str, level: str, confidence: float | None) -> None:
        self.execute(
            "UPDATE events SET triggered_at=?, current_level=?, peak_level=?,"
            " peak_flame_confidence=COALESCE(?, peak_flame_confidence) WHERE id=?",
            (stamp(triggered_at), level, level, confidence, event_id),
        )

    def escalate_event(self, event_id: int, *, level: str, confidence: float | None = None) -> None:
        if level not in LEVELS:
            raise StorageError("预警等级无效")
        self.execute(
            "UPDATE events SET current_level=?, peak_level=CASE WHEN peak_level='emergency' "
            "OR (peak_level='warning' AND ?='notice') THEN peak_level ELSE ? END, "
            "peak_flame_confidence=CASE WHEN peak_flame_confidence IS NULL OR peak_flame_confidence<? "
            "THEN ? ELSE peak_flame_confidence END WHERE id=? AND ended_at IS NULL",
            (level, level, level, confidence, confidence, event_id),
        )

    def bump_repeat(self, event_id: int) -> None:
        self.execute("UPDATE events SET repeat_count=repeat_count+1 WHERE id=?", (event_id,))

    def checkpoint_event(self, event_id: int, elapsed: float) -> None:
        self.execute(
            "UPDATE events SET observed_seconds=? WHERE id=? AND ended_at IS NULL "
            "AND (observed_seconds IS NULL OR observed_seconds<?)", (elapsed, event_id, elapsed)
        )

    def close_event(self, event_id: int, *, ended_at: str, end_reason: str,
                    observed_seconds: float | None = None, action: str = "", user: str = "", detail: str = "") -> None:
        """Record the final risk clock and the reason exactly once, in one transaction."""
        with self.transaction() as conn:
            updated = conn.execute(
                "UPDATE events SET ended_at=?, end_reason=?, observed_seconds=COALESCE(?,observed_seconds) "
                "WHERE id=? AND ended_at IS NULL", (stamp(ended_at), end_reason, observed_seconds, event_id)
            )
            if updated.rowcount and action:
                conn.execute("INSERT INTO event_actions(event_id,ts,action,user_id,detail) VALUES(?,?,?,?,?)",
                             (event_id, stamp(ended_at), action, user, detail))

    def close_orphan_events(self, reason: str = "restart") -> int:
        now = iso()
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO event_actions(event_id,ts,action,user_id,detail) "
                "SELECT id,?,'restart','','监测中断，未确认风险解除' FROM events WHERE ended_at IS NULL",
                (now,),
            )
            cursor = conn.execute(
                "UPDATE events SET ended_at=?, end_reason=? WHERE ended_at IS NULL", (now, reason)
            )
            return cursor.rowcount

    def ack_event(
        self,
        event_id: int,
        *,
        user: str,
        note: str = "",
        quiet_seconds: float = 0,
    ) -> dict[str, Any] | None:
        """Record an acknowledgement; returns the updated event row."""
        now = utc_now()
        quiet_until = iso(now + timedelta(seconds=quiet_seconds)) if quiet_seconds > 0 else None
        with self.transaction() as conn:
            updated = conn.execute(
                "UPDATE events SET acked_at=?, acked_by=?, ack_note=?, quiet_until=? WHERE id=? AND acked_at IS NULL",
                (iso(now), user, note, quiet_until, event_id),
            )
            if not updated.rowcount:
                existing = self.get_event(event_id)
                if existing is None:
                    raise StorageError(f"事件不存在：{event_id}")
                return existing
            conn.execute(
                "INSERT INTO event_actions(event_id, ts, action, user_id, detail) VALUES(?,?,?,?,?)",
                (event_id, iso(now), "ack", user, note),
            )
            conn.execute("INSERT INTO system_logs(ts, level, kind, detail) VALUES(?,?,?,?)",
                         (iso(now), "info", "ack", f"用户 {user} 确认记录 {event_id}"))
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
        source_kind: str | None = None,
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
        if source_kind is not None:
            if source_kind not in EVENT_SOURCES:
                raise StorageError("未知事件来源")
            clauses.append("source_kind=?")
            params.append(source_kind)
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
        source_kind: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        where, params = self._event_filters(start=start, end=end, level=level, camera_id=camera_id, acked=acked, source_kind=source_kind)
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
        source_kind: str | None = None,
    ) -> int:
        where, params = self._event_filters(start=start, end=end, level=level, camera_id=camera_id, acked=acked, source_kind=source_kind)
        row = self.query_one(f"SELECT COUNT(*) AS n FROM events {where}", tuple(params))
        return int(row["n"]) if row else 0

    def all_events_in_range(self, *, start: str | None = None, end: str | None = None, **filters: Any) -> list[dict[str, Any]]:
        where, params = self._event_filters(start=start, end=end, **filters)
        return self.query(f"SELECT * FROM events {where} ORDER BY started_at ASC", tuple(params))

    def summarize_events(self, *, start: str | None = None, end: str | None = None, bucket: str = "day", source_kind: str | None = None) -> dict[str, Any]:
        """Aggregate events per time bucket; durations and ack rates are computed here."""
        if bucket not in {"day", "week", "month"}:
            raise StorageError("bucket 只能是 day/week/month")
        events = self.all_events_in_range(start=start, end=end, source_kind=source_kind)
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

        totals = {"events": 0, "notice": 0, "warning": 0, "emergency": 0, "acked": 0}
        cameras = {}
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
            camera = cameras.setdefault(str(event["camera_id"]), {"name": "", "count": 0})
            camera["count"] += 1
            camera["name"] = event.get("camera_name") or camera["name"]
            seconds = duration_seconds(event) if event.get("ended_at") else None
            for row in (bucket_row, totals):
                if seconds is not None:
                    row["duration_sum"] = row.get("duration_sum", 0) + seconds
                    row["duration_count"] = row.get("duration_count", 0) + 1
                    if event.get("observed_seconds") is None:
                        row["estimated"] = row.get("estimated", 0) + 1
                row["events"] += 1
                row[level] += 1
                row["acked"] += acked

        ordered = [buckets[key] for key in sorted(buckets)]
        hours = max((finish - begin).total_seconds() / 3600.0, 1e-9)
        totals["events_per_hour"] = round(totals["events"] / hours, 3)
        for row in [totals, *ordered]:
            count = row.setdefault("duration_count", 0)
            row.setdefault("estimated", 0)
            row["avg_duration_seconds"] = round(row.pop("duration_sum") / count, 1) if count else None
            row["ack_rate"] = round(row["acked"] / row["events"], 4) if row["events"] else None
        return {
            "bucket": bucket,
            "start": iso(begin),
            "end": iso(finish),
            "buckets": ordered,
            "cameras": cameras,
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
        self.set_settings({key: value})

    def set_settings(self, values: dict[str, Any]) -> None:
        """Commit related settings (especially a threshold triple) together."""
        stamp = iso()
        with self.transaction() as conn:
            conn.executemany(
                "INSERT INTO settings(key, value, updated_at) VALUES(?,?,?)"
                " ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                [(k, json.dumps(v, ensure_ascii=False), stamp) for k, v in values.items()],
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
    def _flush_health(self, item: dict[str, Any]) -> None:
        if item["pending"]:
            self.execute("UPDATE camera_health SET occurrences=occurrences+?, last_seen=?, detail=? WHERE id=?",
                         (item["pending"], iso(item["last"]), item["detail"], item["id"]))
            item.update(pending=0, written=item["last"])

    def flush_health(self, camera_id: str | None = None) -> None:
        """End an observation run on shutdown, even if the next input has the same id."""
        with self._lock:
            for key in list(self._health):
                if camera_id is None or key == str(camera_id):
                    self._flush_health(self._health[key])
                    del self._health[key]

    def record_health(self, camera_id: str, kind: str, detail: str = "", *,
                      retention_days: int = 30) -> None:
        with self._lock:
            now = utc_now()
            key = str(camera_id)
            item = self._health.get(key)
            if item and item["kind"] == kind and 0 <= (now - item["last"]).total_seconds() <= HEALTH_GAP:
                item.update(last=now, pending=item["pending"] + 1, detail=detail)
                if (now - item["written"]).total_seconds() >= HEALTH_FLUSH:
                    self._flush_health(item)
            else:
                if item:
                    self._flush_health(item)
                cursor = self.execute(
                    "INSERT INTO camera_health(camera_id,ts,kind,detail,last_seen) VALUES(?,?,?,?,?)",
                    (key, iso(now), kind, detail, iso(now)),
                )
                self._health[key] = dict(id=cursor.lastrowid, kind=kind, last=now, written=now,
                                         pending=0, detail=detail)
            if now.timestamp() >= self._next_prune:
                removed = self.prune_health(retention_days, limit=1000)
                self._next_prune = now.timestamp() + (60 if removed == 1000 else 3600)

    def prune_health(self, days: int, *, limit: int = -1) -> int:
        cutoff = iso(utc_now() - timedelta(days=max(1, days)))
        return self.execute(
            "DELETE FROM camera_health WHERE id IN (SELECT id FROM camera_health "
            "WHERE COALESCE(last_seen,ts)<? LIMIT ?)", (cutoff, limit)
        ).rowcount

    def health_logs(self, *, camera_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        if camera_id:
            return self.query(
                "SELECT * FROM camera_health WHERE camera_id=? ORDER BY COALESCE(last_seen,ts) DESC, id DESC LIMIT ?", (camera_id, limit)
            )
        return self.query("SELECT * FROM camera_health ORDER BY COALESCE(last_seen,ts) DESC, id DESC LIMIT ?", (limit,))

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
