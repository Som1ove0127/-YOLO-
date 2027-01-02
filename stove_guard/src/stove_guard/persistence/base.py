"""SQLite persistence for users, cameras, events, notifications and settings.

One connection guarded by a re-entrant lock is enough for this single-machine
prototype and keeps every write transactional.  All timestamps are stored as
ISO-8601 strings in UTC so they sort correctly inside SQLite.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
import threading
from typing import Any, Iterable, Iterator, Sequence

from ..source_kind import source_kind

SCHEMA_VERSION = 5
EVENT_SOURCES = {"live": "实时摄像头", "video": "本地视频", "demo": "场景仿真", "unknown": "来源待核实"}
HEALTH_GAP = 45
HEALTH_FLUSH = 15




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


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


def _rows_to_dicts(rows: Iterable[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(row) for row in rows]


class Database:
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
        self._lock = threading.RLock()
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
