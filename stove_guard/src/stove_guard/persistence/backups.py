"""Managed local SQLite snapshots. Media stay in the original workspace."""
from contextlib import closing
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile

from .base import SCHEMA_VERSION
from ..settings import SETTING_DEFAULTS, validate_settings, thresholds_for

NAME = re.compile(r"(manual|before)-([0-9]{8}-[0-9]{12})-([a-f0-9]{64})\.sqlite3")


def directory(storage):
    return storage.path.parent / "backups"


def snapshots(storage):
    folder = directory(storage)
    if not folder.is_dir() or folder.resolve() != storage.path.parent.resolve() / "backups":
        return []
    items = []
    for path in folder.glob("*.sqlite3"):
        match = NAME.fullmatch(path.name)
        if match and path.is_file() and not path.is_symlink():
            kind = "手动备份" if match[1] == "manual" else "恢复前留档"
            stamp = match[2]
            items.append((stamp, path.name, f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]} "
                          f"{stamp[9:11]}:{stamp[11:13]}:{stamp[13:15]} · {kind} · "
                          f"{path.stat().st_size/1048576:.2f} MB · {match[3][:6]}"))
    return sorted(items, reverse=True)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def idle(conn):
    if (conn.execute("SELECT 1 FROM events WHERE ended_at IS NULL LIMIT 1").fetchone()
            or conn.execute("SELECT 1 FROM live_checkpoints LIMIT 1").fetchone()):
        raise ValueError("仍有在途事件或未结束的离人计时，请先核查现场并结束观察。")


def validate(conn):
    if conn.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
        raise ValueError("数据库版本不一致，已取消操作。")
    if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok" or conn.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("数据库完整性检查失败。")
    if not conn.execute("SELECT 1 FROM users WHERE role='admin' AND disabled=0 LIMIT 1").fetchone():
        raise ValueError("备份缺少可用的管理员账号。")
    if conn.execute("SELECT 1 FROM sessions LIMIT 1").fetchone():
        raise ValueError("备份含有登录会话，已取消恢复。")
    settings = dict(SETTING_DEFAULTS)
    for key, value in conn.execute("SELECT key, value FROM settings"):
        if key in settings:
            try:
                settings[key] = json.loads(value)
            except json.JSONDecodeError:
                settings[key] = value
    thresholds_for(validate_settings(settings))
    idle(conn)


def save(storage, conn, kind):
    folder = directory(storage)
    folder.mkdir(exist_ok=True, mode=0o700)
    if folder.resolve() != storage.path.parent.resolve() / "backups":
        raise ValueError("备份目录必须在本机工作目录内。")
    required = conn.execute("PRAGMA page_count").fetchone()[0] * conn.execute("PRAGMA page_size").fetchone()[0]
    if shutil.disk_usage(folder).free < required * 2 + 16 * 1024**2:
        raise ValueError("空间不足，请先为备份和事务日志释放磁盘空间。")
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        path = Path(temp) / "snapshot.db"
        with closing(sqlite3.connect(path)) as copy:
            conn.backup(copy)
            copy.execute("PRAGMA journal_mode=DELETE")
            copy.execute("PRAGMA secure_delete=ON")
            copy.execute("DELETE FROM sessions")
            copy.commit()
            validate(copy)
        name = f"{kind}-{datetime.now():%Y%m%d-%H%M%S%f}-{digest(path)}.sqlite3"
        path.rename(folder / name)
    return name


def maintain(storage, selected=None):
    """Caller serializes HTTP and stops all workers. SQLite commits the restore atomically."""
    storage.flush_health()
    with storage.transaction() as live:
        idle(live)
        if selected is None:
            return save(storage, live, "manual")
        if selected not in {item[1] for item in snapshots(storage)}:
            raise ValueError("未找到本机登记的备份。")
        path = directory(storage) / selected
        if digest(path) != NAME.fullmatch(selected)[3]:
            raise ValueError("备份校验失败，原数据库未修改。")
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as source:
            validate(source)
            schema = "SELECT type,name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY type,name"
            if list(map(tuple, source.execute(schema))) != list(map(tuple, live.execute(schema))):
                raise ValueError("备份结构与当前数据库不一致。")
            safety = save(storage, live, "before")
            source.backup(live)
            return safety
