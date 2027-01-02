from __future__ import annotations

import json
from typing import Any

from .base import CHANNELS, Database, LEVELS, StorageError
from ..timestamps import iso


class Preferences(Database):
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

    def delete_setting(self, key: str) -> None:
        self.execute("DELETE FROM settings WHERE key=?", (key,))

    def get_target(self, target_id: int) -> dict[str, Any] | None:
        return self.query_one("SELECT * FROM notification_targets WHERE id=?", (target_id,))

    def test_deliveries(self) -> list[dict[str, Any]]:
        return self.query("SELECT * FROM notification_deliveries WHERE event_id < 0 ORDER BY id DESC LIMIT 10")

    def failed_deliveries(self, start: str, end: str, source: str | None) -> list[dict[str, Any]]:
        return self.query(
            "SELECT d.* FROM notification_deliveries d JOIN events e ON e.id=d.event_id "
            "WHERE e.started_at BETWEEN ? AND ? AND (? IS NULL OR e.source_kind=?) "
            "AND d.status='failed' ORDER BY d.id DESC LIMIT 10", (start, end, source, source)
        )
