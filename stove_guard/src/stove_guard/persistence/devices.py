from __future__ import annotations

import json
import sqlite3
from typing import Any, Sequence

from ..source_kind import source_kind
from .base import Database, StorageError
from ..timestamps import iso, parse_iso, utc_now


class Devices(Database):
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

    def pending_live(self) -> list[dict[str, Any]]:
        return self.query(
            "SELECT p.camera_id,p.elapsed,p.event_id,e.current_level FROM live_checkpoints p "
            "LEFT JOIN events e ON e.id=p.event_id"
        )
