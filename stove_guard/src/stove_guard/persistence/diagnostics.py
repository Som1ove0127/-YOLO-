from __future__ import annotations

from datetime import timedelta
from typing import Any

from .base import Database, HEALTH_FLUSH, HEALTH_GAP
from ..timestamps import iso, utc_now


class Diagnostics(Database):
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
