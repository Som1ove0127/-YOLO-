from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from ..event_reporting import duration_seconds
from .base import Database, EVENT_SOURCES, LEVELS, StorageError
from ..timestamps import iso, parse_iso, stamp, utc_now


class Events(Database):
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
        hourly = [0] * 24
        for event in events:
            started = parse_iso(event["started_at"])
            if started is None:
                continue
            if started.astimezone() < begin.astimezone() or started.astimezone() > finish.astimezone():
                continue
            hourly[started.astimezone().hour] += 1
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
            "hourly": hourly,
            "cameras": cameras,
            "totals": totals,
        }

    def active_events(self) -> list[dict[str, Any]]:
        return self.query("SELECT * FROM events WHERE ended_at IS NULL ORDER BY id DESC")

    def active_alerts(self) -> list[dict[str, Any]]:
        """Limit the API response to the public summary fields."""
        return self.query(
            "SELECT id, camera_id, source_kind, started_at, current_level, peak_level, acked_at, "
            "quiet_until, exempt_until, repeat_count, observed_seconds FROM events WHERE ended_at IS NULL"
        )

    def historical_cameras(self) -> list[dict[str, Any]]:
        return self.query(
            "SELECT camera_id, camera_name FROM events WHERE id IN "
            "(SELECT MAX(id) FROM events GROUP BY camera_id)"
        )

    def has_active_live_event(self) -> bool:
        return self.query_one(
            "SELECT id FROM events WHERE ended_at IS NULL AND source_kind='live' LIMIT 1"
        ) is not None

    def archive_simulation(self, records: list[dict[str, Any]]) -> list[int]:
        """Save a complete scripted timeline atomically. Wall time is submission time."""
        now = iso()
        ids = []
        with self.transaction() as connection:
            for row in records:
                acked = row["acked_by"] is not None
                cursor = connection.execute(
                    "INSERT INTO events(camera_id,camera_name,source_kind,model_version,rule_version,"
                    "started_at,triggered_at,ended_at,observed_seconds,end_reason,peak_level,current_level,"
                    "acked_by,acked_at,ack_note) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("simulation-3d", "三维仿真灶台", "demo", "synthetic", "interactive-3d-v1",
                     now, now, now, row["duration"], row["reason"], row["level"], row["level"],
                     row["acked_by"], now if acked else None, "仿真中已确认" if acked else ""),
                )
                ids.append(cursor.lastrowid)
                connection.executemany(
                    "INSERT INTO event_actions(event_id,ts,action,user_id,detail) VALUES(?,?,?,?,?)",
                    [(ids[-1], now, kind, user, detail) for kind, user, detail in row["actions"]],
                )
        return ids
