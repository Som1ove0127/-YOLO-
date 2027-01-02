"""Authenticated state and latest-frame endpoints."""
from __future__ import annotations

import hashlib
import time

from ..notifier import suppression_reason
from ..runtime import SIMULATION_LIMITS
from ..storage import EVENT_SOURCES, source_kind
from .http import HTTPError, Request, Response


def register_live_api(router, site, render):
    def api_state(req: Request) -> Response:
        status = site.service.status()
        cameras = list(status["cameras"])
        known = {str(item.get("camera_id")) for item in cameras}
        rows = site.storage.list_cameras()
        kinds = {str(row["id"]): source_kind(row.get("source")) for row in rows}
        cameras = [
            dict(item, source_kind=kinds.get(str(item.get("camera_id")), "unknown"))
            for item in cameras
        ]
        pending = {r["camera_id"]: r for r in site.storage.query(
            "SELECT p.camera_id,p.elapsed,p.event_id,e.current_level FROM live_checkpoints p "
            "LEFT JOIN events e ON e.id=p.event_id")}
        for row in rows:
            if str(row["id"]) in known:
                continue
            cameras.append(
                {
                    "camera_id": str(row["id"]),
                    "source_kind": kinds[str(row["id"])],
                    "thresholds": site.service.monitor_limits(row["source"]).as_dict(),
                    "name": row.get("name"),
                    "running": False,
                    "state": "init",
                    "state_label": "未启动",
                    "level": "none",
                    "elapsed_seconds": 0.0,
                    "flame": False,
                    "person": False,
                    "alert_active": False,
                    "event_id": None,
                    "error": "等待监测服务启动" if row.get("enabled") else "设备已停用",
                }
            )
            saved = pending.get(str(row["id"]))
            if saved and kinds[str(row["id"])] == "live" and row["enabled"]:
                cameras[-1].update(state="fault", state_label="监测中断", recovery_pending=True,
                                   level=saved["current_level"] or "none", elapsed_seconds=saved["elapsed"],
                                   event_id=saved["event_id"], alert_active=bool(saved["event_id"]),
                                   flame=None, person=None, fault_detail="上次监测中断，请检查现场并重新启动监测")
        active = site.storage.query("SELECT id, camera_id, source_kind, started_at, current_level, peak_level, acked_at, "
                                    "quiet_until, exempt_until, repeat_count, observed_seconds FROM events WHERE ended_at IS NULL")
        for event in active:
            event["source_label"] = EVENT_SOURCES[event["source_kind"]]
            event["suppression_reason"] = suppression_reason(event, time.time())
        recent = site.storage.list_events(limit=5)
        configured = site.service.settings
        limit_keys = ("notice_seconds", "warning_seconds", "emergency_seconds")
        return Response.json(
            {
                "cameras": cameras,
                "simulation_thresholds": SIMULATION_LIMITS.as_dict(),
                "configured_thresholds": {key: configured[key] for key in limit_keys},
                "replay_thresholds": {key: status["replay_settings"][key] for key in limit_keys},
                "active_events": active,
                "recent_events": [
                    {
                        "id": row["id"],
                        "camera_id": row["camera_id"],
                        "started_at": row["started_at"],
                        "source_kind": row["source_kind"],
                        "peak_level": row["peak_level"],
                        "acked_at": row.get("acked_at"),
                    }
                    for row in recent
                ],
                "server_time": status["server_time"],
                "sound_volume": site.service.settings.get("sound_volume", 60),
                "preview_fps": configured.get("preview_fps", 5),
                "replay_preview_fps": status["replay_settings"].get("preview_fps", 5),
                "monitor": status.get("monitor", {"state": "stopped", "enabled": False}),
            }
        )

    def api_frame(req: Request, camera_id: str) -> Response:
        data, captured_at = site.service.live_preview(str(camera_id))
        if not data:
            raise HTTPError(404, "暂无画面")
        etag = '"' + hashlib.sha256(data).hexdigest() + '"'
        matches = [value.strip().removeprefix("W/") for value in req.headers.get("If-None-Match", "").split(",")]
        unchanged = etag in matches or "*" in matches
        response = Response.file(b"" if unchanged else data, "image/jpeg", status=304 if unchanged else 200)
        response.headers.extend([
            ("ETag", etag),
            ("X-Frame-Timestamp", f"{captured_at:.6f}"),
            ("X-Frame-Age", f"{max(0.0, time.time() - captured_at):.3f}"),
        ])
        if unchanged:
            response.headers.append(("Content-Length", str(len(data))))
        return response

    router.add("GET", "/api/state", api_state)
    router.add("GET", r"/api/frame/(?P<camera_id>[0-9a-zA-Z_-]+)", api_frame)
