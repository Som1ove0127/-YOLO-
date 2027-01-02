"""端到端 HTTP 测试：真实启动 WSGI 服务，用 http.client 走登录、CSRF、导出与截图。"""

import hashlib
import base64
import io
import http.client
import json
import threading
import urllib.parse
from pathlib import Path

import pytest

from stove_guard.auth import AuthService
from stove_guard.notifier import Notifier
from stove_guard.service import MonitorService
from stove_guard.service import CameraRuntime
from stove_guard.storage import Storage, utc_now
from stove_guard.web import create_app
from stove_guard.web import routes as web_routes
from stove_guard.web.http import serve

STOVE_ZONE = [[0.20, 0.55], [0.80, 0.55], [0.86, 0.95], [0.14, 0.95]]
WORK_ZONE = [[0.05, 0.30], [0.95, 0.30], [0.98, 1.0], [0.02, 1.0]]


class Result:
    def __init__(self, status: int, headers: dict[str, str], body: bytes) -> None:
        self.status = status
        self.headers = headers
        self.body = body

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", "replace")

    def json(self) -> dict:
        return json.loads(self.body.decode("utf-8"))


class Client:
    """Minimal cookie-aware HTTP client so redirects are visible to assertions."""

    def __init__(self, port: int) -> None:
        self.port = port
        self.cookie = ""

    @property
    def session_token(self) -> str:
        prefix = "sg_session="
        if not self.cookie.startswith(prefix):
            return ""
        return self.cookie[len(prefix):]

    @property
    def csrf(self) -> str:
        return hashlib.sha256(self.session_token.encode()).hexdigest()[:24]

    def request(
        self,
        method: str,
        path: str,
        *,
        form: dict | None = None,
        payload: dict | None = None,
        headers: dict | None = None,
        raw: bytes | None = None,
    ) -> Result:
        body = raw
        merged = dict(headers or {})
        if form is not None:
            body = urllib.parse.urlencode(form).encode()
            merged["Content-Type"] = "application/x-www-form-urlencoded"
        elif payload is not None:
            body = json.dumps(payload).encode()
            merged["Content-Type"] = "application/json"
        if self.cookie:
            merged["Cookie"] = self.cookie
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            connection.request(method, path, body=body, headers=merged)
            response = connection.getresponse()
            data = response.read()
            header_map = {key.lower(): value for key, value in response.getheaders()}
            cookie = response.getheader("Set-Cookie")
        finally:
            connection.close()
        if cookie and cookie.startswith("sg_session="):
            self.cookie = cookie.split(";", 1)[0]
        return Result(response.status, header_map, data)

    def get(self, path: str, **kwargs) -> Result:
        return self.request("GET", path, **kwargs)

    def post(self, path: str, **kwargs) -> Result:
        return self.request("POST", path, **kwargs)

    def login(self, username: str, password: str) -> Result:
        return self.post("/login", form={"username": username, "password": password})


@pytest.fixture()
def site(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    storage = Storage(tmp_path / "web.db")
    auth = AuthService(storage)
    auth.create_user(
        username="admin",
        password="Admin12345",
        role="admin",
        display_name="管理员",
        must_change_password=False,
    )
    auth.create_user(
        username="viewer",
        password="Viewer12345",
        role="user",
        display_name="值班员",
        must_change_password=False,
    )
    storage.add_camera(
        name="厨房 1",
        source="synthetic:6",
        kitchen="一楼",
        location="灶台正上方",
        zone_stove=STOVE_ZONE,
        zone_work=WORK_ZONE,
    )
    notifier = Notifier(storage, sound=False)
    service = MonitorService(storage, notifier, root, sound=False)
    app = create_app(storage=storage, service=service, notifier=notifier, auth=auth, root=root)
    server = serve(app, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, name="test-web", daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        yield {"client": Client(port), "storage": storage, "service": service, "root": root}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        service.stop()
        storage.close()


def _open_event(storage: Storage, camera_id: str = "1", level: str = "warning") -> int:
    event_id = storage.open_event(
        camera_id=camera_id,
        started_at=utc_now(),
        rule_version="rules-test",
        model_version="sim-test",
        zone_version="zones-test",
    )
    storage.mark_event_triggered(event_id, triggered_at=utc_now(), level=level, confidence=0.81)
    return event_id


def test_anonymous_requests_are_redirected_to_login(site):
    client = site["client"]
    page = client.get("/")
    assert page.status == 303
    assert page.headers["location"].startswith("/login")

    api = client.get("/api/state")
    assert api.status == 401, "未登录时 API 也不能泄露画面与状态"

    css = client.get("/static/app.css")
    assert css.status == 200
    assert "text/css" in css.headers["content-type"]

    health = client.get("/healthz")
    assert health.status == 200
    assert health.body.strip() == b"ok"


def test_defense_page_permissions_and_csrf(site):
    client = site["client"]
    assert client.get("/defense").status == 303
    client.login("viewer", "Viewer12345")
    assert client.get("/defense").status == 200
    assert 'id="video-import-form"' not in client.get("/defense").text
    for path in ("/defense/start", "/defense/stop", "/api/videos/import"):
        assert client.post(path, form={"csrf": client.csrf}).status == 403
    client.login("admin", "Admin12345")
    assert 'id="video-import-form"' in client.get("/defense").text
    assert client.post("/defense/start", form={"camera": "1", "profile": "demo"}).status == 403
    invalid = client.post("/defense/start", form={"csrf": client.csrf, "camera": "999", "profile": "demo"})
    assert invalid.status == 303 and "err=" in invalid.headers["location"]


def test_video_import_validates_decode_and_does_not_autostart(site, tmp_path):
    from test_video_replay import make_video
    client = site["client"]
    client.login("admin", "Admin12345")
    headers = {"Content-Type": "application/octet-stream", "X-Csrf": client.csrf, "X-Video-Name": "clip.avi"}
    assert client.post("/api/videos/import", raw=b"invalid", headers=headers).status == 400
    payload = make_video(tmp_path / "clip.avi")
    response = client.post("/api/videos/import", raw=payload, headers=headers)
    assert response.status == 200
    camera_id = response.json()["camera_id"]
    assert response.json()["video"]["duration_seconds"] == 2
    camera = site["storage"].get_camera(camera_id)
    assert not camera["enabled"]
    assert camera["source"].startswith("fileonce:")
    assert site["service"].status()["monitor"]["state"] == "stopped"
    repeated = client.post("/api/videos/import", raw=payload, headers=headers)
    assert repeated.json()["camera_id"] == camera_id


def test_defense_replay_isolates_sources_and_never_saves_compressed_thresholds(site, monkeypatch):
    service, storage = site["service"], site["storage"]
    original = service.settings.copy()
    storage.add_camera(name="不要打开的 USB", source="0")
    opened = []
    monkeypatch.setattr(service, "_start_runtime", lambda runtime: opened.append(runtime.camera_id))
    service.start_replay(1, compressed=True, user="admin")
    assert opened == ["1"]
    assert service.status()["settings"]["notice_seconds"] == 8
    assert service.status()["settings"]["preview_fps"] == 15
    assert service.status()["settings"]["inference_fps"] == 15
    assert service.settings == original
    service.update_settings({"sound_volume": 30})
    assert service._runtimes["1"].machine.thresholds.notice_seconds == 8
    assert "replay-8-16-24" in service._runtimes["1"].recorder.policy.rule_version
    service.pause("admin")
    assert service.status()["settings"]["notice_seconds"] == original["notice_seconds"]


def test_video_library_calibration_guard_and_removal_preserves_file(site, tmp_path, monkeypatch):
    from test_video_replay import make_video
    from stove_guard.web.defense_media import video_path
    client, service = site["client"], site["service"]
    client.login("admin", "Admin12345")
    imported = client.post("/api/videos/import", raw=make_video(tmp_path/"library.avi"), headers={"Content-Type":"application/octet-stream", "X-Csrf":client.csrf,"X-Video-Name":"library.avi"})
    cid = imported.json()["camera_id"]
    base = f"/defense/videos/{cid}"
    path = video_path(site["storage"].get_camera(cid))
    assert client.get(base+"/cover").status == 200
    assert client.get(base+"/cover?t=nan").status == 400
    response = client.post("/defense/start", form={"csrf":client.csrf,"camera":cid,"profile":"demo"})
    assert "err=" in response.headers["location"]
    form = {"csrf":client.csrf,"name":"新素材名称","zone_stove":json.dumps(STOVE_ZONE),"zone_work":json.dumps(WORK_ZONE)}
    assert client.post(base+"/save", form={**form,"csrf":"bad"}).status == 403
    assert client.post(base+"/save", form=form).status == 303
    row = site["storage"].get_camera(cid)
    assert row["name"] == "新素材名称" and row["zone_work"] == WORK_ZONE
    monkeypatch.setattr(service, "_start_runtime", lambda runtime: None)
    response = client.post("/defense/start", form={"csrf":client.csrf,"camera":cid,"profile":"demo","notice":1,"warning":2,"emergency":3})
    assert "err=" not in response.headers["location"]
    assert service.status()["settings"]["emergency_seconds"] == 3
    assert client.get("/api/state").json()["configured_thresholds"]["emergency_seconds"] == site["service"].settings["emergency_seconds"]
    assert client.get("/api/state").json()["replay_thresholds"] == {"notice_seconds":1,"warning_seconds":2,"emergency_seconds":3}
    assert service.settings["emergency_seconds"] == 240
    assert client.post("/defense/seek",form={"csrf":client.csrf,"seconds":1}).status == 303
    assert service._replay_start_seconds == 1
    assert not service._runtimes[str(cid)].replay_summary["processed_frames"]
    assert client.post(base+"/remove",form={"csrf":client.csrf}).status == 303
    assert site["storage"].get_camera(cid), "运行中的素材不能移出"
    service.pause()
    client.post(base+"/remove",form={"csrf":client.csrf})
    assert not site["storage"].get_camera(cid)
    assert path.is_file()


def test_video_controls_auth_and_custom_threshold_validation(site):
    client=site["client"]
    client.login("viewer", "Viewer12345")
    for path in ("/defense/control", "/defense/seek", "/defense/videos/1/save", "/defense/videos/1/remove"):
        assert client.post(path,form={"csrf":client.csrf}).status == 403
    client.login("admin", "Admin12345")
    assert client.post("/defense/control",form={"action":"pause"}).status == 403
    assert client.post("/defense/control",form={"csrf":client.csrf,"action":"pause"}).status == 400
    for n,w,e in ((0,2,3),(3,2,1),(1,1,1),("nan",2,3)):
        response=client.post("/defense/start",form={"csrf":client.csrf,"camera":1,"profile":"demo","notice":n,"warning":w,"emergency":e})
        assert "err=" in response.headers["location"]


@pytest.mark.parametrize("kind", ["file", "synthetic"])
def test_replay_timer_uses_media_time_and_summary_counts_valid_observations(site, monkeypatch, kind):
    import time
    from types import SimpleNamespace
    import numpy as np
    from stove_guard.sources import FramePacket, FrameSource
    from stove_guard.temporal import Observation

    class Clip(FrameSource):
        speed = 2
        paused = False
        ended = False
        index = 0

        def read(self):
            if self.index == 4:
                self.ended = True
                return None
            position = self.index * 2
            self.index += 1
            meta = {"source":kind}
            if kind == "file":
                meta["position_seconds"] = position
            else:
                meta.update(virtual_t=position, timeline_end=6)
            return FramePacket(np.zeros((20,20,3),dtype=np.uint8),1000+position,self.index,meta=meta)

    Clip.kind = kind

    service = site["service"]
    monkeypatch.setattr(service,"_start_runtime",lambda runtime: None)
    from stove_guard.state_machine import Thresholds
    service.start_replay(1, compressed=True, thresholds=Thresholds(2, 4, 6))
    runtime=service._runtimes["1"]
    runtime.temporal=SimpleNamespace(process=lambda packet,now: Observation(ts=now,valid=True,flame=True,person=False,pot=True))
    monkeypatch.setattr(service, "source_factory",lambda spec: Clip())
    monkeypatch.setattr(service.worker,"_encode",lambda *args: b"")
    monkeypatch.setattr(service.worker,"_maybe_write_health",lambda *args: None)
    service._worker(runtime)
    summary=runtime.latest["replay_summary"]
    assert summary["processed_frames"] == summary["valid_frames"] == 4
    assert summary["flame_frames"] == summary["pot_frames"] == 4
    assert summary["milestones"] == {"notice": 2, "warning": 4, "emergency": 6}
    if kind == "synthetic":
        assert runtime.latest["source_meta"]["timeline_end"] == 6
    assert runtime.latest["event_id"] is None
    assert len(summary["event_ids"]) == 1
    event = site["storage"].get_event(summary["event_ids"][0])
    assert event["observed_seconds"] == 6 and event["end_reason"] == "video_ended"
    assert summary["person_frames"] == 0
    assert summary["max_away_seconds"] == 6, "四次快速处理不能按处理耗时计时"


def test_eof_closes_event_with_explicit_reason_without_acknowledging_risk(site):
    from stove_guard.sources import FileSource
    service, storage = site["service"], site["storage"]
    runtime = service._create_runtime(storage.get_camera(1))
    event_id = _open_event(storage, level="emergency")
    runtime.recorder.event_id = event_id
    source = FileSource("test.mp4", fps=10, loop=False)
    source.ended = True
    service.worker._finish_video(runtime, source)
    event = storage.get_event(event_id)
    assert event["end_reason"] == "video_ended"
    assert event["peak_level"] == "emergency" and not event.get("acked_at")
    assert runtime.latest["playback_ended"]
    assert "不代表风险解除" in runtime.latest["reason"]


def test_selected_replay_eof_releases_source_and_allows_restart(site, monkeypatch):
    from stove_guard.sources import FrameSource

    class FinishedSource(FrameSource):
        kind = "file"
        ended = True
        closed = False

        def read(self):
            return None

        def close(self):
            self.closed = True

    source = FinishedSource()
    service = site["service"]
    monkeypatch.setattr(service, "source_factory", lambda spec: source)
    service.start_replay(1, compressed=True)
    runtime = service._runtimes["1"]
    runtime.thread.join(timeout=3)
    assert not runtime.is_running()
    assert source.closed and runtime.source is None
    assert runtime.temporal is None and runtime.detector is None
    assert runtime.latest["playback_ended"]
    assert service.status()["monitor"]["state"] == "stopped"
    monkeypatch.setattr(service, "_start_runtime", lambda runtime: None)
    service.start()
    assert service._replay_camera_id is None
    assert service._replay_thresholds is None


def test_login_session_and_dashboard(site):
    client = site["client"]
    bad = client.login("admin", "wrong-password")
    assert bad.status == 401
    assert "用户名或密码错误" in bad.text

    ok = client.login("admin", "Admin12345")
    assert ok.status == 303
    assert ok.headers["location"] == "/"
    assert client.cookie.startswith("sg_session=")
    assert "HttpOnly" in ok.headers.get("set-cookie", "")

    dashboard = client.get("/")
    assert dashboard.status == 200
    assert "总览" in dashboard.text
    assert "厨房 1" in dashboard.text

    state = client.get("/api/state")
    assert state.status == 200
    body = state.json()
    assert [camera["name"] for camera in body["cameras"]] == ["厨房 1"]
    assert body["cameras"][0]["camera_id"] == "1"


def test_post_without_csrf_is_rejected(site):
    client = site["client"]
    client.login("admin", "Admin12345")
    blocked = client.post("/logout", form={})
    assert blocked.status == 403
    allowed = client.post("/logout", form={"csrf": client.csrf})
    assert allowed.status == 303
    assert client.get("/").status == 303


def test_monitor_switch_requires_admin_and_csrf(site):
    client = site["client"]
    assert client.get("/monitor").status == 303
    client.login("viewer", "Viewer12345")
    assert client.get("/monitor").status == 200
    assert 'action="/monitor/start"' not in client.get("/monitor").text
    assert client.post("/monitor/start", form={"csrf": client.csrf}).status == 403
    assert client.post("/monitor/stop", form={"csrf": client.csrf}).status == 403
    client.login("admin", "Admin12345")
    assert client.post("/monitor/start", form={}).status == 403
    assert client.post("/monitor/stop", form={}).status == 403
    assert client.get("/monitor/start").status == 405
    assert client.get("/api/state").json()["monitor"]["state"] == "stopped"


def test_monitor_start_stop_releases_sources_and_can_restart(site):
    import time

    client, service, storage = site["client"], site["service"], site["storage"]
    client.login("admin", "Admin12345")
    assert not service._runtimes
    # Editing settings or enabled cameras during standby must not start them.
    service.update_settings({"imgsz": 320})
    service.reload_cameras()
    assert not service._runtimes
    assert client.post("/monitor/start", form={"csrf": client.csrf}).status == 303
    runtime = service._runtimes["1"]
    deadline = time.monotonic() + 5
    while not runtime.preview.get()[0] and time.monotonic() < deadline:
        time.sleep(.02)
    assert runtime.frames > 0 and runtime.is_running()
    assert client.get("/api/frame/1").status == 200
    assert client.post("/monitor/start", form={"csrf": client.csrf}).status == 303
    assert service._runtimes["1"] is runtime, "Repeated starts must not duplicate workers."
    event_id = _open_event(storage)
    assert client.post("/monitor/stop", form={"csrf": client.csrf}).status == 303
    assert not runtime.is_running() and runtime.source is None
    frames = runtime.frames
    time.sleep(.15)
    assert runtime.frames == frames
    assert not service._runtimes
    assert service.notifier._worker.is_alive(), "Pause must preserve notification delivery for restart."
    assert client.get("/api/state").json()["monitor"]["state"] == "stopped"
    assert client.get("/api/frame/1").status == 404
    event = storage.get_event(event_id)
    assert event["ended_at"] and event["end_reason"] == "monitor_stopped"
    assert not event["acked_at"]
    assert storage.event_actions(event_id)[-1]["action"] == "monitor_stop"
    service.reload_cameras(force=True)
    assert not service._runtimes
    assert client.post("/monitor/stop", form={"csrf": client.csrf}).status == 303
    assert client.post("/monitor/start", form={"csrf": client.csrf}).status == 303
    assert service._runtimes["1"] is not runtime
    assert service._runtimes["1"].is_running()


def test_slow_worker_stop_is_reported_and_blocks_duplicate_start(site, monkeypatch):
    service = site["service"]
    runtime = CameraRuntime("1", "慢视频源", {})
    runtime.thread = type("SlowThread", (), {"is_alive": lambda self: True})()
    service._runtimes["1"] = runtime
    monkeypatch.setattr(service, "_stop_runtime", lambda worker: worker.stop.set())
    with pytest.raises(RuntimeError, match="正在等待"):
        service.pause()
    assert service.status()["monitor"]["state"] == "stopping"
    with pytest.raises(RuntimeError, match="停止中"):
        service.start()
    assert service._runtimes["1"] is runtime
    runtime.thread = None
    service.pause()
    assert service.status()["monitor"]["state"] == "stopped"


def test_exemption_form_and_api_state_for_regular_user(site):
    client, storage = site["client"], site["storage"]
    client.login("viewer", "Viewer12345")
    event_id = _open_event(storage)
    page = client.get(f"/events/{event_id}")
    assert page.status == 200 and 'name="minutes"' in page.text
    endpoint = f"/events/{event_id}/exempt"
    assert client.post(endpoint, form={"minutes": "10"}).status == 403
    assert client.post(endpoint, form={"csrf": client.csrf, "minutes": "5"}).status == 400
    result = client.post(endpoint, form={"csrf": client.csrf, "minutes": "30"})
    assert result.status == 303
    active = client.get("/api/state").json()["active_events"][0]
    assert active["suppression_reason"] == "限时豁免"
    assert active["exempt_until"] and active["repeat_count"] == 0
    assert not storage.get_event(event_id)["acked_at"]
    storage.close_event(event_id, ended_at=utc_now(), end_reason="test")
    assert client.post(endpoint, form={"csrf": client.csrf}).status == 409


def test_events_pages_and_ack_api(site):
    client = site["client"]
    client.login("admin", "Admin12345")
    storage = site["storage"]
    event_id = _open_event(storage)

    listing = client.get("/events")
    assert listing.status == 200
    assert f"/events/{event_id}" in listing.text

    detail = client.get(f"/events/{event_id}")
    assert detail.status == 200
    assert f'data-watch-record="{event_id}"' in detail.text
    assert "rules-test" in detail.text
    assert "sim-test" in detail.text

    missing = client.get("/events/9999")
    assert missing.status == 404

    forged = client.post("/api/ack", payload={"event_id": event_id})
    assert forged.status == 403, "JSON 接口同样必须校验 CSRF"

    acked = client.post(
        "/api/ack",
        payload={"event_id": event_id, "note": "已回厨房"},
        headers={"X-Csrf": client.csrf},
    )
    assert acked.status == 200
    assert acked.json()["ok"] is True
    stored = storage.get_event(event_id)
    assert stored["acked_at"] is not None
    assert stored["acked_by"] == "admin"
    assert stored["quiet_until"] is not None


def test_snapshot_and_live_frame_endpoints(site, tmp_path):
    client = site["client"]
    client.login("admin", "Admin12345")
    storage = site["storage"]
    service = site["service"]
    event_id = _open_event(storage)

    assert client.get(f"/api/snapshot/{event_id}").status == 404

    relative = Path("2026") / "01" / "02" / "1_0001.jpg"
    absolute = service.snapshot_root / relative
    absolute.parent.mkdir(parents=True, exist_ok=True)
    absolute.write_bytes(b"\xff\xd8stove\xff\xd9")
    storage.execute("UPDATE events SET snapshot_path = ? WHERE id = ?", (relative.as_posix(), event_id))

    image = client.get(f"/api/snapshot/{event_id}")
    assert image.status == 200
    assert image.headers["content-type"] == "image/jpeg"
    assert image.body == b"\xff\xd8stove\xff\xd9"

    storage.execute("UPDATE events SET snapshot_path = ? WHERE id = ?", ("../../etc/passwd", event_id))
    assert client.get(f"/api/snapshot/{event_id}").status == 403

    assert client.get("/api/frame/1").status == 404, "还没采到帧时应明确返回无画面"
    assert client.get("/api/frame/9999").status == 404


def test_monitor_workspace_separates_zones_and_scripted_sources(site, monkeypatch):
    client = site["client"]
    client.login("admin", "Admin12345")
    site["storage"].add_camera(name="合成流程", source="synthetic", kitchen="仿真")
    page = client.get("/")
    assert page.status == 200
    assert 'data-show-zones' in page.text and 'data-expand-camera' in page.text
    assert 'data-zone-overlay' in page.text and '不是检测结果' in page.text
    assert 'Blender 三维场景 · 脚本驱动' in page.text
    assert '不运行 YOLO，不用于报告模型精度' in page.text
    assert 'SIM 框来自仿真脚本' in page.text


def test_camera_and_image_share_default_flame_model_discovery(site, monkeypatch):
    monkeypatch.setattr(Path, "is_file", lambda path: "gc_kitchen_v6_baseline_10ep_noamp" in str(path))
    config = site["service"]._detector_config({})
    assert config.weights and "gc_kitchen_v6_baseline_10ep_noamp" in config.weights
    override = site["service"]._detector_config({"weights": "chosen.pt"})
    assert override.weights.endswith("chosen.pt")


def test_csv_export_uses_bom_and_headers(site):
    client = site["client"]
    client.login("admin", "Admin12345")
    _open_event(site["storage"])
    export = client.get("/api/export/events.csv")
    assert export.status == 200
    assert "text/csv" in export.headers["content-type"]
    assert export.body.startswith(b"\xef\xbb\xbf"), "Excel 打开中文 CSV 需要 BOM"
    text = export.body.decode("utf-8-sig")
    assert "编号" in text
    assert "规则版本" in text
    assert "rules-test" in text


def test_preview_conditional_requests_and_real_capture_age(site):
    client, service = site["client"], site["service"]
    assert client.get("/api/frame/1").status == 401
    client.login("admin", "Admin12345")
    runtime = CameraRuntime("1", "厨房 1", site["storage"].get_camera(1))
    runtime.latest = {"state": "fault", "fault_detail": "恢复确认中"}
    service._runtimes["1"] = runtime
    runtime.preview.set(b"\xff\xd8first\xff\xd9", utc_now().timestamp() - 10)
    first = client.get("/api/frame/1")
    assert first.status == 200 and first.body == b"\xff\xd8first\xff\xd9"
    assert first.headers["cache-control"] == "no-store"
    assert float(first.headers["x-frame-age"]) >= 10
    old_etag = first.headers["etag"]
    same = client.get("/api/frame/1", headers={"If-None-Match": old_etag})
    assert same.status == 304 and same.body == b""
    assert int(same.headers["content-length"]) == len(first.body)
    assert float(same.headers["x-frame-age"]) >= 10, "轮询不能把旧采集时间刷新为当前时间"
    runtime.preview.set(b"\xff\xd8second\xff\xd9", utc_now().timestamp())
    changed = client.get("/api/frame/1", headers={"If-None-Match": old_etag})
    assert changed.status == 200 and changed.body == b"\xff\xd8second\xff\xd9"
    assert changed.headers["etag"] != old_etag, "即使处于 fault 也能读取更新画面"
    assert float(changed.headers["x-frame-age"]) < 2
    runtime.preview.set(changed.body, utc_now().timestamp())
    unchanged_pixels = client.get("/api/frame/1", headers={"If-None-Match": 'W/' + changed.headers["etag"]})
    assert unchanged_pixels.status == 304
    assert float(unchanged_pixels.headers["x-frame-age"]) < 2


def test_static_assets_do_not_keep_stale_frontend_code(site):
    response = site["client"].get("/static/app.js")
    assert response.status == 200 and response.headers["cache-control"] == "no-store"


def test_all_pages_render_for_admin(site):
    client = site["client"]
    client.login("admin", "Admin12345")
    _open_event(site["storage"])
    for path in ("/", "/monitor", "/defense", "/images", "/events", "/events/1", "/stats", "/cameras", "/settings", "/models", "/users", "/account", "/help"):
        page = client.get(path)
        assert page.status == 200, f"{path} 渲染失败"
        assert "服务器内部错误" not in page.text
    assert client.get("/api/state").status == 200


def test_image_detection_requires_auth_and_csrf(site):
    client = site["client"]
    assert client.get("/images").status == 303
    assert client.post("/api/detect-image", payload={}).status == 401
    client.login("viewer", "Viewer12345")
    assert client.get("/images").status == 200
    assert client.post("/api/detect-image", payload={}).status == 403


@pytest.mark.parametrize("length", [-1, 16 * 1024 * 1024 + 1])
def test_http_rejects_oversized_body_before_reading(site, length):
    from stove_guard.web.http import App, HTTPError
    with pytest.raises(HTTPError) as exc:
        App._build_request(None, {"CONTENT_LENGTH": str(length)})
    assert exc.value.status == 413


@pytest.mark.parametrize("image", ["", "not base64!", base64.b64encode(b"not an image").decode()])
def test_image_detection_rejects_invalid_input(site, image):
    client = site["client"]
    client.login("admin", "Admin12345")
    result = client.post("/api/detect-image", payload={"csrf": client.csrf, "image_base64": image})
    assert result.status == 400
    assert "error" in result.json()


def test_image_detection_returns_boxes_without_creating_events(site, monkeypatch):
    from PIL import Image
    client = site["client"]
    client.login("viewer", "Viewer12345")
    buffer = io.BytesIO()
    Image.new("RGB", (2000, 1000), "white").save(buffer, format="PNG")
    seen = {}

    def infer(frame):
        seen["shape"] = frame.shape
        return {"jpeg": b"jpeg", "boxes": [{"label": "cookware", "confidence": .8, "xyxy": [1, 2, 3, 4]}]}

    monkeypatch.setattr(site["service"], "detect_image", infer)
    before = site["storage"].count_events()
    result = client.post("/api/detect-image", payload={"csrf": client.csrf, "image_base64": base64.b64encode(buffer.getvalue()).decode()})
    assert result.status == 200
    assert seen["shape"] == (800, 1600, 3)
    assert result.json()["boxes"][0]["label"] == "cookware"
    assert result.json()["original_size"] == [2000, 1000]
    assert result.json()["image"].startswith("data:image/jpeg;base64,")
    assert site["storage"].count_events() == before


def test_image_detection_reports_busy(site, monkeypatch):
    from PIL import Image
    client = site["client"]
    client.login("admin", "Admin12345")
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buffer, format="PNG")
    def busy(frame):
        raise RuntimeError("图片检测正在进行，请稍后重试")
    monkeypatch.setattr(site["service"], "detect_image", busy)
    response = client.post("/api/detect-image", payload={"csrf": client.csrf, "image_base64": base64.b64encode(buffer.getvalue()).decode()})
    assert response.status == 409


def test_models_page_reports_missing_local_dataset_without_claiming_model_metrics(site, tmp_path, monkeypatch):
    client = site["client"]
    client.login("admin", "Admin12345")
    monkeypatch.setattr(web_routes, "PROJECT_ROOT", tmp_path / "no-project-data")

    page = client.get("/models")

    assert page.status == 200
    assert "模型与数据" in page.text
    assert "锅具数据集" in page.text
    assert "各检测系统运行状态" in page.text
    assert "尚未在 data/raw 中发现" in page.text
    assert "尚未发现可用的专用火焰权重" in page.text
    assert "独立场景泛化结果" in page.text


def test_models_page_and_overview_show_independent_detector_states(site):
    client = site["client"]
    client.login("admin", "Admin12345")
    detector = {
        "mode": "custom",
        "loaded": True,
        "weights": "flame.pt",
        "class_names": ["flame"],
        "person_backend_loaded": True,
        "cookware_weights": "cookware.pt",
        "cookware_backend_loaded": True,
        "cookware_class_names": ["cookware"],
        "cookware_error": "",
    }
    camera = {
        "camera_id": "1",
        "name": "厨房 1",
        "running": True,
        "state": "monitoring",
        "state_label": "监测中",
        "level": "none",
        "elapsed_seconds": 0.0,
        "flame": True,
        "person": False,
        "pot": True,
        "detector": detector,
        "simulated": False,
    }
    site["service"].status = lambda: {"cameras": [camera], "settings": site["service"].settings, "server_time": "2026-12-28T00:00:00Z"}

    models = client.get("/models")
    overview = client.get("/")

    assert models.status == 200
    assert "火焰权重已加载" in models.text
    assert "人体" in models.text and "锅具" in models.text
    assert "独立 cookware 后端" in models.text
    assert "cookware.pt" in models.text
    assert overview.status == 200
    assert 'data-pot' in overview.text
    assert "检测到锅具" in overview.text


def test_models_page_reads_local_dataset_metadata_and_split_counts(site):
    client = site["client"]
    client.login("admin", "Admin12345")
    dataset_root = site["root"] / "data" / "raw" / "gc_kitchen_annotation_v6_yolov8"
    for split, image_name in (("train", "a.jpg"), ("valid", "b.jpg"), ("test", "c.jpg")):
        image_dir = dataset_root / split / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        (image_dir / image_name).write_bytes(b"test image")
    (dataset_root / "data.yaml").write_text(
        "names: [flame-reflection, flame-under-pot, gas-stove-flame, no-flame]\n"
        "roboflow:\n  license: CC BY 4.0\n  url: https://example.invalid/dataset\n",
        encoding="utf-8",
    )

    page = client.get("/models")

    assert page.status == 200
    assert "本地数据已就位" in page.text
    assert "CC BY 4.0" in page.text
    assert "gas-stove-flame" in page.text
    assert "train" in page.text and "valid" in page.text and "test" in page.text


def test_models_page_reports_prepared_flame_dataset_from_manifest(site):
    client = site["client"]
    client.login("admin", "Admin12345")
    prepared = site["root"] / "data" / "processed" / "gc_kitchen_stove_state_v2"
    prepared.mkdir(parents=True)
    (prepared / "data.yaml").write_text("names: [flame]\n", encoding="utf-8")
    (prepared / "preparation_manifest.json").write_text(
        '{"splits":{"train":{"images":{"images_included":15}},'
        '"val":{"images":{"images_included":2}},"test":{"images":{"images_included":1}}}}',
        encoding="utf-8",
    )

    page = client.get("/models")

    assert page.status == 200
    assert "训练准备集" in page.text
    assert "train 15" in page.text and "val 2" in page.text and "test 1" in page.text
    assert "不能作为独立场景泛化结果" in page.text


def test_regular_user_cannot_open_admin_pages(site):
    client = site["client"]
    client.login("viewer", "Viewer12345")
    assert client.get("/").status == 200
    for path in ("/cameras", "/settings", "/users"):
        assert f'href="{path}"' not in client.get("/").text
    assert 'href="/models"' in client.get("/").text
    assert client.get("/cameras").status == 403
    assert client.get("/users").status == 403
    assert client.get("/settings").status == 403
    assert client.get("/events").status == 200


def test_settings_page_validates_threshold_chain(site):
    client = site["client"]
    client.login("admin", "Admin12345")
    service = site["service"]
    settings_page = client.get("/settings")
    assert settings_page.status == 200
    assert 'name="cookware_weights_path"' in settings_page.text
    assert 'name="cookware_confidence"' in settings_page.text

    form = {
        "csrf": client.csrf,
        "notice_seconds": "30",
        "warning_seconds": "60",
        "emergency_seconds": "120",
    }
    saved = client.post("/settings", form=form)
    assert saved.status == 303
    assert service.thresholds().notice_seconds == 30
    assert service.thresholds().emergency_seconds == 120

    broken = dict(form, notice_seconds="600")
    rejected = client.post("/settings", form=broken)
    assert rejected.status == 400
    assert "轻提示" in rejected.text
    assert service.thresholds().notice_seconds == 30, "校验失败不得写入"

def test_model_selection_and_diagnostics(site):
    client = site["client"]
    assert client.get("/api/resources").status != 200
    client.login("admin", "Admin12345")
    sample = client.get("/api/resources").json()
    assert set(sample) <= {"gpu", "cpu", "ram", "used", "total"}
    assert all(isinstance(value, (int, float)) and value >= 0 for value in sample.values())
    page = client.get("/models").text
    assert "全局检测配置" in page
    assert all(label in page for label in ("高精度", "均衡", "高性能", "冻结测试集"))
    assert "固定阈值与平均精度" in client.get("/models").text
    assert client.post("/models/select", form={}).status == 403
    form = dict(csrf=client.csrf, weights_path="../x.pt", cookware_weights_path="keep", confidence="0.50")
    client.post("/models/select", form=form)
    assert site["service"].settings["cookware_confidence"] == .35
    form["weights_path"]="auto"
    client.post("/models/select", form=form)
    assert site["service"]._detector_config({}).cookware_conf == .50


def test_round14_opt_in_and_restore(site, tmp_path, monkeypatch):
    from stove_guard.profiles import FLAME, POT

    client = site["client"]
    client.login("admin", "Admin12345")
    results = client.get("/models").text
    assert "留出 mAP50" in results and "蓝火合成实验" in results
    monkeypatch.setattr(web_routes, "PROJECT_ROOT", tmp_path)
    form = dict(csrf=client.csrf, weights_path="r13", cookware_weights_path="r14", confidence="keep")
    assert "err=" in client.post("/models/select", form=form).headers["location"]
    for relative in (FLAME["r13"], FLAME["r14"], POT["r14"]):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    page = client.get("/models").text
    assert "R14 · 蓝火专项候选" in page and "R14 · 混合训练候选" in page
    assert "flash=" in client.post("/models/select", form=form).headers["location"]
    service = site["service"]
    assert service.settings["weights_path"] == FLAME["r13"]
    assert service.settings["cookware_weights_path"] == POT["r14"]
    form.update(weights_path="auto", cookware_weights_path="auto")
    assert "flash=" in client.post("/models/select", form=form).headers["location"]
    assert service.settings["weights_path"] == service.settings["cookware_weights_path"] == ""


def test_automatic_models_match_service_and_keep_manual_settings(site, tmp_path, monkeypatch):
    from stove_guard.profiles import FLAME, POT

    client = site["client"]
    client.login("admin", "Admin12345")
    monkeypatch.setattr(web_routes, "PROJECT_ROOT", tmp_path)
    for relative in (FLAME["v7"], FLAME["r13"], POT["v2"], POT["r15"]):
        path = tmp_path / relative
        path.parent.mkdir(parents=True)
        path.touch()
    service = site["service"]
    service.update_settings({"flame_confidence": .41, "cookware_confidence": .51})
    page = client.get("/models").text
    assert "火焰 R13 · 0.41" in page and "锅具 R15 · 0.51" in page
    assert str(tmp_path / POT["r15"]) in page
    form = dict(csrf=client.csrf, weights_path="v7", cookware_weights_path="v2", confidence="keep")
    assert "flash=" in client.post("/models/select", form=form).headers["location"]
    config = service._detector_config({}, project_root=tmp_path)
    assert config.weights == str(tmp_path / FLAME["v7"])
    assert config.cookware_weights == str(tmp_path / POT["v2"])
    assert service._detector_config({"weights": FLAME["r13"]}, project_root=tmp_path).weights == str(tmp_path / FLAME["r13"])
    assert (config.flame_conf, config.cookware_conf) == (.41, .51)


def test_round15_explicit_selection(site, tmp_path, monkeypatch):
    from stove_guard.profiles import FLAME, POT

    client = site["client"]
    client.login("admin", "Admin12345")
    assert "锅具 R15 · 复核微调" in client.get("/models").text
    monkeypatch.setattr(web_routes, "PROJECT_ROOT", tmp_path)
    form = dict(csrf=client.csrf, weights_path="r15", cookware_weights_path="r15", confidence="keep")
    assert "err=" in client.post("/models/select", form=form).headers["location"]
    for relative in (FLAME["r15"], POT["r15"]):
        path = tmp_path / relative
        path.parent.mkdir(parents=True)
        path.touch()
    page = client.get("/models").text
    assert "R15 · 火焰复核候选" in page and "R15 · 锅具复核（默认）" in page
    assert "flash=" in client.post("/models/select", form=form).headers["location"]
    settings = site["service"].settings
    assert settings["weights_path"] == FLAME["r15"]
    assert settings["cookware_weights_path"] == POT["r15"]


def test_regular_user_cannot_change_profile(site):
    client = site["client"]
    client.login("viewer", "Viewer12345")
    assert client.post("/models/select", form={"csrf":client.csrf}).status == 403


def test_person_presence_depends_on_feet():
    from stove_guard.detector import Box, StoveDetector, Zone
    zone = Zone.from_dict([[0,0],[1,0],[1,.6],[0,.6]])
    detector = StoveDetector(work_zone=zone)
    assert detector._person_in_work_zone(Box(20,1,80,50),100,100)
    assert not detector._person_in_work_zone(Box(20,1,80,90),100,100)


def test_dark_flame_option_and_input_size(site):
    import numpy as np
    from stove_guard.detector import flame_input_size
    from stove_guard.profiles import FLAME

    client = site["client"]
    client.login("admin", "Admin12345")
    form = dict(csrf=client.csrf, weights_path="keep", cookware_weights_path="keep", confidence="keep")
    assert "err=" in client.post("/models/select", form={**form,"lighting":"bad"}).headers["location"]
    assert "flash=" in client.post("/models/select", form={**form,"lighting":"auto"}).headers["location"]
    service = site["service"]
    assert service.load_settings()["low_light"] is True
    # Exercise the single-model options even on installations with full ensembles.
    service.select_models({"weights_path": FLAME["v7"]})
    assert not service._detector_config({}).stove_zoom
    assert "err=" in client.post("/models/select", form={**form, "stove_zoom":"bad"}).headers["location"]
    assert "flash=" in client.post("/models/select", form={**form, "stove_zoom":"on"}).headers["location"]
    assert service._detector_config({}).stove_zoom
    assert "灶台局部复查 · 开启" in client.get("/models").text
    client.post("/models/select", form={**form, "stove_zoom":"off"})
    assert not service._detector_config({}).stove_zoom
    assert service._detector_config({"weights":FLAME["v7"]}).low_light
    assert not service._detector_config({"weights":FLAME["v6"]}).low_light
    dark = np.full((180,320,3),49,dtype=np.uint8)
    assert flame_input_size(dark,640,True)==832
    assert flame_input_size(dark+1,640,True)==640
    assert flame_input_size(dark,640,False)==640
    assert flame_input_size(dark,960,True)==960
    page = client.get("/models").text
    assert "暗光增强 · 选型对比" in page
    assert "新增实拍与合成训练对照" in page and "实拍与合成" in page
    client.post("/models/select", form={**form,"lighting":"off"})
    assert not service.load_settings()["low_light"]


def test_unavailable_source_records_health_without_worker_exception(site, monkeypatch):
    service, storage = site["service"], site["storage"]
    runtime = service._create_runtime(storage.get_camera(1))

    def unavailable(spec):
        raise OSError("offline")

    monkeypatch.setattr(service, "source_factory", unavailable)
    service._worker(runtime)
    assert runtime.latest["fault_kind"] == "source_unavailable"
    assert storage.health_logs(camera_id="1")[0]["kind"] == "fault:source_unavailable"


def test_manual_delivery_reports_actual_outcome(site, monkeypatch):
    client, db = site["client"], site["storage"]
    client.login("admin", "Admin12345")
    def send():
        response = client.post("/settings/test", form={"csrf": client.csrf})
        assert response.status == 303
        return urllib.parse.unquote(response.headers["location"])

    assert "没有启用" in send()
    db.add_target(name="静音设备", channel="local")
    assert "失败 1" in send()
    monkeypatch.setitem(site["service"].notifier._senders, "email", lambda *_: (True, "accepted"))
    db.add_target(name="测试邮箱", channel="email", contact="receiver@example.test")
    assert "通道接受 1，失败 1" in send()
    page = client.get("/settings").text
    assert "最近测试结果" in page and "本地声音已关闭" in page
    assert not db.list_events()
    assert len({row["event_id"] for row in db.deliveries()}) == 2


def test_overview_separates_demo_cover_from_real_camera(site):
    client = site["client"]
    site["storage"].add_camera(name="厨房 2", source="0")
    client.login("viewer", "Viewer12345")
    page = client.get("/")
    assert page.status == 200
    assert 'data-simulated="true"' in page.text and 'data-simulated="false"' in page.text
    assert page.text.count("三维场景预览 · 监测未启动") == 1
    assert page.text.count('data-clip="/static/kitchen-loop.mp4?') == 1
    assert page.text.count('class="preview-toggle"') == 1
    assert "kitchen-loop.mp4" not in client.get("/defense").text
    clip = client.get("/static/kitchen-loop.mp4")
    assert clip.status == 200 and clip.body[4:8] == b"ftyp"
    assert page.text.count("设备未启动 · 暂无监控画面") == 1
    assert 'src="/api/frame/' not in page.text
    assert 'data-monitor-start' not in page.text and 'href="/users"' not in page.text
    assert 'data-view="demo"' in page.text and 'data-view="real"' in page.text
    for key in ("notice_seconds", "warning_seconds", "emergency_seconds"):
        assert page.text.count(f'data-limit="{key}"') == 2
    for asset in ("sage.webp", "kitchen-cover.webp"):
        response = client.get("/static/" + asset)
        assert response.status == 200 and response.body[8:12] == b"WEBP"


def test_source_isolation_summary_exports_and_active_labels(site):
    import csv
    db, client = site["storage"], site["client"]
    client.login("admin", "Admin12345")
    for kind in ["live","video","demo","unknown","demo"]:
        db.open_event(camera_id="1", started_at=utc_now(), source_kind=kind, rule_version="test-"+kind)
    def csv_rows(path):
        response = client.get(path)
        assert response.status == 200
        return list(csv.DictReader(io.StringIO(response.body.decode("utf-8-sig"))))
    for query, total in [("",1),("?source=live",1),("?source=demo",2),("?source=all",5),("?source=unknown",1)]:
        rows = csv_rows("/api/export/stats.csv" + query)
        assert sum(int(r["事件数"]) for r in rows) == total
        page = client.get("/stats"+query)
        assert page.status == 200 and f'<p class="metric">{total}</p>' in page.text
    assert "当前统计 · 实时摄像头" in client.get("/stats").text
    assert "当前统计 · 本地视频" in client.get("/stats?source=video").text
    assert client.get("/stats?source=other").status == 400
    demo = client.get("/events?source=demo").text
    assert "共 2 条" in demo and ">来源</th>" in demo
    assert "&lt;span" not in demo and "&lt;br" not in demo
    assert web_routes._ack_rate({"acked":1, "events":242}) == "0.41%"
    assert web_routes._ack_rate({"acked":0, "events":0}) == "—"
    assert "本地视频" in client.get("/events/2").text
    assert len(csv_rows("/api/export/events.csv")) == 5
    assert [r["事件来源"] for r in csv_rows("/api/export/events.csv?source=live")] == ["实时摄像头"]
    assert {r["source_kind"] for r in client.get("/api/state").json()["active_events"]} == {"demo","video","live","unknown"}
    assert "今日预警 · 实时摄像头" in client.get("/").text
    for _ in range(501):
        db.open_event(camera_id="2", started_at=utc_now(), source_kind="video")
    assert len(csv_rows("/api/export/events.csv?source=video&camera=2")) == 501


def test_image_trial_is_per_request(site, monkeypatch):
    from PIL import Image
    client = site["client"]
    client.login("viewer","Viewer12345")
    called = []
    def fake(frame, *, trial=False, review=False, joint=False, triple=False, burner=False, equal_k=False, quad=False,
             overlap=False, quad_p=False, em_tta=False):
        called.append((trial, review, joint, triple, burner, equal_k, quad, overlap, quad_p, em_tta))
        return {"jpeg": b"image", "flame_model": "V11" if trial else "V7"}
    monkeypatch.setattr(site["service"], "detect_image", fake)
    data = io.BytesIO()
    Image.new("RGB", (90, 90)).save(data, format="PNG")
    payload = dict(csrf=client.csrf, image_base64=base64.b64encode(data.getvalue()).decode())
    for choice, status in [("v11",200),("review",200),("joint",200),("triple",200),
                           ("burner",200),("equal_k",200),("quad",200),("overlap",200),("quad_p",200),("em_tta",200),
                           ("current",200),("invalid",400)]:
        assert client.post("/api/detect-image",payload={**payload,"image_model":choice}).status == status
    assert called == [tuple(i == j for j in range(10)) for i in range(11)]
    assert site["storage"].count_events() == 0


def test_review_missing_model_does_not_fall_back(site, tmp_path, monkeypatch):
    from PIL import Image
    from stove_guard.profiles import FLAME, U2_RECOVER

    client, service = site["client"], site["service"]
    client.login("viewer", "Viewer12345")
    settings = dict(service.settings)
    monkeypatch.setitem(FLAME, U2_RECOVER, str(tmp_path / "absent.pt"))
    assert 'value="review"' not in client.get("/images").text
    data = io.BytesIO()
    Image.new("RGB", (90, 90)).save(data, format="PNG")
    result = client.post("/api/detect-image", payload=dict(
        csrf=client.csrf, image_model="review", image_base64=base64.b64encode(data.getvalue()).decode()))
    assert result.status == 409 and "缺少 E 组" in result.json()["error"]
    assert service.settings == settings and site["storage"].count_events() == 0


def test_featured_video_shortcut_and_fallback(site, tmp_path, monkeypatch):
    from test_video_replay import make_video
    from stove_guard.web.defense_media import video_path
    client, service, storage = site["client"], site["service"], site["storage"]
    client.login("admin", "Admin12345")
    clip = make_video(tmp_path / "test.avi", frames=250)
    headers = {"Content-Type": "application/octet-stream", "X-Csrf": client.csrf, "X-Video-Name": "test.avi"}
    cid = client.post("/api/videos/import", raw=clip, headers=headers).json()["camera_id"]
    assert "开始分析（25 秒）" not in client.get("/defense").text
    form = {"csrf": client.csrf, "name": "仿真短片", "zone_stove": json.dumps(STOVE_ZONE),
            "zone_work": json.dumps(WORK_ZONE), "featured": "yes", "feature_edit": "yes"}
    assert client.post(f"/defense/videos/{cid}/save", form=form).status == 303
    page = client.get("/defense").text
    assert 'class="defense-stage"' in page and 'class="stage-flow"' in page
    assert 'class="replay-options" open' in client.get(f"/defense?camera={cid}").text
    assert "开始分析（25 秒）" in page and f'/defense/videos/{cid}/cover' in page
    assert 'name="emergency" value="8"' in page
    row = storage.get_camera(cid)
    assert not row["enabled"]
    storage.update_camera(cid, width=1280)
    monkeypatch.setattr(service, "_start_runtime", lambda runtime: None)
    service.start_replay(cid, compressed=True)
    assert service._runtimes[str(cid)].detector.config.cookware_imgsz == 960
    assert service._detector_config({}).cookware_imgsz is None
    page = client.get("/defense").text
    assert "重新播放" in page and "开始分析（25 秒）" not in page
    assert f'name="csrf" value="{client.csrf}"' in page.split('data-seek-form>')[1]
    service.pause()
    video_path(row).unlink()
    assert "开始分析（25 秒）" not in client.get("/defense").text

def test_library_is_not_a_live_camera_in_standby(site):
    client, db = site["client"], site["storage"]
    video_id = db.add_camera(name="本地录像", source="fileonce:clip.mp4")
    db.update_camera(video_id, enabled=False)
    db.add_camera(name="厨房镜头", source="0")
    client.login("viewer", "Viewer12345")
    page = client.get("/").text
    assert 'data-kind="video" hidden' in page and '视频库 · 1' in page
    assert 'data-kind="live" hidden' not in page
    assert 'src="/api/frame/' not in page
    kinds = {c["name"]: c["source_kind"] for c in client.get("/api/state").json()["cameras"]}
    assert kinds["厨房镜头"] == "live" and kinds["本地录像"] == "video"


def test_record_timeline_shows_actor_and_closed_reason(site):
    client, db = site["client"], site["storage"]
    client.login("viewer", "Viewer12345")
    event = _open_event(db)
    db.add_event_action(event, action="ack", user="viewer", detail="<现场>")
    db.close_event(event, ended_at=utc_now(), end_reason="video_ended")
    page = client.get(f"/events/{event}").text
    assert "视频播放结束" in page and "video_ended" not in page
    assert "已确认</strong> viewer" in page and "&lt;现场&gt;" in page


def test_trial_bars_use_evidence_and_show_the_denominators():
    from stove_guard.web.model_panel import comparison
    page = comparison(Path(__file__).resolve().parents[1])
    assert page.count("<meter ") == 15
    assert page.count('max="5"') == page.count('max="14"') == page.count('max="15"') == 5
    assert "越少越好" in page and "仅用于开发对比" in page


def test_product_labels_and_local_voice_preview(site, monkeypatch):
    client = site["client"]
    client.login("admin", "Admin12345")
    for path in ("/", "/defense", "/help", "/monitor", "/settings"):
        page = client.get(path).text
        assert "视频分析" in page and "答辩" not in page and "演示" not in page
    url = "/settings/voice-preview"
    assert client.post(url, form={"level": "notice"}).status == 403
    calls = []
    monkeypatch.setattr(site["service"].notifier, "preview_voice",
                        lambda level, seconds, source: (calls.append((level, seconds, source)) is None, "成功"))
    assert client.post(url, form={"level": "emergency", "csrf": client.csrf}).status == 303
    assert calls == [("emergency", site["service"].settings["emergency_seconds"], "test")]
    assert client.post(url, form={"level": "notice", "voice_source": "video", "csrf": client.csrf}).status == 303
    assert calls[-1][2] == "video"
    assert client.post(url, form={"level": "notice", "voice_source": "other", "csrf": client.csrf}).status == 400
    assert "试听场景" in client.get("/settings").text
    assert "试听与设置" in client.get("/defense").text
    assert not site["storage"].list_events() and not site["storage"].deliveries()
    client.login("viewer", "Viewer12345")
    assert client.post(url, form={"level": "notice", "csrf": client.csrf}).status == 403


def test_replay_and_monitor_controls_keep_other_worker_and_event(site, monkeypatch):
    from stove_guard.sources import SyntheticSource, source_from_spec

    client, db, service = site["client"], site["storage"], site["service"]
    # Exercise a live source identity without opening any physical camera.
    monkeypatch.setattr(service, "source_factory",
                        lambda spec: SyntheticSource() if spec == "0" else source_from_spec(spec))
    live_id = str(db.add_camera(name="实时测试", source="0"))
    client.login("admin", "Admin12345")

    def post(path, **values):
        response = client.post(path, form={"csrf": client.csrf, **values})
        assert response.status == 303 and "err=" not in response.headers["location"]

    post("/monitor/start")
    live = service._runtimes[live_id]
    original = service._runtimes["1"]
    live_event = _open_event(db, live_id)
    post("/defense/start", camera=1, profile="demo")
    replay = service._runtimes["1"]
    assert not original.is_running() and replay.replay and replay.is_running()
    assert service._runtimes[live_id] is live and live.is_running()
    state = client.get("/api/state").json()
    assert state["monitor"]["state"] == state["monitor"]["replay_state"] == "running"
    assert state["configured_thresholds"]["notice_seconds"] == 60
    assert state["replay_thresholds"]["notice_seconds"] == 8
    assert state["preview_fps"] == 5 and state["replay_preview_fps"] == 15
    assert client.post("/cameras/1/delete", form={"csrf": client.csrf}).status == 409
    replay_event = _open_event(db)
    post("/defense/stop")
    assert db.get_event(replay_event)["ended_at"] and not db.get_event(live_event)["ended_at"]
    assert service._runtimes[live_id] is live and live.is_running()
    assert service._runtimes["1"].is_running() and not service._runtimes["1"].replay
    post("/defense/start", camera=1, profile="configured")
    replay = service._runtimes["1"]
    replay_event = _open_event(db)
    service.update_settings({"notice_seconds": 45, "repeat_seconds": 90})
    assert live.machine.thresholds.notice_seconds == 45 and live.recorder.policy.repeat_seconds == 90
    assert replay.machine.thresholds.notice_seconds == 60
    with pytest.raises(ValueError):
        service.update_settings({"warning_seconds": 40, "sound_volume": 72})
    with pytest.raises(ValueError):
        service.update_settings({"device": "0"})
    assert db.get_setting("sound_volume") is None and db.get_setting("warning_seconds") is None
    post("/monitor/stop")
    assert not live.is_running() and db.get_event(live_event)["ended_at"]
    assert not db.get_event(replay_event)["ended_at"] and replay.is_running()
    post("/monitor/start")
    assert service._runtimes["1"] is replay and not db.get_event(replay_event)["ended_at"]
    post("/monitor/stop")
    post("/defense/stop")
    assert not service.status()["cameras"] and db.get_event(replay_event)["ended_at"]


def test_live_fault_freezes_incident_until_healthy_recovery(site):
    from stove_guard.state_machine import Tick
    from stove_guard.temporal import Observation

    service, db = site["service"], site["storage"]
    row = db.get_camera(1)
    row["source"] = "0"
    runtime = service._create_runtime(row)

    def observe(ts):
        result = runtime.machine.update(Tick(ts=ts, flame=True, person=False))
        runtime.recorder.apply(result, Observation(ts, True, True, False))
        return result

    observe(100)
    assert observe(161).elapsed_seconds == 61
    event = runtime.recorder.event_id
    runtime.latest.update(event_id=event, boxes=[{"label": "flame"}], flame=True, flame_confidence=.8)
    service.clock = lambda: 162
    service.worker._on_fault(runtime, "no_frame", "断流")
    assert runtime.latest["flame"] is runtime.latest["flame_confidence"] is None
    assert not runtime.latest["boxes"] and runtime.latest["event_id"] == event
    assert observe(300).state.value == "fault"
    assert observe(303).elapsed_seconds == 61
    assert observe(304).elapsed_seconds == 62
    assert runtime.recorder.event_id == event and not db.get_event(event)["ended_at"]
    assert "fault" in [a["action"] for a in db.event_actions(event)]


def test_monitor_stop_cancels_reconnect_wait(site, monkeypatch):
    from unittest.mock import Mock

    service, db = site["service"], site["storage"]
    db.update_camera(1, source="0")
    disconnected = threading.Event()
    source = Mock()
    source.open.side_effect = OSError("unavailable")
    source.close.side_effect = disconnected.set
    factory = Mock(return_value=source)
    monkeypatch.setattr(service, "source_factory", factory)
    service.start()
    runtime = service._runtimes["1"]
    assert disconnected.wait(3)
    service.pause_monitor()
    assert not runtime.is_running() and runtime.source is runtime.temporal is runtime.detector is None
    assert runtime.latest["state"] == "fault"
    source.close.assert_called_once()
    factory.assert_called_once()


def test_analysis_eof_keeps_enabled_sources_running(site, monkeypatch):
    from unittest.mock import Mock
    from stove_guard.sources import source_from_spec

    db, service = site["storage"], site["service"]
    clip = db.add_camera(name="短视频", source="fileonce:empty.mp4")
    db.update_camera(clip, enabled=False)
    eof = Mock(kind="file", ended=True, paused=False)
    eof.read.return_value = None
    eof.status.return_value = {"ended": True}
    monkeypatch.setattr(service, "source_factory",
                        lambda spec: eof if spec == "fileonce:empty.mp4" else source_from_spec(spec))
    service.start()
    current = service._runtimes["1"]
    incident = _open_event(db)
    service.start_replay(clip, compressed=True)
    replay = service._runtimes[str(clip)]
    replay.thread.join(4)
    assert service.status()["monitor"]["replay_state"] == "ended"
    assert not replay.is_running() and replay.detector is None
    eof.close.assert_called_once()
    assert not db.get_event(incident)["ended_at"]
    assert service._runtimes["1"] is current and current.is_running()


def test_overview_simulation_uses_own_clock_and_one_record(site, monkeypatch):
    from datetime import datetime
    from stove_guard.state_machine import Thresholds
    from stove_guard.sources import SyntheticSource

    client, service, db = site["client"], site["service"], site["storage"]
    client.login("admin", "Admin12345")
    live_id = str(db.add_camera(name="正式摄像头", source="0"))
    monkeypatch.setattr(service, "_start_runtime", lambda runtime: None)
    page = client.get("/").text
    assert 'name="origin" value="overview"' in page
    assert 'data-simulation-only' in page and '仅运行仿真' in page
    import re
    shortcut = page.split("data-simulation-only", 1)[1].split("</form>", 1)[0]
    assert 'action="/defense/start"' in shortcut
    fields = dict(re.findall(r'name="([^"]+)" value="([^"]*)"', shortcut))
    assert client.post("/defense/start", form=fields).headers["location"] == "/defense"
    assert list(service._runtimes) == ["1"] and service._runtimes["1"].replay
    service.stop_replay()
    state = client.get("/api/state").json()
    assert state["cameras"][0]["thresholds"]["emergency_seconds"] == 24
    response = client.post("/monitor/start", form={"csrf": client.csrf, "origin": "overview"})
    assert response.headers["location"] == "/"
    demo, live = service._runtimes["1"], service._runtimes[live_id]
    assert live.machine.thresholds == Thresholds()
    assert service.monitor_limits("file:a.mp4") == Thresholds()
    service.update_settings({"notice_seconds": 45, "sound_volume": 23})
    assert demo.machine.thresholds == Thresholds(8, 16, 24)
    assert live.machine.thresholds == Thresholds(45, 120, 240)
    state = client.get("/api/state").json()
    by_id = {camera["camera_id"]: camera for camera in state["cameras"]}
    assert by_id["1"]["thresholds"]["notice_seconds"] == 8
    assert by_id[live_id]["thresholds"]["notice_seconds"] == 45
    assert "仿真压缩计时 · 8 / 16 / 24 秒" in client.get("/").text
    assert "45 / 120 / 240 秒" in client.get("/monitor").text

    # A complete loop and the beginning of the next one, without sleeping or
    # capturing physical devices. Use real annotations, voting and recording.
    from stove_guard.sources import FramePacket
    source = SyntheticSource(speed=6, width=320, height=180)
    demo.started_at = 1000
    ticks = iter(range(56))
    def read():
        seq = next(ticks, None)
        if seq is None:
            source.ended = True
            return None
        t = seq % 51
        frame, annotation = source.render(source.segment_at(t), t, seq)
        return FramePacket(frame, demo.started_at + seq / 6, seq, annotation,
                           {"source": "synthetic", "virtual_t": t, "timeline_end": 51})

    monkeypatch.setattr(source, "read", read)
    monkeypatch.setattr(service, "source_factory", lambda spec: source)
    monkeypatch.setattr(demo.stop, "wait", lambda delay: False)
    service._worker(demo)
    assert not demo.error and demo.frames == 56
    (event,) = db.list_events()
    assert event["source_kind"] == "demo" and event["peak_level"] == "emergency"
    assert event["model_version"] == "synthetic" and event["rule_version"].endswith("-demo-8-16-24")
    assert event["end_reason"].startswith("cleared:")
    assert (datetime.fromisoformat(event["ended_at"]) - datetime.fromisoformat(event["started_at"])).total_seconds() <= 8
    assert db.count_events(source_kind="live") == 0
    actions = db.event_actions(event["id"])
    assert event["observed_seconds"] > 24
    import cv2
    import numpy as np
    positions = [a for a in actions if a["action"] == "simulation_position"]
    frames = [json.loads(a["detail"]) for a in actions if a["action"] == "keyframe"]
    assert [f["stage"] for f in frames] == ["notice", "warning", "emergency", "cleared"]
    assert len({f["path"] for f in frames}) == 4 and len(actions) == 7
    api = f"/api/snapshot/{event['id']}"
    for f in frames:
        img = client.get(api + "?stage=" + f["stage"])
        assert img.status == 200
        assert cv2.imdecode(np.frombuffer(img.body, dtype=np.uint8), cv2.IMREAD_COLOR) is not None
    assert client.get(api).body == client.get(api + "?stage=notice").body
    assert client.get(api + "?stage=other").status == 404
    assert client.get(f"/api/snapshot/{_open_event(db)}?stage=warning").status == 404
    page = client.get(f"/events/{event['id']}").text
    assert page.count("data-shot=") == 4 and frames[0]["path"] not in page
    (service.snapshot_root / frames[0]["path"]).unlink()
    assert client.get(api + "?stage=notice").status == 404
    page = client.get(f"/events/{event['id']}").text
    assert "已清理" in page and "?stage=warning" in page
    assert len(positions) == 3
    for action, level in zip(positions, ("轻提示", "警示", "紧急")):
        assert action["action"] == "simulation_position" and level in action["detail"]
    assert "仿真压缩计时" in client.get(f"/events/{event['id']}").text


def test_training_dashboard_separates_config_baselines_and_experiments(site):
    from stove_guard.profiles import FLAME, POT
    from stove_guard.web.training_view import data_payload
    client, service = site["client"], site["service"]
    client.login("admin", "Admin12345")
    service.update_settings({"weights_path": FLAME["v7"], "cookware_weights_path": POT["v2"]})
    page = client.get("/models").text
    assert "火焰定位复测" in page and "专项复核" in page and "39 张灶具图" in page
    assert "当前全局检测配置" in page and "火焰 V7" in page and "锅具 V2" in page
    assert "R18S 单模型" in page and "R18S + R13 暖色复查 · 组合复测" in page
    assert "组合未测 mAP" in page and "41/50" in page
    payload = data_payload(web_routes.PROJECT_ROOT)
    assert payload["default"] == {"flame": "r18_flame_s_42", "pot": "pot_r15"}
    runs = payload["runs"]
    assert len(runs["r13"]["points"]) == 20 and len(runs["pot_r15"]["points"]) == 12
    assert len(runs["r13"]["nist"]["hit_seconds"]["large_fire"]) == 34
    assert "map50" not in runs["pot_r15"]["old_val"]
    assert all(row["label"].startswith("R18") for key, row in runs.items() if key.startswith("r18_"))
    assert service.settings["weights_path"] == FLAME["v7"]


@pytest.mark.parametrize("profile", ["r19-u2-640", "r19-u2-stove", "r19-u2-recover", "r19-u2-dim"])
def test_u2_640_hd_replay_size_is_scoped_and_traceable(site, monkeypatch, profile):
    from stove_guard.profiles import FLAME
    from stove_guard.state_machine import Thresholds

    service = site["service"]
    monkeypatch.setattr(service, "_replay_camera_id", "9")
    monkeypatch.setattr(service, "_replay_thresholds", Thresholds(2, 5, 8))
    row = dict(id=9, source="file:local.mp4", width=1280, weights=FLAME[profile], name="clip")
    config = service._detector_config(row)
    assert config.flame_imgsz == 960 and config.imgsz == 640 and not config.warm_weights
    policy = service._create_runtime(row).recorder.policy
    assert f"{profile}-input960" in policy.model_version and "frame-v1" in policy.rule_version
    for change in (dict(source="0"), dict(id=8), dict(width=720), dict(weights=FLAME["r19-u2-960"])):
        assert service._detector_config({**row, **change}).flame_imgsz is None
    service.update_settings({"imgsz": 832})
    custom = service._detector_config(row)
    assert custom.imgsz == 832 and custom.flame_imgsz is None


def test_r18s_automatic_pair_and_manual_override(site, tmp_path, monkeypatch):
    from stove_guard.profiles import FLAME, default_flame
    service = site["service"]
    monkeypatch.setattr(web_routes, "PROJECT_ROOT", tmp_path)
    primary, warm = (tmp_path / FLAME[k] for k in ("r18s", "r13"))
    primary.parent.mkdir(parents=True)
    primary.touch()
    assert default_flame(tmp_path) is None
    warm.parent.mkdir(parents=True)
    warm.touch()
    client = site["client"]
    client.login("admin", "Admin12345")
    assert "火焰 R18S + R13 暖色复查" in client.get("/models").text
    config = service._detector_config({"width": 1280}, project_root=tmp_path)
    assert config.weights == str(primary) and config.warm_weights == str(warm)
    assert config.flame_imgsz == 960 and config.imgsz == 640 and config.cookware_imgsz is None
    assert service._detector_config({"width": 720}, project_root=tmp_path).flame_imgsz == 640
    assert config.copy().warm_weights == str(warm) and config.copy().flame_imgsz == 960
    service.update_settings({"imgsz": 832})
    assert service._detector_config({"width": 1280}, project_root=tmp_path).flame_imgsz == 832
    old = service._detector_config({"weights": FLAME["r13"]}, project_root=tmp_path)
    assert old.weights == str(warm) and not old.warm_weights and not old.flame_imgsz


def test_stove_candidate_is_explicit_and_reversible(site, tmp_path, monkeypatch):
    from stove_guard.profiles import FLAME, U2_STOVE, default_flame

    client, service = site["client"], site["service"]
    client.login("admin", "Admin12345")
    monkeypatch.setattr(web_routes, "PROJECT_ROOT", tmp_path)
    path = tmp_path / FLAME[U2_STOVE]
    form = dict(csrf=client.csrf, weights_path=U2_STOVE, cookware_weights_path="keep", confidence="keep")
    assert "err=" in client.post("/models/select", form=form).headers["location"]
    path.parent.mkdir(parents=True)
    path.touch()
    assert default_flame(tmp_path) is None
    assert "B 组灶火补样" in client.get("/models").text
    assert "flash=" in client.post("/models/select", form=form).headers["location"]
    assert service.settings["weights_path"] == FLAME[U2_STOVE]
    assert "flash=" in client.post("/models/select", form=dict(form, weights_path="auto")).headers["location"]
    assert not service.settings["weights_path"]


def test_triple_review_missing_third_checkpoint(site, monkeypatch, tmp_path):
    from stove_guard import model_runtime as api
    from stove_guard.profiles import FLAME, U2_RECOVER
    import numpy as np
    first = tmp_path / "present.pt"
    first.touch()
    monkeypatch.setitem(FLAME, U2_RECOVER, str(first))
    monkeypatch.setattr(api, "IMAGE_SECONDARY", str(first))
    monkeypatch.setattr(api, "IMAGE_WARM", str(tmp_path / "absent.pt"))
    service = site["service"]
    before = dict(service.settings)
    frame = np.zeros((90, 90, 3), np.uint8)
    with pytest.raises(ValueError, match="一次只能"):
        service.detect_image(frame, triple=True, joint=True)
    with pytest.raises(RuntimeError, match="缺少 J 组"):
        service.detect_image(frame, triple=True)
    monkeypatch.setattr(api, "IMAGE_BURNER", str(tmp_path / "missing-k.pt"))
    with pytest.raises(RuntimeError, match="缺少 K 组"):
        service.detect_image(frame, equal_k=True)
    with pytest.raises(RuntimeError, match="缺少 K 组"):
        service.detect_image(frame, burner=True)
    monkeypatch.setattr(api, "IMAGE_BURNER", str(first))
    monkeypatch.setattr(api, "IMAGE_ORIENTED", str(tmp_path / "missing-m.pt"))
    with pytest.raises(RuntimeError, match="缺少 M 组"):
        service.detect_image(frame, quad=True)
    with pytest.raises(ValueError, match="一次只能"):
        service.detect_image(frame, quad=True, equal_k=True)
    monkeypatch.setattr(api, "IMAGE_OVERLAP", str(tmp_path / "missing-p.pt"))
    for mode in ("overlap", "quad_p"):
        with pytest.raises(RuntimeError, match="缺少 P 组"):
            service.detect_image(frame, **{mode: True})
    with pytest.raises(ValueError, match="一次只能"):
        service.detect_image(frame, quad_p=True, overlap=True)
    assert before == service.settings and site["storage"].count_events() == 0



def test_fusion_order_selection_and_model_trace(site, tmp_path, monkeypatch):
    from stove_guard.profiles import FLAME, FUSIONS, FUSION_THRESHOLDS
    service, client = site["service"], site["client"]
    monkeypatch.setattr(web_routes, "PROJECT_ROOT", tmp_path)
    client.login("admin", "Admin12345")
    service.update_settings({"stove_zoom": True, "low_light": True})

    def config(**row):
        return service._detector_config(row, project_root=tmp_path)

    for key in ("em_tta", "quad_p"):
        for name in FUSIONS[key]:
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        chosen = config(width=1920)
        assert chosen.flame_profile == key and chosen.flame_conf == FUSION_THRESHOLDS[key]
        assert chosen.flame_imgsz == 640 and not chosen.use_flame_heuristic and not chosen.stove_zoom
        assert chosen.flame_views == chosen.flame_equal == (key == "quad_p")
        assert (chosen.weights, *chosen.flame_helpers) == tuple(str(tmp_path / n) for n in FUSIONS[key])
        assert chosen.copy().flame_profile == key
    assert config(weights=FLAME["v7"]).low_light and config(weights=FLAME["v7"]).stove_zoom
    assert not config(weights=FLAME["r19-u2-recover"]).flame_profile
    page = client.get("/models").text
    assert "首选 · E + I + P + M" in page and "次选 · E + M" in page
    assert "当前监测配置 · E + I + P + M" in client.get("/images").text
    form = dict(csrf=client.csrf, weights_path="em_tta", cookware_weights_path="keep", confidence="keep")
    assert "flash=" in client.post("/models/select", form=form).headers["location"]
    assert config().flame_profile == "em_tta"
    assert service.load_settings()["weights_path"] == "@em_tta"
    for source in ("file:example.mp4", "0"):
        runtime = service._create_runtime(dict(id=9, name="camera", source=source))
        assert "flame-em_tta+" in runtime.recorder.policy.model_version
    (tmp_path / FUSIONS["em_tta"][1]).unlink()
    assert "权重缺失，无法运行" in client.get("/models").text
    assert "err=" in client.post("/models/select", form=form).headers["location"]
    assert config().flame_profile == "em_tta"
    form["weights_path"] = "auto"
    assert "flash=" in client.post("/models/select", form=form).headers["location"]
    assert config().flame_profile == "quad_p"
    (tmp_path / FUSIONS["quad_p"][2]).unlink()
    assert not config().flame_profile


def test_fusion_rejects_unknown_settings(site):
    service = site["service"]
    with pytest.raises(ValueError, match="未知"):
        service.update_settings({"weights_path": "@other"})
    assert not service.settings["weights_path"]


def test_video_override_is_scoped_and_survives_seeking(site, monkeypatch):
    from stove_guard.web import defense_media
    from stove_guard import service as api
    client, db, service = site["client"], site["storage"], site["service"]
    client.login("admin", "Admin12345")
    cid = db.add_camera(name="clip", source="fileonce:clip.mp4")
    db.update_camera(cid, enabled=False)
    other = db.add_camera(name="other", source="fileonce:other.mp4")
    db.update_camera(other, enabled=False)
    monkeypatch.setattr(api, "replay_models", lambda root: ["global", "em_tta"])
    monkeypatch.setattr(defense_media, "replay_models", api.replay_models)
    monkeypatch.setattr(service, "_start_runtime", lambda runtime: None)
    service.select_models({"weights_path": "@quad_p"})
    form = dict(csrf=client.csrf, name="clip", zone_stove=json.dumps(STOVE_ZONE),
                zone_work=json.dumps(WORK_ZONE), replay_flame="em_tta")
    save = f"/defense/videos/{cid}/save"
    assert "err=" in client.post(save, form={**form, "replay_flame": "arbitrary.pt"}).headers["location"]
    assert "flash=" in client.post(save, form=form).headers["location"]
    assert "火焰模型 · E + M" in client.get("/defense").text
    service.start_replay(cid, compressed=True)
    assert service._runtimes[str(cid)].detector.config.flame_profile == "em_tta"
    assert service._detector_config({}).flame_profile == "quad_p"
    service.seek_replay(cid, 2, "admin")
    assert service._runtimes[str(cid)].detector.config.flame_profile == "em_tta"
    service.start_replay(other, compressed=True)
    assert service._runtimes[str(other)].detector.config.flame_profile == "quad_p"
    service.stop_replay()
    monkeypatch.setattr(api, "replay_models", lambda root: ["global"])
    with pytest.raises(ValueError, match="重新选择"):
        service.start_replay(cid, compressed=True)
    assert "flash=" in client.post(save, form={**form, "replay_flame": "global"}).headers["location"]
    service.start_replay(cid, compressed=True)
    assert service._runtimes[str(cid)].detector.config.flame_profile == "quad_p"


def test_record_durations_labels_and_exports_are_consistent(site):
    import csv
    from datetime import timedelta

    db, client = site["storage"], site["client"]
    client.login("admin", "Admin12345")
    now = utc_now().replace(microsecond=0)
    event = db.open_event(camera_id="1", camera_name="原灶台", started_at=now-timedelta(seconds=120),
                          source_kind="video", observed_seconds=12.5, snapshot_path="missing.jpg")
    db.ack_event(event, user="viewer", note="=1+1")
    db.close_event(event, ended_at=now, end_reason="video_ended")
    legacy = db.open_event(camera_id="1", started_at=now-timedelta(seconds=10), source_kind="video")
    db.close_event(legacy, ended_at=now, end_reason="monitor_stopped")
    db.open_event(camera_id="1", started_at=now, source_kind="video", observed_seconds=90)
    db.record_delivery(event_id=event, target_id=None, channel="local", level="notice",
                       status="skipped", error="确认静默")
    db.record_delivery(event_id=event, target_id=None, channel="local", level="notice",
                       status="failed", error="设备忙")
    db.execute("UPDATE cameras SET name=? WHERE id=1", ("改名后",))
    detail = client.get(f"/events/{event}").text
    assert "原灶台" in client.get("/events").text and "原灶台" in detail
    assert "data-watch-record" not in detail
    assert "12.5 秒" in detail and "视频离人计时" in detail and "未确认风险解除" in detail
    assert "截图已清理或无法访问" in detail and 'id="event-snapshot"' not in detail
    assert "旧记录 · 按起止时间估算" in client.get(f"/events/{legacy}").text

    def export(path):
        response = client.get("/api/export/"+path+".csv?source=video")
        assert response.status == 200
        return list(csv.DictReader(io.StringIO(response.body.decode("utf-8-sig"))))

    rows = {int(row["编号"]): row for row in export("events")}
    assert rows[event]["持续(秒)"] == "12.5" and rows[event]["摄像头名称"] == "原灶台"
    assert rows[event]["状态"] == "视频结束" and rows[event]["处置说明"] == "'=1+1"
    assert rows[legacy]["持续(秒)"] == "10.0"
    assert sum(row["持续(秒)"] == "" for row in rows.values()) == 1
    for bucket in ("day", "week", "month"):
        page = client.get("/stats?days=7&source=video&bucket=" + bucket).text
        assert "已结束 2 条，含估算 1 条" in page
        assert "设备忙" in page and "确认静默" not in page
    stats = export("stats")
    assert sum(int(row["已计时条数"]) for row in stats) == 2
    assert sum(int(row["含估算条数"]) for row in stats) == 1
    assert all(row["平均持续(秒)"] for row in stats if int(row["已计时条数"]))


def test_invalid_record_inputs_do_not_return_server_errors(site):
    client = site["client"]
    client.login("admin", "Admin12345")
    for query in ("start=2026-01-02&end=2026-01-01", "start=no", "level=oops", "acked=oops"):
        for path in ("/events?", "/api/export/events.csv?"):
            assert client.get(path + query).status == 400
    for event_id, expected in (("invalid", 400), (99999, 404), (2**64, 400)):
        result = client.post("/api/ack", payload={"event_id": event_id}, headers={"X-Csrf": client.csrf})
        assert result.status == expected


def test_interactive_simulation_routes_and_isolated_archive(site):
    from stove_guard.simulation import SCRIPT

    client, db = site["client"], site["storage"]
    assert client.get("/simulation").status == 303
    client.login("viewer", "Viewer12345")
    page = client.get("/simulation")
    assert page.status == 200 and 'id="lab-save"' not in page.text
    assert all(f'data-view="{view}"' in page.text for view in ("free", "close", "above", "wide"))
    headers = {"X-Csrf": client.csrf}
    data = {"run": "a"*32, "changes": SCRIPT, "until": 51, "acks": [22]}
    assert client.post("/api/simulation/plan", payload=data).status == 403
    assert client.post("/api/simulation/save", payload=data, headers=headers).status == 403
    preview = client.post("/api/simulation/plan", payload=data, headers=headers)
    assert preview.json()["episodes"][0]["trigger"] == 11
    assert not db.count_events()
    for level in ("notice", "warning", "emergency"):
        clip = client.get("/api/simulation/voice/" + level)
        assert clip.status == 200 and clip.body.startswith(b"RIFF")
    assert client.get("/api/simulation/voice/other").status == 404
    assert client.get("/static/lab/three.js").headers["content-type"] == "text/javascript"
    assert client.get("/static/lab/kitchen.glb").headers["content-type"] == "model/gltf-binary"
    client.login("admin", "Admin12345")
    assert 'id="lab-save"' in client.get("/simulation").text
    headers = {"X-Csrf": client.csrf}
    assert client.post("/api/simulation/save", payload=data).status == 403
    for invalid in ({"run": ""}, {"until": -10}, {"changes": []}, {"until": 8}, {"acks": [80]}):
        assert client.post("/api/simulation/save", payload={**data, **invalid}, headers=headers).status == 400
    assert db.count_events() == 0
    for _ in range(2):
        result = client.post("/api/simulation/save", payload=data, headers=headers)
        assert result.status == 200
    event_id, = result.json()["ids"]
    assert db.count_events() == db.count_events(source_kind="demo") == 1
    assert not db.count_events(source_kind="live") and not db.deliveries()
    row = db.get_event(event_id)
    assert row["peak_level"] == "emergency" and row["observed_seconds"] == 42
    assert row["acked_by"] == "admin" and row["model_version"] == "synthetic"
    assert not client.get("/api/state").json()["active_events"]
    assert [a["action"] for a in db.event_actions(event_id)].count("ack") == 1
    assert "仿真结果保存时刻" in client.get(f"/events/{event_id}").text
    assert "三维仿真灶台（已移除）" not in client.get("/events").text


def test_interrupted_live_camera_recovers_through_web(site, monkeypatch):
    import time
    from stove_guard.storage import iso
    from unittest.mock import Mock

    db, service, client = site["storage"], site["service"], site["client"]
    db.update_camera(1, enabled=False)
    key = str(db.add_camera(name="厨房 A & B", source="0"))
    incident = db.open_event(camera_id=key, started_at=iso(), level="warning",
                             source_kind="live", observed_seconds=180)
    service.prepare_console()
    client.login("admin", "Admin12345")

    def state():
        return next(c for c in client.get("/api/state").json()["cameras"] if c["camera_id"] == key)

    assert state()["recovery_pending"] and state()["elapsed_seconds"] == 180
    unavailable = Mock()
    unavailable.open.side_effect = OSError("offline")
    monkeypatch.setattr(service, "source_factory", lambda _: unavailable)
    monkeypatch.setattr(service, "clock", lambda: time.time() + 65)
    client.post("/monitor/start", form={"csrf": client.csrf})
    deadline = time.monotonic() + 4
    while not state().get("outage_alert") and time.monotonic() < deadline:
        time.sleep(.05)
    current = state()
    assert current["state"] == "fault" and current["outage_alert"]
    assert current["outage_seconds"] >= 60 and current["elapsed_seconds"] == 180
    assert current["level"] == "warning" and current["event_id"] == incident
    assert db.count_events() == 1
    assert "中断核查提醒" in client.get(f"/events/{incident}").text
    client.post("/monitor/stop", form={"csrf": client.csrf})
    assert db.get_event(incident)["end_reason"] == "monitor_stopped"
    assert not db.live_checkpoint(key)
    assert state()["state"] == "init"


def test_admin_pages_and_persisted_voting_config(site):
    from stove_guard.web.pages import PAGES

    client, service = site["client"], site["service"]
    client.login("admin", "Admin12345")
    for key, page in PAGES.items():
        response = client.get(page.path)
        assert response.status == 200, page.path
        assert f'data-page="{key}"' in response.text
    assert client.get("/account").status == 200
    html = client.get("/settings").text
    votes = {"flame_vote_window_seconds": "1.5", "person_vote_window_seconds": "2.5",
             "flame_vote_ratio": "0.7", "person_vote_ratio": "0.8", "min_vote_samples": "4"}
    assert all(f'name="{key}"' in html for key in votes)
    assert client.post("/settings", form={**votes, "csrf": client.csrf, "flame_heuristic": "on"}).status == 303
    runtime = service._create_runtime(site["storage"].get_camera(1))
    assert runtime.temporal.config.flame_window == 1.5
    assert runtime.temporal.config.person_window == 2.5
    assert runtime.temporal.config.flame_ratio == .7
    assert runtime.temporal.config.person_ratio == .8
    assert runtime.temporal.config.min_samples == 4
    assert service.load_settings()["min_vote_samples"] == 4
    assert runtime.machine.thresholds.notice_seconds == 8
    assert service.thresholds().notice_seconds == 60


def test_rapid_monitor_sessions_release_workers(site):
    import time
    service = site["service"]
    for _ in range(10):
        service.start()
        worker = service._runtimes["1"]
        until = time.monotonic() + 5
        while not worker.frames and time.monotonic() < until:
            time.sleep(.01)
        assert worker.frames > 0
        service.pause_monitor()
        assert not worker.is_running() and worker.source is None and not service._runtimes


def test_decision_history_and_legacy_records(site):
    client, db = site["client"], site["storage"]
    client.login("admin", "Admin12345")
    event = db.open_event(camera_id="1", started_at=utc_now(), source_kind="video")
    path = f"/events/{event}"
    assert "未保存分级判定依据" in client.get(path).text
    db.add_event_action(event, action="decision", detail="轻提示 8 秒")
    db.add_event_action(event, action="decision", detail="警示 16 秒 <条件>")
    text = client.get(path).text
    assert "轻提示 8 秒" in text and "警示 16 秒 &lt;条件&gt;" in text
    assert "<条件>" not in text and "未保存分级判定依据" not in text


def test_report_requires_original_artifact(tmp_path):
    from stove_guard.web.flame_evidence import frozen_holdout
    root = Path(__file__).resolve().parents[1]
    assert "57.70%" in frozen_holdout(root)
    assert not frozen_holdout(tmp_path)
    rel = Path("docs/evidence/flame_trials/eipm_frozen/holdout_results.json")
    (tmp_path / rel).parent.mkdir(parents=True)
    (tmp_path / rel).write_bytes((root / rel).read_bytes().replace(b"0.577", b"0.677"))
    assert not frozen_holdout(tmp_path)


def test_local_maintenance_round_trip_and_rollback(site):
    from stove_guard.persistence.backups import snapshots
    c, db, service = site["client"], site["storage"], site["service"]
    c.login("admin", "Admin12345")
    viewer = Client(c.port)
    viewer.login("viewer", "Viewer12345")
    for route in ("/settings/backup", "/settings/restore"):
        assert c.post(route, form={}).status == 403
        assert viewer.post(route, form={"csrf": viewer.csrf}).status == 403
    assert snapshots(db) == []
    service.update_settings({"sound_volume": 37})
    result = c.post("/settings/backup", form={"csrf": c.csrf})
    assert result.headers["location"].endswith("#maintenance")
    saved = snapshots(db)[0][1]
    assert saved in c.get("/settings").text
    service.update_settings({"sound_volume": 86})
    event = _open_event(db)
    form = {"csrf": c.csrf, "snapshot": saved, "confirmed": "yes"}
    assert "err=" in c.post("/settings/restore", form=form).headers["location"]
    db.close_event(event, ended_at=utc_now(), end_reason="test")
    assert "err=" in c.post("/settings/restore", form={**form, "confirmed": ""}).headers["location"]
    assert len(snapshots(db)) == 1
    assert c.post("/settings/restore", form=form).headers["location"] == "/login?restored=1"
    assert service.settings["sound_volume"] == 37 and not db.get_event(event)
    assert viewer.get("/api/state").status == 401 and not db.query("SELECT * FROM sessions")
    c.login("admin", "Admin12345")
    before = snapshots(db)[0][1]
    assert before.startswith("before-")
    form.update(csrf=c.csrf, snapshot=before)
    assert c.post("/settings/restore", form=form).headers["location"] == "/login?restored=1"
    assert db.get_event(event) and service.settings["sound_volume"] == 86


def test_local_maintenance_refuses_changed_or_busy(site):
    c, db, service = site["client"], site["storage"], site["service"]
    name = service.maintain_database()
    service.update_settings({"sound_volume": 57})
    with (db.path.parent / "backups" / name).open("ab") as f:
        f.write(b"invalid")
    with pytest.raises(ValueError, match="校验失败"):
        service.maintain_database(name)
    assert db.get_setting("sound_volume") == 57
    with service.images.lock, pytest.raises(ValueError, match="正在检测"):
        service.maintain_database()
    service.start()
    with pytest.raises(ValueError, match="停止监测"):
        service.maintain_database()
    service.pause()
    with pytest.raises(ValueError, match="未找到"):
        service.maintain_database("../" + name)
    db.set_setting("notice_seconds", 0)
    with pytest.raises(ValueError, match="范围"):
        service.maintain_database()


def test_diagnostics_admin_and_redaction(site, monkeypatch):
    from stove_guard import diagnostics
    c, service = site["client"], site["service"]
    url = "/api/export/diagnostics.json"
    assert c.get(url).status == 401
    c.login("viewer", "Viewer12345")
    assert c.get(url).status == 403
    c.login("admin", "Admin12345")
    monkeypatch.setattr(diagnostics, "resources", lambda: {"total": 8192, "used": 8100})
    state = service.status()
    state["cameras"] = [{"name":"private-camera", "source":"private-video", "error":"out of memory private-log"}]
    monkeypatch.setattr(service, "status", lambda: state)
    result = c.get(url)
    assert result.status == 200 and "attachment" in result.headers["content-disposition"]
    assert "private-" not in result.text and c.session_token not in result.text
    assert "显存" in result.text and result.json()["sources"][0]["fault"]


def test_local_hour_grouping_separates_sources(site):
    db = site["storage"]
    now = utc_now()
    for kind in ("live", "demo", "demo"):
        ident = db.open_event(camera_id="1", started_at=now, source_kind=kind)
        db.escalate_event(ident, level="emergency")
        db.close_event(ident, ended_at=now, end_reason="test")
    for kind, count in (("live", 1), ("demo", 2), ("video", 0), (None, 3)):
        hours = db.summarize_events(source_kind=kind)["hourly"]
        assert len(hours) == 24 and sum(hours) == hours[now.astimezone().hour] == count


def test_restore_serializes_other_web_requests(site, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    c, service = site["client"], site["service"]
    c.login("admin", "Admin12345")
    other = Client(c.port)
    other.login("admin", "Admin12345")
    name = service.maintain_database()
    ready, release = threading.Event(), threading.Event()
    original = service.maintain_database

    def controlled(selected):
        ready.set()
        assert release.wait(5)
        return original(selected)

    monkeypatch.setattr(service, "maintain_database", controlled)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(c.post, "/settings/restore",
                             form={"snapshot": name, "confirmed": "yes", "csrf": c.csrf})
        try:
            assert ready.wait(5)
            assert other.post("/settings/backup", form={"csrf": other.csrf}).status == 409
            assert other.get("/api/state").status == 409
        finally:
            release.set()
        assert future.result().headers["location"] == "/login?restored=1"
    assert other.get("/api/state").status == 401
