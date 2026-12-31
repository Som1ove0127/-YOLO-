"""HTTP routes for the local console: pages plus a small JSON API.

Every page is rendered on the server; the browser only polls ``/api/state`` and
``/api/frame/<id>`` for live updates, which keeps the UI usable on a LAN machine
without internet access.
"""

from __future__ import annotations

import csv
import base64
import binascii
from datetime import datetime, timedelta, timezone
import io
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Sequence
from urllib.parse import quote

from ..detector import Zone, default_zones
from ..notifier import AlertPayload, suppression_reason
from ..state_machine import LEVEL_LABELS, STATE_LABELS
from ..service import SIMULATION_LIMITS
from ..storage import EVENT_SOURCES, StorageError, source_kind
from . import charts
from . import html as H
from .http import HTTPError, Request, Response, Router

LEVEL_TONES = {"notice": "warn", "warning": "warn", "emergency": "danger"}
MAX_PAGE_SIZE = 50
PROJECT_ROOT = Path(__file__).resolve().parents[3]
SOURCE_OPTIONS = [*EVENT_SOURCES.items(), ("all", "全部来源（含仿真）")]


def _ack_rate(totals: dict[str, Any]) -> str:
    if not totals["events"]:
        return "—"
    ratio = 100 * totals["acked"] / totals["events"]
    if 99.99 < ratio < 100:
        return "＞99.99%"
    if 0 < ratio < 0.01:
        return "＜0.01%"
    return f"{ratio:.2f}".rstrip("0").rstrip(".") + "%"


def _source_filter(req: Request, default: str) -> str | None:
    value = req.param("source", default=default)
    if value == "all":
        return None
    if value not in EVENT_SOURCES:
        raise HTTPError(400, "事件来源无效")
    return value


class Site:
    """Bundle of long-lived objects shared by all request handlers."""

    def __init__(self, storage: Any, service: Any, notifier: Any, auth: Any, root: Path | str) -> None:
        self.storage = storage
        self.service = service
        self.notifier = notifier
        self.auth = auth
        self.root = Path(root).resolve()


# --------------------------------------------------------------------- helpers
def _synthetic_source(camera: dict[str, Any]) -> bool:
    source = camera.get("source") or ""
    if isinstance(source, dict):
        return str(source.get("kind", "")).lower() in {"synthetic", "simulated", "sim"}
    return str(source).lower().startswith("synthetic") or bool(camera.get("simulated"))


def _exemption_form(event: dict[str, Any] | None, csrf: str) -> str:
    if not event or event.get("ended_at"):
        return ""
    return f'''<form method="post" action="/events/{int(event['id'])}/exempt" class="inline-form exempt-form">
<input type="hidden" name="csrf" value="{H.esc(csrf)}">
<label>提醒豁免 <select name="minutes" aria-label="提醒豁免时长">
<option value="10">10 分钟</option><option value="20">20 分钟</option>
<option value="30" selected>30 分钟</option></select></label>
<button class="btn btn-secondary" type="submit">暂时不打扰</button></form>
<p class="muted" data-exempt-status>继续计时和分级，到期风险持续会补报。豁免不代表安全。</p>'''


def _local_midnight(days_ago: int = 0) -> str:
    local_now = datetime.now().astimezone()
    midnight = local_now.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=days_ago)
    return midnight.astimezone(timezone.utc).isoformat(timespec="seconds")


def _parse_day(value: str, end_of_day: bool = False) -> str | None:
    if not value:
        return None
    try:
        parsed = datetime.strptime(value.strip(), "%Y-%m-%d")
    except ValueError:
        return None
    local_tz = datetime.now().astimezone().tzinfo
    moment = parsed.replace(tzinfo=local_tz)
    if end_of_day:
        moment = moment + timedelta(days=1) - timedelta(seconds=1)
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def _bool_param(value: str) -> bool | None:
    text = (value or "").strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return None


def _duration(event: dict[str, Any]) -> str:
    start = event.get("started_at")
    end = event.get("ended_at")
    if not start:
        return "—"
    try:
        begun = datetime.fromisoformat(str(start))
        finish = datetime.fromisoformat(str(end)) if end else datetime.now(timezone.utc)
        seconds = max(0.0, (finish - begun).total_seconds())
    except ValueError:
        return "—"
    return H.fmt_seconds(seconds)


def _csv_response(header: Sequence[str], rows: Sequence[Sequence[Any]], filename: str) -> Response:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(header)
    for row in rows:
        writer.writerow(row)
    data = ("\ufeff" + buffer.getvalue()).encode("utf-8")
    response = Response(status=200, body=data, content_type="text/csv; charset=utf-8")
    response.headers.append(("Content-Disposition", f'attachment; filename="{filename}"'))
    return response


def _safe_next(value: str) -> str:
    value = (value or "").strip()
    if not value.startswith("/") or value.startswith("//"):
        return "/"
    return value


def _zone_text(raw: Any) -> str:
    try:
        points = json.loads(raw) if isinstance(raw, str) else raw
    except (ValueError, TypeError):
        points = []
    if not points:
        return ""
    return json.dumps(points, ensure_ascii=False)


def _parse_zone(text: str, name: str) -> list[list[float]] | None:
    text = (text or "").strip()
    if not text:
        return None
    try:
        points = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"{name} 不是合法 JSON：{exc}") from exc
    if not isinstance(points, list) or not points:
        raise ValueError(f"{name} 至少需要 3 个点")
    zone = Zone.from_dict(points, name)
    if not zone.is_valid:
        raise ValueError(f"{name} 的点坐标必须在 0–1 之间且不少于 3 个")
    return zone.points


def _level_label(level: str) -> str:
    return LEVEL_LABELS.get(level, level)


# ---------------------------------------------------------------------- router
def build_router(site: Site) -> Router:
    router = Router()

    def render(
        req: Request,
        active: str,
        title: str,
        body: str,
        *,
        status: int = 200,
        error: str = "",
        flash: str = "",
        refresh: int = 0,
    ) -> Response:
        return Response.html(
            H.page(
                title,
                body,
                user=req.user,
                active=active,
                flash=flash or req.query.get("flash", ""),
                error=error or req.query.get("err", ""),
                csrf=req.csrf_token,
                refresh=refresh,
            ),
            status=status,
        )

    # ------------------------------------------------------------------ session
    def _login_form(next_url: str, username: str = "", error: str = "") -> Response:
        message = f'<p class="login-error" role="alert">{H.esc(error)}</p>' if error else ""
        body = f"""
<div class="login-shell">
  <div class="login-card">
    <div class="login-brand"><span class="brand-mark" aria-hidden="true"><i></i></span>
      <div><h1>灶台守护</h1><p>登录本机监测控制台</p></div></div>
    {message}
    <form method="post" action="/login" class="stack" data-login>
      <input type="hidden" name="next" value="{H.esc(next_url)}">
      <label class="field"><span>用户名</span>
        <input type="text" name="username" value="{H.esc(username)}" autocomplete="username" required></label>
      <label class="field"><span>密码</span>
        <input type="password" name="password" autocomplete="current-password" required></label>
      <div class="login-options" hidden>
        <label><input type="checkbox" data-remember>记住用户名</label>
        <label><input type="checkbox" data-reveal>显示密码</label>
      </div>
      {H.submit("登录", "primary")}
    </form>
    <p class="hint">使用本机账号登录。首次启动桌面端时设置管理员密码，命令行部署请查看启动终端。</p>
  </div>
</div>"""
        return Response.html(H.page("登录", body, user=None, active=""), status=401 if error else 200)

    def login_page(req: Request) -> Response:
        next_url = _safe_next(req.query.get("next", "/"))
        if req.user:
            return Response.redirect(next_url)
        return _login_form(next_url)

    def login_submit(req: Request) -> Response:
        next_url = _safe_next(req.param("next", default="/"))
        try:
            user, token = site.auth.login(req.param("username"), req.param("password"))
        except Exception as exc:  # noqa: BLE001 - AuthError and friends
            return _login_form(next_url, req.param("username"), str(exc) or "登录失败")
        response = Response.redirect(next_url)
        response.with_cookie("sg_session", token, max_age=int(site.auth.session_ttl_seconds))
        site.storage.log("login", f"用户 {user['username']} 登录", level="info")
        return response

    def logout(req: Request) -> Response:
        site.auth.logout(req.session_token)
        response = Response.redirect("/login?flash=" + quote("已退出登录"))
        response.with_cookie("sg_session", "", max_age=0)
        return response

    # ----------------------------------------------------------------- overview
    def image_page(req: Request) -> Response:
        trial = ""
        if (PROJECT_ROOT / IMAGE_TRIAL).is_file():
            trial = H.field("本次火焰模型", "image_model", "current", kind="select",
                            options=[("current", "当前监测配置"), ("v11", "V11 · 图片实验")],
                            hint="切换后可用同一张图复测，不影响视频监测。")
        body = f'''
<section class="hero"><div><h1>本地图片检测</h1><p class="muted">识别火焰、人体和锅具。图片仅在本机处理，无需启动摄像头。</p></div></section>
<form id="image-detection-form" class="image-workspace" action="/api/detect-image" method="post">
  <input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">
  <section class="card image-canvas">
    <div class="work-head"><h2>图片与检测框</h2>
      <div class="image-tools">
        <button type="button" id="image-compare" class="btn btn-small" hidden>查看原图</button>
        <button type="button" class="btn btn-small" data-enlarge="image-detection-preview" id="image-expand" hidden>放大查看</button>
      </div>
    </div>
    <div id="image-drop" class="image-detection-preview">
      <input id="detection-file" type="file" name="image" accept="image/jpeg,image/png,image/webp" required aria-describedby="image-file-help">
      <label for="detection-file" id="image-placeholder">
        <svg viewBox="0 0 64 56" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><rect x="5" y="7" width="47" height="42" rx="7"/><circle cx="19" cy="20" r="4"/><path d="m6 41 12-10 8 6 12-14 14 15"/><path d="M51 2v14m-7-7h14"/></svg>
        <strong>选择图片或拖到这里</strong><span>JPG、PNG、WebP · 最大 10 MB</span>
      </label>
      <img id="image-detection-preview" alt="所选图片预览" hidden>
    </div>
    <div class="work-head image-file-bar"><span id="image-filename" class="muted">尚未选择图片</span>
      <label class="btn btn-secondary" for="detection-file">选择图片</label>
    </div>
  </section>
  <section class="card image-inspector">
    <h2>检测设置</h2>
    {trial}
    <button type="submit" class="btn btn-primary">开始检测</button>
    <p id="image-detection-status" role="status" aria-live="polite">选图后点击开始检测，首次加载模型可能较慢。</p>
    <noscript><p>请启用浏览器 JavaScript 后再检测。</p></noscript>
    <h2>检测结果</h2>
    <div id="image-detection-results" aria-live="polite"><p class="muted">等待检测。这里将显示三类目标的检测状态、置信度和框坐标。</p></div>
  </section>
</form>
<p id="image-file-help" class="hint">最多 2000 万像素，长边超过 1600 像素会等比例缩小。按整张图片检测，不套用摄像头区域。图片默认不保存。</p>
<section class="card boundary-note"><h2>单张图片的能力边界</h2><p>图片检测展示当前可见目标及模型状态。单张图片无法判断人员离开时长、锅内液位或真实干烧，不触发离人计时、不写入预警记录，也不发送通知。</p><p>自动发现优先使用火焰 R13 和锅具 R15，实际加载的版本见检测结果。蓝色灶火仍有漏检，尚未通过实际厨房泛化验证。“模型已加载”仅表示后端可运行，“未检测到”不能解释为安全。自定义权重的验证状态需单独核对。</p></section>'''
        return render(req, "images", "本地图片检测", body)

    def detect_image(req: Request) -> Response:
        import warnings
        import cv2
        import numpy as np
        from PIL import Image, ImageOps, UnidentifiedImageError

        raw = req.form.get("image_base64")
        if not isinstance(raw, str) or not raw:
            return Response.json({"error": "请选择图片后再检测"}, 400)
        if len(raw) > 14 * 1024 * 1024:
            return Response.json({"error": "图片不能超过 10 MB"}, 413)
        try:
            data = base64.b64decode(raw, validate=True)
            if len(data) > 10 * 1024 * 1024:
                return Response.json({"error": "图片不能超过 10 MB"}, 413)
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(data)) as image:
                    if image.format not in {"JPEG", "PNG", "WEBP"}:
                        raise ValueError("仅支持 JPG、PNG 和 WebP 图片")
                    if image.width * image.height > 20_000_000:
                        raise ValueError("图片不能超过 2000 万像素")
                    original_size = list(image.size)
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    image.thumbnail((1600, 1600))
                    frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        except (ValueError, OSError, binascii.Error, UnidentifiedImageError, Image.DecompressionBombWarning, Image.DecompressionBombError):
            return Response.json({"error": "图片无效、格式不支持或尺寸过大，请重新选择 JPG、PNG 或 WebP"}, 400)
        try:
            choice = req.param("image_model", default="current")
            if choice not in {"current", "v11"}:
                return Response.json({"error": "图片模型选项无效"}, 400)
            result = site.service.detect_image(frame, trial=True) if choice == "v11" else site.service.detect_image(frame)
        except RuntimeError as exc:
            return Response.json({"error": str(exc)}, 409)
        except Exception:
            return Response.json({"error": "模型检测失败，请检查本地模型配置后重试"}, 503)
        jpeg = result.pop("jpeg")
        result["image"] = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        result["original_size"] = original_size
        return Response.json(result)

    def _monitor_controls(req: Request, status: dict[str, Any], *, full: bool = False, compact: bool = False) -> str:
        state = status.get("monitor", {}).get("state", "stopped")
        running = state == "running"
        stopping = state == "stopping"
        label = "监测运行中" if running else "正在停止监测" if stopping else "监测已停止 · 待机"
        detail = ("正在采集已启用的视频源并执行检测。" if running else
                  "仍有任务正在退出，请稍后再次点击停止，完成前不能重新启动。" if stopping else
                  "摄像头待机，视频分析可独立运行。")
        controls = f'<p class="muted">普通用户可查看状态，由管理员控制监测启停。</p>'
        if req.is_admin:
            controls = f'''<div class="monitor-switch-actions">
<form method="post" action="/monitor/start" data-monitor-start {"hidden" if running or stopping else ""}>
{('<input type="hidden" name="origin" value="overview">' if compact else '')}
<input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">
<button class="btn btn-primary" type="submit" title="启动所有已启用的视频源，画面筛选不影响监测范围">开始监测</button></form>
<form method="post" action="/monitor/stop" data-monitor-stop {"" if running or stopping else "hidden"}>
<input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">
<button class="btn btn-secondary" type="submit">停止监测</button></form>
{H.link("仅检测本地图片", "/images", "default")}</div>'''
        if compact:
            scope = '<small class="monitor-scope">启动所有已启用设备</small>' if req.is_admin else ""
            return f'''<div class="monitor-strip" data-monitor-control data-monitor-state="{H.esc(state)}">
<span class="monitor-switch-status" data-monitor-label role="status" aria-live="polite">{H.esc(label)}</span>
<span class="hint" data-monitor-detail>{H.esc(detail)}</span>
{controls}{scope}{H.link("监测开关说明", "/monitor")}</div>'''
        return f'''<section class="card monitor-switch" data-monitor-control data-monitor-state="{H.esc(state)}" aria-labelledby="monitor-switch-title">
<div><h2 id="monitor-switch-title">监测开关</h2><p class="monitor-switch-status" data-monitor-label role="status" aria-live="polite">{H.esc(label)}</p>
<p class="muted" data-monitor-detail>{H.esc(detail)}</p></div>{controls}
<p class="hint">停止监测会结束摄像头计时，正在分析的视频继续播放。关闭网页不会停止监测。</p>
{'' if full else H.link("打开监测开关页面", "/monitor")}</section>'''

    def monitor_page(req: Request) -> Response:
        status = site.service.status()
        body = f'''<section class="hero"><div><h1>监测开关</h1><p class="muted">需要值守时再开启，用完停止，释放摄像头和推理任务。</p></div>{H.link("返回实时画面", "/", "default")}</section>
{_monitor_controls(req, status, full=True)}
<section class="card"><h2>按需使用</h2><ul>
<li>控制台启动后默认待机，查看记录、统计和设置不会开启监测。</li>
<li>开始监测后运行设备管理中已启用的视频源，包含真实摄像头与三维仿真。</li>
<li>实时摄像头按当前设置计时（{site.service.thresholds().label()}）。场景仿真使用压缩计时，离人 {SIMULATION_LIMITS.label()} 依次触发轻提示、警示和紧急。仿真记录单独标记，不计入实时统计。</li>
<li>停止监测只结束对应设备的事件，保留截图和处置记录。视频分析在独立页面启停。</li>
<li>本地图片检测按点击执行，可在监测停止时单独使用。</li>
<li>网页服务保持待机以便再次开启。桌面端可从托盘退出，命令行启动时按 Ctrl+C 退出。</li>
</ul></section>'''
        return render(req, "monitor", "监测开关", body)

    def monitor_start(req: Request) -> Response:
        try:
            site.service.start()
        except RuntimeError as exc:
            return Response.redirect("/monitor?err=" + quote(str(exc)))
        if req.param("origin") == "overview":
            return Response.redirect("/")
        return Response.redirect("/monitor?flash=" + quote("已开始监测，请到总览查看各视频源状态"))

    def monitor_stop(req: Request) -> Response:
        try:
            site.service.pause_monitor(user=req.user["username"])
        except RuntimeError as exc:
            return Response.redirect("/monitor?err=" + quote(str(exc)))
        return Response.redirect("/monitor?flash=" + quote("已停止监测并释放视频源，重新启动后重新计时"))

    def overview(req: Request) -> Response:
        status = site.service.status()
        active_rows = site.storage.query("SELECT * FROM events WHERE ended_at IS NULL ORDER BY id DESC")
        active_by_camera = {str(row["camera_id"]): row for row in active_rows}
        today = site.storage.summarize_events(start=_local_midnight(0), source_kind="live")
        recent = site.storage.list_events(limit=8)

        camera_cards = []
        runtime_by_id = {str(item.get("camera_id")): item for item in status["cameras"]}
        camera_rows = site.storage.list_cameras()
        videos = sum(source_kind(row.get("source")) == "video" for row in camera_rows)
        # Keep live inputs first during monitoring. In standby show the labelled
        # demonstration cover before inactive cameras.
        standby = status.get("monitor", {}).get("state") == "stopped"
        for row in sorted(camera_rows, key=_synthetic_source, reverse=standby):
            camera = runtime_by_id.get(str(row["id"]))
            if camera is None:
                # Configured but never started: show the device, never imply safety.
                camera = {
                    "camera_id": str(row["id"]),
                    "name": row.get("name"),
                    "kitchen": row.get("kitchen"),
                    "location": row.get("location"),
                    "source": row.get("source"),
                    "inference_fps": row.get("inference_fps"),
                    "running": False,
                    "state": "init",
                    "state_label": "未启动",
                    "level": "none",
                    "elapsed_seconds": 0.0,
                    "simulated": False,
                    "error": "等待监测服务启动" if row.get("enabled") else "设备已停用",
                }
            event = active_by_camera.get(str(camera["camera_id"]))
            camera = {**camera, "source": row.get("source")}
            limits = site.service.monitor_limits(row["source"]).as_dict()
            camera_cards.append(_camera_card(req, camera, event, limits, overview=True))
        shortcut = ""
        sim = next((row for row in camera_rows if row["enabled"] and str(row["source"]).startswith("synthetic")), None)
        if req.is_admin and sim and any(row["enabled"] and source_kind(row["source"]) == "live" for row in camera_rows):
            available = standby and status["monitor"].get("replay_state") in {None, "stopped", "ended"}
            shortcut = (f'<div data-simulation-only {"" if available else "hidden"}>'
                        + quick_start(req, sim["id"], "仅运行仿真", SIMULATION_LIMITS.as_dict(), secondary=True)
                        + "</div>")
        library = ""
        if videos:
            library = f'<a class="library-link" href="/defense">视频库 · {videos} ↗</a>'
        if not camera_cards:
            empty_help = (f'请先到{H.link("设备管理", "/cameras")}添加视频源。' if req.is_admin else
                          '请联系管理员添加视频源。')
            camera_cards.append(
                H.card(
                    "还没有摄像头",
                    f'<p class="muted">{empty_help}也可以直接使用{H.link("本地图片检测", "/images")}。</p>',
                )
            )

        totals = today["totals"]
        summary_cards = "".join(
            H.card(
                label,
                f'<p class="metric">{value}</p>{sub}',
                classes="metric-card",
            )
            for label, value, sub in (
                ("今日预警 · 实时摄像头", totals["events"], f'<p class="muted">轻提示 {totals["notice"]} · 警示 {totals["warning"]} · 紧急 {totals["emergency"]}</p>'),
                ("已确认", _ack_rate(totals), f'<p class="muted">确认 {totals["acked"]} / {totals["events"]}</p>'),
                ("平均持续", H.fmt_seconds(totals["avg_duration_seconds"]) if totals["avg_duration_seconds"] is not None else "—", '<p class="muted">从离人开始到结束</p>'),
                ("未结束", sum(r["source_kind"] == "live" for r in active_rows), '<p class="muted">实时摄像头的规则事件</p>'),
            )
        )

        body = f"""
<section class="kitchen-title">
  <h1>厨房监控</h1>
  {_monitor_controls(req, status, compact=True)}
  {shortcut}
  <div class="source-switch" title="仅切换显示，开始监测将启动全部启用的设备" role="group" aria-label="筛选画面，不改变监测状态" hidden>
    <button type="button" data-view="all" aria-pressed="true">全部</button>
    <button type="button" data-view="real" aria-pressed="false">实时画面</button>
    <button type="button" data-view="video" aria-pressed="false">本地回放</button>
    <button type="button" data-view="demo" aria-pressed="false">场景仿真</button>
  </div>
  {library}
</section>
<section class="grid grid-cameras monitor-workspace" aria-label="监测画面">{"".join(camera_cards)}</section>
<div class="card" data-empty-sources hidden>暂无监测画面。<a href="/defense">打开本地视频库</a> 或 <a href="/events?source=video">查看回放记录</a></div>
<section class="grid grid-4 overview-metrics" id="overview-metrics">{summary_cards}</section>
<div id="recent-events">{H.card("最近记录", _events_table(recent, camera_names={str(row["id"]): str(row.get("name") or row["id"]) for row in camera_rows}), subtitle="全部来源 · 最近 8 条", actions=H.link("全部记录", "/events"))}</div>
<section class="card boundary-note"><h2>现场说明</h2>
<p class="muted">视觉系统不能证明锅内已干烧，只能提示「有火且作业区无人达到阈值」。仿真源（synthetic）用于验证计时和分级逻辑，不是真实厨房数据，不能用于报告精度。</p></section>
"""
        return render(req, "overview", "总览", body)

    # ---------------------------------------------------------- models / data
    from .model_panel import panel, resources
    from .training_view import render as render_training_view
    from ..profiles import FLAME, IMAGE_TRIAL, POT, model_key

    def select_models(req: Request) -> Response:
        try:
            changes = {}
            for key, catalog in (("weights_path", FLAME), ("cookware_weights_path", POT)):
                choice = req.param(key)
                if choice == "keep":
                    continue
                if choice == "auto":
                    changes[key] = ""
                elif choice in catalog and (PROJECT_ROOT / catalog[choice]).is_file():
                    changes[key] = catalog[choice]
                else:
                    raise ValueError("所选权重不可用")
            zoom = req.param("stove_zoom", default="keep")
            if zoom != "keep":
                if zoom not in {"on", "off"}:
                    raise ValueError("灶台局部复查模式无效")
                changes["stove_zoom"] = zoom == "on"
            lighting = req.param("lighting", default="keep")
            if lighting != "keep":
                if lighting not in {"auto", "off"}:
                    raise ValueError("低照度模式无效")
                changes["low_light"] = lighting == "auto"
            confidence = req.param("confidence")
            if confidence != "keep":
                if confidence not in {"0.35", "0.50"}:
                    raise ValueError("阈值无效")
                changes["cookware_confidence"] = float(confidence)
            if changes:
                site.service.select_models(changes)
        except (ValueError, StorageError) as exc:
            return Response.redirect("/models?err=" + quote(str(exc)))
        return Response.redirect("/models?flash=" + quote("检测配置已保存"))

    def models_page(req: Request) -> Response:
        code_root = PROJECT_ROOT
        dataset_root = site.root / "data" / "raw" / "gc_kitchen_annotation_v6_yolov8"
        dataset_yaml = dataset_root / "data.yaml"
        if not dataset_yaml.is_file():
            packaged_dataset = code_root / "data" / "raw" / "gc_kitchen_annotation_v6_yolov8"
            if (packaged_dataset / "data.yaml").is_file():
                dataset_root = packaged_dataset
                dataset_yaml = dataset_root / "data.yaml"
        image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        split_rows: list[list[str]] = []
        class_names: list[str] = []
        license_name = "—"
        source_url = "https://universe.roboflow.com/sojib-ldk6u/gc_kitchen_annotation/dataset/6"
        dataset_ready = dataset_yaml.is_file()
        parse_error = ""
        if dataset_ready:
            try:
                import yaml

                metadata = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8")) or {}
                raw_names = metadata.get("names", [])
                if isinstance(raw_names, dict):
                    class_names = [str(raw_names[key]) for key in sorted(raw_names, key=lambda value: int(value))]
                elif isinstance(raw_names, list):
                    class_names = [str(value) for value in raw_names]
                roboflow = metadata.get("roboflow", {}) or {}
                license_name = str(roboflow.get("license") or "未在 data.yaml 中声明")
                source_url = str(roboflow.get("url") or source_url)
                for split in ("train", "valid", "test"):
                    image_dir = dataset_root / split / "images"
                    count = sum(1 for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in image_suffixes) if image_dir.is_dir() else 0
                    split_rows.append([split, str(count), "已找到" if image_dir.is_dir() else "目录缺失"])
            except Exception as exc:  # noqa: BLE001 - status page should remain available
                parse_error = f"{type(exc).__name__}: {exc}"
                dataset_ready = False

        runtime = site.service.status()
        class_rows = [[str(index), H.esc(name)] for index, name in enumerate(class_names)]
        split_table = H.table(["数据划分", "图像数", "状态"], split_rows) if dataset_ready else H.empty_state("尚未在 data/raw 中发现已审计的 gc_kitchen_annotation v6 数据集。")
        classes_table = H.table(["类别编号", "原始类别"], class_rows) if class_rows else H.empty_state("没有可读取的类别定义。")
        dataset_status = H.pill("本地数据已就位", "ok") if dataset_ready else H.pill("未就绪", "warn")
        dataset_detail = f"Roboflow Universe · v6 · {H.esc(license_name)} · {dataset_status}"
        if parse_error:
            dataset_detail += f'<p class="fault-line">读取数据集元信息失败：{H.esc(parse_error)}</p>'
        dataset_detail += f'<p><a href="{H.esc(source_url)}" target="_blank" rel="noopener">查看数据来源与许可</a></p>'

        prepared_root = site.root / "data" / "processed" / "gc_kitchen_stove_state_v2"
        if not (prepared_root / "data.yaml").is_file():
            packaged_prepared = code_root / "data" / "processed" / "gc_kitchen_stove_state_v2"
            if (packaged_prepared / "data.yaml").is_file():
                prepared_root = packaged_prepared
        prepared_manifest = prepared_root / "preparation_manifest.json"
        if (prepared_root / "data.yaml").is_file() and prepared_manifest.is_file():
            try:
                prepared_data = json.loads(prepared_manifest.read_text(encoding="utf-8"))
                split_counts = []
                for split_name in ("train", "val", "test"):
                    split_report = prepared_data.get("splits", {}).get(split_name, {})
                    kept = int(split_report.get("images", {}).get("images_included", 0))
                    split_counts.append(f"{split_name} {kept}")
                prepared_status = (
                    f'<p>{H.pill("已生成", "ok")} 三类灶火状态数据准备集</p>'
                    f'<p class="muted">保留样本：{H.esc(" · ".join(split_counts))}</p>'
                    '<p class="muted">公开 test 只可用于探索性诊断，不能作为独立场景泛化结果。</p>'
                )
            except (OSError, ValueError, TypeError) as exc:
                prepared_status = f'<p class="fault-line">准备清单读取失败：{H.esc(exc)}</p>'
        else:
            prepared_status = '<p>尚未生成灶火状态训练准备集。</p><p class="muted">可运行 <code>python scripts/prepare_gc_kitchen.py</code> 生成带逐图映射清单的数据副本。</p>'

        settings = site.service.settings
        config = site.service._detector_config({}, project_root=code_root)
        configured_weights = config.weights or ""
        weights_path = Path(configured_weights) if configured_weights else None
        weights_exists = bool(weights_path and weights_path.is_file())
        flame_status = (
            f'<p>当前火焰权重</p><p class="muted"><code>{H.esc(configured_weights)}</code></p>'
            if weights_exists
            else "尚未发现可用的专用火焰权重。当前仿真或 COCO 路径不代表已训练灶火模型。"
        )
        coco_path = Path(config.coco_model) if config.coco_model else None
        person_status = (
            "本机已找到配置的 COCO 权重，可作为 person 类基线；仍需在本机灶台视角验证。"
            if coco_path and coco_path.is_file()
            else "本机未找到配置的 COCO 权重文件。当前不能确认 person 检测已可运行。"
        )
        custom_detectors = [
            item.get("detector") or {}
            for item in runtime.get("cameras", [])
            if source_kind(item.get("source")) != "demo" and str((item.get("detector") or {}).get("mode")) == "custom"
        ]
        if custom_detectors:
            person_available = all(
                bool(detector.get("person_backend_loaded"))
                or any(str(name).casefold() == "person" for name in detector.get("class_names", []))
                for detector in custom_detectors
            )
            person_status = (
                "自定义火焰模型与 person 检测模型均已加载；仍需用目标灶台视角验证人员区域判定。"
                if person_available
                else "自定义模型当前未显示可用的 person 类检测后端，人体在位不能判为已验证。"
            )

        cookware_data_root = code_root / "data/processed/kitchen_safety_pot_v2_grouped"
        cookware_split_rows = []
        cookware_data_ready = (cookware_data_root / "data.yaml").is_file()
        if cookware_data_ready:
            for split_name in ("train", "val", "test"):
                image_dir = cookware_data_root / "images" / split_name
                image_count = sum(1 for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in image_suffixes) if image_dir.is_dir() else 0
                cookware_split_rows.append([split_name, str(image_count), "已找到" if image_dir.is_dir() else "目录缺失"])
        cookware_path = config.cookware_weights or "未发现锅具权重"
        cookware_exists = bool(config.cookware_weights and Path(cookware_path).is_file())
        cookware_detectors = [item.get("detector") or {} for item in runtime.get("cameras", [])]
        cookware_loaded = any(bool(item.get("cookware_backend_loaded")) for item in cookware_detectors)
        cookware_errors = [str(item.get("cookware_error")) for item in cookware_detectors if item.get("cookware_error")]
        if cookware_loaded:
            cookware_model_status = f'<p>{H.pill("后端已加载", "ok")} 单类 cookware 检测</p>'
        elif cookware_errors:
            cookware_model_status = f'<p>{H.pill("加载异常", "danger")} {H.esc(cookware_errors[0])}</p>'
        elif cookware_exists:
            cookware_model_status = f'<p>{H.pill("权重已找到", "ok")} 等待监测服务加载</p>'
        else:
            cookware_model_status = f'<p>{H.pill("未配置", "muted")} 请在设置中指定权重文件。</p>'
        cookware_model_status += f'<p class="muted"><code>{H.esc(str(cookware_path))}</code></p>'
        cookware_model_status += '<p class="muted">锅具检测只表示画面中是否检测到可见锅具，不判断锅内液位或干烧。</p>'
        cookware_dataset_status = (
            f'<p>{H.pill("数据已就位", "ok")} 单类 cookware，train / val / test 按来源组拆分</p>'
            if cookware_data_ready
            else '<p>本机未找到已准备的 Kitchen Safety v9 分组数据集。</p>'
        )
        cookware_dataset_status += (
            H.table(["划分", "图像数", "状态"], cookware_split_rows)
            if cookware_split_rows
            else ""
        )

        detector_rows = []
        for camera in runtime.get("cameras", []):
            if source_kind(camera.get("source")) == "demo":
                detector_rows.append([H.esc(camera["name"]), "场景仿真 · 无模型推理", "脚本", "脚本", "—"])
                continue
            detector = camera.get("detector") or {}
            names = {str(name).casefold() for name in detector.get("class_names", [])}
            mode = str(detector.get("mode") or "unknown")
            flame_state = ("加载异常" if detector.get("error") else "等待加载" if not detector.get("loaded") else
                           "火焰权重已加载" if mode == "custom" else "颜色先验兜底" if mode == "heuristic" else "COCO 模式")
            if detector.get("weights"):
                flame_state = model_key(detector["weights"], FLAME).upper() + " · " + flame_state
            if detector.get("warm_calls") or detector.get("warm_error"):
                flame_state += f" · R13 暖色复查 {detector['warm_calls']} 次，补检 {detector['warm_hits']} 帧"
                if detector.get("warm_error"):
                    flame_state += " · 暖色复查异常"
            person_state = "已加载" if detector.get("person_backend_loaded") or "person" in names else "未确认"
            if detector.get("cookware_backend_loaded"):
                pot_state = "已加载"
            elif detector.get("cookware_error"):
                pot_state = "加载异常"
            elif detector.get("cookware_weights"):
                pot_state = "等待加载"
            else:
                pot_state = "未配置"
            zoom_info = ""
            if detector.get("stove_zoom"):
                zoom_info = f" · 局部复查 {detector.get('zoom_calls', 0)} 次（V9 {detector.get('blue_calls', 0)} 次），失败 {detector.get('zoom_errors', 0)} 次" if detector.get("stove_zone") else " · 未标定灶台"
                if detector.get("blue_failed"):
                    zoom_info += " · V9 异常，已停用辅助模型"
            detector_rows.append([
                H.esc(camera.get("name") or camera.get("camera_id")),
                H.esc(flame_state + (f" · {detector['flame_input_size']} px" if detector.get("flame_input_size") else "") + zoom_info),
                H.esc(person_state),
                H.esc(model_key(detector["cookware_weights"], POT).upper() + " · " + pot_state if detector.get("cookware_weights") else pot_state),
                H.esc(detector.get("cookware_weights") or "—"),
            ])
        if not detector_rows:
            detector_rows = [["当前无运行摄像头", "—", "—", "—", H.esc(str(cookware_path) if cookware_exists else "—")]]
        try:
            training_html = render_training_view(code_root)
        except (OSError, ValueError, KeyError, TypeError):
            training_html = '<section class="card"><h2>训练分析台</h2><p class="muted">本机未找到可核对的完整训练证据。部署包可继续使用模型配置与历史说明。</p></section>'

        def configured_name(path, catalog=None):
            if not path:
                return "未配置"
            name = model_key(path, catalog).upper() if catalog else path.stem
            if name == "CUSTOM":
                name = "自定义 " + path.name
            return H.esc(name) + ("" if path.is_file() else "（文件缺失）")

        body = f"""
<section class="hero"><div><h1>模型与数据</h1>
<p class="muted"><strong>当前全局检测配置</strong>　火焰 {configured_name(weights_path, FLAME)}{" + R13 暖色复查" if config.warm_weights else ""}　·　锅具 {configured_name(Path(cookware_path) if config.cookware_weights else None, POT)}　·　人体 {configured_name(coco_path)}</p>
<p class="hint">自动发现优先使用 R18S 与 R13 组合、锅具 R15，人体默认使用 COCO YOLO11n。设备单独指定的权重优先。<a href="#backend-status">查看各设备加载状态</a></p></div></section>
{training_html}<script src="{H.asset('training.js')}" defer></script>
{panel(req, code_root, config, settings.get("low_light"))}
<section class="grid grid-2">
  {H.card("厨房火焰数据集", dataset_detail, subtitle="gc_kitchen_annotation v6")}
  {H.card("专用火焰权重", flame_status, subtitle="部署状态")}
</section>
<section class="grid grid-2">{H.card("训练准备集", prepared_status, subtitle="火焰 / 反光 / 无火状态 pilot")}</section>
<section class="grid grid-2">
  {H.card("锅具数据集", cookware_dataset_status, subtitle="Kitchen Safety System v9 · 单类映射")}
  {H.card("锅具模型", cookware_model_status, subtitle="独立 cookware 后端")}
</section>
<section class="grid grid-2" id="backend-status">
  {H.card("各检测系统运行状态", H.table(["设备", "火焰", "人体", "锅具", "锅具权重路径"], detector_rows), subtitle="各后端独立加载和显示")}
  {H.card("人员在位能力", f'<p>{person_status}</p><p class="muted">公开 v6 数据没有 person 类。当前视觉逻辑也不能判断锅内是否无水、温度是否过高或真实干烧。</p>')}
</section>
<section class="grid grid-2">
  {H.card("原始类别", classes_table, subtitle="数据源标签保持原样")}
  {H.card("数据划分", split_table, subtitle="按本地文件实际计数")}
</section>
<section class="card"><h2>评估边界</h2>
<p>该版本的文件完整性检查已通过，但近似图像跨越 train、valid、test 的风险较高。公开 test 划分暂不作为独立场景泛化结果。后续应记录按采集场次划分的测试数据；数据集本身没有人员、锅内干烧或无人时长真值。</p>
<p>早期火焰基线在跨来源蓝色灶火样例上存在漏检。另一公开数据的 fire 标签中还发现瓷盘等语义问题，不能直接合并标签重训或当作真实误报率依据。旧权重保留供对比，数据复核、跨来源诊断和失败样例见 <code>docs/火焰数据复核与跨来源评估.md</code>。</p>
<p class="muted">完整审计见 <code>docs/dataset_audit_gc_kitchen_v6.md</code>。训练映射和逐图记录见本地准备清单。人员检测继续使用单独的 person 基线。</p></section>
"""
        return render(req, "models", "模型与数据", body)

    def _camera_card(
        req: Request, camera: dict[str, Any], event: dict[str, Any] | None, settings: dict[str, Any],
        *, overview: bool = False,
    ) -> str:
        camera_id = str(camera.get("camera_id"))
        running = bool(camera.get("running"))
        state = str(camera.get("state") or "init")
        # A stopped device without an actual fault has no monitoring result.
        if not running and state != "fault":
            state = "init"
        level = str(camera.get("level") or "none") if state != "init" else "none"
        label = "未启动" if not running and state == "init" else STATE_LABELS.get(state, state)
        detector = camera.get("detector") or {}
        mode = _mode_label(str(detector.get("mode") or camera.get("mode") or "none")) if running else "尚未推理"
        is_simulated = _synthetic_source(camera)
        kind = "demo" if is_simulated else source_kind(camera.get("source"))
        archived = overview and kind == "video" and not running and state != "fault" and event is None
        simulated = " · 场景仿真" if is_simulated else ""
        if is_simulated:
            mode = "Blender 三维场景 · 脚本驱动"
        elapsed = max(0.0, float(camera.get("elapsed_seconds") or 0))
        replay_active = camera.get("replay") and (not overview or running)
        effective_settings = camera.get("thresholds") or settings
        if camera.get("replay") and not replay_active:
            effective_settings = settings  # Overview returns to standby at EOF.
        timing = "视频分析 · 本段阈值" if replay_active else "仿真压缩计时" if is_simulated else "监测阈值"
        timing_values = " / ".join(f"{float(effective_settings[k + '_seconds']):g}" for k in ("notice", "warning", "emergency"))
        threshold = max(1.0, float(effective_settings.get("emergency_seconds") or 240))
        ratio = min(1.0, elapsed / threshold) if running else 0.0
        initial_src = f' src="/api/frame/{H.esc(camera_id)}"' if running and camera.get("preview_ts") else ""
        preview_text = "正在接收首帧" if running else "设备未启动 · 暂无监控画面"
        scene_preview = ""
        if overview and is_simulated:
            if not running:
                preview_text = "三维场景预览 · 监测未启动"
            scene_preview = f"""
    <video class="kitchen-loop" data-clip="{H.asset('kitchen-loop.mp4')}" muted loop playsinline
      preload="none" aria-hidden="true" disablepictureinpicture></video>
    <button type="button" class="preview-toggle" hidden>播放预览</button>
    <div class="sim-vapour" aria-hidden="true" hidden><i></i><i></i><i></i><i></i></div>"""
        fault = camera.get("fault_detail") or camera.get("error") or ""
        healthy = running and state not in {"fault", "init"}
        flame = ("检测到火焰" if camera.get("flame") else "未检测到火焰") if healthy else "火焰待检测"
        person = ("作业区有人" if camera.get("person") else "作业区无人") if healthy else "人体待检测"
        if not healthy:
            cookware = "锅具待检测"
        elif camera.get("pot_pending"):
            cookware = "锅具确认中"
        elif camera.get("pot") is True:
            cookware = "检测到锅具"
        elif camera.get("pot") is False:
            cookware = "未检测到锅具"
        elif detector.get("cookware_error"):
            cookware = "锅具模型故障"
        elif detector.get("cookware_weights"):
            cookware = "锅具模型加载中"
        else:
            cookware = "锅具模型未配置"
        event_id = str(event["id"]) if event else ""
        acked = bool(event and event.get("acked_at"))
        ack_button = ""
        if event is not None and not acked:
            ack_button = (
                f'<form method="post" action="/events/{int(event["id"])}/ack" class="inline-form ack-form">'
                f'<input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">'
                f'<button class="btn btn-warn" type="submit">已查看并确认</button></form>'
            )
        ack_text = "已确认 · 风险是否解除仍以现场和监测为准" if acked else "确认仅记录处置，不代表风险解除"
        signals = f'<div class="monitor-signals"><span data-level-pill>{H.level_pill(level, _level_label(level))}</span><span data-flame>{H.esc(flame)}</span><span data-person>{H.esc(person)}</span><span data-pot>{H.esc(cookware)}</span></div>'
        below = steps = ""
        if overview:
            signals = ""
            steps = '<div class="risk-steps">' + "".join(
                f'<div><span>{label}</span><strong data-limit="{key}">{float(effective_settings[key]):g} 秒</strong></div>'
                for key, label in (("notice_seconds", "轻提示"), ("warning_seconds", "警示"), ("emergency_seconds", "紧急"))
            ) + "</div>"
            below = f"""
  <section class="recognition"><header><h3>当前识别</h3><small>{"脚本模拟 · 非模型推理" if is_simulated else "本地视频 · 抽帧" if kind == "video" else "连续帧判定"}</small></header>
    <div class="signal-list">
      <div><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2c1 5-4 6-3 11-2-1-3-3-3-4-7 13 13 18 14 5 0-3-2-6-4-8 1 4-1 5-1 5 0-4-1-6-3-9Z"/></svg><span>灶台火焰<strong data-flame>{H.esc(flame)}</strong></span></div>
      <div><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M2 9h20M4 9l1 10h14l1-10M5 6h14M10 3h4"/></svg><span>锅具<strong data-pot>{H.esc(cookware)}</strong></span></div>
      <div><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="7" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/></svg><span>作业区人员<strong data-person>{H.esc(person)}</strong></span></div>
    </div>
    <p class="frame-scores" data-frame-scores hidden></p>
  </section>
  <section class="history"><header><h3>事件时间线</h3><a href="/events?camera={H.esc(camera_id)}">查看记录 ›</a></header>
    <div data-history>等待同步记录</div>
  </section>"""
        return f"""<section class="card camera-card state-{H.esc(state)}" data-camera="{H.esc(camera_id)}"
  data-level="{H.esc(level)}" data-running="{str(running).lower()}" data-event="{H.esc(event_id)}" data-acked="{str(acked).lower()}"
  data-threshold="{threshold:g}" data-simulated="{str(is_simulated).lower()}" data-kind="{kind}" {"hidden" if archived else ""}>
  <div class="card-head"><div><h2>{H.esc(camera.get("name"))}</h2>
  <p class="sub">{H.esc(camera.get("kitchen"))} · {H.esc(camera.get("location") or "未填写位置")} · {EVENT_SOURCES[kind]}</p></div>
  <div class="camera-head-actions"><span data-state-pill>{H.state_pill(state, label)}</span><button type="button" class="btn btn-secondary" data-expand-camera aria-pressed="false" aria-label="放大{H.esc(camera.get('name'))}画面">放大画面</button></div></div>
  <div class="camera-stage">
  <div class="preview-shell" data-frame-state="{"loading" if running else "off"}">
    {scene_preview}
    <div class="frame-placeholder"><span class="frame-placeholder-icon">{H.icon()}</span><strong data-frame-message>{preview_text}</strong><span>16∶9 · 画面仅在本机处理</span></div>
    <img class="preview frame-layer is-current" data-live-frame="{H.esc(camera_id)}" alt="{H.esc(camera.get("name"))} 监控画面" width="1280" height="720"{initial_src}>
    <img class="preview frame-layer" alt="" aria-hidden="true" width="1280" height="720">
    <svg class="zone-overlay" data-zone-overlay viewBox="0 0 1280 720" preserveAspectRatio="xMidYMid meet" role="img" aria-label="灰色虚线为标定区域，不是检测结果" hidden><polygon data-stove-polygon points=""/><polygon data-work-polygon points=""/><text data-stove-zone-label>灶台区</text><text data-work-zone-label>作业区</text></svg>
    <span class="live-label"><i class="live-dot" aria-hidden="true"></i><span data-live-label>等待画面</span></span>
    <span class="frame-age" data-frame-age>尚无画面</span>
    <span class="demo-label" {"" if is_simulated else "hidden"}>三维仿真 · 框来自脚本</span>
  </div>
  <details class="frame-settings"><summary>机位信息与区域标注</summary>
  <p class="hint">{H.esc(camera.get("kitchen"))} · {H.esc(camera.get("location") or "未填写位置")}</p>
  <div class="frame-tools"><div class="detection-legend" aria-label="检测框图例"><span class="legend-flame">火焰</span><span class="legend-person">人体</span><span class="legend-pot">锅具</span></div><label><input type="checkbox" data-show-zones>显示标定区域</label></div>
  <p class="frame-explanation hint">{"SIM 框来自仿真脚本，仅展示计时流程。" if is_simulated else "实线框为当前处理帧的检测结果，含类别与置信度。"}灰色虚线仅为标定参考，区域外的检测框不一定参与告警。</p>
  </details>
  <p class="playback-progress hint" data-video-progress hidden></p>
  <div class="demo-context" {"" if is_simulated else "hidden"}><strong>Blender 三维场景 · 预渲染状态回放</strong><span data-demo-note>{H.esc((camera.get('source_meta') or {}).get('note') or '按脚本模拟有人用火、离人计时、关火与返回')}</span><span class="hint">不运行 YOLO，不用于报告模型精度 · <span data-demo-time>等待场景</span></span></div>
  </div>
  <aside class="camera-inspector" aria-label="{H.esc(camera.get('name'))}判定与处置"><h3>{"离人监测" if overview else "持续状态与处置"}</h3>
  {f'<span data-level-pill>{H.level_pill(level, _level_label(level))}</span>' if overview else ""}<p class="hint">下方状态经时间窗口确认，与单帧框可能短暂不同。</p>
  <div class="monitor-readout">
    <div class="threshold-ring" role="img" aria-label="距紧急阈值 {threshold:g} 秒，已离人 {elapsed:g} 秒">
      <svg viewBox="0 0 64 64" aria-hidden="true"><circle class="ring-track" cx="32" cy="32" r="26"/><circle class="ring-value" cx="32" cy="32" r="26" pathLength="100" stroke-dasharray="100" style="stroke-dashoffset:{100-ratio*100:.2f}"/></svg>
      {'<div class="ring-clock">离人时长<strong data-clock>—</strong><span data-next>等待同步</span></div>' if overview else ""}
      <span data-ring-percent>{ratio*100:.0f}%</span>
    </div>
    <div class="away-readout"><span class="muted">离人时长</span><strong data-elapsed>{H.fmt_seconds(elapsed) if running else "—"}</strong>
      <div class="threshold-track" role="progressbar" aria-label="离人时长占紧急阈值" aria-valuemin="0" aria-valuemax="{threshold:g}" aria-valuenow="{min(elapsed, threshold):g}"><span style="transform:scaleX({ratio:.4f})"></span></div>
      <span class="hint">紧急阈值 <span data-threshold-label>{threshold:g} 秒</span></span>
    </div>
    {signals}
  </div>
  {steps}
  <p class="camera-mode muted" data-mode>{H.esc(mode)}{simulated}</p>
  <p class="threshold-mode" data-threshold-mode>{timing} · {timing_values} 秒</p>
  <p class="{"fault-line" if state == "fault" else "reason"}" data-reason>{H.esc(fault or camera.get("reason") or "等待监测服务启动")}</p>
  <div class="camera-response"><span class="hint" data-ack-status>{H.esc(ack_text)}</span>{ack_button}</div>
  <div data-exempt-controls data-event="{H.esc(event_id)}">{_exemption_form(event, req.csrf_token)}</div>
  </aside>
  {below}
</section>"""

    # ------------------------------------------------------------------- events
    def events_page(req: Request) -> Response:
        filters = _event_filters(req)
        page = max(1, req.int_param("page", 1))
        size = min(MAX_PAGE_SIZE, max(10, req.int_param("size", 25)))
        rows = site.storage.list_events(**filters, limit=size, offset=(page - 1) * size)
        total = site.storage.count_events(**filters)
        pages = max(1, (total + size - 1) // size)
        camera_options = [("", "全部摄像头")] + [
            (str(cam["id"]), str(cam.get("name") or cam["id"])) for cam in site.storage.list_cameras()
        ]
        level_options = [("", "全部等级")] + [(lv, _level_label(lv)) for lv in ("notice", "warning", "emergency")]
        acked_options = [("", "全部状态"), ("0", "未确认"), ("1", "已确认")]
        query = {k: v for k, v in req.query.items() if k != "page"}
        base = "/events?" + "&".join(f"{quote(k)}={quote(v)}" for k, v in query.items() if v)
        pager = ""
        if pages > 1:
            prev_link = f'{base}{"&" if not base.endswith("?") else ""}page={page - 1}'
            next_link = f'{base}{"&" if not base.endswith("?") else ""}page={page + 1}'
            pager = (
                '<div class="pager">'
                + (H.link("上一页", prev_link) if page > 1 else '<span class="link disabled">上一页</span>')
                + f'<span class="muted">第 {page} / {pages} 页 · 共 {total} 条</span>'
                + (H.link("下一页", next_link) if page < pages else '<span class="link disabled">下一页</span>')
                + "</div>"
            )
        search_form = f"""
<form method="get" action="/events" class="filters" data-partial-form="events-results">
  {H.field("开始日期", "start", req.query.get("start", ""), kind="date")}
  {H.field("结束日期", "end", req.query.get("end", ""), kind="date")}
  {H.field("等级", "level", req.query.get("level", ""), kind="select", options=level_options)}
  {H.field("摄像头", "camera", req.query.get("camera", ""), kind="select", options=camera_options)}
  {H.field("来源", "source", filters["source_kind"] or "all", kind="select", options=SOURCE_OPTIONS)}
  {H.field("确认", "acked", req.query.get("acked", ""), kind="select", options=acked_options)}
  <div class="filter-actions">{H.submit("筛选", "primary")}{H.link("重置", "/events")}
  {H.link("导出 CSV", "/api/export/events.csv?" + "&".join(f"{quote(k)}={quote(v)}" for k, v in req.query.items() if k))}</div>
</form>"""
        body = f"""
<section class="hero"><div><h1>预警记录</h1><p class="muted">可按来源、时间、等级、摄像头与确认状态检索。默认展示全部来源，正式统计只计实时摄像头。</p></div></section>
{H.card("筛选条件", search_form, classes="filters-card")}
<div id="events-results">{H.card("记录列表", _events_table(rows, camera_names=dict(camera_options)) + pager, subtitle=f"共 {total} 条")}</div>
"""
        return render(req, "events", "预警记录", body)

    def _event_filters(req: Request) -> dict[str, Any]:
        filters: dict[str, Any] = {
            "start": _parse_day(req.param("start")),
            "end": _parse_day(req.param("end"), end_of_day=True),
            "level": req.param("level") or None,
            "camera_id": req.param("camera") or None,
            "acked": _bool_param(req.param("acked")),
            "source_kind": _source_filter(req, "all"),
        }
        return filters

    def _events_table(
        rows: Sequence[dict[str, Any]], camera_names: dict[str, str] | None = None
    ) -> str:
        table_rows = []
        for event in rows:
            ended = event.get("ended_at")
            status = "已结束" if ended else "进行中"
            ended_tone = "muted" if ended else "warn"
            table_rows.append(
                [
                    H.fmt_time(event.get("started_at")),
                    "<span>" + H.esc((camera_names or {}).get(str(event.get("camera_id")), "已移除设备")) + "</span>",
                    H.pill(EVENT_SOURCES[event["source_kind"]], "muted"),
                    H.level_pill(str(event.get("peak_level")), _level_label(str(event.get("peak_level")))),
                    _duration(event),
                    H.pill(status, ended_tone),
                    H.pill("已确认" if event.get("acked_at") else "待确认", "muted" if event.get("acked_at") else "warn"),
                    H.link("详情", f"/events/{int(event['id'])}"),
                ]
            )
        headers = ["开始时间", "摄像头", "来源", "最高等级", "持续", "状态", "确认", "操作"]
        if not table_rows:
            return '<p class="muted">暂无匹配记录。可尝试扩大日期范围，或将来源切换为全部。</p>'
        return H.table(headers, table_rows, classes="events-table")

    def event_detail(req: Request, event_id: str) -> Response:
        event = site.storage.get_event(int(event_id))
        if event is None:
            raise HTTPError(404, "记录不存在")
        action_labels = {
            "ack": "已确认", "exempt": "限时豁免", "exemption_expired": "豁免到期",
            "monitor_stop": "停止监测", "fault": "监测故障", "replay_position": "回放节点",
            "video_ended": "回放结束", "simulation_position": "仿真节点",
        }
        action_items = []
        for row in site.storage.event_actions(int(event_id)):
            label = action_labels.get(row.get("action"), row.get("action") or "处置")
            detail = f'<p class="muted">{H.esc(row.get("detail"))}</p>' if row.get("detail") else ""
            action_items.append(
                f'<li><strong>{H.esc(label)}</strong> {H.esc(row.get("user_id") or "系统")}'
                f'<span class="muted"> · {H.fmt_time(row.get("ts"))}</span>{detail}</li>'
            )
        actions = "".join(action_items)
        deliveries = site.storage.deliveries(event_id=int(event_id), limit=20)
        delivery_rows = [
            [
                H.fmt_time(row.get("created_at")),
                H.esc(row.get("channel")),
                H.esc(_level_label(str(row.get("level")))),
                H.esc(row.get("status")),
                H.esc(row.get("error") or "—"),
            ]
            for row in deliveries
        ]
        ack_form = ""
        if not event.get("acked_at"):
            ack_form = f"""
<form method="post" action="/events/{int(event_id)}/ack" class="stack narrow ack-form">
  <input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">
  {H.field("处置说明（可选）", "note", "", hint="例如：已回到灶台、已关火、误报说明")}
  {H.submit("已查看并确认", "warn")}
</form>"""
        ack_form += _exemption_form(event, req.csrf_token)
        if event.get("exempt_until") and not event.get("ended_at"):
            ack_form += f'<p class="toast toast-warn">提醒豁免截止 {H.fmt_time(event["exempt_until"])}，风险持续计时；到期将重新核对。</p>'
        snapshot_title = {"video": "视频截图", "demo": "模拟截图", "live": "现场截图"}.get(event["source_kind"], "事件截图")
        enlarge = ""
        if event.get("snapshot_path"):
            snapshot = f'<img id="event-snapshot" class="snapshot" alt="触发时的{snapshot_title}" src="/api/snapshot/{int(event_id)}">'
            enlarge = '<button type="button" class="btn btn-small" data-enlarge="event-snapshot">放大查看</button>'
        else:
            snapshot = '<p class="muted">该记录没有保存截图，可能已关闭截图或写入失败。</p>'
        closed = bool(event.get("ended_at"))
        reason = str(event.get("end_reason") or "—")
        reason = {"monitor_stopped": "手动停止监测", "video_ended": "视频播放结束"}.get(
            reason, reason.replace("cleared: ", "预警解除 · "))
        facts = [
            ("视频源", f'<span data-camera-name="{H.esc(event.get("camera_id"))}">设备 #{H.esc(event.get("camera_id"))}</span>'),
            ("开始时间", H.fmt_time(event.get("started_at"))),
            ("首次触发", H.fmt_time(event.get("triggered_at")) if event.get("triggered_at") else "—"),
            ("结束时间", H.fmt_time(event.get("ended_at")) if closed else "进行中"),
            ("结束原因", H.esc(reason) if closed else "尚未结束"),
            ("确认", f'{H.esc(event.get("acked_by") or "未确认")} {H.fmt_time(event.get("acked_at")) if event.get("acked_at") else ""}'),
        ]
        info = '<dl class="record-facts">' + "".join(
            f"<div><dt>{label}</dt><dd>{value}</dd></div>" for label, value in facts
        ) + "</dl>"
        versions = " · ".join(f"{title} {H.esc(event.get(key) or '—')}" for title, key in
                              [("规则", "rule_version"), ("模型", "model_version"), ("区域", "zone_version")])
        info += f'<details class="record-version"><summary>规则、模型与区域版本</summary><p>{versions}</p></details>'
        if not ack_form:
            ack_form = '<p class="muted">已记录确认，详见处置时间线。</p>'
        timeline = f'<ol class="timeline">{actions}</ol>' if actions else '<p class="muted">暂无处置记录。</p>'
        peak = str(event.get("peak_level"))
        body = f"""
<section class="hero"><div><h1>记录 #{int(event_id)} · {H.esc(EVENT_SOURCES[event["source_kind"]])}</h1>
<p class="muted record-status">{"事件已结束" if closed else "事件进行中"} · 持续 {_duration(event)} · 最高等级 {H.level_pill(peak, _level_label(peak))}</p></div>
<div class="hero-actions">{H.link("返回列表", "/events")}</div></section>
<div class="record-grid">
{H.card(snapshot_title, snapshot, actions=enlarge, classes="record-shot")}
<div id="record-info">{H.card("记录信息", info)}</div>
<div id="record-timeline">{H.card("处置时间线", timeline)}</div>
<div id="record-response">{H.card("处置", ack_form)}</div>
</div>
{H.card("通知投递", H.table(["时间", "通道", "等级", "状态", "错误"], delivery_rows) if delivery_rows else '<p class="muted">此事件没有通知投递记录。</p>')}
"""
        return render(req, "events", f"记录 #{event_id}", body)

    def event_ack(req: Request, event_id: str) -> Response:
        note = req.param("note")
        try:
            updated = site.service.acknowledge(int(event_id), req.user["username"], note)
        except StorageError as exc:
            raise HTTPError(404, str(exc)) from exc
        site.storage.log("ack", f"用户 {req.user['username']} 确认记录 {event_id}：{note}", level="info")
        target = f"/events/{event_id}" if updated else "/events"
        return Response.redirect(f"{target}?flash=" + quote("已确认；提醒将在静默期内暂停，风险继续计时分级"))

    def event_exempt(req: Request, event_id: str) -> Response:
        try:
            minutes = int(req.param("minutes", default="30"))
            site.service.exempt(int(event_id), req.user["username"], minutes)
        except ValueError as exc:
            raise HTTPError(400, "豁免时长只能选择 10、20、30 分钟") from exc
        except StorageError as exc:
            raise HTTPError(409, str(exc)) from exc
        return Response.redirect(f"/events/{event_id}?flash=" + quote(f"提醒已豁免 {minutes} 分钟；继续计时与分级"))

    # -------------------------------------------------------------------- stats
    def stats_page(req: Request) -> Response:
        days = max(1, min(365, req.int_param("days", 7)))
        bucket = req.param("bucket", default="day")
        if bucket not in {"day", "week", "month"}:
            bucket = "day"
        start = _local_midnight(days - 1)
        source = _source_filter(req, "live")
        label = dict(SOURCE_OPTIONS)[source or "all"]
        summary = site.storage.summarize_events(start=start, bucket=bucket, source_kind=source)
        rows = summary["buckets"]
        totals = summary["totals"]
        bar = charts.bar_chart(
            [row["bucket"] for row in rows],
            [row["events"] for row in rows],
            title="预警次数趋势",
        )
        donut = charts.donut_chart(
            [
                ("轻提示", totals["notice"], "#986300"),
                ("警示", totals["warning"], "#ad5008"),
                ("紧急", totals["emergency"], "#bc303a"),
            ],
            title="等级分布",
        )
        camera_counts: dict[str, int] = {}
        for event in site.storage.all_events_in_range(start=start, end=summary["end"], source_kind=source):
            key = str(event.get("camera_id"))
            camera_counts[key] = camera_counts.get(key, 0) + 1
        cameras = {str(cam["id"]): cam.get("name") or str(cam["id"]) for cam in site.storage.list_cameras()}
        per_camera = [
            [H.esc(cameras.get(cid, cid)), count, f"{count / max(1, totals['events']) * 100:.0f}%"]
            for cid, count in sorted(camera_counts.items(), key=lambda item: -item[1])
        ]
        failed = site.storage.query(
            "SELECT d.* FROM notification_deliveries d JOIN events e ON e.id=d.event_id "
            "WHERE e.started_at BETWEEN ? AND ? AND (? IS NULL OR e.source_kind=?) "
            "AND d.status!='sent' ORDER BY d.id DESC LIMIT 10", (start, summary["end"], source, source)
        )
        failed_rows = [
            [H.fmt_time(row.get("created_at")), H.esc(row.get("channel")), H.esc(row.get("error") or row.get("status"))]
            for row in failed
        ]
        selector = f"""
<form method="get" action="/stats" class="filters" data-partial-form="stats-results">
  {H.field("来源", "source", source or "all", kind="select", options=SOURCE_OPTIONS)}
  {H.field("统计范围", "days", str(days), kind="select", options=[("7", "最近 7 天"), ("30", "最近 30 天"), ("90", "最近 90 天")])}
  {H.field("时间粒度", "bucket", bucket, kind="select", options=[("day", "按天"), ("week", "按周"), ("month", "按月")])}
  <div class="filter-actions">{H.submit("刷新", "primary")}{H.link("导出统计 CSV", f"/api/export/stats.csv?days={days}&bucket={bucket}&source={source or 'all'}")}</div>
</form>"""
        body = f"""
<section class="hero"><div><h1>统计分析</h1><p class="muted">默认仅统计实时摄像头。按离人开始时间归类，同一事件升级不重复计数。</p></div></section>
{H.card("筛选", selector, classes="filters-card")}
<div id="stats-results">
<p class="hint" role="status">当前统计 · {H.esc(label)} · 最近 {days} 天 · {"正式统计" if source == "live" else "非正式统计，勿作现场数据"}</p>
<section class="grid grid-4">
{H.card("事件总数", f'<p class="metric">{totals["events"]}</p>', classes="metric-card")}
{H.card("确认率", f'<p class="metric">{_ack_rate(totals)}</p><p class="muted">确认 {totals["acked"]} 条</p>', classes="metric-card")}
{H.card("平均持续", f'<p class="metric">{H.fmt_seconds(totals["avg_duration_seconds"]) if totals["avg_duration_seconds"] is not None else "—"}</p>', classes="metric-card")}
{H.card("每小时次数", f'<p class="metric">{totals["events_per_hour"]}</p><p class="muted">事件数 / 区间小时</p>', classes="metric-card")}
</section>
<section class="grid grid-2">
{H.card("趋势", bar, subtitle="柱高为每个时间桶内的事件数")}
{H.card("等级分布", donut)}
</section>
{H.card("按摄像头", H.table(["摄像头", "事件数", "占比"], per_camera) if per_camera else '<p class="muted">该范围内没有事件。</p>')}
{H.card("通知失败", H.table(["时间", "通道", "错误"], failed_rows) if failed_rows else '<p class="muted">最近没有投递失败。</p>')}
</div>
<p class="muted small">注意：这里统计的是「规则事件」，不是「真实干烧事故」。没有合法标注数据时，系统不报告准确率、召回率等模型指标；功能验证使用合成与回放序列，见 docs/。</p>
"""
        return render(req, "stats", "统计分析", body)

    # ------------------------------------------------------------------ cameras
    def cameras_page(req: Request) -> Response:
        rows = site.storage.list_cameras()
        cards = []
        for row in rows:
            cid = str(row["id"])
            logs = site.storage.health_logs(camera_id=cid, limit=5)
            health_rows = [
                [H.fmt_time(log["ts"]), H.fmt_time(log["last_seen"] or log["ts"]),
                 H.esc(log["kind"]), log["occurrences"], H.esc(log.get("detail") or "—")] for log in logs
            ]
            enabled = bool(row.get("enabled"))
            cards.append(
                H.card(
                    str(row.get("name") or cid),
                    f"""
<div class="camera-meta">
  <div><span class="muted">编号</span><strong>{H.esc(cid)}</strong></div>
  <div><span class="muted">厨房</span><span>{H.esc(row.get("kitchen"))}</span></div>
  <div><span class="muted">位置</span><span>{H.esc(row.get("location") or "—")}</span></div>
  <div><span class="muted">状态</span>{H.pill("启用" if enabled else "停用", "ok" if enabled else "muted")}</div>
</div>
<details><summary>视频源与区域（JSON）</summary>
<pre class="code">{H.esc(row.get("source"))}</pre>
<pre class="code">灶台区域：{H.esc(_zone_text(row.get("zone_stove")) or "未标定")}
作业区域：{H.esc(_zone_text(row.get("zone_work")) or "未标定")}</pre></details>
<form method="post" action="/cameras/{cid}/test" class="inline-form">
  <input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">
  <button class="btn" type="submit">测试视频源</button>
</form>
<form method="post" action="/cameras/{cid}/toggle" class="inline-form">
  <input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">
  <button class="btn" type="submit">{"停用" if enabled else "启用"}</button>
</form>
<form method="post" action="/cameras/{cid}/delete" class="inline-form" data-confirm="删除后该摄像头的记录仍会保留，确定删除？">
  <input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">
  <button class="btn btn-danger" type="submit">删除</button>
</form>
<details open><summary>最近健康事件</summary>{H.table(["首次", "最近", "类型", "观测次数", "最近说明"], health_rows) if health_rows else '<p class="muted">暂无</p>'}</details>
<details><summary>修改</summary>
<form method="post" action="/cameras/{cid}/update" class="stack">
  <input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">
  {H.field("名称", "name", row.get("name"))}
  {H.field("厨房", "kitchen", row.get("kitchen"))}
  {H.field("位置", "location", row.get("location") or "")}
  {H.field("视频源", "source", row.get("source"), hint="0 = 本机第一个摄像头；synthetic = 场景仿真；file:C:\\\\path\\\\clip.mp4；http://ip:port/video")}
  {H.field("灶台区域 JSON", "zone_stove", _zone_text(row.get("zone_stove")), hint='[[0.2,0.3],[0.6,0.3],[0.6,0.8],[0.4,0.85],[0.2,0.8]]，归一化 0–1')}
  {H.field("作业区域 JSON", "zone_work", _zone_text(row.get("zone_work")), hint="留空表示整幅画面都算作业区")}
  {H.submit("保存修改")}
</form></details>
""",
                    subtitle=f"ID {cid} · {H.esc(row.get('source'))}",
                )
            )
        stove_default = json.dumps(default_zones()[0].points, ensure_ascii=False)
        work_default = json.dumps(default_zones()[1].points, ensure_ascii=False)
        add_form = f"""
<form method="post" action="/cameras/add" class="stack">
  <input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">
  <div class="grid grid-3">
  {H.field("名称", "name", "厨房主摄像头", required=True)}
  {H.field("厨房", "kitchen", "home")}
  {H.field("位置", "location", "灶台上方")}
  </div>
  {H.field("视频源", "source", "0", hint="0 = 本机摄像头；synthetic = 场景仿真；file:...；http://...", required=True)}
  <div class="grid grid-3">
  {H.field("设备推理帧率上限（同时受全局限制）", "inference_fps", "5", kind="number", step="0.5", minimum="0.5", maximum="30")}
  {H.field("分辨率宽", "width", "1280", kind="number")}
  {H.field("分辨率高", "height", "720", kind="number")}
  </div>
  {H.field("灶台区域 JSON", "zone_stove", stove_default, hint="默认区域仅供参考，必须按现场重新标定")}
  {H.field("作业区域 JSON", "zone_work", work_default, hint="留空 = 整幅画面")}
  {H.submit("添加摄像头")}
</form>"""
        body = f"""
<section class="hero"><div><h1>设备管理</h1><p class="muted">编号、位置、厨房、视频源与区域都在这里维护；区域必须按现场画面重新标定后才有意义。</p></div></section>
{H.card("新增摄像头", add_form)}
<section class="grid grid-2">{"".join(cards) if cards else H.empty_state("还没有摄像头，先添加一个吧。")}</section>
<p class="muted small">不要把教室摄像头画面当作灶台标定或项目数据。默认区域只是占位。</p>
"""
        return render(req, "cameras", "设备管理", body)

    def camera_add(req: Request) -> Response:
        source = req.param("source").strip()
        if not source:
            raise HTTPError(400, "视频源不能为空")
        try:
            stove = _parse_zone(req.param("zone_stove"), "灶台区域")
            work = _parse_zone(req.param("zone_work"), "作业区域")
        except ValueError as exc:
            raise HTTPError(400, str(exc)) from exc
        try:
            fps = float(req.param("inference_fps", default="5") or 5)
        except ValueError:
            fps = 5.0
        camera_id = site.storage.add_camera(
            name=req.param("name") or f"摄像头 {source}",
            source=source,
            kitchen=req.param("kitchen") or "home",
            location=req.param("location"),
            width=max(160, req.int_param("width", 1280)),
            height=max(120, req.int_param("height", 720)),
            inference_fps=max(0.5, min(30.0, fps)),
            zone_stove=stove,
            zone_work=work,
        )
        site.service.reload_cameras()
        site.storage.log("camera", f"添加摄像头 {camera_id}（{source}）", level="info")
        return Response.redirect("/cameras?flash=" + quote(f"已添加摄像头 #{camera_id}"))

    def camera_update(req: Request, camera_id: str) -> Response:
        if site.service.status()["monitor"]["camera_id"] == camera_id:
            raise HTTPError(409, "请先在视频分析页停止该素材的回放")
        row = site.storage.get_camera(int(camera_id))
        if row is None:
            raise HTTPError(404, "摄像头不存在")
        fields: dict[str, Any] = {
            "name": req.param("name") or row.get("name"),
            "kitchen": req.param("kitchen") or row.get("kitchen"),
            "location": req.param("location"),
            "source": req.param("source") or row.get("source"),
        }
        try:
            stove = _parse_zone(req.param("zone_stove"), "灶台区域")
            work = _parse_zone(req.param("zone_work"), "作业区域")
        except ValueError as exc:
            raise HTTPError(400, str(exc)) from exc
        fields["zone_stove"] = stove
        fields["zone_work"] = work
        site.storage.update_camera(int(camera_id), **fields)
        site.service.reload_cameras()
        return Response.redirect("/cameras?flash=" + quote("已保存摄像头设置"))

    def camera_toggle(req: Request, camera_id: str) -> Response:
        if site.service.status()["monitor"]["camera_id"] == camera_id:
            raise HTTPError(409, "请先在视频分析页停止该素材的回放")
        row = site.storage.get_camera(int(camera_id))
        if row is None:
            raise HTTPError(404, "摄像头不存在")
        site.storage.update_camera(int(camera_id), enabled=0 if row.get("enabled") else 1)
        site.service.reload_cameras()
        return Response.redirect("/cameras?flash=" + quote("已切换启停状态"))

    def camera_delete(req: Request, camera_id: str) -> Response:
        if site.service.status()["monitor"]["camera_id"] == camera_id:
            raise HTTPError(409, "请先在视频分析页停止该素材的回放")
        site.storage.delete_camera(int(camera_id))
        site.service.reload_cameras()
        site.storage.log("camera", f"删除摄像头 {camera_id}", level="warn")
        return Response.redirect("/cameras?flash=" + quote("已删除摄像头"))

    def camera_test(req: Request, camera_id: str) -> Response:
        row = site.storage.get_camera(int(camera_id))
        if row is None:
            raise HTTPError(404, "摄像头不存在")
        result = site.service.test_source(row.get("source"), timeout=8.0)
        if result.get("ok"):
            flash = f"视频源可用：{result.get('width')}×{result.get('height')}，耗时 {result.get('elapsed_ms')} ms"
        else:
            flash = f"视频源不可用：{result.get('error') or '未知错误'}"
        return Response.redirect("/cameras?flash=" + quote(flash))

    # ----------------------------------------------------------------- settings
    def settings_page(req: Request, error: str = "") -> Response:
        settings = site.service.settings
        setting_keys = _settings_order()
        groups = (("预警与恢复", 0, 4), ("检测与画面", 4, 9), ("提醒与保留", 9, 14), ("模型与设备", 14, 19), ("版本追踪", 19, 23))
        fields = "".join(
            f'<fieldset class="settings-group"><legend>{H.esc(label)}</legend><div class="grid grid-3">'
            + "".join(_setting_field(key, settings.get(key, "")) for key in setting_keys[start:end])
            + "</div></fieldset>"
            for label, start, end in groups
        )
        targets = site.storage.list_targets()
        target_rows = []
        names = {t["id"]: t["name"] for t in targets}
        statuses = {"sent": "通道已接受", "failed": "失败", "skipped": "已跳过"}
        test_rows = [
            [H.fmt_time(row["created_at"]), H.esc(names.get(row["target_id"], "已删除")),
             H.esc(row["channel"]), H.esc(statuses.get(row["status"], "未知")),
             H.esc(row["error"] or "—")]
            for row in site.storage.query(
                "SELECT * FROM notification_deliveries WHERE event_id < 0 ORDER BY id DESC LIMIT 10"
            )
        ]
        for target in targets:
            target_rows.append(
                [
                    H.esc("本机语音预警" if target.get("channel") == "local" and target.get("name") == "本机提示音" else target.get("name")),
                    H.esc(target.get("relation") or "—"),
                    H.esc(target.get("channel")),
                    H.esc(target.get("contact") or "—"),
                    H.esc(_level_label(str(target.get("min_level")))),
                    H.esc(target.get("priority")),
                    H.pill("启用" if target.get("enabled") else "停用", "ok" if target.get("enabled") else "muted"),
                    _target_controls(req, target),
                ]
            )
        add_target = f"""
<form method="post" action="/settings/targets/add" class="stack">
  <input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">
  <div class="grid grid-3">
    {H.field("姓名", "name", "", required=True)}
    {H.field("关系", "relation", "家人")}
    {H.field("通道", "channel", "local", kind="select", options=[("local", "本机语音"), ("webhook", "Webhook"), ("email", "邮件")])}
  </div>
  <div class="grid grid-3">
    {H.field("联系方式", "contact", "", hint="Webhook 地址或邮箱；页面提示可留空")}
    {H.field("最低等级", "min_level", "notice", kind="select", options=[("notice", "轻提示及以上"), ("warning", "警示及以上"), ("emergency", "仅紧急")])}
    {H.field("优先级（数字越小越先）", "priority", "100", kind="number", minimum="1")}
  </div>
  {H.submit("添加通知对象")}
</form>"""
        banner = f'<div class="toast toast-error">{H.esc(error)}</div>' if error else ""
        body = f"""
{banner}
<section class="hero"><div><h1>阈值与通知</h1><p class="muted">阈值链必须满足 轻提示 ≤ 警示 ≤ 紧急；修改后立即作用于所有正在运行的摄像头。</p></div></section>
<p class="toast toast-warn">本机声音发送{'已启用，仍需音频输出可用' if site.notifier.sound_enabled else '已关闭，本次启动使用了静音设置'}。浏览器仅显示提醒，避免多个页面重复发声。</p>
{H.card("预警阈值与检测参数", f'<form method="post" action="/settings" class="stack settings-form"><input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">{fields}<div class="save-bar"><span class="hint">实时摄像头立即生效。仿真压缩计时独立，回放沿用本段开始时的阈值。</span>{H.submit("保存设置")}</div></form>')}
<section class="card stack" id="voice-preview"><h2>离线语音预警</h2>
<p>实时监测播报离人时长。视频与仿真使用本机预录短句，建议以 1 倍速播放。可在上方“录像与仿真语音”开启自动播报。实时预警未结束时，回放语音暂停。录像和仿真不向外部发送通知。</p>
<form action="/settings/voice-preview" method="post" class="row">
<input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">
{H.field("试听场景", "voice_source", "video", kind="select", options=[("video", "视频分析"), ("demo", "场景仿真"), ("test", "实时监测")])}
{H.field("试听等级", "level", "notice", kind="select", options=[("notice", "轻提示"), ("warning", "警示"), ("emergency", "紧急")])}
<button class="btn btn-secondary" type="submit">试听本机语音</button>
</form>
<p class="hint">试听使用已保存的音量，不创建预警或发送外部通知。实时语音需 Windows 中文语音包。音量为 0 或启动参数 --no-sound 均会静音。</p>
<p class="hint">正式播报需启用本机通知对象。确认静默及 10、20、30 分钟提醒豁免期间继续计时，豁免到期后风险仍在时补报。</p></section>
{H.card("本机显示偏好", '''
<div class="display-preferences">
  <label class="preference"><input type="checkbox" data-pref="motion"><span><strong>减少动效</strong><small>关闭过渡、呼吸与数字滚动，始终遵循系统减少动态效果设置</small></span></label>
  <label class="preference"><input type="checkbox" data-pref="theme"><span><strong>夜间模式</strong><small>降低监控室环境中的屏幕亮度</small></span></label>
  <label class="preference"><input type="checkbox" data-pref="wall"><span><strong>电视墙模式</strong><small>突出视频与关键状态，隐藏次要内容；按 Esc 退出</small></span></label>
</div><p class="hint">仅保存在当前浏览器，不修改监测阈值与服务器配置。</p>''')}
{H.card("通知对象", H.table(["姓名", "关系", "通道", "联系方式", "最低等级", "优先级", "状态", "操作"], target_rows) + add_target,
        subtitle="按等级与优先级选择；同一提醒轮次去重，冷却结束可重复提醒")}
{H.card("通知测试", f'''
<form method="post" action="/settings/test" class="inline-form">
  <input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">
  <button class="btn btn-warn" type="submit">发送一条测试通知（轻提示）</button>
</form>
<p class="muted small">测试仅发给已启用且接收轻提示的对象，不写入预警事件。通道接受不代表收件人已读。若仍在等待，请稍后刷新本页。</p>''')}
{H.card("最近测试结果", H.table(["时间", "对象", "通道", "投递状态", "原因"], test_rows) if test_rows else '<p class="muted">暂无测试记录</p>')}
{H.card("数据维护", f'''
<form method="post" action="/settings/cleanup" class="inline-form" data-confirm="将清理过期截图、健康日志和会话，保留预警事件。确定继续？">
  <input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">
  <button class="btn" type="submit">清理过期数据（{H.esc(settings.get("retention_days"))} 天前）</button>
</form>''')}
"""
        return render(req, "settings", "阈值与通知", body, status=400 if error else 200)

    def _setting_field(key: str, value: Any) -> str:
        label = _SETTING_LABELS.get(key, key)
        if key == "flame_heuristic":
            return f'<label class="field checkbox"><span>{H.esc(label)}</span><input type="checkbox" name="{key}" {"checked" if value else ""}></label>'
        if key in {"device", "weights_path", "cookware_weights_path", "coco_model", "rule_version", "model_version", "zone_version"}:
            return H.field(label, key, value)
        if key in {"imgsz"}:
            return H.field(label, key, value, kind="number", minimum="320", maximum="1280")
        if key in {"notice_seconds", "warning_seconds", "emergency_seconds", "repeat_seconds", "recovery_healthy_seconds"}:
            return H.field(label, key, value, kind="number", step="1", minimum="1")
        if key in {"flame_confidence", "person_confidence", "cookware_confidence"}:
            return H.field(label, key, value, kind="number", step="0.01", minimum="0.05", maximum="0.99")
        if key in {"inference_fps", "preview_fps"}:
            return H.field(label, key, value, kind="number", step="0.5", minimum="0.5", maximum="30")
        if key == "replay_voice":
            return H.field("录像与仿真语音", key, "1" if value else "0", kind="select",
                           options=[("0", "静音，仅显示提醒"), ("1", "播报并说明来源")])
        if key == "sound_volume":
            return H.field(label, key, value, kind="number", step="1", minimum="0", maximum="100")
        if key in {"quiet_minutes"}:
            return H.field(label, key, value, kind="number", step="1", minimum="0", maximum="1440")
        if key in {"retention_days"}:
            return H.field(label, key, value, kind="number", step="1", minimum="1", maximum="3650")
        return H.field(label, key, value)

    def _target_controls(req: Request, target: dict[str, Any]) -> str:
        tid = int(target["id"])
        toggle = "停用" if target.get("enabled") else "启用"
        return (
            f'<form method="post" action="/settings/targets/{tid}/toggle" class="inline-form">'
            f'<input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">'
            f'<button class="btn btn-small" type="submit">{toggle}</button></form>'
            f'<form method="post" action="/settings/targets/{tid}/delete" class="inline-form" data-confirm="删除通知对象？">'
            f'<input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">'
            f'<button class="btn btn-small btn-danger" type="submit">删除</button></form>'
        )

    def settings_save(req: Request) -> Response:
        changes: dict[str, Any] = {}
        raw = req.form
        for key in _settings_order():
            if key == "flame_heuristic":
                changes[key] = bool(raw.get(key))
                continue
            if key not in raw:
                continue
            changes[key] = raw.get(key)
        try:
            site.service.update_settings(changes)
        except (ValueError, StorageError) as exc:
            return settings_page(req, str(exc))
        site.storage.log("settings", "更新阈值与检测参数", level="info")
        return Response.redirect("/settings?flash=" + quote("设置已保存"))


    def target_add(req: Request) -> Response:
        try:
            site.storage.add_target(
                name=req.param("name"),
                channel=req.param("channel", default="local"),
                contact=req.param("contact"),
                relation=req.param("relation"),
                min_level=req.param("min_level", default="notice"),
                priority=req.int_param("priority", 100),
            )
        except StorageError as exc:
            raise HTTPError(400, str(exc)) from exc
        return Response.redirect("/settings?flash=" + quote("已添加通知对象"))

    def target_toggle(req: Request, target_id: str) -> Response:
        row = site.storage.query_one("SELECT * FROM notification_targets WHERE id=?", (int(target_id),))
        if row is None:
            raise HTTPError(404, "通知对象不存在")
        site.storage.update_target(int(target_id), enabled=0 if row.get("enabled") else 1)
        return Response.redirect("/settings?flash=" + quote("已切换通知对象状态"))

    def target_delete(req: Request, target_id: str) -> Response:
        site.storage.delete_target(int(target_id))
        return Response.redirect("/settings?flash=" + quote("已删除通知对象"))

    def preview_voice(req: Request) -> Response:
        level = req.param("level")
        if level not in {"notice", "warning", "emergency"}:
            raise HTTPError(400, "请选择有效的试听等级")
        source = req.param("voice_source", default="test")
        if source not in {"video", "demo", "test"}:
            raise HTTPError(400, "请选择有效的试听场景")
        ok, message = site.notifier.preview_voice(level, site.service.settings[f"{level}_seconds"], source)
        return Response.redirect("/settings?" + ("flash=" if ok else "err=") + quote(message))

    def settings_test(req: Request) -> Response:
        payload = AlertPayload(
            event_id=-time.time_ns(),
            camera_id="test",
            camera_name="测试通知",
            level="notice",
            state="risk_alert",
            elapsed_seconds=60.0,
            reason="这是一条测试通知，用于检查通道是否可用。",
            triggered_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        count = site.notifier.dispatch(payload)
        if not count:
            failed = site.storage.deliveries(event_id=payload.event_id)
            message = "测试通知未入队，请查看失败记录" if failed else "没有启用且接收轻提示的通知对象"
            return Response.redirect("/settings?err=" + quote(message))
        site.notifier.flush(timeout=3.0)
        rows = site.storage.deliveries(event_id=payload.event_id, limit=count)
        sent, failed, skipped = (sum(row["status"] == status for row in rows)
                                 for status in ("sent", "failed", "skipped"))
        message = f"通知测试 · 通道接受 {sent}，失败 {failed}，跳过 {skipped}，等待 {count-len(rows)}"
        key = "err" if failed or skipped else "flash"
        return Response.redirect(f"/settings?{key}=" + quote(message))

    def settings_cleanup(req: Request) -> Response:
        result = site.service.cleanup()
        return Response.redirect("/settings?flash=" + quote(f"已清理截图 {result['snapshots_removed']} 张，健康日志 {result['health_removed']} 条，过期会话 {result['sessions_removed']} 条"))

    # -------------------------------------------------------------------- users
    def users_page(req: Request) -> Response:
        rows = site.storage.list_users()
        table_rows = [
            [
                H.esc(row.get("username")),
                H.esc(row.get("display_name") or "—"),
                H.esc(row.get("role")),
                H.esc(row.get("email") or "—"),
                H.esc(row.get("phone") or "—"),
                H.fmt_time(row.get("last_login_at")),
                H.pill("已禁用" if row.get("disabled") else "正常", "muted" if row.get("disabled") else "ok"),
                _user_controls(req, row),
            ]
            for row in rows
        ]
        add_form = f"""
<form method="post" action="/users/add" class="stack">
  <input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">
  <div class="grid grid-3">
    {H.field("用户名", "username", "", required=True, hint="字母、数字、下划线，至少 3 位")}
    {H.field("显示名", "display_name", "")}
    {H.field("初始密码", "password", "", kind="password", required=True, hint="至少 10 位，需包含字母和数字")}
  </div>
  <div class="grid grid-3">
    {H.field("角色", "role", "user", kind="select", options=[("user", "普通用户"), ("admin", "管理员")])}
    {H.field("邮箱", "email", "")}
    {H.field("手机号", "phone", "")}
  </div>
  {H.submit("添加用户")}
</form>"""
        body = f"""
<section class="hero"><div><h1>用户管理</h1><p class="muted">普通用户可查看全部记录与阈值；管理员额外可以管理设备、阈值、通知对象与账号。</p></div></section>
{H.card("账号列表", H.table(["用户名", "显示名", "角色", "邮箱", "手机", "最近登录", "状态", "操作"], table_rows))}
{H.card("新增账号", add_form)}
"""
        return render(req, "users", "用户管理", body)

    def _user_controls(req: Request, row: dict[str, Any]) -> str:
        uid = int(row["id"])
        is_admin = row.get("role") == "admin"
        toggle = "设为普通用户" if is_admin else "设为管理员"
        controls = (
            f'<form method="post" action="/users/{uid}/role" class="inline-form">'
            f'<input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">'
            f'<input type="hidden" name="role" value="{"user" if is_admin else "admin"}">'
            f'<button class="btn btn-small" type="submit">{toggle}</button></form>'
            f'<form method="post" action="/users/{uid}/toggle" class="inline-form">'
            f'<input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">'
            f'<button class="btn btn-small" type="submit">{"启用" if row.get("disabled") else "禁用"}</button></form>'
        )
        if int(req.user["id"]) != uid:
            controls += (
                f'<form method="post" action="/users/{uid}/delete" class="inline-form" data-confirm="删除账号？">'
                f'<input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">'
                f'<button class="btn btn-small btn-danger" type="submit">删除</button></form>'
            )
        return controls

    def user_add(req: Request) -> Response:
        try:
            site.auth.create_user(
                username=req.param("username"),
                password=req.param("password"),
                role=req.param("role", default="user"),
                display_name=req.param("display_name"),
                email=req.param("email"),
                phone=req.param("phone"),
                must_change_password=True,
            )
        except Exception as exc:  # noqa: BLE001 - AuthError
            return _error_page(req, "用户管理", str(exc), "/users")
        return Response.redirect("/users?flash=" + quote("已添加用户；首次登录需修改密码"))

    def user_toggle(req: Request, user_id: str) -> Response:
        row = site.storage.get_user(int(user_id))
        if row is None:
            raise HTTPError(404, "用户不存在")
        if int(user_id) == int(req.user["id"]):
            return _error_page(req, "用户管理", "不能禁用当前登录的账号", "/users")
        disabled = 0 if row.get("disabled") else 1
        if disabled and row.get("role") == "admin" and site.storage.count_admins() <= 1:
            return _error_page(req, "用户管理", "至少保留一个启用的管理员", "/users")
        site.storage.update_user(int(user_id), disabled=disabled)
        return Response.redirect("/users?flash=" + quote("已切换账号状态"))

    def user_role(req: Request, user_id: str) -> Response:
        role = req.param("role")
        row = site.storage.get_user(int(user_id))
        if row is None:
            raise HTTPError(404, "用户不存在")
        if role not in {"admin", "user"}:
            raise HTTPError(400, "角色非法")
        if role == "user" and row.get("role") == "admin" and site.storage.count_admins() <= 1:
            return _error_page(req, "用户管理", "至少保留一个启用的管理员", "/users")
        site.auth.set_role(int(user_id), role)
        return Response.redirect("/users?flash=" + quote("已更新角色"))

    def user_delete(req: Request, user_id: str) -> Response:
        row = site.storage.get_user(int(user_id))
        if row is None:
            raise HTTPError(404, "用户不存在")
        if int(user_id) == int(req.user["id"]):
            return _error_page(req, "用户管理", "不能删除当前登录的账号", "/users")
        if row.get("role") == "admin" and site.storage.count_admins() <= 1:
            return _error_page(req, "用户管理", "至少保留一个启用的管理员", "/users")
        site.storage.delete_user(int(user_id))
        return Response.redirect("/users?flash=" + quote("已删除账号"))

    def account_page(req: Request) -> Response:
        user = req.user
        profile = f"""
<form method="post" action="/account/profile" class="stack">
  <input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">
  <div class="grid grid-3">
    {H.field("显示名", "display_name", user.get("display_name"))}
    {H.field("邮箱", "email", user.get("email"))}
    {H.field("手机号", "phone", user.get("phone"))}
  </div>
  {H.submit("保存资料")}
</form>"""
        password = f"""
<form method="post" action="/account/password" class="stack">
  <input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">
  {H.field("原密码", "old_password", "", kind="password", required=True)}
  {H.field("新密码", "new_password", "", kind="password", required=True, hint="至少 10 位，需包含字母与数字")}
  {H.field("再输一次新密码", "confirm", "", kind="password", required=True)}
  {H.submit("修改密码")}
</form>"""
        must = ""
        if user.get("must_change_password"):
            must = '<div class="toast toast-error">当前是初始密码，请先修改密码。</div>'
        body = f"""
<section class="hero"><div><h1>账号</h1><p class="muted">用户名：{H.esc(user.get("username"))} · 角色：{H.esc(user.get("role"))} · 最近登录 {H.fmt_time(user.get("last_login_at"))}</p></div></section>
{must}
<section class="grid grid-2">{H.card("资料", profile)}{H.card("修改密码", password)}</section>
"""
        return render(req, "account", "账号", body)

    def account_profile(req: Request) -> Response:
        site.storage.update_user(
            int(req.user["id"]),
            display_name=req.param("display_name"),
            email=req.param("email"),
            phone=req.param("phone"),
        )
        return Response.redirect("/account?flash=" + quote("资料已保存"))

    def account_password(req: Request) -> Response:
        if req.param("new_password") != req.param("confirm"):
            return _error_page(req, "账号", "两次输入的新密码不一致", "/account")
        try:
            site.auth.change_password(int(req.user["id"]), req.param("old_password"), req.param("new_password"))
        except Exception as exc:  # noqa: BLE001 - AuthError
            return _error_page(req, "账号", str(exc), "/account")
        return Response.redirect("/account?flash=" + quote("密码已修改"))

    def help_page(req: Request) -> Response:
        limits = site.service.thresholds()
        body = f"""
<section class="hero"><div><h1>使用说明</h1><p class="muted">这一页解释状态机、预警等级与系统边界及使用方法。</p></div></section>
<section class="grid grid-2">
{H.card("五种状态", f'<ul class="plain">{"".join(f"<li><strong>{H.esc(key)}</strong> {H.esc(text)}</li>" for key, text in STATE_LABELS.items())}</ul>')}
{H.card("三级预警", f'<ul class="plain">{"".join(f"<li><strong>{H.esc(text)}</strong> 离人计时达到 {seconds:g} 秒</li>" for (text, seconds) in (("轻提示", limits.notice_seconds), ("警示", limits.warning_seconds), ("紧急", limits.emergency_seconds)))}</ul><p class="muted small">实时摄像头阈值可在「阈值与通知」页修改。首页仿真单独按 {SIMULATION_LIMITS.label()} 计时。</p>')}
</section>
{H.card("判定逻辑", '''
<ol class="plain">
<li>检测火焰（自定义权重或颜色先验兜底）与人体（COCO 预训练模型），人体是否落在「作业区域」内。</li>
<li>时间滤波去抖：火焰需在最近 1 秒窗口内占比 ≥60%，人体需在最近 2 秒窗口内占比 ≥50%。</li>
<li>状态机：有人 = 正常监测；火焰 + 无人 = 离人计时；无人计时达到阈值 = 风险提醒并升级。</li>
<li>只触发一次事件，按持续时间升级；人回来且画面健康 N 秒后自动关闭并记录结束原因。</li>
</ol>''')}
{H.card("系统边界（必须如实说明）", '''
<ul class="plain">
<li>视觉系统不能证明锅内已干烧，只提示「有火且作业区无人达到阈值」。</li>
<li>模型页的精确率和召回率来自有标注的开发数据，不能推断实际厨房的预警效果。</li>
<li>仿真源（synthetic）是程序化生成的画面，用于验证状态机与页面流程，不是真实厨房数据。</li>
<li>断流、黑屏、冻结、模型异常都显示「监测不可用」，不会被当成安全。</li>
<li>画面与截图仅保存在本机 outputs 目录，不上传云端。</li>
</ul>''')}
"""
        return render(req, "help", "使用说明", body)

    def _error_page(req: Request, title: str, message: str, back: str) -> Response:
        body = f'<div class="toast toast-error">{H.esc(message)}</div><p>{H.link("返回", back)}</p>'
        return render(req, title, title, body, status=400)

    # ---------------------------------------------------------------------- API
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
        active = site.storage.query("SELECT id, camera_id, source_kind, started_at, current_level, peak_level, acked_at, "
                                    "quiet_until, exempt_until, repeat_count FROM events WHERE ended_at IS NULL")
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

    def api_snapshot(req: Request, event_id: str) -> Response:
        event = site.storage.get_event(int(event_id))
        if event is None or not event.get("snapshot_path"):
            raise HTTPError(404, "没有截图")
        path = (site.service.snapshot_root / str(event["snapshot_path"])).resolve()
        try:
            path.relative_to(site.service.snapshot_root.resolve())
        except ValueError:
            raise HTTPError(403, "非法路径")
        if not path.is_file():
            raise HTTPError(404, "截图文件不存在")
        return Response.file(path.read_bytes(), "image/jpeg")

    def api_ack(req: Request) -> Response:
        event_id = int(req.param("event_id", default="0") or 0)
        if event_id <= 0:
            raise HTTPError(400, "缺少记录编号")
        updated = site.service.acknowledge(event_id, req.user["username"], req.param("note"))
        return Response.json({"ok": True, "event": updated})

    def export_events(req: Request) -> Response:
        filters = _event_filters(req)
        rows = reversed(site.storage.all_events_in_range(**filters))
        header = ["编号", "摄像头", "事件来源", "开始时间", "结束时间", "触发时间", "最高等级", "持续(秒)", "确认人", "确认时间", "结束原因", "规则版本", "模型版本", "区域版本"]
        data = []
        for row in rows:
            data.append(
                [
                    row["id"],
                    row.get("camera_id"),
                    EVENT_SOURCES[row["source_kind"]],
                    row.get("started_at"),
                    row.get("ended_at") or "",
                    row.get("triggered_at") or "",
                    row.get("peak_level"),
                    round((datetime.fromisoformat(row["ended_at"]) - datetime.fromisoformat(row["started_at"])).total_seconds(), 1)
                    if row.get("ended_at")
                    else "",
                    row.get("acked_by") or "",
                    row.get("acked_at") or "",
                    row.get("end_reason") or "",
                    row.get("rule_version") or "",
                    row.get("model_version") or "",
                    row.get("zone_version") or "",
                ]
            )
        return _csv_response(header, data, "stove_guard_events.csv")

    def export_stats(req: Request) -> Response:
        days = max(1, min(365, req.int_param("days", 7)))
        bucket = req.param("bucket", default="day")
        source = _source_filter(req, "live")
        summary = site.storage.summarize_events(start=_local_midnight(days - 1), source_kind=source, bucket=bucket if bucket in {"day", "week", "month"} else "day")
        header = ["事件来源", "时间桶", "事件数", "轻提示", "警示", "紧急", "已确认", "确认率"]
        data = [
            [dict(SOURCE_OPTIONS)[source or "all"], row["bucket"], row["events"], row["notice"], row["warning"], row["emergency"], row["acked"], row["ack_rate"] if row["ack_rate"] is not None else ""]
            for row in summary["buckets"]
        ]
        return _csv_response(header, data, "stove_guard_stats.csv")

    # ------------------------------------------------------------------- routes
    from .defense import quick_start, register_defense
    register_defense(router, site, render, _camera_card)
    router.add("GET", "/login", login_page, public=True)
    router.add("POST", "/login", login_submit, public=True)
    router.add("POST", "/logout", logout)
    router.add("GET", "/", overview)
    router.add("GET", "/monitor", monitor_page)
    router.add("POST", "/monitor/start", monitor_start, admin=True)
    router.add("POST", "/monitor/stop", monitor_stop, admin=True)
    router.add("GET", "/images", image_page)
    router.add("POST", "/api/detect-image", detect_image)
    router.add("GET", "/help", help_page)
    router.add("GET", "/events", events_page)
    router.add("GET", "/models", models_page)
    router.add("POST", "/models/select", select_models, admin=True)
    router.add("GET", "/api/resources", lambda req: Response.json(resources()))
    router.add("GET", r"/events/(?P<event_id>\d+)", event_detail)
    router.add("POST", r"/events/(?P<event_id>\d+)/ack", event_ack)
    router.add("POST", r"/events/(?P<event_id>\d+)/exempt", event_exempt)
    router.add("GET", "/stats", stats_page)
    router.add("GET", "/cameras", cameras_page, admin=True)
    router.add("POST", "/cameras/add", camera_add, admin=True)
    router.add("POST", r"/cameras/(?P<camera_id>\d+)/update", camera_update, admin=True)
    router.add("POST", r"/cameras/(?P<camera_id>\d+)/toggle", camera_toggle, admin=True)
    router.add("POST", r"/cameras/(?P<camera_id>\d+)/delete", camera_delete, admin=True)
    router.add("POST", r"/cameras/(?P<camera_id>\d+)/test", camera_test, admin=True)
    router.add("GET", "/settings", settings_page, admin=True)
    router.add("POST", "/settings", settings_save, admin=True)
    router.add("POST", "/settings/targets/add", target_add, admin=True)
    router.add("POST", r"/settings/targets/(?P<target_id>\d+)/toggle", target_toggle, admin=True)
    router.add("POST", r"/settings/targets/(?P<target_id>\d+)/delete", target_delete, admin=True)
    router.add("POST", "/settings/voice-preview", preview_voice, admin=True)
    router.add("POST", "/settings/test", settings_test, admin=True)
    router.add("POST", "/settings/cleanup", settings_cleanup, admin=True)
    router.add("GET", "/users", users_page, admin=True)
    router.add("POST", "/users/add", user_add, admin=True)
    router.add("POST", r"/users/(?P<user_id>\d+)/toggle", user_toggle, admin=True)
    router.add("POST", r"/users/(?P<user_id>\d+)/role", user_role, admin=True)
    router.add("POST", r"/users/(?P<user_id>\d+)/delete", user_delete, admin=True)
    router.add("GET", "/account", account_page)
    router.add("POST", "/account/profile", account_profile)
    router.add("POST", "/account/password", account_password)
    router.add("GET", "/api/state", api_state)
    router.add("GET", r"/api/frame/(?P<camera_id>[0-9a-zA-Z_-]+)", api_frame)
    router.add("GET", r"/api/snapshot/(?P<event_id>\d+)", api_snapshot)
    router.add("POST", "/api/ack", api_ack)
    router.add("GET", "/api/export/events.csv", export_events)
    router.add("GET", "/api/export/stats.csv", export_stats)
    return router


_SETTING_LABELS = {
    "notice_seconds": "轻提示时长（秒）",
    "warning_seconds": "警示时长（秒）",
    "emergency_seconds": "紧急时长（秒）",
    "recovery_healthy_seconds": "故障恢复确认时长（秒）",
    "flame_confidence": "火焰置信度阈值",
    "person_confidence": "人体置信度阈值",
    "cookware_confidence": "锅具置信度阈值",
    "sound_volume": "语音与备用蜂鸣音量（0-100）",
    "repeat_seconds": "重复提醒间隔（秒）",
    "quiet_minutes": "确认后静默（分钟）",
    "retention_days": "截图与健康日志保留（天）",
    "inference_fps": "推理帧率",
    "preview_fps": "预览帧率",
    "weights_path": "自定义权重路径",
    "cookware_weights_path": "锅具模型路径（留空自动发现本机训练权重）",
    "coco_model": "人体模型路径",
    "device": "推理设备（cpu 或 0）",
    "imgsz": "推理分辨率",
    "flame_heuristic": "无火焰权重时用颜色先验兜底",
    "rule_version": "规则版本",
    "model_version": "模型版本",
    "zone_version": "区域版本",
}


def _settings_order() -> tuple[str, ...]:
    return (
        "notice_seconds",
        "warning_seconds",
        "emergency_seconds",
        "recovery_healthy_seconds",
        "flame_confidence",
        "person_confidence",
        "cookware_confidence",
        "inference_fps",
        "preview_fps",
        "sound_volume",
        "replay_voice",
        "repeat_seconds",
        "quiet_minutes",
        "retention_days",
        "weights_path",
        "cookware_weights_path",
        "coco_model",
        "device",
        "imgsz",
        "flame_heuristic",
        "rule_version",
        "model_version",
        "zone_version",
    )


def _mode_label(mode: str) -> str:
    return {
        "custom": "自定义权重",
        "coco": "COCO 人体 + 火焰先验",
        "heuristic": "纯颜色先验",
        "none": "未加载",
        "unknown": "未加载",
    }.get(mode, "未加载")
