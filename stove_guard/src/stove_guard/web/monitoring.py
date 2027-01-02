"""Live monitoring, controls and the shared replay card."""
from __future__ import annotations

from typing import Any
from urllib.parse import quote

from ..profiles import FUSION_NAMES
from ..runtime import SIMULATION_LIMITS
from ..state_machine import STATE_LABELS
from ..storage import EVENT_SOURCES, source_kind
from . import html as H
from .defense import quick_start
from .pages import register_page
from .http import Request, Response
from .records import _ack_rate, _events_table, _exemption_form, _level_label, _local_midnight


def _synthetic_source(camera: dict[str, Any]) -> bool:
    source = camera.get("source") or ""
    if isinstance(source, dict):
        return str(source.get("kind", "")).lower() in {"synthetic", "simulated", "sim"}
    return str(source).lower().startswith("synthetic") or bool(camera.get("simulated"))


def _mode_label(mode: str) -> str:
    return {
        "custom": "自定义权重",
        "coco": "COCO 人体 + 火焰先验",
        "heuristic": "纯颜色先验",
        "none": "未加载",
        "unknown": "未加载",
    }.get(mode, "未加载")


def register_monitoring(router, site, render):
    def _monitor_controls(req: Request, status: dict[str, Any], *, full: bool = False, compact: bool = False) -> str:
        state = status.get("monitor", {}).get("state", "stopped")
        running = state == "running"
        stopping = state == "stopping"
        label = "监测运行中" if running else "正在停止监测" if stopping else "监测已停止 · 待机"
        detail = ("正在采集已启用的视频源并执行检测。" if running else
                  "正在释放视频源，完成后会自动恢复启动按钮。" if stopping else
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
<li>实时摄像头异常中断后保留已观测时长，恢复画面确认后续计。若已有离人用火风险，断流达到轻提示时长会单独提醒核查。断流时间不计入离人时长。</li>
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
                ("平均持续", H.fmt_seconds(totals["avg_duration_seconds"]) if totals["avg_duration_seconds"] is not None else "—", f'<p class="muted">已结束 {totals["duration_count"]} 条，含估算 {totals["estimated"]} 条</p>'),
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
        if running and detector.get("mode") == "custom" and detector.get("flame_profile") in FUSION_NAMES:
            mode = FUSION_NAMES[detector["flame_profile"]] + " · " + mode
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

    register_page(router, "overview", overview)
    register_page(router, "monitor", monitor_page)
    router.add("POST", "/monitor/start", monitor_start, admin=True)
    router.add("POST", "/monitor/stop", monitor_stop, admin=True)
    return _camera_card
