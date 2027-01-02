"""Event records, intervention, statistics and exports for the shared console."""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import io
from typing import Any, Sequence
from urllib.parse import quote

from ..event_reporting import duration_basis, duration_seconds, event_outcome
from ..state_machine import LEVEL_LABELS
from ..storage import EVENT_SOURCES, LEVELS, StorageError
from ..evaluator import snapshot_path
from . import charts, history
from . import html as H
from .pages import register_page
from .http import HTTPError, Request, Response


MAX_PAGE_SIZE = 50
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
    except ValueError as exc:
        raise HTTPError(400, "请选择有效日期") from exc
    local_tz = datetime.now().astimezone().tzinfo
    moment = parsed.replace(tzinfo=local_tz)
    if end_of_day:
        moment = moment.replace(hour=23, minute=59, second=59)
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def _bool_param(value: str) -> bool | None:
    text = (value or "").strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return None


def _duration(event: dict[str, Any]) -> str:
    seconds = duration_seconds(event, now=datetime.now(timezone.utc))
    if seconds is None:
        return "—"
    prefix = "估算 " if event.get("observed_seconds") is None else ""
    label = f"{prefix}{seconds:.1f} 秒"
    if not prefix and not event.get("ended_at"):
        return H.TrustedHTML(f'<span data-record-clock="{int(event["id"])}">{label}</span>')
    return label


def _camera_name(event, names):
    return event.get("camera_name") or names.get(str(event.get("camera_id")), "已移除设备")


def _csv_cell(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _csv_response(header: Sequence[str], rows: Sequence[Sequence[Any]], filename: str) -> Response:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(header)
    for row in rows:
        writer.writerow([_csv_cell(value) for value in row])
    data = ("\ufeff" + buffer.getvalue()).encode("utf-8")
    response = Response(status=200, body=data, content_type="text/csv; charset=utf-8")
    response.headers.append(("Content-Disposition", f'attachment; filename="{filename}"'))
    return response


def _level_label(level: str) -> str:
    return LEVEL_LABELS.get(level, level)


def _events_table(
    rows: Sequence[dict[str, Any]], camera_names: dict[str, str] | None = None
) -> str:
    table_rows = []
    for event in rows:
        ended = event.get("ended_at")
        status = event_outcome(event)
        ended_tone = "muted" if ended else "warn"
        table_rows.append(
            [
                H.fmt_time(event.get("started_at")),
                _camera_name(event, camera_names or {}),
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


def register_records(router, site, render):
    def camera_names():
        return {str(cam["id"]): cam.get("name") or str(cam["id"]) for cam in site.storage.list_cameras()}

    def events_page(req: Request) -> Response:
        filters = _event_filters(req)
        page = max(1, req.int_param("page", 1))
        size = min(MAX_PAGE_SIZE, max(10, req.int_param("size", 25)))
        rows = site.storage.list_events(**filters, limit=size, offset=(page - 1) * size)
        total = site.storage.count_events(**filters)
        pages = max(1, (total + size - 1) // size)
        names = camera_names()
        for old in site.storage.historical_cameras():
            cid = str(old["camera_id"])
            names.setdefault(cid, "三维仿真灶台" if cid == "simulation-3d" else f"{old['camera_name'] or cid}（已移除）")
        camera_options = [("", "全部摄像头"), *names.items()]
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
        if filters["level"] and filters["level"] not in LEVELS:
            raise HTTPError(400, "预警等级无效")
        if req.param("acked") and filters["acked"] is None:
            raise HTTPError(400, "确认状态无效")
        if filters["start"] and filters["end"] and filters["start"] > filters["end"]:
            raise HTTPError(400, "结束日期不能早于开始日期")
        return filters

    def event_detail(req: Request, event_id: str) -> Response:
        event = site.storage.get_event(int(event_id))
        if event is None:
            raise HTTPError(404, "记录不存在")
        action_labels = {
            "decision": "判定依据", "ack": "已确认", "exempt": "限时豁免", "exemption_expired": "豁免到期",
            "monitor_stop": "停止监测", "fault": "监测故障", "replay_position": "回放节点",
            "video_ended": "回放结束", "simulation_position": "仿真节点",
            "outage_alert": "中断核查提醒", "stream_restored": "监测恢复", "restart": "服务重启", "snapshot_failed": "截图未保存",
        }
        action_items = []
        evidence = ""
        actions_rows = site.storage.event_actions(int(event_id))
        shots = history.frames(actions_rows)
        for row in actions_rows:
            if row.get("action") == "keyframe":
                continue
            if row.get("action") == "decision":
                evidence = H.esc(row.get("detail"))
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
                row.get("channel"),
                _level_label(str(row.get("level"))),
                row.get("status"),
                row.get("error") or "—",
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
        path = snapshot_path(site.service.snapshot_root, event.get("snapshot_path") or "")
        if shots:
            snapshot_title = "关键帧回顾" if event["source_kind"] != "demo" else "仿真关键帧"
            snapshot, available = history.gallery(site.service.snapshot_root, event, shots)
            if available:
                enlarge = '<button type="button" class="btn btn-small" data-enlarge="event-snapshot">放大查看</button>'
        elif path and path.is_file():
            snapshot = f'<img id="event-snapshot" class="snapshot" alt="触发时的{snapshot_title}" src="/api/snapshot/{int(event_id)}">'
            snapshot += '<p class="muted">截图取自首次触发时刻。后续升级的置信度可能不同，分级依据见处置时间线。</p>'
            enlarge = '<button type="button" class="btn btn-small" data-enlarge="event-snapshot">放大查看</button>'
        elif event.get("camera_id") == "simulation-3d":
            snapshot = '<p class="muted">三维场景由浏览器实时绘制。仿真只保存状态和预警节点，具体时刻见处置时间线。</p>'
        elif event.get("snapshot_path"):
            snapshot = '<p class="muted">截图已清理或无法访问，事件记录仍可查看。</p>'
        else:
            snapshot = '<p class="muted">该记录没有保存截图，可能已关闭截图或写入失败。</p>'
        closed = bool(event.get("ended_at"))
        reason = str(event.get("end_reason") or "—")
        reason = {"camera_changed": "设备配置变更，未确认风险解除", "monitor_stopped": "手动停止监测", "video_ended": "视频播放结束"}.get(
            reason, reason.replace("cleared: ", "预警解除 · "))
        if event_outcome(event) == "服务重启":
            reason = "服务重启"
        if reason in {"手动停止监测", "视频播放结束", "服务重启"}:
            reason += "，未确认风险解除"
        facts = [
            ("视频源", H.esc(_camera_name(event, camera_names())) + f' · #{H.esc(event["camera_id"])}'),
            ("计时依据", duration_basis(event)),
            ("开始时间", H.fmt_time(event.get("started_at"))),
            ("首次触发", H.fmt_time(event.get("triggered_at")) if event.get("triggered_at") else "—"),
            ("结束时间", H.fmt_time(event.get("ended_at")) if closed else "进行中"),
            ("结束原因", H.esc(reason) if closed else "尚未结束"),
            ("确认", f'{H.esc(event.get("acked_by") or "未确认")} {H.fmt_time(event.get("acked_at")) if event.get("acked_at") else ""}'),
        ]
        info = '<dl class="record-facts">' + "".join(
            f"<div><dt>{label}</dt><dd>{value}</dd></div>" for label, value in facts
        ) + "</dl>"
        if event.get("camera_id") == "simulation-3d":
            info += '<p class="muted">此处日期时间为仿真结果保存时刻，离人时长按场景时间计算。</p>'
        if event.get("source_kind") == "demo":
            evidence = "本次离人时长来自仿真脚本，未运行检测模型。"
        elif not evidence:
            evidence = "该记录未保存分级判定依据，无法还原当时的阈值和置信度。"
        info = (f'<section class="decision-note"><strong>最近一次分级依据</strong><p>{evidence}</p>'
                '<small>锅具仅作辅助，画面无法确认锅内液位或温度。</small></section>' + info)
        versions = " · ".join(f"{title} {H.esc(event.get(key) or '—')}" for title, key in
                              [("规则", "rule_version"), ("模型", "model_version"), ("区域", "zone_version")])
        info += f'<details class="record-version"><summary>规则、模型与区域版本</summary><p>{versions}</p></details>'
        if not ack_form:
            ack_form = '<p class="muted">已记录确认，详见处置时间线。</p>'
        timeline = f'<ol class="timeline">{actions}</ol>' if actions else '<p class="muted">暂无处置记录。</p>'
        peak = str(event.get("peak_level"))
        watch = "" if closed else f'data-watch-record="{int(event_id)}" data-initial-level="{H.esc(peak)}"'
        body = f"""
<section class="hero"><div><h1>记录 #{int(event_id)} · {H.esc(EVENT_SOURCES[event["source_kind"]])}</h1>
<p id="record-status" {watch} class="muted record-status">{"事件已结束" if closed else "事件进行中"} · 持续 {_duration(event)} · 最高等级 {H.level_pill(peak, _level_label(peak))}</p></div>
<div class="hero-actions">{H.link("返回列表", "/events")}</div></section>
<div class="record-grid">
<div id="record-frames">{H.card(snapshot_title, snapshot, actions=enlarge, classes="record-shot")}</div>
<div id="record-info">{H.card("记录信息", info)}</div>
<div id="record-timeline">{H.card("处置时间线", timeline)}</div>
<div id="record-response">{H.card("处置", ack_form)}</div>
</div>
<div id="record-deliveries">{H.card("通知投递", H.table(["时间", "通道", "等级", "状态", "错误"], delivery_rows) if delivery_rows else '<p class="muted">此事件没有通知投递记录。</p>')}</div>
"""
        return render(req, "events", f"记录 #{event_id}", body)

    def event_ack(req: Request, event_id: str) -> Response:
        note = req.param("note")
        try:
            updated = site.service.acknowledge(int(event_id), req.user["username"], note)
        except StorageError as exc:
            raise HTTPError(404, str(exc)) from exc
        message = f"已由 {updated['acked_by']} 确认"
        if not updated.get("ended_at"):
            message += "，静默期内暂停提醒，风险继续计时分级"
        return Response.redirect(f"/events/{event_id}?flash=" + quote(message))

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
    def _stats(req: Request):
        days = max(1, min(365, req.int_param("days", 7)))
        bucket = req.param("bucket", default="day")
        if bucket not in {"day", "week", "month"}:
            bucket = "day"
        start = _local_midnight(days - 1)
        source = _source_filter(req, "live")
        summary = site.storage.summarize_events(start=start, bucket=bucket, source_kind=source)
        return days, bucket, source, summary

    def stats_page(req: Request) -> Response:
        days, bucket, source, summary = _stats(req)
        label = dict(SOURCE_OPTIONS)[source or "all"]
        start = summary["start"]
        rows = summary["buckets"]
        totals = summary["totals"]
        average = f"{totals['avg_duration_seconds']:.1f} 秒" if totals["duration_count"] else "—"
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
        names = camera_names()
        per_camera = [
            [names.get(cid) or entry["name"] or cid, entry["count"],
             f"{entry['count'] / max(1, totals['events']) * 100:.0f}%"]
            for cid, entry in sorted(summary["cameras"].items(), key=lambda item: -item[1]["count"])
        ]
        periods = [
            [row["bucket"], row["events"], row["notice"], row["warning"], row["emergency"],
             _ack_rate(row), f"{row['avg_duration_seconds']:.1f} 秒" if row["duration_count"] else "—",
             row["duration_count"], row["estimated"]]
            for row in rows if row["events"]
        ]
        failed = site.storage.failed_deliveries(start, summary["end"], source)
        failed_rows = [
            [H.fmt_time(row.get("created_at")), row.get("channel"), row.get("error") or row.get("status")]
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
{H.card("平均持续", f'<p class="metric">{average}</p><p class="muted">已结束 {totals["duration_count"]} 条，含估算 {totals["estimated"]} 条</p>', classes="metric-card")}
{H.card("每小时次数", f'<p class="metric">{totals["events_per_hour"]}</p><p class="muted">事件数 / 区间小时</p>', classes="metric-card")}
</section>
<section class="grid grid-2">
{H.card("趋势", bar, subtitle="柱高为每个时间桶内的事件数")}
{H.card("等级分布", donut)}
</section>
{H.card("预警高发时段", history.hourly_summary(summary["hourly"]), subtitle="按离人开始时刻统计 · 00 至 23 时")}
{H.card("分时段明细", H.table(["时段", "事件数", "轻提示", "警示", "紧急", "确认率", "平均持续", "已计时", "含估算"], periods) if periods else '<p class="muted">暂无事件。</p>', subtitle="仅列出有事件的时段。平均时长只计已结束记录，旧记录按起止时间估算。")}
{H.card("按摄像头", H.table(["摄像头", "事件数", "占比"], per_camera) if per_camera else '<p class="muted">该范围内没有事件。</p>')}
{H.card("通知失败", H.table(["时间", "通道", "错误"], failed_rows) if failed_rows else '<p class="muted">最近没有投递失败。</p>')}
</div>
<p class="muted small">统计对象为离人用火预警事件。停止监测或回放结束只代表观察截止，无法据此确认现场风险已解除。</p>
"""
        return render(req, "stats", "统计分析", body)

    def api_snapshot(req: Request, event_id: str) -> Response:
        event = site.storage.get_event(int(event_id))
        if event is None:
            raise HTTPError(404, "没有截图")
        stage = req.param("stage")
        relative = event.get("snapshot_path")
        if stage:
            linked = history.frames(site.storage.event_actions(int(event_id)))
            relative = linked.get(stage, {}).get("path")
        if not relative:
            raise HTTPError(404, "没有截图")
        path = snapshot_path(site.service.snapshot_root, relative)
        if path is None:
            raise HTTPError(403, "非法路径")
        if not path.is_file():
            raise HTTPError(404, "截图文件不存在")
        try:
            return Response.file(path.read_bytes(), "image/jpeg")
        except OSError as exc:
            raise HTTPError(404, "截图已不可用") from exc

    def api_ack(req: Request) -> Response:
        event_id = req.int_param("event_id", 0)
        if not 0 < event_id < 2**63:
            raise HTTPError(400, "记录编号无效")
        try:
            updated = site.service.acknowledge(event_id, req.user["username"], req.param("note"))
        except StorageError as exc:
            raise HTTPError(404, str(exc)) from exc
        return Response.json({"ok": True, "event": updated})

    def export_events(req: Request) -> Response:
        filters = _event_filters(req)
        rows = reversed(site.storage.all_events_in_range(**filters))
        header = ["编号", "摄像头", "事件来源", "开始时间", "结束时间", "触发时间", "最高等级", "持续(秒)", "确认人", "确认时间", "结束原因", "规则版本", "模型版本", "区域版本",
                  "摄像头名称", "计时依据", "状态", "处置说明"]
        names = camera_names()
        data = []
        for row in rows:
            seconds = duration_seconds(row) if row.get("ended_at") else None
            data.append(
                [
                    row["id"],
                    row.get("camera_id"),
                    EVENT_SOURCES[row["source_kind"]],
                    row.get("started_at"),
                    row.get("ended_at") or "",
                    row.get("triggered_at") or "",
                    row.get("peak_level"),
                    round(seconds, 1) if seconds is not None else "",
                    row.get("acked_by") or "",
                    row.get("acked_at") or "",
                    row.get("end_reason") or "",
                    row.get("rule_version") or "",
                    row.get("model_version") or "",
                    row.get("zone_version") or "",
                    _camera_name(row, names), duration_basis(row), event_outcome(row), row.get("ack_note") or "",
                ]
            )
        return _csv_response(header, data, "stove_guard_events.csv")

    def export_stats(req: Request) -> Response:
        _, _, source, summary = _stats(req)
        header = ["事件来源", "时间桶", "事件数", "轻提示", "警示", "紧急", "已确认", "确认率",
                  "平均持续(秒)", "已计时条数", "含估算条数"]
        data = [
            [dict(SOURCE_OPTIONS)[source or "all"], row["bucket"], row["events"], row["notice"], row["warning"], row["emergency"], row["acked"], row["ack_rate"] if row["ack_rate"] is not None else "",
             row["avg_duration_seconds"] if row["duration_count"] else "", row["duration_count"], row["estimated"]]
            for row in summary["buckets"]
        ]
        return _csv_response(header, data, "stove_guard_stats.csv")

    register_page(router, "events", events_page)
    router.add("GET", r"/events/(?P<event_id>\d+)", event_detail)
    router.add("POST", r"/events/(?P<event_id>\d+)/ack", event_ack)
    router.add("POST", r"/events/(?P<event_id>\d+)/exempt", event_exempt)
    register_page(router, "stats", stats_page)
    router.add("GET", r"/api/snapshot/(?P<event_id>\d+)", api_snapshot)
    router.add("POST", "/api/ack", api_ack)
    router.add("GET", "/api/export/events.csv", export_events)
    router.add("GET", "/api/export/stats.csv", export_stats)
