"""Registered cameras and capture zones."""
from __future__ import annotations

import json
from typing import Any
from urllib.parse import quote

from ..detector import Zone, default_zones
from . import html as H
from .pages import register_page
from .http import HTTPError, Request, Response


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


def register_cameras(router, site, render):
    def cameras_page(req: Request) -> Response:
        rows = site.storage.list_cameras()
        cards = []
        for row in rows:
            cid = str(row["id"])
            logs = site.storage.health_logs(camera_id=cid, limit=5)
            health_rows = [
                [H.fmt_time(log["ts"]), H.fmt_time(log["last_seen"] or log["ts"]),
                 log["kind"], log["occurrences"], log.get("detail") or "—"] for log in logs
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

    register_page(router, "cameras", cameras_page)
    router.add("POST", "/cameras/add", camera_add, admin=True)
    router.add("POST", r"/cameras/(?P<camera_id>\d+)/update", camera_update, admin=True)
    router.add("POST", r"/cameras/(?P<camera_id>\d+)/toggle", camera_toggle, admin=True)
    router.add("POST", r"/cameras/(?P<camera_id>\d+)/delete", camera_delete, admin=True)
    router.add("POST", r"/cameras/(?P<camera_id>\d+)/test", camera_test, admin=True)
