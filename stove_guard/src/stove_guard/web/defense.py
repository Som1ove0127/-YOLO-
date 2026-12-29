"""Offline defense workflow. Recorded footage always uses real inference."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import quote, unquote
from uuid import uuid4

from . import html as H
from .http import HTTPError, Request, Response
from .defense_media import library_markup, register_media_routes, video_path, parse_polygon
from ..state_machine import Thresholds


def probe_video(path: Path) -> dict:
    import cv2
    import math

    cap = cv2.VideoCapture(str(path))
    try:
        fps, count = float(cap.get(5)), float(cap.get(7))
        width, height = int(cap.get(3)), int(cap.get(4))
        ok, frame = cap.read()
        if not cap.isOpened() or not ok or frame is None:
            raise ValueError("视频无法解码，请选择有效的 MP4、AVI、MOV、MKV 或 WebM")
        if not all(math.isfinite(v) and v > 0 for v in (fps, count)) or fps > 240:
            raise ValueError("视频没有可靠的帧率或时长信息")
        if count / fps > 1800 or max(width, height) > 4096:
            raise ValueError("请选择 30 分钟以内、分辨率不超过 4096 像素的视频")
        return {"fps": fps, "frames": int(count), "width": width, "height": height,
                "duration_seconds": round(count / fps, 2)}
    finally:
        cap.release()


def register_defense(router, site, render, camera_card) -> None:
    register_media_routes(router, site)
    def page(req: Request) -> Response:
        status = site.service.status()
        rows = [row for row in site.storage.list_cameras()
                if str(row.get("source", "")).startswith(("file:", "fileonce:", "synthetic"))]
        selected = req.param("camera", default=str(status.get("monitor", {}).get("camera_id") or (rows[0]['id'] if rows else "")))
        options = [(str(row["id"]), ("模拟流程 · " if str(row["source"]).startswith("synthetic") else "实拍视频 · ") + str(row["name"])) for row in rows]
        control = "<p>普通用户可以查看演示结果，由管理员导入和开始回放。</p>"
        if req.is_admin:
            source_field = H.field("选择回放素材", "camera", selected, kind="select", options=options, required=True) if options else '<p class="muted">尚无本地视频，请先导入。合成源可在设备管理中登记。</p>'
            control = f'''<form method="post" action="/defense/start" class="stack">
<input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">{source_field}
{H.field("计时方案", "profile", "demo", kind="select", options=[("demo", "答辩压缩阈值 · 8 / 16 / 24 秒"), ("configured", "使用当前设置中的阈值")])}
<details><summary>调整本次演示阈值</summary><div class="row">
{H.field("轻提示秒数", "notice", "8", kind="number")}{H.field("警示秒数", "warning", "16", kind="number")}{H.field("紧急秒数", "emergency", "24", kind="number")}</div><p class="hint">只在压缩方案生效，需满足 0 &lt; 轻提示 &lt; 警示 &lt; 紧急，不改变正式设置。过短素材仍受投票窗口影响。</p></details>
<p class="hint">正式设计阈值为 60 / 120 / 240 秒。压缩方案只作用于本次回放，不修改设置。开始或重新开始会停止其他监测源并从头计时。</p>
<button class="btn btn-primary" type="submit" {'' if options else 'disabled'}>开始 / 从头重新演示</button></form>
<form method="post" action="/defense/stop"><input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}"><button class="btn btn-secondary" type="submit">停止回放并释放资源</button></form>'''
        upload = ""
        if req.is_admin:
            upload = '''<section class="card stack"><h2>导入电脑中的视频</h2>
<form id="video-import-form" class="stack"><label class="field"><span>选择本地视频</span><input id="video-file" type="file" accept=".mp4,.avi,.mov,.mkv,.webm" required></label>
<p class="hint">最大 256 MB、30 分钟。仅传入本机服务，保存到运行目录 videos。不会自动播放，不播放视频原声音。大文件处理会占用内存，请逐个导入。</p>
<button class="btn btn-secondary" type="submit">导入视频</button><progress id="video-upload-progress" max="100" value="0" hidden aria-label="视频传输进度"></progress><p id="video-import-status" role="status" aria-live="polite">导入后先在视频库标定两个区域，再开始回放。支持离线使用。</p></form></section>'''
        cards = []
        for camera in status["cameras"]:
            if str(camera.get("camera_id")) == str(status.get("monitor", {}).get("camera_id")):
                event = next((e for e in site.storage.list_events(limit=100) if str(e["camera_id"]) == str(camera["camera_id"]) and not e.get("ended_at")), None)
                cards.append(camera_card(req, camera, event, status["settings"]))
        view = ''.join(cards) or '<section class="card"><h2>准备好后开始演示</h2><p>此页面不会自动开启摄像头。视频使用真实火焰、锅具、人体检测后端；模拟素材会明确标注脚本来源。</p></section>'
        body = f'''<section class="hero"><div><h1>离线答辩演示</h1><p class="muted">图片看识别，视频看连续判断，事件记录看处置闭环。无需连接厨房摄像头。</p></div><div class="hero-actions">{H.link("先展示图片检测", "/images", "primary")}{H.link("查看预警记录", "/events", "default")}</div></section>
<section class="defense-workflow" aria-label="答辩展示顺序"><span>1　图片识别</span><span>2　视频连续检测</span><span>3　分级预警与确认</span><span>4　记录、统计与导出</span></section>
<div class="defense-workspace"><section class="card stack" id="replay-controls"><h2>视频回放控制</h2>{control}</section>{upload}</div>
<div class="defense-playback-status" role="status" aria-live="polite"><strong data-replay-status>等待开始</strong><span data-replay-thresholds></span></div>
<section class="card stack" data-replay-tools hidden><h2>视频位置与检测证据</h2><progress data-replay-progress max="100" value="0" aria-label="视频播放进度"></progress><p data-replay-position></p>
<p data-frame-detections aria-live="off">等待实际处理帧。</p><p data-replay-summary></p><p class="hint">检出帧数来自有效处理帧的时序判定，不是原视频总帧数，也不是准确率。脚本结果另行标注。</p>
{'<div class="row"><button type="button" class="btn btn-secondary" data-replay-pause>暂停检测与计时</button><label>播放速度<select data-replay-speed><option value=".5">0.5 倍</option><option value="1" selected>1 倍</option><option value="1.5">1.5 倍</option><option value="2">2 倍</option></select></label></div><form method="post" action="/defense/seek" class="stack" data-seek-form><input type="hidden" name="csrf" value="'+H.esc(req.csrf_token)+'"><label>跳转位置（秒）<input type="range" min="0" max="1" step=".1" value="0" name="seconds" data-replay-seek></label><output data-seek-label>0 秒</output><button class="btn btn-secondary">从此处建立新的分析段</button><p class="hint">跳转会结束旧分析段并清零计时和汇总，跳过的画面不算已观察。离人计时按视频时间推进，暂停不累计。</p></form>' if req.is_admin else ''}
<div data-replay-ended hidden><h3>本段已结束</h3><p>结束不表示风险解除。可查看下方本段事件或使用上方按钮从头演示。</p><div data-replay-events class="row"></div><a class="btn btn-primary" href="#replay-controls">重新开始演示</a></div><p data-replay-control-status role="status" aria-live="polite"></p></section>
<section class="grid grid-cameras monitor-workspace">{view}</section>
{library_markup(rows, req)}
<section class="card"><h2>演示时说明</h2><ul><li>本地视频只显示实际推理结果，模型漏检时不会伪造火焰或强制触发告警。</li><li>视频结束会停止检测并记录结束原因，不表示现场风险解除。重新开始会建立新的计时过程。</li><li>蓝火漏检与锅具误检仍存在。可以使用明确标注的三维模拟素材补充讲解规则，模拟结果不能算模型精度。</li><li>回放产生的事件在规则版本中标记 replay，视频源名称也应与实地设备区分。答辩记录不能当现场实验。</li><li>仅使用有权使用的素材，来源与许可见项目文档。当前尚未验收满足全过程条件的外部实拍视频。</li></ul></section>'''
        return render(req, "defense", "离线答辩演示", body + '<script src="/static/defense.js" defer></script>')

    def import_video(req: Request) -> Response:
        if site.service.status()["monitor"]["state"] == "stopping":
            return Response.json({"error": "监测正在停止，请稍后导入"}, 409)
        name = Path(unquote(req.headers.get("X-Video-Name", "video.mp4")).replace("\\", "/")).name
        suffix = Path(name).suffix.lower()
        if suffix not in {".mp4", ".avi", ".mov", ".mkv", ".webm"} or not req.body:
            return Response.json({"error": "请选择有效的视频文件"}, 400)
        folder = site.root / "videos"
        folder.mkdir(parents=True, exist_ok=True)
        temporary = folder / (uuid4().hex + suffix)
        temporary.write_bytes(req.body)
        try:
            metadata = probe_video(temporary)
        except (ValueError, OSError) as exc:
            temporary.unlink(missing_ok=True)
            return Response.json({"error": str(exc)}, 400)
        digest = hashlib.sha256(req.body).hexdigest()
        final = folder / (digest + suffix)
        temporary.replace(final)
        metadata.update(original_name=name, sha256=digest, provenance="user_import", license="由导入者核实", audio="not_played")
        final.with_suffix(suffix + ".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        source = "fileonce:" + str(final)
        existing = next((row for row in site.storage.list_cameras() if row["source"] == source), None)
        if existing:
            camera_id = existing["id"]
        else:
            camera_id = site.storage.add_camera(name=f"视频 · {Path(name).stem[:50]} · {digest[:8]}", source=source,
                kitchen="答辩回放", location="本地素材，需按拍摄视角标定", width=metadata["width"], height=metadata["height"])
            # Imported media is never activated by the normal monitoring switch.
            site.storage.update_camera(camera_id, enabled=False)
        return Response.json({"ok": True, "camera_id": camera_id, "video": metadata,
                              "next": f"/defense?camera={camera_id}&flash=" + quote("导入成功，请先在视频库画出灶台区与作业区")})

    def start(req: Request) -> Response:
        try:
            profile = req.param("profile")
            if profile not in {"demo", "configured"}:
                raise ValueError("请选择有效的计时方案")
            cid = req.int_param("camera")
            row = site.storage.get_camera(cid)
            if row and str(row['source']).startswith(("file:", "fileonce:")) and not (row.get("zone_stove") and row.get("zone_work")):
                raise ValueError("该视频尚未标定，请在视频库展开区域工具，画出并保存灶台区和作业区")
            if row and str(row["source"]).startswith(("file:", "fileonce:")):
                for key in ("zone_stove", "zone_work"):
                    parse_polygon(json.dumps(row[key]))
            thresholds = None
            if profile == "demo":
                thresholds = Thresholds(notice_seconds=float(req.param("notice", default="8")), warning_seconds=float(req.param("warning", default="16")), emergency_seconds=float(req.param("emergency", default="24")))
                if not thresholds.notice_seconds < thresholds.warning_seconds < thresholds.emergency_seconds:
                    raise ValueError("演示阈值需严格递增，且轻提示至少 1 秒")
            site.service.start_replay(cid, compressed=profile == "demo", thresholds=thresholds, user=req.user["username"])
        except (ValueError, RuntimeError) as exc:
            return Response.redirect("/defense?err=" + quote(str(exc)))
        return Response.redirect("/defense?flash=" + quote("已从头开始回放，仅运行所选素材，不连接摄像头"))

    def stop(req: Request) -> Response:
        try:
            site.service.pause(user=req.user["username"])
        except RuntimeError as exc:
            return Response.redirect("/defense?err=" + quote(str(exc)))
        return Response.redirect("/defense?flash=" + quote("已停止回放并释放视频源"))

    def playback_control(req):
        try:
            action = req.param("action")
            if action in {"pause", "resume"}:
                site.service.control_replay(paused=action == "pause")
            elif action == "speed":
                site.service.control_replay(speed=float(req.param("speed")))
            else:
                raise ValueError("无效的播放操作")
        except (ValueError, RuntimeError) as exc:
            return Response.json({"error": str(exc)}, 400)
        return Response.json({"ok": True})

    def seek(req):
        try:
            monitor = site.service.status()["monitor"]
            cid = int(monitor.get("camera_id") or 0)
            row = site.storage.get_camera(cid)
            if not row:
                raise ValueError("请先开始本地视频")
            metadata = probe_video(video_path(row))
            seconds = float(req.param("seconds"))
            if not 0 <= seconds < metadata['duration_seconds']:
                raise ValueError("跳转位置必须在视频有效时长内")
            thresholds = site.service._replay_thresholds
            site.service.start_replay(cid, compressed=monitor['compressed'], thresholds=thresholds, start_seconds=seconds, user=req.user['username'])
            site.storage.log("replay_seek", f"跳转到 {seconds} 秒，开始新分析段")
        except (ValueError, RuntimeError, TypeError) as exc:
            return Response.redirect("/defense?err=" + quote(str(exc)))
        return Response.redirect("/defense?flash=" + quote("已跳转，计时与本段汇总从零开始"))

    router.add("GET", "/defense", page)
    router.add("POST", "/api/videos/import", import_video, admin=True)
    router.add("POST", "/defense/start", start, admin=True)
    router.add("POST", "/defense/stop", stop, admin=True)
    router.add("POST", "/defense/control", playback_control, admin=True)
    router.add("POST", "/defense/seek", seek, admin=True)
