"""Offline defense workflow. Recorded footage always uses real inference."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import quote, unquote
from uuid import uuid4

from . import html as H
from .http import HTTPError, Request, Response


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
    def page(req: Request) -> Response:
        status = site.service.status()
        rows = [row for row in site.storage.list_cameras()
                if str(row.get("source", "")).startswith(("file:", "fileonce:", "synthetic"))]
        selected = req.param("camera", default=str(status.get("monitor", {}).get("camera_id") or ""))
        options = [(str(row["id"]), ("模拟流程 · " if str(row["source"]).startswith("synthetic") else "实拍视频 · ") + str(row["name"])) for row in rows]
        control = "<p>普通用户可以查看演示结果，由管理员导入和开始回放。</p>"
        if req.is_admin:
            source_field = H.field("选择回放素材", "camera", selected, kind="select", options=options, required=True) if options else '<p class="muted">尚无本地视频，请先导入。合成源可在设备管理中登记。</p>'
            control = f'''<form method="post" action="/defense/start" class="stack">
<input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">{source_field}
{H.field("计时方案", "profile", "demo", kind="select", options=[("demo", "答辩压缩阈值 · 8 / 16 / 24 秒"), ("configured", "使用当前设置中的阈值")])}
<p class="hint">正式设计阈值为 60 / 120 / 240 秒。压缩方案只作用于本次回放，不修改设置。开始或重新开始会停止其他监测源并从头计时。</p>
<button class="btn btn-primary" type="submit" {'' if options else 'disabled'}>开始 / 从头重新演示</button></form>
<form method="post" action="/defense/stop"><input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}"><button class="btn btn-secondary" type="submit">停止回放并释放资源</button></form>'''
        upload = ""
        if req.is_admin:
            upload = '''<section class="card stack"><h2>导入电脑中的视频</h2>
<form id="video-import-form" class="stack"><label class="field"><span>选择本地视频</span><input id="video-file" type="file" accept=".mp4,.avi,.mov,.mkv,.webm" required></label>
<p class="hint">最大 64 MB、30 分钟。仅传入本机服务，保存到运行目录 videos。不会自动播放，不播放视频原声音。</p>
<button class="btn btn-secondary" type="submit">导入视频</button><p id="video-import-status" role="status" aria-live="polite">导入后在上方选择素材。支持离线使用。</p></form></section>'''
        cards = []
        for camera in status["cameras"]:
            if str(camera.get("camera_id")) == str(status.get("monitor", {}).get("camera_id")):
                event = next((e for e in site.storage.list_events(limit=100) if str(e["camera_id"]) == str(camera["camera_id"]) and not e.get("ended_at")), None)
                cards.append(camera_card(req, camera, event, status["settings"]))
        view = ''.join(cards) or '<section class="card"><h2>准备好后开始演示</h2><p>此页面不会自动开启摄像头。视频使用真实火焰、锅具、人体检测后端；模拟素材会明确标注脚本来源。</p></section>'
        body = f'''<section class="hero"><div><h1>离线答辩演示</h1><p class="muted">图片看识别，视频看连续判断，事件记录看处置闭环。无需连接厨房摄像头。</p></div><div class="hero-actions">{H.link("先展示图片检测", "/images", "primary")}{H.link("查看预警记录", "/events", "default")}</div></section>
<section class="defense-workflow" aria-label="答辩展示顺序"><span>1　图片识别</span><span>2　视频连续检测</span><span>3　分级预警与确认</span><span>4　记录、统计与导出</span></section>
<div class="defense-workspace"><section class="card stack"><h2>视频回放控制</h2>{control}</section>{upload}</div>
<div class="defense-playback-status" role="status" aria-live="polite"><strong data-replay-status>等待开始</strong><span data-replay-thresholds></span></div>
<section class="grid grid-cameras monitor-workspace">{view}</section>
<section class="card"><h2>演示时说明</h2><ul><li>本地视频只显示实际推理结果，模型漏检时不会伪造火焰或强制触发告警。</li><li>视频结束会停止检测并记录结束原因，不表示现场风险解除。重新开始会建立新的计时过程。</li><li>蓝火漏检与锅具误检仍存在。可以使用明确标注的三维模拟素材补充讲解规则，模拟结果不能算模型精度。</li><li>回放产生的事件在规则版本中标记 replay，视频源名称也应与实地设备区分。答辩记录不能当现场实验。</li><li>仅使用有权使用的素材，来源与许可见项目文档。当前尚未验收满足全过程条件的外部实拍视频。</li></ul></section>'''
        return render(req, "defense", "离线答辩演示", body)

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
                              "next": f"/defense?camera={camera_id}"})

    def start(req: Request) -> Response:
        try:
            profile = req.param("profile")
            if profile not in {"demo", "configured"}:
                raise ValueError("请选择有效的计时方案")
            site.service.start_replay(req.int_param("camera"), compressed=profile == "demo", user=req.user["username"])
        except (ValueError, RuntimeError) as exc:
            return Response.redirect("/defense?err=" + quote(str(exc)))
        return Response.redirect("/defense?flash=" + quote("已从头开始回放，仅运行所选素材，不连接摄像头"))

    def stop(req: Request) -> Response:
        try:
            site.service.pause(user=req.user["username"])
        except RuntimeError as exc:
            return Response.redirect("/defense?err=" + quote(str(exc)))
        return Response.redirect("/defense?flash=" + quote("已停止回放并释放视频源"))

    router.add("GET", "/defense", page)
    router.add("POST", "/api/videos/import", import_video, admin=True)
    router.add("POST", "/defense/start", start, admin=True)
    router.add("POST", "/defense/stop", stop, admin=True)
