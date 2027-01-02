"""Offline defense workflow. Recorded footage always uses real inference."""
from __future__ import annotations

import hashlib
import math
import json
from pathlib import Path
from urllib.parse import quote, unquote
from uuid import uuid4

from . import html as H
from .pages import register_page
from .http import HTTPError, Request, Response
from .defense_media import library_markup, register_media_routes, video_path, parse_polygon
from ..state_machine import Thresholds
from ..service import SIMULATION_LIMITS
from ..profiles import REPLAY_NAMES


def probe_video(path: Path) -> dict:
    import cv2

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


def register_video(storage, temporary: Path, name: str, metadata: dict) -> int:
    """Register a probed, staged copy, leaving the original recording untouched."""
    folder, suffix = temporary.parent, temporary.suffix.lower()
    with temporary.open("rb") as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    final = folder / (digest + suffix)
    temporary.replace(final)
    metadata.update(original_name=name, sha256=digest, provenance="user_import", license="由导入者核实", audio="not_played")
    final.with_suffix(suffix + ".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    source = "fileonce:" + str(final)
    existing = next((row for row in storage.list_cameras() if row["source"] == source), None)
    if existing:
        camera_id = existing["id"]
    else:
        camera_id = storage.add_camera(name=f"视频 · {Path(name).stem[:50]} · {digest[:8]}", source=source,
            kitchen="本地录像", location="本地素材，需按拍摄视角标定", width=metadata["width"], height=metadata["height"])
        # Imported media is never activated by the normal monitoring switch.
        storage.update_camera(camera_id, enabled=False)
    return camera_id


def featured_video(rows, featured_id):
    row = next((r for r in rows if r["id"] == featured_id), None)
    if not row or not row.get("zone_stove") or not row.get("zone_work"):
        return None
    try:
        path = video_path(row)
        if not path.is_file():
            return None
        meta = json.loads(path.with_suffix(path.suffix + ".json").read_text(encoding="utf-8"))
        duration = float(meta["duration_seconds"])
        if math.isfinite(duration) and 0 < duration <= 1800:
            return row, duration
    except (ValueError, KeyError, TypeError, OSError):
        pass
    return None


def quick_start(req, cid, label, settings=None, compressed=True, *, secondary=False):
    if not req.is_admin:
        return '<p class="hint">请由管理员启动分析。</p>'
    limits = settings or {"notice_seconds": 2, "warning_seconds": 5, "emergency_seconds": 8}
    fields = {"csrf": req.csrf_token, "camera": cid, "profile": "demo" if compressed else "configured"}
    fields.update({key: limits[key + "_seconds"] for key in ("notice", "warning", "emergency")})
    inputs = "".join(f'<input type="hidden" name="{k}" value="{H.esc(v)}">' for k, v in fields.items())
    style = "btn-secondary" if secondary else "btn-primary"
    return f'<form method="post" action="/defense/start">{inputs}<button type="submit" class="btn {style}">{H.esc(label)}</button></form>'


def register_defense(router, site, render, camera_card) -> None:
    register_media_routes(router, site)
    def page(req: Request) -> Response:
        status = site.service.status()
        rows = [row for row in site.storage.list_cameras()
                if str(row.get("source", "")).startswith(("file:", "fileonce:", "synthetic"))]
        for row in rows:
            row["replay_flame"] = site.storage.get_setting(f"replay_flame_{row['id']}", "global")
        monitor = status["monitor"]
        active_id = monitor.get("camera_id")
        settings = site.service.settings
        volume = int(settings.get("sound_volume", 60))
        if not site.notifier.sound_enabled or volume <= 0:
            voice_status = "本机已静音"
        elif not settings.get("replay_voice"):
            voice_status = "回放语音已关闭"
        elif not any(t["channel"] == "local" for t in site.storage.list_targets(enabled_only=True)):
            voice_status = "未启用本机语音通知"
        else:
            voice_status = f"语音提醒已开启 · 音量 {volume}"
        if req.is_admin:
            voice_status = f'<a class="replay-voice" href="/settings#voice-preview">{voice_status} · 试听与设置</a>'
        featured_id = site.storage.get_setting("defense_featured_id")
        featured = featured_video(rows, featured_id)
        fallback = featured_id if featured else (rows[0]["id"] if rows else "")
        selected = req.param("camera", default=str(active_id or fallback))
        options = [(str(row["id"]), ("模拟流程 · " if str(row["source"]).startswith("synthetic") else "本地视频 · ") + str(row["name"])) for row in rows]
        control = "<p>普通用户可以查看分析结果，由管理员导入和开始回放。</p>"
        if req.is_admin:
            source_field = H.field("选择回放素材", "camera", selected, kind="select", options=options, required=True) if options else '<p class="muted">尚无本地视频，请先导入。合成源可在设备管理中登记。</p>'
            control = f'''<form method="post" action="/defense/start" class="stack">
<input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">{source_field}
{H.field("计时方案", "profile", "demo", kind="select", options=[("demo", "自定义压缩阈值 · 默认 8 / 16 / 24 秒"), ("configured", "使用当前设置中的阈值")])}
<details><summary>调整本次分析阈值</summary><div class="row">
{H.field("轻提示秒数", "notice", "8", kind="number")}{H.field("警示秒数", "warning", "16", kind="number")}{H.field("紧急秒数", "emergency", "24", kind="number")}</div><p class="hint">只在压缩方案生效，需满足 0 &lt; 轻提示 &lt; 警示 &lt; 紧急，不改变正式设置。过短素材仍受投票窗口影响。</p></details>
<p class="hint">运行中的回放保留本段阈值。重新分析仅重置本段计时，不中断实时摄像头。</p>
<button class="btn btn-primary" type="submit" {'' if options else 'disabled'}>开始 / 从头重新分析</button></form>
'''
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
                cards.append(camera_card(req, camera, event, status["replay_settings"]))
        sim = next((row for row in rows if str(row["source"]).startswith("synthetic")), None)
        spotlight = restart = stop = seek = start = ""
        if cards:
            restart = quick_start(req, active_id, "重新播放", status["replay_settings"], monitor["compressed"])
            if req.is_admin:
                stop = f'''<form method="post" action="/defense/stop"><input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}"><button class="btn btn-secondary" type="submit">停止回放</button></form>'''
                seek = f'''<details data-seek-options><summary>跳转并开始新的分析段</summary><form method="post" action="/defense/seek" class="stack" data-seek-form><input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}"><label>跳转位置（秒）<input type="range" min="0" max="1" step=".1" value="0" name="seconds" data-replay-seek></label><output data-seek-label>0 秒</output><button class="btn btn-secondary">从此处建立新的分析段</button><p class="hint">跳转会结束旧分析段并清零计时和汇总，跳过的画面不算已观察。离人计时按视频时间推进，暂停不累计。</p></form></details>'''
        elif featured:
            row, duration = featured
            cover = f"/defense/videos/{featured_id}/cover"
            title = str(row["name"])
            steps = '<span>轻提示<strong>2 秒</strong></span><span>警示<strong>5 秒</strong></span><span>紧急<strong>8 秒</strong></span>'
            start = quick_start(req, featured_id, f"开始分析（{duration:g} 秒）")
            note = "已标定灶台区和作业区 · 火焰模型 " + REPLAY_NAMES.get(row["replay_flame"], "配置异常")
            description = "识别火焰、锅具和人体。灶台有火、作业区无人时开始计时，持续离人将逐级预警。"
            kind = f"本地视频 · {duration:g} 秒"
        else:
            cover, title = "/static/kitchen-cover.webp", "灶台离人预警仿真"
            steps = "".join(f"<span>{name}<strong>{value:g} 秒</strong></span>" for name, value in (
                ("轻提示", SIMULATION_LIMITS.notice_seconds), ("警示", SIMULATION_LIMITS.warning_seconds),
                ("紧急", SIMULATION_LIMITS.emergency_seconds)))
            start = quick_start(req, sim["id"], "启动场景仿真",
                                SIMULATION_LIMITS.as_dict()) if sim else '<p class="hint">请由管理员导入视频或在设备管理中登记合成源后开始分析。</p>'
            note = "脚本驱动，不用于评估模型精度"
            description = "用仿真画面回放人员离开、预警升级和返回后的状态变化。"
            kind = "模拟场景" if sim else "等待导入视频"
        if not cards:
            spotlight = f'''<section class="defense-stage" data-replay-idle aria-label="视频分析工作区">
  <img class="stage-cover" src="{cover}" width="1280" height="720" alt="{H.esc(title)}封面">
  <div class="stage-copy">
    <span class="stage-kicker">{kind}　 /　{voice_status}</span>
    <h2>{H.esc(title)}</h2>
    <p>{description}</p>
    <div class="replay-steps" aria-label="本次分析阈值">{steps}</div>
    <div class="stage-actions">{start}<a class="btn btn-secondary" href="/images">图片检测</a></div>
    <ol class="stage-flow"><li><b>01</b>{"抽帧检测" if featured else "脚本回放"}</li><li><b>02</b>离人计时</li><li><b>03</b>分级预警</li><li><b>04</b>事件回查</li></ol>
    <small>{note}。压缩计时仅用于本次分析，实时摄像头继续监测。</small>
  </div></section>'''
        player = ''.join(cards)
        admin_tools = '''<div class="row replay-buttons"><button type="button" class="btn btn-secondary" data-replay-pause>暂停检测与计时</button>
<label>播放速度<select data-replay-speed><option value=".5">0.5 倍</option><option value="1" selected>1 倍</option><option value="1.5">1.5 倍</option><option value="2">2 倍</option></select></label></div>''' if req.is_admin else ""
        details_open = "open" if req.param("camera") or not (cards or featured or sim) else ""
        body = f'''<section class="hero replay-heading"><div><h1>本地视频分析</h1>
<p class="muted"><span data-analysis-live>设备监测{"已开启" if monitor["enabled"] else "待机"}</span> · 视频单独计时，停止回放不影响摄像头</p></div>
<div class="hero-actions">{H.link("图片检测", "/images", "default")}{H.link("预警记录", "/events", "default")}</div></section>
{spotlight}
<section data-replay-tools {"" if cards else "hidden"}>
<div class="replay-transport"><div><strong data-replay-status>正在准备</strong><span data-replay-thresholds></span>
<p data-replay-position></p><span>{voice_status}</span><span data-voice-priority hidden> · 实时预警优先，回放语音暂停</span><div class="replay-progress"><progress data-replay-progress max="100" value="0" aria-label="视频播放进度"></progress>
<div class="replay-ticks" data-replay-ticks hidden aria-hidden="true"><i data-tick="notice"></i><i data-tick="warning"></i><i data-tick="emergency"></i></div></div></div>
{admin_tools}{stop}<button type="button" class="btn btn-secondary" data-replay-immersive aria-pressed="false">全屏查看</button></div>
<div class="replay-steps replay-milestones" aria-label="各级首次触发的回放位置" aria-live="polite" hidden>
<span data-stage="notice">轻提示<strong>未触发</strong></span><span data-stage="warning">警示<strong>未触发</strong></span><span data-stage="emergency">紧急<strong>未触发</strong></span></div>
<p data-replay-control-status role="status" aria-live="polite"></p>
<div class="replay-strip" data-focus-strip hidden><strong data-focus-level></strong><span data-focus-signals></span><span data-focus-time></span></div>
<section class="grid grid-cameras monitor-workspace" data-replay-view>{player}</section>
<section class="card stack replay-report">
<div data-replay-ended hidden><h2>本段检测结束</h2><p>视频结束只表示停止观察，不能据此判断风险解除。</p>
<div class="row"><div data-replay-events class="row"></div>{restart}</div></div>
<p data-frame-detections aria-live="off">等待实际处理帧。</p><strong data-replay-summary></strong>
<p class="hint">检出帧数按有效处理帧统计，不能用作准确率。预警时间按视频进度记录。</p>{seek}</section></section>
<details class="replay-options" {details_open}><summary>切换素材、调整阈值与导入视频</summary>
<div class="defense-workspace"><section class="card stack" id="replay-controls"><h2>视频回放控制</h2>{control}</section>{upload}</div>
{library_markup(rows, req, featured_id)}</details>
<details class="replay-options"><summary>使用说明与识别边界</summary>
<p>本地视频按实际推理结果告警。人体位置取检测框底边中点，局部遮挡可能造成偏差。锅具识别用于辅助观察，无法直接判断锅内液位或确认干烧。</p>
<p>本地视频、模拟脚本和实时摄像头的记录按来源区分。录像分析不能代替实际厨房验证。请仅使用有权展示的素材。</p></details>'''
        return render(req, "defense", "本地视频分析", body + f'<script src="{H.asset("defense.js")}" defer></script>')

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
        camera_id = register_video(site.storage, temporary, name, metadata)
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
                    raise ValueError("分析阈值需严格递增，且轻提示至少 1 秒")
            site.service.start_replay(cid, compressed=profile == "demo", thresholds=thresholds, user=req.user["username"])
        except (ValueError, RuntimeError) as exc:
            return Response.redirect("/defense?err=" + quote(str(exc)))
        return Response.redirect("/defense")

    def stop(req: Request) -> Response:
        try:
            site.service.stop_replay(user=req.user["username"])
        except RuntimeError as exc:
            return Response.redirect("/defense?err=" + quote(str(exc)))
        return Response.redirect("/defense")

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
            site.service.seek_replay(cid, seconds, req.user["username"])
            site.storage.log("replay_seek", f"跳转到 {seconds} 秒，开始新分析段")
        except (ValueError, RuntimeError, TypeError) as exc:
            return Response.redirect("/defense?err=" + quote(str(exc)))
        return Response.redirect("/defense?flash=" + quote("已跳转，计时与本段汇总从零开始"))

    register_page(router, "defense", page)
    router.add("POST", "/api/videos/import", import_video, admin=True)
    router.add("POST", "/defense/start", start, admin=True)
    router.add("POST", "/defense/stop", stop, admin=True)
    router.add("POST", "/defense/control", playback_control, admin=True)
    router.add("POST", "/defense/seek", seek, admin=True)
