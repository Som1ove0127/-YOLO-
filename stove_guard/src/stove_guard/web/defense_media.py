"""Local video library and polygon calibration, sharing auth/CSRF router guards."""

from __future__ import annotations

import json
import math
from pathlib import Path
from urllib.parse import quote

from ..profiles import REPLAY_NAMES, replay_models
from . import html as H
from .http import HTTPError, Response


def video_path(row):
    source = str(row.get("source", ""))
    for prefix in ("fileonce:", "file:"):
        if source.startswith(prefix):
            return Path(source[len(prefix) :])
    raise ValueError("请选择本地视频")


def parse_polygon(value):
    try:
        points = json.loads(value)
        if not isinstance(points, list) or not 3 <= len(points) <= 24:
            raise ValueError()
        polygon = []
        for p in points:
            if (
                not isinstance(p, list)
                or len(p) != 2
                or any(
                    isinstance(x, bool)
                    or not isinstance(x, (int, float))
                    or not math.isfinite(x)
                    or not 0 <= x <= 1
                    for x in p
                )
            ):
                raise ValueError()
            polygon.append([float(p[0]), float(p[1])])

        def cross(a, b, c):
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

        n = len(polygon)
        if len({tuple(p) for p in polygon}) != n:
            raise ValueError()
        area = (
            abs(
                sum(
                    polygon[i][0] * polygon[(i + 1) % n][1]
                    - polygon[(i + 1) % n][0] * polygon[i][1]
                    for i in range(n)
                )
            )
            / 2
        )
        if area < 0.0001:
            raise ValueError()
        # Reject intersecting and touching non-adjacent edges.
        for i in range(n):
            a, b = polygon[i], polygon[(i + 1) % n]
            for j in range(i + 1, n):
                if j == i + 1 or (i == 0 and j == n - 1):
                    continue
                c, d = polygon[j], polygon[(j + 1) % n]
                if (
                    cross(a, b, c) * cross(a, b, d) <= 0
                    and cross(c, d, a) * cross(c, d, b) <= 0
                    and max(min(a[0], b[0]), min(c[0], d[0]))
                    <= min(max(a[0], b[0]), max(c[0], d[0]))
                    and max(min(a[1], b[1]), min(c[1], d[1]))
                    <= min(max(a[1], b[1]), max(c[1], d[1]))
                ):
                    raise ValueError()
        return polygon
    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            "区域需有 3 至 24 个不重复顶点，坐标在 0–1 内，不能交叉或退化"
        ) from None


def library_markup(rows, req, featured_id=None):
    available = replay_models(Path(__file__).resolve().parents[3])
    cards = []
    for row in rows:
        if not str(row["source"]).startswith(("file:", "fileonce:")):
            continue
        cid = int(row["id"])
        calibrated = bool(row.get("zone_stove") and row.get("zone_work"))
        token = f'<input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">'
        editor = ""
        selected = row.get("replay_flame", "global")
        model_label = REPLAY_NAMES.get(selected, "配置异常")
        if selected not in available:
            model_label += "（不可用）"
        if req.is_admin:
            zones = H.esc(
                json.dumps(
                    {
                        "stove": row.get("zone_stove") or [],
                        "work": row.get("zone_work") or [],
                    }
                )
            )
            choices = [(key, REPLAY_NAMES[key]) for key in available]
            if selected not in available:
                choices.append((selected, model_label))
            editor = f'''<details><summary>标定区域与修改名称 · 火焰模型</summary>
<form method="post" action="/defense/videos/{cid}/save" class="stack zone-editor" data-zones="{zones}">
{token}{H.field("素材名称", "name", row["name"], required=True)}
{H.field("本视频火焰模型", "replay_flame", selected, kind="select", options=choices, hint="仅用于此素材的回放，不改变图片、摄像头和其他视频。")}
<p>在图上依次点选多边形顶点，先画灶台，再画作业区。人体按脚底位置判断，作业区应覆盖人员站立的地面。</p>
<label>标定参考位置（秒）<input type="number" min="0" max="1800" step="1" value="0" data-zone-time></label>
<button type="button" class="btn btn-secondary" data-zone-preview>更新参考帧</button>
<div class="zone-canvas"><img src="/defense/videos/{cid}/cover" alt="视频标定参考帧" data-cover="/defense/videos/{cid}/cover" loading="lazy"><svg viewBox="0 0 1000 1000" preserveAspectRatio="none" role="img" aria-label="鼠标点选区域，或使用下方坐标输入"><polygon data-zone-shape="stove"/><polygon data-zone-shape="work"/><g data-zone-points></g></svg></div>
<label>正在绘制<select data-zone-kind><option value="stove">灶台区 · 实线</option><option value="work">作业区 · 虚线</option></select></label>
<div class="row"><button type="button" class="btn btn-secondary" data-zone-undo>撤销顶点</button><button type="button" class="btn btn-secondary" data-zone-clear>清空当前区</button></div>
<div class="row"><label>横坐标 0–1<input type="number" min="0" max="1" step=".01" value=".5" data-zone-x></label><label>纵坐标 0–1<input type="number" min="0" max="1" step=".01" value=".5" data-zone-y></label><button type="button" class="btn btn-secondary" data-zone-add>添加坐标点</button></div>
<p data-zone-status role="status" aria-live="polite"></p><input type="hidden" name="zone_stove"><input type="hidden" name="zone_work">
<label><input type="checkbox" name="featured" value="yes" {"checked" if cid == featured_id else ""}> 设为默认分析视频（快速分析使用 2 / 5 / 8 秒）</label>
<input type="hidden" name="feature_edit" value="yes">
<button class="btn btn-primary" type="submit">保存视频配置</button></form></details>
<form method="post" action="/defense/videos/{cid}/remove" class="stack">{token}<p class="hint">移出列表会保留视频文件和既有事件，重新导入可恢复登记。</p><button class="btn btn-secondary">移出素材列表</button></form>'''
        cards.append(
            f'''<article class="card stack video-library-card"><img class="video-cover" src="/defense/videos/{cid}/cover" alt="{H.esc(row["name"])}首帧" loading="lazy"><h3>{H.esc(row["name"])}</h3><p>火焰模型 · {H.esc(model_label)}</p><p>{"已标定两个区域" if calibrated else "待标定 · 先展开下方区域工具，才能开始离人判定"}</p><a class="btn btn-secondary" href="/defense?camera={cid}#replay-controls">选择此素材</a>{editor}</article>'''
        )
    return (
        '<section class="stack"><h2>本地视频库</h2><div class="video-library">'
        + ("".join(cards) or "<p>尚未导入视频。导入后会在这里显示封面和标定入口。</p>")
        + "</div></section>"
    )


def register_media_routes(router, site):
    def get_row(cid):
        row = site.storage.get_camera(int(cid))
        if not row:
            raise HTTPError(404, "素材不存在")
        try:
            video_path(row)
        except ValueError:
            raise HTTPError(400, "仅支持本地视频") from None
        return row

    def cover(req, camera_id):
        import cv2

        row = get_row(camera_id)
        try:
            second = float(req.param("t", default="0"))
            if not math.isfinite(second) or not 0 <= second <= 1800:
                raise ValueError()
        except ValueError:
            raise HTTPError(400, "参考位置无效") from None
        cap = cv2.VideoCapture(str(video_path(row)))
        try:
            if second:
                cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
            ok, frame = cap.read()
            if not ok or frame is None:
                raise HTTPError(422, "无法读取参考帧，请选择视频有效位置")
            height, width = frame.shape[:2]
            if width > 960:
                frame = cv2.resize(frame, (960, max(1, round(height * 960 / width))))
            ok, image = cv2.imencode(".jpg", frame)
            if not ok:
                raise HTTPError(422, "参考帧编码失败")
            response = Response.file(image.tobytes(), "image/jpeg")
            response.headers.append(("Cache-Control", "private, max-age=60"))
            return response
        finally:
            cap.release()

    def save(req, camera_id):
        row = get_row(camera_id)
        try:
            monitor = site.service.status()["monitor"]
            if row["enabled"] and monitor["enabled"]:
                raise ValueError("该素材已作为监测源启用，请先在设备管理中停用")
            if str(monitor.get("camera_id")) == camera_id and monitor["replay_state"] != "ended":
                raise ValueError("请先停止当前回放，再修改区域")
            name = req.param("name").strip()
            if not name or len(name) > 100:
                raise ValueError("名称应为 1 至 100 字")
            choice = req.param("replay_flame", default="keep")
            if choice != "keep" and choice not in replay_models(Path(__file__).resolve().parents[3]):
                raise ValueError("请选择本机已安装的火焰模型")
            if req.param("zone_stove") == req.param("zone_work") == "[]":
                site.storage.update_camera(int(camera_id), name=name)
                if choice != "keep":
                    site.storage.set_setting(f"replay_flame_{row['id']}", choice)
                return Response.redirect(
                    f"/defense?camera={camera_id}&flash="
                    + quote("名称已保存，原区域保持不变")
                )
            stove = parse_polygon(req.param("zone_stove"))
            work = parse_polygon(req.param("zone_work"))
            site.storage.update_camera(
                int(camera_id), name=name, zone_stove=stove, zone_work=work
            )
            if choice != "keep":
                site.storage.set_setting(f"replay_flame_{row['id']}", choice)
            if req.param("feature_edit") == "yes":
                if req.param("featured") == "yes":
                    site.storage.set_setting("defense_featured_id", int(camera_id))
                elif site.storage.get_setting("defense_featured_id") == int(camera_id):
                    site.storage.set_setting("defense_featured_id", None)
        except ValueError as exc:
            return Response.redirect("/defense?err=" + quote(str(exc)))
        return Response.redirect(
            f"/defense?camera={camera_id}&flash=" + quote("视频配置已保存")
        )

    def remove(req, camera_id):
        row = get_row(camera_id)
        monitor = site.service.status()["monitor"]
        if row["enabled"] and monitor["enabled"]:
            return Response.redirect("/defense?err=" + quote("该素材已作为监测源启用，请先停止回放并在设备管理中停用"))
        if str(monitor.get("camera_id")) == camera_id and monitor["replay_state"] != "ended":
            return Response.redirect(
                "/defense?err=" + quote("请先停止当前回放，再移出素材")
            )
        if str(monitor.get("camera_id")) == camera_id:
            site.service.stop_replay(user=req.user["username"])
        site.storage.delete_camera(int(camera_id))
        site.storage.execute("DELETE FROM settings WHERE key=?", (f"replay_flame_{row['id']}",))
        if site.storage.get_setting("defense_featured_id") == int(camera_id):
            site.storage.set_setting("defense_featured_id", None)
        return Response.redirect(
            "/defense?flash=" + quote("已移出列表，视频文件与历史事件保留")
        )

    router.add("GET", r"/defense/videos/(?P<camera_id>\d+)/cover", cover)
    router.add("POST", r"/defense/videos/(?P<camera_id>\d+)/save", save, admin=True)
    router.add("POST", r"/defense/videos/(?P<camera_id>\d+)/remove", remove, admin=True)
