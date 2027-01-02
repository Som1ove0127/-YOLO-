"""Warning thresholds, notification targets and retention."""
from __future__ import annotations

from datetime import datetime, timezone
import time
from typing import Any
from urllib.parse import quote

from ..notifier import AlertPayload
from ..settings import DEFAULT_VOTES, SETTING_LABELS
from ..storage import StorageError
from . import html as H
from .pages import register_page
from .http import HTTPError, Request, Response
from .records import _level_label


GROUPS = {
    "预警与恢复": ("notice_seconds", "warning_seconds", "emergency_seconds", "recovery_healthy_seconds"),
    "检测与画面": ("flame_confidence", "person_confidence", "cookware_confidence", "inference_fps", "preview_fps"),
    "时序投票": tuple(DEFAULT_VOTES),
    "提醒与保留": ("sound_volume", "replay_voice", "repeat_seconds", "quiet_minutes", "retention_days"),
    "模型与设备": ("weights_path", "cookware_weights_path", "coco_model", "device", "imgsz", "flame_heuristic"),
    "版本追踪": ("rule_version", "model_version", "zone_version"),
}
FIELDS = tuple(key for keys in GROUPS.values() for key in keys)


def register_preferences(router, site, render):
    def settings_page(req: Request, error: str = "") -> Response:
        settings = site.service.settings
        fields = "".join(
            f'<fieldset class="settings-group"><legend>{H.esc(label)}</legend><div class="grid grid-3">'
            + "".join(_setting_field(key, settings.get(key, "")) for key in keys)
            + "</div></fieldset>"
            for label, keys in GROUPS.items()
        )
        targets = site.storage.list_targets()
        target_rows = []
        names = {t["id"]: t["name"] for t in targets}
        statuses = {"sent": "通道已接受", "failed": "失败", "skipped": "已跳过"}
        test_rows = [
            [H.fmt_time(row["created_at"]), names.get(row["target_id"], "已删除"),
             row["channel"], statuses.get(row["status"], "未知"),
             row["error"] or "—"]
            for row in site.storage.query(
                "SELECT * FROM notification_deliveries WHERE event_id < 0 ORDER BY id DESC LIMIT 10"
            )
        ]
        for target in targets:
            target_rows.append(
                [
                    "本机语音预警" if target.get("channel") == "local" and target.get("name") == "本机提示音" else target.get("name"),
                    target.get("relation") or "—",
                    target.get("channel"),
                    target.get("contact") or "—",
                    _level_label(str(target.get("min_level"))),
                    target.get("priority"),
                    H.pill("启用" if target.get("enabled") else "停用", "ok" if target.get("enabled") else "muted"),
                    H.TrustedHTML(_target_controls(req, target)),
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
<section class="hero"><div><h1>阈值与通知</h1><p class="muted">阈值链必须满足 轻提示 ≤ 警示 ≤ 紧急。设置保存在本机数据库，仿真与回放单独计时。调整投票参数前请先停止监测和回放，窗口为 0 时按当前帧判断。</p></div></section>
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
        label = SETTING_LABELS.get(key, key)
        if key == "min_vote_samples":
            return H.field(label, key, value, kind="number", step="1", minimum="1", maximum="120")
        if key in DEFAULT_VOTES:
            ratio = key.endswith("_ratio")
            return H.field(label, key, value, kind="number", step="any",
                           minimum="0.001" if ratio else "0", maximum="1" if ratio else "60")
        if key == "flame_heuristic":
            return f'<label class="field checkbox"><span>{H.esc(label)}</span><input type="checkbox" name="{key}" {"checked" if value else ""}></label>'
        if key in {"device", "weights_path", "cookware_weights_path", "coco_model", "rule_version", "model_version", "zone_version"}:
            return H.field(label, key, value)
        if key in {"imgsz"}:
            return H.field(label, key, value, kind="number", minimum="320", maximum="1280")
        if key in {"notice_seconds", "warning_seconds", "emergency_seconds", "repeat_seconds", "recovery_healthy_seconds"}:
            minimum = {"repeat_seconds": "30", "recovery_healthy_seconds": "0"}.get(key, "1")
            return H.field(label, key, value, kind="number", step="any", minimum=minimum)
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
            return H.field(label, key, value, kind="number", step="any", minimum="0", maximum="1440")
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
        for key in FIELDS:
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

    register_page(router, "settings", settings_page)
    router.add("POST", "/settings", settings_save, admin=True)
    router.add("POST", "/settings/targets/add", target_add, admin=True)
    router.add("POST", r"/settings/targets/(?P<target_id>\d+)/toggle", target_toggle, admin=True)
    router.add("POST", r"/settings/targets/(?P<target_id>\d+)/delete", target_delete, admin=True)
    router.add("POST", "/settings/voice-preview", preview_voice, admin=True)
    router.add("POST", "/settings/test", settings_test, admin=True)
    router.add("POST", "/settings/cleanup", settings_cleanup, admin=True)
