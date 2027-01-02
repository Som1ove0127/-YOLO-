"""Small server-side HTML builder (escaping by default, no template language)."""

from __future__ import annotations

from datetime import datetime
from html import escape as _escape
from pathlib import Path
from typing import Any, Iterable, Sequence

_STATIC = Path(__file__).resolve().parent / "static"


def asset(name: str) -> str:
    """Static URL carrying the file's stamp, so a redeploy is never served from cache."""
    try:
        stamp = (_STATIC / name).stat()
        return f"/static/{name}?v={int(stamp.st_mtime):x}{stamp.st_size:x}"
    except OSError:  # pragma: no cover - packaging without the file
        return f"/static/{name}"

NAV = (
    ("/", "监控总览", "overview"),
    ("/monitor", "监测开关", "monitor"),
    ("/images", "图片检测", "images"),
    ("/defense", "视频分析", "defense"),
    ("/simulation", "三维仿真", "simulation"),
    ("/events", "预警记录", "events"),
    ("/stats", "统计分析", "stats"),
    ("/cameras", "设备管理", "cameras"),
    ("/settings", "阈值与通知", "settings"),
    ("/models", "模型与数据", "models"),
    ("/users", "用户管理", "users"),
)

STATE_TONES = {
    "init": "muted",
    "monitoring": "ok",
    "away_timer": "warn",
    "risk_alert": "danger",
    "fault": "fault",
}
LEVEL_TONES = {"none": "muted", "notice": "warn", "warning": "warn", "emergency": "danger"}

def esc(value: Any) -> str:
    return _escape("" if value is None else str(value), quote=True)


def fmt_time(value: Any) -> str:
    if not value:
        return "—"
    text = str(value)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return esc(text)
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone()
    return parsed.strftime("%Y-%m-%d %H:%M:%S")


def fmt_seconds(value: Any) -> str:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return "—"
    if seconds < 60:
        return f"{seconds:.0f} 秒"
    minutes, rest = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes} 分 {rest:02d} 秒"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} 时 {minutes:02d} 分"


def icon(tone: str = "muted") -> str:
    paths = {
        "ok": '<path d="m5 10 3 3 7-7"/>',
        "warn": '<path d="m10 3 8 14H2Z"/><path d="M10 8v3m0 3h.01"/>',
        "danger": '<path d="M6 2h8l4 4v8l-4 4H6l-4-4V6Z"/><path d="M10 6v5m0 3h.01"/>',
        "fault": '<path d="m5 3 12 14M3 9a7 7 0 0 0 8 8m6-6a7 7 0 0 0-8-8"/>',
        "info": '<circle cx="10" cy="10" r="8"/><path d="M10 9v5m0-8h.01"/>',
        "muted": '<circle cx="10" cy="10" r="8"/><path d="M7 7v6m6-6v6"/>',
    }
    return '<svg class="icon" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + paths.get(tone, paths["muted"]) + '</svg>'


class TrustedHTML(str):
    """Explicit rendered component. Never wrap database or request text."""


def pill(text: Any, tone: str = "muted") -> str:
    return TrustedHTML(f'<span class="pill pill-{esc(tone)}">{icon(tone)}<span>{esc(text)}</span></span>')


def state_pill(state: str, label: str | None = None) -> str:
    return pill(label or state, STATE_TONES.get(state, "muted"))


def level_pill(level: str, label: str | None = None) -> str:
    labels = {"none": "无", "notice": "轻提示", "warning": "警示", "emergency": "紧急"}
    return pill(label or labels.get(level, level), LEVEL_TONES.get(level, "muted"))


def card(title: str, body: str, subtitle: str = "", actions: str = "", classes: str = "") -> str:
    head = ""
    if title or actions:
        head = (
            '<div class="card-head">'
            f'<div><h2>{esc(title)}</h2>{f"<p class=sub>{esc(subtitle)}</p>" if subtitle else ""}</div>'
            + (f'<div class="card-actions">{actions}</div>' if actions else "")
            + "</div>"
        )
    return f'<section class="card {esc(classes)}">{head}{body}</section>'


def table(headers: Sequence[str], rows: Iterable[Sequence[Any]], classes: str = "") -> str:
    head = "".join(f'<th scope="col">{esc(h or "操作")}</th>' for h in headers)
    body_rows = []
    for row in rows:
        cells = "".join(f"<td>{cell if isinstance(cell, TrustedHTML) else esc(cell)}</td>" for cell in row)
        body_rows.append(f"<tr>{cells}</tr>")
    if not body_rows:
        body_rows.append(f'<tr><td colspan="{len(headers)}" class="empty">暂无数据</td></tr>')
    return f'<div class="table-wrap"><table class="{esc(classes)}"><thead><tr>{head}</tr></thead><tbody>{"".join(body_rows)}</tbody></table></div>'


def field(
    label: str,
    name: str,
    value: Any = "",
    kind: str = "text",
    hint: str = "",
    step: str = "",
    minimum: str = "",
    maximum: str = "",
    options: Sequence[tuple[str, str]] | None = None,
    required: bool = False,
) -> str:
    # A wrapping label associates the control without duplicate IDs across forms.
    attrs = [f'name="{esc(name)}"']
    if required:
        attrs.append("required")
    if kind == "select" and options:
        choices = "".join(
            f'<option value="{esc(v)}"{" selected" if str(value) == str(v) else ""}>{esc(text)}</option>'
            for v, text in options
        )
        control = f'<select {" ".join(attrs)}>{choices}</select>'
    elif kind == "checkbox":
        checked = " checked" if value else ""
        control = f'<input type="checkbox" {" ".join(attrs)}{checked}>'
    else:
        if step:
            attrs.append(f'step="{esc(step)}"')
        if minimum != "":
            attrs.append(f'min="{esc(minimum)}"')
        if maximum != "":
            attrs.append(f'max="{esc(maximum)}"')
        attrs.append(f'value="{esc(value)}"')
        control = f'<input type="{esc(kind)}" {" ".join(attrs)}>'
    hint_html = f'<p class="hint">{esc(hint)}</p>' if hint else ""
    return f'<label class="field"><span>{esc(label)}</span>{control}{hint_html}</label>'


def submit(text: str = "保存", tone: str = "primary") -> str:
    return f'<button class="btn btn-{esc(tone)}" type="submit">{esc(text)}</button>'


def link(text: str, href: str, tone: str = "") -> str:
    css = f"btn btn-{esc(tone)}" if tone else "link"
    return TrustedHTML(f'<a class="{css}" href="{esc(href)}">{esc(text)}</a>')


def page(
    title: str,
    body: str,
    user: dict[str, Any] | None = None,
    active: str = "",
    flash: str = "",
    error: str = "",
    csrf: str = "",
    refresh: int = 0,
    extra_head: str = "",
) -> str:
    nav, management = [], []
    for href, label, key in NAV:
        if key in {"users", "settings", "cameras"} and not (user and user.get("role") == "admin"):
            continue
        current = ' aria-current="page"' if key == active else ""
        cls = "nav-item active" if current else "nav-item"
        links = management if key in {"cameras", "settings", "models", "users"} else nav
        links.append(f'<a class="{cls}" href="{esc(href)}"{current}>{esc(label)}</a>')
    management.append('<a class="nav-item" href="/help">使用说明</a>')
    selected = " active" if active in {"cameras", "settings", "models", "users", "help"} else ""
    menu = f'<details class="manage"><summary class="nav-item{selected}">系统管理</summary><div class="menu-panel">{"".join(management)}</div></details>'
    user_block = ""
    if user:
        account = '<a class="link" href="/account">账号</a>'
        logout = (
            f'<form method="post" action="/logout" class="logout-form">'
            f'<input type="hidden" name="csrf" value="{esc(csrf)}">'
            f'<button class="link" type="submit">退出</button></form>'
        )
        user_block = (
            f'<div class="whoami"><span>{esc(user.get("display_name") or user.get("username"))}</span>'
            f'{pill("管理员" if user.get("role") == "admin" else "普通用户", "info")}{account}{logout}</div>'
        )
    flash_html = ""
    if flash:
        flash_html = f'<div class="toast toast-ok" role="status">{esc(flash)}</div>'
    if error:
        flash_html += f'<div class="toast toast-error" role="alert">{esc(error)}</div>'
    refresh_meta = f'<meta http-equiv="refresh" content="{int(refresh)}">' if refresh else ""
    csrf_meta = f'<meta name="csrf" content="{esc(csrf)}">' if csrf else ""
    monitor_bar = ""
    if user:
        monitor_bar = f'''<div class="status-rack">
<div class="global-status" aria-label="监控服务状态">
  <span id="connection-state">{icon()}<span>状态待同步</span></span>
  <span id="global-counts">请以设备状态和现场为准</span>
  <div class="view-actions"><a class="link" href="/monitor">监测开关</a><button type="button" class="link" data-theme-toggle aria-pressed="false">夜间模式</button><button type="button" class="link" data-wall-toggle aria-pressed="false">电视墙</button></div>
</div>
<div class="alert-slot"><div id="alert-banner" class="alert-banner" data-level="none" role="status" aria-live="polite" aria-atomic="true"><span class="banner-icon">{icon("info")}</span><strong id="alert-title">等待监控状态</strong><span id="alert-detail">正在连接本机服务</span><a class="link" href="/events">查看记录</a></div></div>
</div>'''
    theme_js = '(localStorage.getItem("sg-theme-v3") === "dark") ? "dark" : "light"'
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{refresh_meta}
{csrf_meta}
<title>{esc(title)} · 灶台守护</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='7' fill='%23b3261e'/%3E%3Cpath d='M16 7c3 4 5 6 5 9a5 5 0 0 1-10 0c0-3 2-5 5-9z' fill='%23fff'/%3E%3C/svg%3E">
<link rel="stylesheet" href="{asset('app.css')}">
{extra_head}
</head>
<body data-page="{esc(active)}" data-authenticated="{"true" if user else "false"}" data-admin="{"true" if user and user.get("role") == "admin" else "false"}">
<div class="bg" aria-hidden="true"></div>
<script>
/* Apply local display choices before the first visible element is parsed. */
document.documentElement.classList.add("js");
try {{
  document.body.dataset.motion = localStorage.getItem("sg-motion") === "off" ? "off" : "on";
  document.body.dataset.theme = {theme_js};
  document.body.dataset.wall = localStorage.getItem("sg-wall") === "on" ? "on" : "off";
}} catch (e) {{ /* Browser storage is optional. */ }}
</script>
<a class="skip-link" href="#main">跳到主要内容</a>
<header class="topbar">
  <a class="brand" href="/"><span class="brand-mark" aria-hidden="true"><i></i></span><span class="brand-text">灶安<small>StoveGuard</small></span></a>
  <nav class="nav" aria-label="主导航">{"".join(nav) if user else ""}</nav>
  {menu if user else ""}
  {user_block}
</header>
{monitor_bar}
<main class="main" id="main" tabindex="-1">
{flash_html}
{body}
</main>
<footer class="foot">本地单机部署 · 画面与截图仅保存在本机 · 视觉系统不能证明锅内已干烧</footer>
<p id="status-announcer" class="sr-only" role="status" aria-live="polite" aria-atomic="true"></p>
<div id="sg-toasts" aria-label="操作反馈与预警通知"></div>
<noscript><p class="noscript">JavaScript 已关闭，实时画面与状态不会更新。表单仍可提交，请刷新页面获取最新状态。</p></noscript>
<script src="{asset('app.js')}"></script>
</body>
</html>"""


def empty_state(text: str) -> str:
    return f'<div class="empty-state">{esc(text)}</div>'
