"""Small server-side HTML builder (escaping by default, no template language)."""

from __future__ import annotations

from datetime import datetime
from html import escape as _escape
from typing import Any, Iterable, Sequence

NAV = (
    ("/", "总览", "overview"),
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
LEVEL_TONES = {"none": "muted", "notice": "info", "warning": "warn", "emergency": "danger"}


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


def pill(text: Any, tone: str = "muted") -> str:
    return f'<span class="pill pill-{esc(tone)}">{esc(text)}</span>'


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
            f'<div class="card-actions">{actions}</div>'
            "</div>"
        )
    return f'<section class="card {esc(classes)}">{head}{body}</section>'


def table(headers: Sequence[str], rows: Iterable[Sequence[Any]], classes: str = "") -> str:
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body_rows = []
    for row in rows:
        cells = "".join(f"<td>{cell if _is_html(cell) else esc(cell)}</td>" for cell in row)
        body_rows.append(f"<tr>{cells}</tr>")
    if not body_rows:
        body_rows.append(f'<tr><td colspan="{len(headers)}" class="empty">暂无数据</td></tr>')
    return f'<div class="table-wrap"><table class="{esc(classes)}"><thead><tr>{head}</tr></thead><tbody>{"".join(body_rows)}</tbody></table></div>'


def _is_html(value: Any) -> bool:
    return hasattr(value, "__html__") or (isinstance(value, str) and value.startswith("<"))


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
    attrs = [f'name="{esc(name)}"', f'id="f-{esc(name)}"']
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
    return f'<label class="field" for="f-{esc(name)}"><span>{esc(label)}</span>{control}{hint_html}</label>'


def submit(text: str = "保存", tone: str = "primary") -> str:
    return f'<button class="btn btn-{esc(tone)}" type="submit">{esc(text)}</button>'


def link(text: str, href: str, tone: str = "") -> str:
    css = f"btn btn-{tone}" if tone else "link"
    return f'<a class="{css}" href="{esc(href)}">{esc(text)}</a>'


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
    nav = []
    for href, label, key in NAV:
        if key == "users" and not (user and user.get("role") == "admin"):
            continue
        cls = "nav-item active" if key == active else "nav-item"
        nav.append(f'<a class="{cls}" href="{esc(href)}">{esc(label)}</a>')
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
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{refresh_meta}
{csrf_meta}
<title>{esc(title)} · 灶台守护</title>
<link rel="stylesheet" href="/static/app.css">
{extra_head}
</head>
<body>
<header class="topbar">
  <a class="brand" href="/"><span class="brand-mark">灶</span><span class="brand-text">灶台守护<small>StoveGuard</small></span></a>
  <nav class="nav">{"".join(nav)}</nav>
  {user_block}
</header>
<main class="main">
{flash_html}
{body}
</main>
<footer class="foot">本地单机部署 · 画面与截图仅保存在本机 · 视觉系统不能证明锅内已干烧</footer>
<script src="/static/app.js"></script>
</body>
</html>"""


def empty_state(text: str) -> str:
    return f'<div class="empty-state">{esc(text)}</div>'
