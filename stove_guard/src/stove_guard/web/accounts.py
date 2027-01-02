"""Sessions, accounts and user administration."""
from __future__ import annotations

from typing import Any
from urllib.parse import quote

from ..runtime import SIMULATION_LIMITS
from ..state_machine import STATE_LABELS
from . import html as H
from .pages import register_page
from .http import HTTPError, Request, Response


def _safe_next(value: str) -> str:
    value = (value or "").strip()
    if not value.startswith("/") or value.startswith("//"):
        return "/"
    return value


def register_accounts(router, site, render):
    def _login_form(next_url: str, username: str = "", error: str = "", restored: bool = False, expired: bool = False) -> Response:
        message = f'<p class="login-error" role="alert">{H.esc(error)}</p>' if error else ""
        if expired:
            message = '<p role="status">登录已过期，请重新登录。监测任务由本机服务管理，请核查现场。</p>'
        if restored:
            message = '<p role="status">数据库已恢复，恢复前的数据已留档。请使用备份时的账号重新登录。</p>'
        body = f"""
<div class="login-shell">
  <div class="login-card">
    <div class="login-brand"><span class="brand-mark" aria-hidden="true"><i></i></span>
      <div><h1>灶台守护</h1><p>登录本机监测控制台</p></div></div>
    {message}
    <form method="post" action="/login" class="stack" data-login>
      <input type="hidden" name="next" value="{H.esc(next_url)}">
      <label class="field"><span>用户名</span>
        <input type="text" name="username" value="{H.esc(username)}" autocomplete="username" required></label>
      <label class="field"><span>密码</span>
        <input type="password" name="password" autocomplete="current-password" required></label>
      <div class="login-options" hidden>
        <label><input type="checkbox" data-remember>记住用户名</label>
        <label><input type="checkbox" data-reveal>显示密码</label>
      </div>
      {H.submit("登录", "primary")}
    </form>
    <p class="hint">使用本机账号登录。首次启动桌面端时设置管理员密码，命令行部署请查看启动终端。</p>
  </div>
</div>"""
        return Response.html(H.page("登录", body, user=None, active=""), status=401 if error else 200)

    def login_page(req: Request) -> Response:
        next_url = _safe_next(req.query.get("next", "/"))
        if req.user:
            return Response.redirect(next_url)
        return _login_form(next_url, restored=req.query.get("restored") == "1",
                           expired=req.query.get("expired") == "1")

    def login_submit(req: Request) -> Response:
        next_url = _safe_next(req.param("next", default="/"))
        try:
            user, token = site.auth.login(req.param("username"), req.param("password"))
        except Exception as exc:  # noqa: BLE001 - AuthError and friends
            return _login_form(next_url, req.param("username"), str(exc) or "登录失败")
        response = Response.redirect(next_url)
        response.with_cookie("sg_session", token, max_age=int(site.auth.session_ttl_seconds))
        site.storage.log("login", f"用户 {user['username']} 登录", level="info")
        return response

    def logout(req: Request) -> Response:
        site.auth.logout(req.session_token)
        response = Response.redirect("/login?flash=" + quote("已退出登录"))
        response.with_cookie("sg_session", "", max_age=0)
        return response

    def users_page(req: Request) -> Response:
        rows = site.storage.list_users()
        table_rows = [
            [
                row.get("username"),
                row.get("display_name") or "—",
                row.get("role"),
                row.get("email") or "—",
                row.get("phone") or "—",
                H.fmt_time(row.get("last_login_at")),
                H.pill("已禁用" if row.get("disabled") else "正常", "muted" if row.get("disabled") else "ok"),
                H.TrustedHTML(_user_controls(req, row)),
            ]
            for row in rows
        ]
        add_form = f"""
<form method="post" action="/users/add" class="stack">
  <input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">
  <div class="grid grid-3">
    {H.field("用户名", "username", "", required=True, hint="字母、数字、下划线，至少 3 位")}
    {H.field("显示名", "display_name", "")}
    {H.field("初始密码", "password", "", kind="password", required=True, hint="至少 10 位，需包含字母和数字")}
  </div>
  <div class="grid grid-3">
    {H.field("角色", "role", "user", kind="select", options=[("user", "普通用户"), ("admin", "管理员")])}
    {H.field("邮箱", "email", "")}
    {H.field("手机号", "phone", "")}
  </div>
  {H.submit("添加用户")}
</form>"""
        body = f"""
<section class="hero"><div><h1>用户管理</h1><p class="muted">普通用户可查看全部记录与阈值；管理员额外可以管理设备、阈值、通知对象与账号。</p></div></section>
{H.card("账号列表", H.table(["用户名", "显示名", "角色", "邮箱", "手机", "最近登录", "状态", "操作"], table_rows))}
{H.card("新增账号", add_form)}
"""
        return render(req, "users", "用户管理", body)

    def _user_controls(req: Request, row: dict[str, Any]) -> str:
        uid = int(row["id"])
        is_admin = row.get("role") == "admin"
        toggle = "设为普通用户" if is_admin else "设为管理员"
        controls = (
            f'<form method="post" action="/users/{uid}/role" class="inline-form">'
            f'<input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">'
            f'<input type="hidden" name="role" value="{"user" if is_admin else "admin"}">'
            f'<button class="btn btn-small" type="submit">{toggle}</button></form>'
            f'<form method="post" action="/users/{uid}/toggle" class="inline-form">'
            f'<input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">'
            f'<button class="btn btn-small" type="submit">{"启用" if row.get("disabled") else "禁用"}</button></form>'
        )
        if int(req.user["id"]) != uid:
            controls += (
                f'<form method="post" action="/users/{uid}/delete" class="inline-form" data-confirm="删除账号？">'
                f'<input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">'
                f'<button class="btn btn-small btn-danger" type="submit">删除</button></form>'
            )
        return controls

    def user_add(req: Request) -> Response:
        try:
            site.auth.create_user(
                username=req.param("username"),
                password=req.param("password"),
                role=req.param("role", default="user"),
                display_name=req.param("display_name"),
                email=req.param("email"),
                phone=req.param("phone"),
                must_change_password=True,
            )
        except Exception as exc:  # noqa: BLE001 - AuthError
            return _error_page(req, "用户管理", str(exc), "/users")
        return Response.redirect("/users?flash=" + quote("已添加用户；首次登录需修改密码"))

    def user_toggle(req: Request, user_id: str) -> Response:
        row = site.storage.get_user(int(user_id))
        if row is None:
            raise HTTPError(404, "用户不存在")
        if int(user_id) == int(req.user["id"]):
            return _error_page(req, "用户管理", "不能禁用当前登录的账号", "/users")
        disabled = 0 if row.get("disabled") else 1
        if disabled and row.get("role") == "admin" and site.storage.count_admins() <= 1:
            return _error_page(req, "用户管理", "至少保留一个启用的管理员", "/users")
        site.storage.update_user(int(user_id), disabled=disabled)
        return Response.redirect("/users?flash=" + quote("已切换账号状态"))

    def user_role(req: Request, user_id: str) -> Response:
        role = req.param("role")
        row = site.storage.get_user(int(user_id))
        if row is None:
            raise HTTPError(404, "用户不存在")
        if role not in {"admin", "user"}:
            raise HTTPError(400, "角色非法")
        if role == "user" and row.get("role") == "admin" and site.storage.count_admins() <= 1:
            return _error_page(req, "用户管理", "至少保留一个启用的管理员", "/users")
        site.auth.set_role(int(user_id), role)
        return Response.redirect("/users?flash=" + quote("已更新角色"))

    def user_delete(req: Request, user_id: str) -> Response:
        row = site.storage.get_user(int(user_id))
        if row is None:
            raise HTTPError(404, "用户不存在")
        if int(user_id) == int(req.user["id"]):
            return _error_page(req, "用户管理", "不能删除当前登录的账号", "/users")
        if row.get("role") == "admin" and site.storage.count_admins() <= 1:
            return _error_page(req, "用户管理", "至少保留一个启用的管理员", "/users")
        site.storage.delete_user(int(user_id))
        return Response.redirect("/users?flash=" + quote("已删除账号"))

    def account_page(req: Request) -> Response:
        user = req.user
        profile = f"""
<form method="post" action="/account/profile" class="stack">
  <input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">
  <div class="grid grid-3">
    {H.field("显示名", "display_name", user.get("display_name"))}
    {H.field("邮箱", "email", user.get("email"))}
    {H.field("手机号", "phone", user.get("phone"))}
  </div>
  {H.submit("保存资料")}
</form>"""
        password = f"""
<form method="post" action="/account/password" class="stack">
  <input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">
  {H.field("原密码", "old_password", "", kind="password", required=True)}
  {H.field("新密码", "new_password", "", kind="password", required=True, hint="至少 10 位，需包含字母与数字")}
  {H.field("再输一次新密码", "confirm", "", kind="password", required=True)}
  {H.submit("修改密码")}
</form>"""
        must = ""
        if user.get("must_change_password"):
            must = '<div class="toast toast-error">当前是初始密码，请先修改密码。</div>'
        body = f"""
<section class="hero"><div><h1>账号</h1><p class="muted">用户名：{H.esc(user.get("username"))} · 角色：{H.esc(user.get("role"))} · 最近登录 {H.fmt_time(user.get("last_login_at"))}</p></div></section>
{must}
<section class="grid grid-2">{H.card("资料", profile)}{H.card("修改密码", password)}</section>
"""
        return render(req, "account", "账号", body)

    def account_profile(req: Request) -> Response:
        site.storage.update_user(
            int(req.user["id"]),
            display_name=req.param("display_name"),
            email=req.param("email"),
            phone=req.param("phone"),
        )
        return Response.redirect("/account?flash=" + quote("资料已保存"))

    def account_password(req: Request) -> Response:
        if req.param("new_password") != req.param("confirm"):
            return _error_page(req, "账号", "两次输入的新密码不一致", "/account")
        try:
            site.auth.change_password(int(req.user["id"]), req.param("old_password"), req.param("new_password"))
        except Exception as exc:  # noqa: BLE001 - AuthError
            return _error_page(req, "账号", str(exc), "/account")
        return Response.redirect("/account?flash=" + quote("密码已修改"))

    def help_page(req: Request) -> Response:
        limits = site.service.thresholds()
        body = f"""
<section class="hero"><div><h1>使用说明</h1><p class="muted">这一页解释状态机、预警等级与系统边界及使用方法。</p></div></section>
<section class="grid grid-2">
{H.card("五种状态", f'<ul class="plain">{"".join(f"<li><strong>{H.esc(key)}</strong> {H.esc(text)}</li>" for key, text in STATE_LABELS.items())}</ul>')}
{H.card("三级预警", f'<ul class="plain">{"".join(f"<li><strong>{H.esc(text)}</strong> 离人计时达到 {seconds:g} 秒</li>" for (text, seconds) in (("轻提示", limits.notice_seconds), ("警示", limits.warning_seconds), ("紧急", limits.emergency_seconds)))}</ul><p class="muted small">实时摄像头阈值可在「阈值与通知」页修改。首页仿真单独按 {SIMULATION_LIMITS.label()} 计时。</p>')}
</section>
{H.card("判定逻辑", '''
<ol class="plain">
<li>检测火焰（自定义权重或颜色先验兜底）与人体（COCO 预训练模型），人体是否落在「作业区域」内。</li>
<li>时间滤波去抖：火焰需在最近 1 秒窗口内占比 ≥60%，人体需在最近 2 秒窗口内占比 ≥50%。</li>
<li>状态机：有人 = 正常监测；火焰 + 无人 = 离人计时；无人计时达到阈值 = 风险提醒并升级。</li>
<li>只触发一次事件，按持续时间升级；人回来且画面健康 N 秒后自动关闭并记录结束原因。</li>
</ol>''')}
{H.card("系统边界（必须如实说明）", '''
<ul class="plain">
<li>视觉系统不能证明锅内已干烧，只提示「有火且作业区无人达到阈值」。</li>
<li>模型页的精确率和召回率来自有标注的开发数据，不能推断实际厨房的预警效果。</li>
<li>仿真源（synthetic）是程序化生成的画面，用于验证状态机与页面流程，不是真实厨房数据。</li>
<li>断流、黑屏、冻结、模型异常都显示「监测不可用」，不会被当成安全。</li>
<li>画面与截图仅保存在本机 outputs 目录，不上传云端。</li>
</ul>''')}
"""
        return render(req, "help", "使用说明", body)

    def _error_page(req: Request, title: str, message: str, back: str) -> Response:
        body = f'<div class="toast toast-error">{H.esc(message)}</div><p>{H.link("返回", back)}</p>'
        return render(req, title, title, body, status=400)

    router.add("GET", "/login", login_page, public=True)
    router.add("POST", "/login", login_submit, public=True)
    router.add("POST", "/logout", logout)
    register_page(router, "help", help_page)
    register_page(router, "users", users_page)
    router.add("POST", "/users/add", user_add, admin=True)
    router.add("POST", r"/users/(?P<user_id>\d+)/toggle", user_toggle, admin=True)
    router.add("POST", r"/users/(?P<user_id>\d+)/role", user_role, admin=True)
    router.add("POST", r"/users/(?P<user_id>\d+)/delete", user_delete, admin=True)
    router.add("GET", "/account", account_page)
    router.add("POST", "/account/profile", account_profile)
    router.add("POST", "/account/password", account_password)
