"""Administrator-only database maintenance and local diagnostics."""
import json
import logging
import sqlite3
from urllib.parse import quote

from ..diagnostics import report
from . import html as H
from .http import Response, SESSION_COOKIE


def maintenance_panel(site, req):
    try:
        choices = [(name, label) for _, name, label in site.storage.database_snapshots()]
    except OSError:
        choices = []
    token = f'<input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">'
    restore = '<p class="muted">尚无本机备份。创建后可在这里选择恢复点。</p>'
    if choices:
        picker = H.field("恢复点", "snapshot", "", kind="select", options=[("", "选择本机备份"), *choices])
        restore = f"""
<form method="post" action="/settings/restore" class="stack" data-confirm="恢复将覆盖当前账号、设置和记录，并退出全部登录。确认已保存工作并继续？">
{token}{picker}
<label><input type="checkbox" name="confirmed" value="yes" required> 我知道恢复后需要使用备份时的账号和密码重新登录。</label>
<div>{H.submit("恢复所选备份","warn")}</div>
</form>"""
    notice = ('<p role="status"><strong>已创建本机数据库备份。</strong></p>'
              if req.query.get("saved") == "1" and choices else "")
    content = f"""
{notice}<p>请先停止监测和视频分析。备份包含账号、设备、通知配置、预警记录和截图索引。视频和截图原文件不随数据库备份，请另行保留。</p>
<p class="hint">只保存在数据库同级的 backups 文件夹。备份含个人信息，请妥善保管。恢复前自动留存当前数据库，恢复后所有会话失效。</p>
<form method="post" action="/settings/backup" class="row">{token}{H.submit("创建本机备份")}
<a class="btn" href="/api/export/diagnostics.json" download>导出诊断报告</a></form>
{restore}"""
    return '<div id="maintenance">' + H.card("数据库备份与恢复", content) + '</div>'


def register_maintenance(router, site):
    def maintain(req):
        restoring = req.path == "/settings/restore"
        try:
            name = req.form.get("snapshot", "") if restoring else None
            if restoring and (not isinstance(name, str) or not name or req.form.get("confirmed") != "yes"):
                raise ValueError("请选择恢复点并确认恢复。")
            site.service.maintain_database(name)
        except ValueError as exc:
            error = str(exc)
        except (sqlite3.Error, OSError):
            logging.exception("数据库维护未完成")
            error = "数据库维护未完成，请检查磁盘空间、文件访问权限及备份完整性。"
        else:
            if restoring:
                return Response.redirect("/login?restored=1").with_cookie(SESSION_COOKIE, "")
            return Response.redirect("/settings?saved=1#maintenance")
        return Response.redirect("/settings?err=" + quote(error))

    def export(req):
        data = json.dumps(report(site.service), ensure_ascii=False, indent=2).encode("utf8")
        return Response(body=data, content_type="application/json; charset=utf-8",
                        headers=[("Content-Disposition", 'attachment; filename="stoveguard-diagnostics.json"')])

    router.add("POST", "/settings/backup", maintain, admin=True)
    router.add("POST", "/settings/restore", maintain, admin=True)
    router.add("GET", "/api/export/diagnostics.json", export, admin=True)
