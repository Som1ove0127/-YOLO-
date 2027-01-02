"""Interactive Qt smoke test. Use only a fresh temporary account and simulated source."""
import os
from pathlib import Path
import runpy
import socket
import sys
import tempfile
import time
from unittest.mock import patch


def run():
    base = Path(__file__).resolve().parents[1]
    target = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else base / "desktop"
    out = base / "outputs" / "desktop-check"
    out.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=out))
    os.environ["LOCALAPPDATA"] = str(root)
    ui = runpy.run_path(str(target / "desktop.pyw"), run_name="smoke")
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication, QMessageBox
    from stove_guard.auth import AuthService
    from stove_guard.profiles import FLAME, installed_fusions, FUSION_NAMES
    from stove_guard.storage import Storage

    app = QApplication([sys.argv[0]])
    app.setWindowIcon(ui["QIcon"](str(target / "stove.ico")))
    app.setQuitOnLastWindowClosed(False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    db = Storage(root / "outputs/stove_guard.db")
    for name, role in [("admin", "admin"), ("viewer", "user")]:
        AuthService(db).create_user(username=name, password="Temporary12345", role=role,
                                    must_change_password=False)
    db.add_camera(name="测试厨房", source="synthetic:1", kitchen="仿真", location="测试")
    analysis_id = db.add_camera(name="独立分析", source="synthetic:2", kitchen="仿真", location="测试")
    db.update_camera(analysis_id, enabled=False)
    db.close()
    splash = ui["Startup"]()
    splash.step(2, "正在打开本机工作目录和监测数据库")
    splash.grab().save(str(out / "startup.png"))
    splash.hide()
    owner = ui["Console"]()
    assert owner.open(root, port)
    win = ui["Window"](owner, port)
    win.resize(1130, 740)
    win.show()

    def wait(check, label):
        end = time.monotonic() + 12
        while not check():
            if time.monotonic() >= end:
                raise AssertionError(f"{label}: {win.web.url().path()} {win.readout.text()}")
            app.processEvents()
            time.sleep(.02)

    def js(script):
        result = []
        win.web.page().runJavaScript(script, result.append)
        wait(lambda: result, "JavaScript")
        return result[0]

    def capture(name, widget=win):
        until = time.monotonic() + .65
        wait(lambda: time.monotonic() > until, "paint")
        if widget is win:
            print(name, js("document.readyState + ' ' + document.body.innerText.slice(0,35)"))
        assert widget.grab().save(str(out / (name + ".png")))

    def login(name):
        js(f"""(() => {{
          const form = document.querySelector('[data-login]');
          form.elements.username.value = '{name}';
          form.elements.password.value = 'Temporary12345';
          form.requestSubmit();
        }})()""")
        wait(lambda: win.signed_in, f"login {name}")

    try:
        wait(lambda: win.web.url().path() == "/login" and win.switch.isEnabled(), "login")
        capture("login")
        js("""(() => {
            const form = document.querySelector('[data-login]');
            form.elements.username.value = 'viewer';
            form.elements.password.value = 'Wrong12345';
            form.requestSubmit();
        })()""")
        wait(lambda: js("!!document.querySelector('.login-error')"), "invalid password")
        wait(lambda: not win.retry.isVisible(), "bad password is not a connection failure")
        assert js("document.querySelector('[name=password]').value") == ""
        assert js("document.querySelector('[data-reveal]').click(); document.querySelector('[name=password]').type") == "text"
        js("document.querySelector('[data-remember]').click()")
        login("viewer")
        assert not win.admin and win.command is None
        assert js("localStorage.getItem('sg-login-name')") == "viewer"
        js("document.querySelector('.logout-form').requestSubmit()")
        wait(lambda: win.web.url().path() == "/login" and win.switch.isEnabled(), "logout")
        assert js("document.querySelector('[name=username]').value") == "viewer"
        assert js("document.querySelector('[name=password]').value") == ""
        js("document.querySelector('[data-remember]').click()")
        assert js("!localStorage.getItem('sg-login-name')")
        login("admin")
        assert win.command == "start"
        capture("console")
        assert win.health_button.isEnabled()
        from stove_guard.web.pages import PAGES
        for path in [p.path for p in PAGES.values()] + ["/account"]:
            js(f"window.probe=0;fetch('{path}').then(r=>window.probe=r.status)")
            wait(lambda: js("window.probe") == 200, path)
        print("PASS authenticated GET", len(PAGES)+1, "pages")
        health = ui["StatusDialog"](win)
        health.show()
        wait(lambda: "更新" in health.timestamp.text(), "asynchronous resource sample")
        assert "全局配置" in health.details.text()
        capture("status-panel", health)
        assert "全局权重文件" in health.summary.text()
        from PySide6.QtWidgets import QFileDialog
        import json
        diagnostic = root / "report.json"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(diagnostic), "")):
            health.export.click()
            wait(diagnostic.is_file, "download diagnostic")
        assert json.loads(diagnostic.read_text("utf-8"))["managed"]
        health = ui["StatusDialog"](win)
        health.show()
        health.maintenance.click()
        wait(lambda: js("!!document.querySelector('#maintenance')"), "maintenance")
        js("document.querySelector('#maintenance form').requestSubmit()")
        wait(lambda: js("!!document.querySelector('[name=snapshot]')"), "first backup")
        capture("maintenance")
        assert js("document.documentElement.scrollWidth <= innerWidth")
        js("""let restore=document.querySelector('[name=snapshot]').form;
              restore.elements.snapshot.selectedIndex=1;restore.elements.confirmed.checked=true;
              window.confirm=msg=>{window.confirmText=msg; return false};restore.requestSubmit()""")
        assert js("window.confirmText.includes('退出全部登录') && !restore.dataset.submitting")
        js("window.confirm=()=>true;restore.requestSubmit()")
        wait(lambda: win.web.url().path()=="/login" and js("!!document.querySelector('[data-login]')"), "restore")
        login("admin")
        print("PASS diagnostics, maintenance, backup, restore and new session")
        assert not health.timer.isActive()
        win.resize(760,570)
        capture("compact")
        assert win.health_button.isVisible() and win.readout.width() > 100
        win.resize(1130,740)
        win.web.setUrl(ui["QUrl"](owner.url + "models"))
        wait(lambda: js("!!document.querySelector('[data-host-resources]')"), "models")
        wait(lambda: js("document.querySelector('[data-mv-run]')?.value") == "r18_flame_s_42", "R18S historical curve")
        assert js("document.body.innerText.includes('火焰定位复测')")
        assert js("document.body.innerText.includes('专项复核')")
        assert js("document.documentElement.scrollWidth <= window.innerWidth")
        assert js("document.body.innerText.includes('57.70%')")
        capture("flame-evidence")
        js("var groups=document.querySelector('[data-focus-groups]');groups.open=true;groups.scrollIntoView()")
        assert js("groups.querySelectorAll('tbody tr').length") == 6
        assert js("document.documentElement.scrollWidth <= innerWidth")
        capture("flame-groups")
        js("groups.open=false")
        js("var paired=document.querySelector('[data-blue-pair]');paired.open=true;paired.scrollIntoView()")
        assert js("paired.querySelectorAll('tbody tr').length === 3 && paired.innerText.includes('13 / 54')")
        assert js("document.documentElement.scrollWidth <= innerWidth")
        capture("flame-paired")
        js("paired.open=false")
        js("var edges=document.querySelector('[data-flame-edges]');edges.open=true;edges.scrollIntoView()")
        assert js("edges.querySelectorAll('tbody tr').length === 5 && edges.innerText.includes('41.36%')")
        assert js("document.documentElement.scrollWidth <= innerWidth")
        capture("flame-edges")
        js("edges.open=false")
        js("var labels=document.querySelector('[data-flame-kitchen]');labels.open=true;labels.scrollIntoView()")
        assert js("labels.querySelectorAll('tbody tr').length === 6 && labels.innerText.includes('短边加权')")
        assert js("document.documentElement.scrollWidth <= innerWidth")
        capture("flame-kitchen")
        js("labels.open=false")
        js("var views=document.querySelector('[data-flame-views]');views.open=true;views.scrollIntoView()")
        assert js("views.querySelectorAll('tbody tr').length") == 14
        assert js("document.documentElement.scrollWidth <= innerWidth")
        capture("flame-views")
        js("views.open=false")
        js("var rings=document.querySelector('[data-ring-views]');rings.open=true;rings.scrollIntoView()")
        assert js("rings.querySelectorAll('tbody tr').length") == 13
        assert js("document.documentElement.scrollWidth <= innerWidth")
        capture("ring-views")
        js("rings.open=false")
        js("var ext=document.querySelector('[data-external-views]');ext.open=true;ext.scrollIntoView()")
        assert js("ext.querySelectorAll('tbody tr').length") == 9
        assert js("document.documentElement.scrollWidth <= innerWidth")
        capture("external-views")
        js("ext.open=false")
        assert js("document.querySelectorAll('[data-flame-curves] svg').length") == 17
        js("var chart=document.querySelector('[data-flame-curves]');chart.open=true;chart.scrollIntoView()")
        capture("flame-curves")
        assert js("chart.innerText.includes('Q · COCO 初始化对照 · 24 轮') && chart.innerText.includes('N · 同场景筛查后训练 · 24 轮')")
        js("chart.querySelector('tbody tr:last-child').scrollIntoView({block:'end'})")
        assert js("chart.innerText.includes('S · 同源变体限额训练 · 24 轮')")
        capture("flame-stage4")
        js("chart.open=false;window.scrollTo(0,0)")
        assert js("document.body.innerText.includes('R18S + R13 暖色复查 · 组合复测')")
        js("var runs=document.querySelector('[data-mv-run]');runs.value='r13';runs.dispatchEvent(new Event('change'))")
        assert js("document.querySelector('[data-mv-origin]').textContent.includes('插值')")
        assert js("document.querySelector('[data-mv-video]').textContent.includes('34/50')")
        js("var taskSelect=document.querySelector('[data-mv-task]');taskSelect.value='pot';taskSelect.dispatchEvent(new Event('change'))")
        assert js("document.querySelector('[data-mv-run]').value") == "pot_r15"
        js("var splitSelect=document.querySelector('[data-mv-split]');splitSelect.value='old_val';splitSelect.dispatchEvent(new Event('change'))")
        assert js("document.querySelector('[data-mv-kpis] strong').textContent") == "未测"
        target = target.parent if target.name == "desktop" else target
        primary = "未配置"
        if (target / "models/runs/r13v21_flame_balance/blend50.pt").is_file():
            available = installed_fusions(target)
            primary = "R18S" if (target / "models/runs/r18_flame_s_42/weights/best.pt").is_file() else "R13"
            if available:
                primary = FUSION_NAMES[available[0]]
                assert js("document.querySelectorAll('.inference-preset').length===3")
            assert js(f"document.body.innerText.includes('火焰 {primary}')")
            if {"em_tta", "quad_p"} <= set(available):
                original = owner.service.settings
                for choice in ("em_tta", "r19-u2-recover", "quad_p"):
                    expected = FLAME.get(choice, "@" + choice)
                    js(f"""document.querySelector('.inference-preset input[value="{choice}"]').form.requestSubmit()""")
                    wait(lambda: owner.service.settings["weights_path"] == expected and js(
                        f"""!!document.querySelector('.inference-preset[data-selected="true"]')
                         && !document.querySelector('.inference-preset input[value="{choice}"]')"""),
                         f"quick select {choice}")
                    assert all(owner.service.settings[k] == v for k, v in original.items() if k != "weights_path")
            assert js("document.body.innerText.includes('锅具 R15 · 0.35')")
            js("Array.from(document.querySelectorAll('summary')).find(n=>n.innerText.includes('降低阈值')).click()")
            assert js("document.body.innerText.includes('23.4%–59.3%')")
        assert js("document.documentElement.scrollWidth <= innerWidth")
        if js("!!document.querySelector('select[name=weights_path] option[value=r19-u2-stove]')"):
            for choice in ("r19-u2-stove", "r19-u2-recover", "r19-u2-dim", "auto"):
                js(f"""(() => {{
                    const input = document.querySelector('select[name=weights_path]');
                    document.documentElement.dataset.previousModelPage = '1';
                    input.value = '{choice}';
                    input.form.requestSubmit();
                }})()""")
                desired = choice.upper() if choice != "auto" else primary
                expected = "" if choice == "auto" else FLAME[choice]
                wait(lambda: owner.service.settings["weights_path"] == expected and js(
                    "document.readyState === 'complete' && !document.documentElement.dataset.previousModelPage && "
                    f"document.querySelector('.hero')?.innerText.includes('{desired}')"),
                    f"flame selection {choice}")
                assert owner.service.settings["weights_path"] == expected
        win.web.setUrl(ui["QUrl"](owner.url + "images"))
        wait(lambda: js("!!document.querySelector('[name=image_model] option[value=review]')"), "image review")
        assert js("document.querySelector('[name=image_model]').value") == "current"
        assert js("!!document.querySelector('[name=image_model] option[value=joint]')")
        assert js("!!document.querySelector('[name=image_model] option[value=triple]')")
        assert js("!!document.querySelector('[name=image_model] option[value=burner]')")
        assert js("!!document.querySelector('[name=image_model] option[value=equal_k]')")
        assert js("!!document.querySelector('[name=image_model] option[value=quad]')")
        assert js("!!document.querySelector('[name=image_model] option[value=overlap]')")
        assert js("!!document.querySelector('[name=image_model] option[value=quad_p]')")
        js("document.querySelector('[name=image_model]').value='quad_p'")
        assert js("document.documentElement.scrollWidth <= innerWidth")
        capture("image-review")
        win.web.setUrl(ui["QUrl"](owner.url))
        wait(lambda: js("!!document.querySelector('#recent-events')"), "overview")
        dialog = ui["SettingsDialog"](win)
        dialog.show()
        capture("settings", dialog)
        dialog.mode.setCurrentIndex(dialog.mode.findData("tray"))
        dialog.accept()
        assert win.prefs.close_mode() == "tray"
        if win.tray.isVisible():
            win.close()
            assert not win.isVisible()
            win.restore()
            assert win.isVisible()
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            win.switch.trigger()
            wait(lambda: win.command == "stop" and win.web.url().path() == "/monitor", "start")
            assert owner.service.status()["monitor"]["state"] == "running"
            capture("monitor")
            first = owner.service._runtimes["1"]
            owner.service.start_replay(analysis_id, compressed=True)
            win.web.setUrl(ui["QUrl"](owner.url + "defense"))
            wait(lambda: win.signed_in and js("document.querySelector('[data-replay-status]')?.textContent") == "视频分析中", "replay")
            wait(lambda: "分析 8/16/24 秒" in win.readout.toolTip(), "parallel status")
            assert "仿真压缩计时 8/16/24 秒" in win.readout.toolTip()
            assert "监测 60/120/240 秒" in win.readout.toolTip()
            assert win.command == "stop" and "停止监测" in win.switch.text()
            assert owner.service._runtimes["1"] is first and first.is_running()
            capture("parallel")
            from stove_guard.web.http import Response
            from unittest.mock import Mock
            router = owner.server.get_app().router
            state_route = router.match("GET", "/api/state")[0]
            frame_route = router.match("GET", "/api/frame/1")[0]
            trace = Mock(wraps=frame_route.handler)
            with patch.object(frame_route, "handler", trace):
                wait(lambda: trace.call_count >= 2, "preview streaming")
                with patch.object(state_route, "handler", return_value=Response.json({"error":"busy"},503)):
                    wait(lambda: win.sync_lost, "lost state during replay")
                    assert js("document.querySelector('.preview-shell').dataset.frameState==='stale'")
                    until = time.monotonic()+.2
                    wait(lambda: time.monotonic()>until, "pending frame settled")
                    count = trace.call_count
                    until = time.monotonic()+1.2
                    wait(lambda: time.monotonic()>until, "offline preview paused")
                    assert trace.call_count == count
                wait(lambda: not win.sync_lost and trace.call_count > count+1, "automatic replay recovery")
                assert owner.service._runtimes["1"] is first and first.is_running()
                print("PASS frame requests suspended during outage, automatic recovery without restarting")

            assert js("document.documentElement.scrollWidth <= innerWidth")
            win.switch.trigger()
            wait(lambda: win.command == "start", "stop")
            assert owner.service.status()["monitor"]["state"] == "stopped"
            assert owner.service.status()["monitor"]["replay_state"] == "running"
            assert "开始监测" in win.switch.text() and not first.is_running()
            owner.service.stop_replay()
            assert not owner.service.status()["cameras"]
        if win.tray.isVisible():
            from datetime import datetime, timezone
            win.hide()
            with patch.object(win.tray, "showMessage") as message:
                event = owner.storage.open_event(camera_id="1", source_kind="live",
                                                 started_at=datetime.now(timezone.utc).isoformat())
                win.poll()
                wait(lambda: message.called, "background alert")
                win.poll()
                wait(lambda: win.alert_job is None, "no duplicate")
                assert message.call_count == 1
                win.tray.messageClicked.emit()
                wait(lambda: win.web.url().path() == f"/events/{event}" and win.signed_in, "notification detail")
                assert win.isVisible()
        win.showMinimized()
        wait(lambda: win.isMinimized() or not win.isVisible(), "minimize")
        win.restore()
        wait(lambda: win.isVisible() and not win.isMinimized(), "restore")
        wait(lambda: win.signed_in and win.switch.isEnabled() and
             js("!!document.getElementById('record-info')") if win.tray.isVisible() else win.signed_in,
             "page ready before recovery")
        win.renderer_exited()
        wait(lambda: win.signed_in and win.web.url().path()=="/" and not win.retry.isVisible(), "renderer recovery")
        had_tray = win.tray.isVisible()
        win.quit_client()
        assert not win.isVisible() and not win.timer.isActive() and not win.tray.isVisible()
        print("PASS login/logout, roles, remember/forget, settings, tray available =", had_tray,
              "monitor start/stop, output =", out)
    finally:
        win.timer.stop()
        win.tray.hide()
        win.web.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        win.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        owner.close()
        assert not ui["existing_console"](port)


if __name__ == "__main__":
    run()
