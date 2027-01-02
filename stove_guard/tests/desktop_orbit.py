"""Run with a visible Qt window: python tests/desktop_orbit.py desktop [screenshot.png]."""
import json
import math
import os
from pathlib import Path
import runpy
import socket
import sys
import tempfile
import time


def main(target, root):
    os.environ["LOCALAPPDATA"] = str(root)
    ui = runpy.run_path(str(target / "desktop.pyw"), run_name="test_desktop")
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication
    from stove_guard.storage import Storage
    from stove_guard.auth import AuthService

    app = QApplication([sys.argv[0]])
    app.setQuitOnLastWindowClosed(False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    db = Storage(root / "outputs/stove_guard.db")
    AuthService(db).create_user(username="admin", password="TestOnly12345", role="admin",
                                must_change_password=False)
    db.close()
    owner = ui["Console"]()
    assert owner.open(root, port) and owner.storage
    win = ui["Window"](owner, port)
    win.resize(1280, 840)
    win.showNormal()

    def pump(seconds):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            app.processEvents()
            time.sleep(.001)

    def wait(fn, label):
        end = time.monotonic() + 30
        while not fn():
            if time.monotonic() > end:
                raise AssertionError((label, win.web.url().path(), win.readout.text()))
            pump(.025)

    def js(script):
        result = []
        win.web.page().runJavaScript(script, result.append)
        wait(lambda: result, "JS")
        return result[0]

    def fullscreen():
        x, y = json.loads(js("""JSON.stringify((r=>[r.left+r.width/2,r.top+r.height/2])
                               ($lab('full').getBoundingClientRect()))"""))
        proxy = win.web.focusProxy()
        pos = QPointF(x,y)
        for kind in (QEvent.MouseButtonPress, QEvent.MouseButtonRelease):
            buttons = Qt.LeftButton if kind == QEvent.MouseButtonPress else Qt.NoButton
            app.sendEvent(proxy, QMouseEvent(kind, pos, proxy.mapToGlobal(pos),
                          Qt.LeftButton, buttons, Qt.NoModifier))
        pump(.65)

    def drag(mode, slow=False):
        x, y = json.loads(js("""JSON.stringify((r=>[r.left+r.width*.48,r.top+r.height*.42])
                               (c.getBoundingClientRect()))"""))
        proxy = win.web.focusProxy()
        left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton

        def mouse(kind, dx=0, dy=0):
            pos = QPointF(round(x+dx), round(y+dy))
            app.sendEvent(proxy, QMouseEvent(kind, pos, proxy.mapToGlobal(pos),
                          none if kind == QEvent.MouseMove else left,
                          none if kind == QEvent.MouseButtonRelease else left, Qt.NoModifier))

        js("rest=[c.width,c.height];times=[];angles=[];sizes=new Set();tasks=[];pointer=[];shadows=0;recording=true")
        mouse(QEvent.MouseButtonPress)
        start = time.monotonic()
        while (t := time.monotonic()-start) < 4:
            if slow:
                mouse(QEvent.MouseMove, t*24, 0)
            else:
                mouse(QEvent.MouseMove, 114*math.sin(t*math.pi), 30*math.sin(t*math.pi*2))
            pump(.007)
        mouse(QEvent.MouseButtonRelease)
        data = json.loads(js("""recording=false;JSON.stringify({times,angles,pointer,shadows,
                            sizes:[...sizes],tasks})"""))
        times = data.pop("times")
        intervals = sorted(b-a for a, b in zip(times, times[1:]))
        angles = data.pop("angles")
        pointer = data.pop("pointer")
        if slow:
            assert 92 <= max(pointer)-min(pointer) <= 99, pointer[:40]
        assert max(angles)-min(angles)>.1, data
        steps = [math.degrees(b-a) for a,b in zip(angles,angles[1:])]
        if slow:
            data["degrees"] = round(math.degrees(max(angles)-min(angles)),2)
            data["step_p95"] = round(sorted(map(abs, steps))[int(.95*len(steps))],3)
        print(mode, dict(data, frames=len(times), fps=round(len(times)/4, 1),
                         p95=round(intervals[math.ceil(.95*len(intervals))-1], 1),
                         over33=sum(v>33.5 for v in intervals), over50=sum(v>50 for v in intervals),
                         worst=round(intervals[-1], 1)), flush=True)
        pump(.6)
        assert js("c.width===rest[0] && c.height===rest[1] && !gl.isContextLost()")
        if mode not in ("playing", "GPU playback + orbit"):
            js("times=[];recording=true")
            pump(.25)
            assert js("recording=false;times.length===0"), "still drawing after settling"

    try:
        wait(lambda: js("!!document.querySelector('[data-login]')"), "login")
        js("""(() => {const f=document.querySelector('[data-login]');
            f.elements.username.value='admin';f.elements.password.value='TestOnly12345';
            f.requestSubmit()})()""")
        wait(lambda: win.signed_in, "signed in")
        win.web.setUrl(ui["QUrl"](owner.url + "simulation"))
        wait(lambda: js("document.querySelector('#lab-loading')?.hidden"), "kitchen")
        pump(1)
        print(js("""
            var $lab=id=>document.getElementById('lab-'+id), c=$lab('canvas'), gl=c.getContext('webgl2'),
                rest=[c.width,c.height], ext=gl.getExtension('WEBGL_debug_renderer_info'),
                recording=false,times,angles,sizes,tasks,pointer,shadows,hooked=false;
            c.addEventListener('pointermove',e=>{if(recording && e.buttons)pointer.push(e.clientX)});
            new PerformanceObserver(list=>{if(recording)tasks.push(...list.getEntries().map(e=>e.duration))})
                .observe({type:'longtask'});
            import(location.origin+'/static/lab/three.js').then(({Scene})=>{
              const original=Scene.prototype.onBeforeRender;
              Scene.prototype.onBeforeRender=function(renderer,scene,camera,...rest){
                if(recording && camera.isPerspectiveCamera){
                  if(renderer.shadowMap.needsUpdate) shadows++;
                  times.push(performance.now()); sizes.add(c.width+'x'+c.height);
                  angles.push(Math.atan2(camera.matrixWorld.elements[8],camera.matrixWorld.elements[10]));
                }
                return original.call(this,renderer,scene,camera,...rest)
              };
              hooked=true;
            }).catch(err=>hooked=String(err));
            JSON.stringify({gpu:ext && gl.getParameter(ext.UNMASKED_RENDERER_WEBGL),rest,
               dpr:devicePixelRatio, viewport:[innerWidth,innerHeight],msaa:gl.getParameter(gl.SAMPLES)})
        """), flush=True)
        wait(lambda: js("hooked"), "render probe")
        assert js("hooked") is True, js("hooked")
        if os.environ.get("SG_BENCH_VIDEO"):
            # Only a local file explicitly passed by the operator. No production database.
            from stove_guard.state_machine import Thresholds
            clip = Path(os.environ["SG_BENCH_VIDEO"]).resolve(strict=True)
            zones = json.loads(os.environ.get("SG_BENCH_ZONES", "{}"))
            key = owner.storage.add_camera(name="本地回放", source="fileonce:"+str(clip), **zones)
            owner.storage.update_camera(key, enabled=False)
            owner.service.select_models({"device":"0", "weights_path":"@em_tta"})
            owner.service.start_replay(key, compressed=True, thresholds=Thresholds(2,5,8))
            runtime = owner.service._runtimes[str(key)]
            wait(lambda: runtime.frames >= 3, "YOLO playback")
            before = runtime.frames
            js("$lab('voice').checked=false;$lab('play').click()")
            drag("GPU playback + orbit")
            assert runtime.frames > before and runtime.latest["state"] != "fault", runtime.error
            print("Concurrent frames", runtime.frames-before)
            for route in ("images","models","events","monitor","defense","simulation","defense"):
                win.web.setUrl(ui["QUrl"](owner.url+route))
                wait(lambda: js(f"location.pathname==='/{route}' && document.readyState==='complete'"), route)
                pump(.2)
            if os.environ.get("SG_CHECK_CONTROLS"):
                wait(lambda: js("document.querySelector('[data-replay-status]')?.textContent==='视频分析中'"), "controls ready")
                js("document.querySelector('[data-replay-pause]').click()")
                wait(lambda: runtime.latest.get("playback_paused") and
                     js("document.querySelector('[data-replay-status]').textContent==='视频已暂停'"), "paused")
                paused = runtime.frames
                pump(.6)
                assert runtime.frames == paused
                for choice in (".5", "1"):
                    js(f"var sp=document.querySelector('[data-replay-speed]');sp.value='{choice}';sp.dispatchEvent(new Event('change'))")
                    wait(lambda: runtime.latest["source_meta"].get("speed")==float(choice)
                         and js("!document.querySelector('[data-replay-speed]').disabled"), "playback speed")
                js("document.querySelector('[data-replay-pause]').click()")
                wait(lambda: runtime.frames>paused and not runtime.latest.get("playback_paused"), "resumed")
                print("PASS pause, no frame advance, speed control and resume")
            wait(lambda: runtime.latest.get("playback_ended"), "playback end")
            events = owner.storage.list_events(source_kind="video")
            print("Analyzed",runtime.frames,"frames, events",len(events))
            assert events and runtime.replay_summary["valid_frames"] > 0
            ident = events[0]["id"]
            actions = owner.storage.event_actions(ident)
            notes = [a["detail"] for a in actions if a["action"]=="decision"]
            assert notes and "阈值" in notes[0]
            print("Evidence", notes)
            win.web.setUrl(ui["QUrl"](owner.url+f"events/{ident}"))
            wait(lambda: js("!!document.querySelector('.decision-note')"), "historical evidence")
            shots = [json.loads(a["detail"])["stage"] for a in actions if a["action"]=="keyframe"]
            print("Keyframes", shots)
            assert shots and js("document.querySelectorAll('[data-shot]').length") == len(shots)
            for stage in shots:
                js(f"document.querySelector('[data-shot={stage}]').click()")
                wait(lambda: js(f"document.querySelector('#event-snapshot').src.endsWith('stage={stage}') && "
                                "document.querySelector('#event-snapshot').naturalWidth>0"), stage)
            js("document.querySelector('[data-enlarge]').click()")
            wait(lambda: js("!!document.querySelector('dialog.image-viewer[open]')"), "enlarge")
            js("document.querySelector('dialog.image-viewer').close()")
            wait(lambda: js("document.activeElement.matches('[data-enlarge]')"), "focus restored")
            js("document.querySelector('.ack-form').requestSubmit()")
            wait(lambda: js("!document.querySelector('.ack-form')"), "confirm event")
            assert js(f"document.querySelector('[data-shot={shots[-1]}]').getAttribute('aria-pressed')==='true'")
            js("document.querySelector('#record-frames').scrollIntoView()")
            pump(.6)
            if len(sys.argv)>2:
                assert win.grab().save(sys.argv[2])
                win.resize(720, 850)
                pump(.5)
                assert js("document.documentElement.scrollWidth <= innerWidth")
                assert win.grab().save(str(Path(sys.argv[2]).with_name("narrow-record.png")))
                win.resize(1280, 820)
                win.web.setUrl(ui["QUrl"](owner.url + "stats?source=video"))
                wait(lambda: js("document.querySelectorAll('.hour-slot').length===24"), "hourly")
                js("document.querySelector('.hour-grid').scrollIntoView({block:'center'})")
                pump(.5)
                assert js("document.documentElement.scrollWidth <= innerWidth")
                assert win.grab().save(str(Path(sys.argv[2]).with_name("hourly.png")))
            owner.service.stop_replay()
            assert not runtime.is_running()
            print("PASS GPU, orbit, navigation, playback, evidence and stop")
            return
        drag("slow", True)
        js("$lab('home').click()")
        pump(.75)
        drag("paused")
        js("$lab('home').click();$lab('voice').checked=false")
        pump(.75)
        js("$lab('play').click()")
        pump(3.7)
        js("$lab('play').click()")
        pump(.35)
        drag("mid-stride pause")
        js("$lab('home').click()")
        pump(.75)
        js("$lab('play').click()")
        drag("playing")
        js("$lab('play').click();$lab('reset').click()")
        pump(.9)
        if len(sys.argv)>2:
            assert win.grab().save(sys.argv[2])
        fullscreen()
        assert js("!!document.fullscreenElement") and win.isFullScreen()
        drag("full")
        fullscreen()
        assert js("!document.fullscreenElement") and not win.isFullScreen()
        for view in ("close","above","wide","free"):
            js(f"""document.querySelector('[data-view="{view}"]').click()""")
            pump(.65)
            assert js(f"""document.querySelector('[data-view="{view}"]').ariaPressed==='true'""")
        js("$lab('in').click();$lab('tags').click()")
        pump(.4)
        assert js("$lab('pan').hidden && $lab('burner').hidden")
        js("$lab('out').click();$lab('tags').click()")
        pump(.4)
        assert js("!$lab('pan').hidden && !$lab('burner').hidden && !gl.isContextLost()")
        js("document.body.dataset.motion='off';$lab('home').click()")
        pump(.5)
        drag("reduced", True)
        print("PASS orbit, playback, views, zoom, labels")
    finally:
        win.timer.stop()
        win.tray.hide()
        win.web.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        win.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        owner.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="sg-orbit-", ignore_cleanup_errors=True) as temp:
        main(Path(sys.argv[1]).resolve(), Path(temp))
