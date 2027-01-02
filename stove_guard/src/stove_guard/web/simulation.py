"""Three-dimensional simulation page, local rule computation and optional archival."""
import json
from pathlib import Path
import re
from threading import Lock

from ..simulation import SCRIPT, archive, schedule
from . import html as H
from .pages import register_page
from .http import HTTPError, Response


def register_simulation(router, site, render):
    recent = {}
    guard = Lock()

    def page(req):
        config = json.dumps(dict(script=SCRIPT, plan=schedule(SCRIPT),
                                 volume=site.service.settings.get("sound_volume", 60)))
        save = '<button id="lab-save" disabled>保存仿真记录</button>' if req.is_admin else ""
        body = f"""
<section id="lab" data-model="{H.asset('lab/kitchen.glb')}" aria-label="三维厨房仿真">
<header class="lab-head">
  <h1>三维仿真</h1><span class="lab-place">家庭厨房</span>
  <select id="lab-mode" aria-label="选择仿真模式"><option value="auto">离人用火</option><option value="manual">自主操作</option></select>
  <div class="lab-tools">
    <button id="lab-help" data-icon="book">操作说明</button>
    <button id="lab-reset" data-icon="reset" class="lab-primary">重置场景</button>
  </div>
</header>
<div class="lab-grid">
  <section class="lab-stage">
    <div id="lab-world">
      <canvas id="lab-canvas" tabindex="0" aria-label="三维灶台。方向键旋转，加减号缩放，Home 复位"></canvas>
      <div class="lab-views" role="group" aria-label="场景视角">
        <button data-view="free" aria-pressed="true" data-icon="cube">自由视角</button>
        <button data-view="close" aria-pressed="false">灶眼特写</button>
        <button data-view="above" aria-pressed="false">俯视</button>
        <button data-view="wide" aria-pressed="false">全景</button>
      </div>
      <button id="lab-full" data-icon="full" title="全屏或退出" aria-label="全屏或退出"></button>
      <svg id="lab-lines" aria-hidden="true"><path/><path/><circle r="5"/><circle r="5"/></svg>
      <button class="lab-tag" id="lab-pan" data-icon="pot" title="切换锅具在位状态" hidden>锅具在位</button>
      <button class="lab-tag" id="lab-burner" data-icon="fire" title="切换火力" hidden><span>火焰 · 中火</span></button>
      <div class="lab-zoom">
        <button data-icon="plus" id="lab-in" aria-label="放大" title="放大"></button>
        <button data-icon="minus" id="lab-out" aria-label="缩小" title="缩小"></button>
        <button data-icon="target" id="lab-home" aria-label="恢复当前视角" title="恢复当前视角"></button>
      </div>
      <div class="lab-overlay"><span data-icon="mouse">拖动旋转 · 滚轮缩放</span>
        <label>显示标注<input type="checkbox" id="lab-tags" role="switch" checked></label></div>
      <div id="lab-loading" role="status">正在加载本地三维厨房…</div>
    </div>
    <div class="lab-transport">
      <button id="lab-play" class="lab-primary" aria-label="开始仿真" title="开始仿真" disabled data-icon="play"></button>
      <div class="lab-time"><strong id="lab-time">00:00</strong> / 00:51</div>
      <div class="lab-track"><input id="lab-seek" aria-label="仿真进度" type="range" min="0" max="51" step="0.125" value="0">
      <div id="lab-marks"></div></div>
      <select id="lab-speed" aria-label="播放倍速"><option value=".5">0.5×</option><option value="1" selected>1.0×</option>
        <option value="2">2.0×</option><option value="4">4.0×</option></select>
    </div>
  </section>
  <aside class="lab-side">
    <section class="lab-risk" data-level="none">
      <div class="lab-title"><h2 data-icon="clock">离人计时</h2><span id="lab-level" role="status">人员在场</span></div>
      <div class="lab-progress">
        <div class="lab-ring"><div><strong id="lab-elapsed">00:00</strong><span id="lab-caption">未离人</span></div></div>
        <ol id="lab-limits"></ol>
      </div>
      <p class="lab-prompt" data-icon="bell"><span id="lab-message">点击播放，观察离人用火过程</span></p>
    </section>
    <section class="lab-controls">
      <div class="lab-title"><h2 data-icon="sliders">场景控制</h2><span id="lab-state">待启动</span></div>
      <div class="lab-choices">
        <div><span data-icon="fire">火力</span><div data-field="heat" role="group" aria-label="火力"></div></div>
        <div><span data-icon="pot">锅具</span><div data-field="pan" role="group" aria-label="锅具"></div></div>
        <div><span data-icon="person">人员</span><div data-field="person" role="group" aria-label="人员"></div></div>
      </div>
      <label class="lab-voice"><span data-icon="sound">语音播报</span><input id="lab-voice" type="checkbox" role="switch" checked></label>
      <button id="lab-ack" data-icon="check" disabled>已查看并确认</button>
    </section>
  </aside>
</div>
<div class="lab-notes">
  <span id="lab-notice" role="status">仿真数据 · 按场景状态触发预警，不参与实时摄像头统计。</span>
  {save}<a id="lab-history" href="/events?source=demo">仿真记录</a>
</div>
<dialog id="lab-guide" aria-labelledby="lab-guide-title"><h2 id="lab-guide-title">三维仿真操作说明</h2>
<p>点击播放，人物在第 3 秒离开，灶台在第 45 秒关火。离人有火持续 8、16、24 秒时分别触发轻提示、警示、紧急预警。</p>
<p>拖动视角，滚轮或双指缩放。也可用方向键旋转，Home 键复位。点画面标注或右侧控制，会转为自主操作，从当前时刻接管后续场景。</p>
<p>锅具只提供情境信息。关火或人员返回会解除本段预警，确认只静默本次离人。拖动进度可复看，后台自动暂停。</p>
<p>此页使用脚本和交互输入，不执行 YOLO 检测，不操作实际设备。语音仅在本页播放。管理员可保存已触发的预警，记录时间为保存时刻，仿真时间见处置时间线。</p>
<button class="lab-primary" id="lab-close">知道了</button></dialog>
<script type="application/json" id="lab-config">{config}</script>
<script type="module" src="{H.asset('lab/app.js')}"></script>
</section>"""
        return render(req, "simulation", "三维仿真", body,
                      extra_head=f'<link rel="stylesheet" href="{H.asset("lab/style.css")}">')

    def voice(req, level):
        path = Path(__file__).resolve().parents[1] / "voice_assets" / f"demo_{level}.wav"
        if not path.is_file():
            raise HTTPError(404, "本地语音素材缺失")
        return Response.file(path.read_bytes(), "audio/wav")

    def plan(req):
        try:
            return schedule(req.form.get("changes"))
        except ValueError as exc:
            raise HTTPError(400, str(exc)) from exc

    def save(req):
        key = req.param("run")
        if not re.fullmatch(r"[a-f0-9-]{32,36}", key):
            raise HTTPError(400, "场景编号无效")
        until = req.form.get("until")
        username = req.user["username"]
        try:
            compiled = schedule(req.form.get("changes"), until)
            with guard:
                token = (username, key)
                if token not in recent:
                    recent[token] = archive(site.storage, compiled, until, req.form.get("acks", []), username)
                    if len(recent) > 256:
                        del recent[next(iter(recent))]
                return {"ids": recent[token]}
        except ValueError as exc:
            raise HTTPError(400, str(exc)) from exc

    register_page(router, "simulation", page)
    router.add("GET", r"/api/simulation/voice/(?P<level>notice|warning|emergency)", voice)
    router.add("POST", "/api/simulation/plan", plan)
    router.add("POST", "/api/simulation/save", save, admin=True)
