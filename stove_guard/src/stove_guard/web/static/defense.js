/* Offline replay and polygon calibration. No external dependencies. */
(function () {
  "use strict";
  if (document.body.dataset.page !== "defense") return;
  var csrf = document.querySelector('meta[name="csrf"]').content;
  function set(selector,value) { var e = document.querySelector(selector); if (e) e.textContent = value; }
  document.querySelectorAll(".zone-editor").forEach(function (form) {
    var zones = JSON.parse(form.dataset.zones), kind = form.querySelector("[data-zone-kind]"), svg = form.querySelector("svg");
    function draw() {
      ["stove","work"].forEach(function (name) {
        form.querySelector('[data-zone-shape="'+name+'"]').setAttribute("points",zones[name].map(function (p) { return p[0]*1000+","+p[1]*1000; }).join(" "));
        form.querySelector('[name="zone_'+name+'"]').value = JSON.stringify(zones[name]);
      });
      var dots = form.querySelector("[data-zone-points]"); dots.replaceChildren();
      zones[kind.value].forEach(function (p,i) {
        var t = document.createElementNS("http://www.w3.org/2000/svg","text"); t.setAttribute("x",p[0]*1000); t.setAttribute("y",Math.max(28,p[1]*1000)); t.textContent = i+1; dots.appendChild(t);
      });
      form.querySelector("[data-zone-status]").textContent = "灶台区 " + zones.stove.length + " 点，作业区 " + zones.work.length + " 点。每区至少 3 点，按轮廓顺序选点，避免交叉。";
    }
    function add(x,y) {
      if (Number.isFinite(x) && Number.isFinite(y) && x>=0 && x<=1 && y>=0 && y<=1 && zones[kind.value].length<24) zones[kind.value].push([Math.round(x*10000)/10000,Math.round(y*10000)/10000]);
      draw();
    }
    svg.addEventListener("click",function (e) { var r=svg.getBoundingClientRect(); add((e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height); });
    kind.addEventListener("change",draw);
    form.querySelector("[data-zone-undo]").addEventListener("click",function () { zones[kind.value].pop(); draw(); });
    form.querySelector("[data-zone-clear]").addEventListener("click",function () { zones[kind.value]=[]; draw(); });
    form.querySelector("[data-zone-add]").addEventListener("click",function () { add(Number(form.querySelector("[data-zone-x]").value),Number(form.querySelector("[data-zone-y]").value)); });
    form.querySelector("[data-zone-preview]").addEventListener("click",function () {
      var img=form.querySelector("img"), second=Number(form.querySelector("[data-zone-time]").value);
      if (!Number.isFinite(second) || second<0 || second>1800) return;
      img.src=img.dataset.cover+"?t="+encodeURIComponent(second);
    });
    form.querySelector("img").addEventListener("error",function () { form.querySelector("[data-zone-status]").textContent="参考帧读取失败，请选择有效视频位置。区域未被修改。"; });
    draw();
  });
  var current, metas = {}, pause = document.querySelector("[data-replay-pause]"), speed = document.querySelector("[data-replay-speed]"), seek = document.querySelector("[data-replay-seek]");
  if (seek) seek.addEventListener("input",function () { set("[data-seek-label]",Number(seek.value).toFixed(1)+" 秒"); });
  async function control(action,value) {
    if (pause.disabled) return;
    pause.disabled=true; speed.disabled=true;
    try {
      var data = new URLSearchParams({csrf:csrf,action:action,speed:String(value || 1)});
      var response=await fetch("/defense/control",{method:"POST",credentials:"same-origin",headers:{"Content-Type":"application/x-www-form-urlencoded"},body:data});
      var result=await response.json(); if (!response.ok) throw Error(result.error || "操作失败");
      if (action === "pause" || action === "resume") { current.playback_paused=action === "pause"; pause.textContent=current.playback_paused ? "继续检测与计时" : "暂停检测与计时"; }
      set("[data-replay-control-status]","");
    } catch (e) { set("[data-replay-control-status]",e.message); }
    finally { pause.disabled=false; speed.disabled=false; }
  }
  if (pause) pause.addEventListener("click",function () { control(current && current.playback_paused ? "resume" : "pause"); });
  if (speed) speed.addEventListener("change",function () { control("speed",Number(speed.value)); });
  function focusMode(on) {
    document.body.dataset.defenseFocus = on ? "on" : "off";
    var button=document.querySelector("[data-replay-immersive]");
    if (button) { button.setAttribute("aria-pressed",String(on)); button.textContent=on ? "退出全屏演示" : "全屏演示"; }
  }
  document.addEventListener("click",function (event) {
    var button=event.target.closest("[data-replay-immersive]"); if (!button) return;
    focusMode(document.body.dataset.defenseFocus !== "on");
  });
  document.addEventListener("keydown",function (event) {
    if (event.key !== "Escape" || document.body.dataset.defenseFocus !== "on") return;
    if (document.querySelector(".camera-card.is-expanded")) return;
    focusMode(false);
  });
  document.addEventListener("stove:replay-state",function (event) {
    var data=event.detail, monitor=data.monitor || {}, camera=(data.cameras || []).find(function (c) { return String(c.camera_id)===String(monitor.camera_id); });
    var panel=document.querySelector("[data-replay-tools]"), view=panel.querySelector("[data-replay-view]");
    var idle=document.querySelector("[data-replay-idle]");
    var ended=!!(camera && camera.playback_ended);
    // A finished replay keeps the paused console on screen; only a page that
    // never showed a frame falls back to the theatre cover.
    var idleMode=!camera || (ended && !view.querySelector(".preview-shell"));
    if (idle) idle.hidden=!idleMode;
    panel.hidden=!camera || idleMode;
    if (!camera) return; current=camera;
    // While the source runs, source_meta carries the live clock; after it ends
    // the server only reports the source descriptor, so remember the last
    // clock-bearing meta to keep the final report honest.
    var meta=camera.source_meta || {}, metaKey=String(camera.camera_id);
    if (Number.isFinite(Number(meta.virtual_t)) || Number.isFinite(Number(meta.position_seconds))) metas[metaKey]=meta; else meta=metas[metaKey] || meta;
    var summary=camera.replay_summary || {}, file=meta.source === "file";
    var position=Number(meta.position_seconds || meta.virtual_t || 0), duration=Number(meta.duration_seconds || meta.timeline_end || 0);
    var p=panel.querySelector("[data-replay-progress]"); p.value=ended ? 100 : duration>0 ? Math.min(100,position/duration*100) : 0;
    var ticks=panel.querySelector("[data-replay-ticks]");
    if (ticks) {
      var limits=data.replay_thresholds || {};
      ticks.hidden=!duration;
      [["notice",limits.notice_seconds],["warning",limits.warning_seconds],["emergency",limits.emergency_seconds]].forEach(function (item) {
        var mark=ticks.querySelector('[data-tick="'+item[0]+'"]'); if (!mark) return;
        var at=Number(item[1]);
        if (!duration || !Number.isFinite(at) || at<=0 || at>duration) { mark.hidden=true; return; }
        mark.hidden=false; mark.style.left=(at/duration*100).toFixed(2)+"%";
        mark.title="第 "+at+" 秒 · "+item[0];
      });
    }
    view.hidden=ended && !view.querySelector(".preview-shell");
    var stages=panel.querySelector(".replay-milestones");
    stages.hidden=!duration;
    stages.querySelectorAll("[data-stage]").forEach(function (step) {
      var at=(summary.milestones || {})[step.dataset.stage];
      var label=Number.isFinite(at) ? "第 "+at.toFixed(1)+" 秒" : "未触发";
      var node=step.querySelector("strong");
      if (node.textContent!==label) node.textContent=label;
      step.classList.toggle("reached",Number.isFinite(at));
    });
    var stop=panel.querySelector('form[action="/defense/stop"] button');
    if (stop) stop.textContent=ended ? "返回演示首页" : "停止回放";
    if (ended) position=duration;
    set("[data-replay-position]",!meta.source ? "上次回放已结束 · 从头演示请点击「开始演示」" : (ended ? "已结束" : camera.playback_paused ? "已暂停" : "回放中")+" · "+position.toFixed(1)+" / "+duration.toFixed(1)+" 秒 · "+(file ? Number(meta.speed || 1)+" 倍 · 视频时间" : "SIM 脚本"));
    panel.querySelector("[data-frame-detections]").hidden=false;
    var labels={flame:"火焰",person:"人体",cookware:"锅具"}, boxes=camera.boxes || [];
    set("[data-frame-detections]",(camera.simulated ? "脚本框" : "最近有效处理帧")+" · "+boxes.length+" 个目标"+(boxes.length ? " · "+boxes.slice(0,16).map(function (b) { return (labels[b.label] || b.label)+" "+Number(b.confidence).toFixed(2); }).join("，") : " · 无目标不表示安全"));
    set("[data-replay-summary]",(summary.simulated ? "模拟流程汇总" : "本分析段汇总")+" · 处理 "+(summary.processed_frames || 0)+" 帧，有效 "+(summary.valid_frames || 0)+" 帧，检出火焰 "+(summary.flame_frames || 0)+" 帧、人体 "+(summary.person_frames || 0)+" 帧、锅具 "+(summary.pot_frames || 0)+" 帧，最长连续离人 "+Number(summary.max_away_seconds || 0).toFixed(1)+" 秒");
    if (pause) { pause.parentElement.hidden=!file || ended; pause.hidden=!file; pause.disabled=ended; pause.textContent=camera.playback_paused ? "继续检测与计时" : "暂停检测与计时"; }
    if (speed) { speed.parentElement.hidden=!file; speed.disabled=ended; if (document.activeElement!==speed) speed.value=Number(meta.speed)===0.5 ? ".5" : String(meta.speed || 1); }
    var seekForm=document.querySelector("[data-seek-form]");
    if (seekForm) { seekForm.closest("details").hidden=!file; seekForm.hidden=!file; seek.max=String(Math.max(0,duration-.1)); }
    panel.querySelector("[data-replay-ended]").hidden=!ended;
    var links=panel.querySelector("[data-replay-events]"), ids=summary.event_ids || [], signature=ids.join(",");
    if (links.dataset.ids!==signature) { links.dataset.ids=signature; links.replaceChildren(); ids.forEach(function (id) { var a=document.createElement("a"); a.className="btn btn-secondary"; a.href="/events/"+encodeURIComponent(id); a.textContent="查看本段事件 #"+id; links.appendChild(a); }); }
    if (ended && !ids.length) links.textContent="本段没有产生预警事件。";
  });
})();
