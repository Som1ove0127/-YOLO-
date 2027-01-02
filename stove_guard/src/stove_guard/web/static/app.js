/* StoveGuard · local enhancement for the server-rendered console. No dependencies. */
(function () {
  "use strict";
  var body = document.body;
  var bar = document.querySelector(".topbar");
  if (bar && window.ResizeObserver) {
    new ResizeObserver(function () {
      body.style.setProperty("--topbar-height",bar.offsetHeight + "px");
    }).observe(bar);
  }
  var csrf = (document.querySelector('meta[name="csrf"]') || {}).content || "";
  var baseTitle = document.title;
  var RANK = { none: 0, notice: 1, warning: 2, emergency: 3 };
  var LABEL = { none: "无", notice: "轻提示", warning: "警示", emergency: "紧急" };
  var STATE = { init: "初始化", monitoring: "正常监测", away_timer: "离人计时", risk_alert: "风险提醒", fault: "监测不可用" };
  var TONE = { init: "muted", monitoring: "ok", away_timer: "warn", risk_alert: "danger", fault: "fault" };
  var reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
  var controllers = new Set(), frames = new Map(), numbers = new Map(), cameraNames = new Map();
  var seen = readJSON("sg-seen", sessionStorage), acknowledged = readJSON("sg-acknowledged", sessionStorage);
  var latestData = null, pollTimer = 0, lastPartialAt = 0, recentSignature = "", partialBusy = false;
  var hasInitialState = false;
  var stateRequest = false, disposed = false, expired = false;
  var failures = 0, lastSync = "", retry = document.getElementById("sync-retry");

  function readJSON(key, storage) { try { return JSON.parse(storage.getItem(key) || "{}") || {}; } catch (_) { return {}; } }
  function store(key, value, storage) { try { storage.setItem(key, value); } catch (_) { /* Storage is optional. */ } }
  function motionOK() { return !reduced.matches && body.dataset.motion !== "off"; }
  function node(tag, className, value) {
    var result = document.createElement(tag);
    if (className) result.className = className;
    if (value !== undefined) result.textContent = value;
    return result;
  }
  function text(element, value, animate) {
    if (!element || element.textContent === String(value)) return;
    element.textContent = value;
    if (animate && motionOK()) {
      element.classList.remove("text-arrived");
      requestAnimationFrame(function () { element.classList.add("text-arrived"); });
    }
  }
  function announce(value) { text(document.getElementById("status-announcer"), value); }
  function seconds(value) {
    var n = Math.max(0, Number(value) || 0);
    if (n < 60) return Math.round(n) + " 秒";
    if (n < 3600) return Math.floor(n / 60) + " 分 " + String(Math.floor(n % 60)).padStart(2, "0") + " 秒";
    return Math.floor(n / 3600) + " 时 " + String(Math.floor(n % 3600 / 60)).padStart(2, "0") + " 分";
  }
  // SVG paths are fixed local assets. API text is always assigned via textContent.
  function icon(tone) {
    var svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    Object.entries({ viewBox:"0 0 20 20", class:"icon", fill:"none", stroke:"currentColor", "stroke-width":"1.7", "stroke-linecap":"round", "stroke-linejoin":"round", "aria-hidden":"true" }).forEach(function (pair) { svg.setAttribute(pair[0], pair[1]); });
    var path = document.createElementNS(svg.namespaceURI, "path");
    path.setAttribute("d", {
      ok:"m5 10 3 3 7-7", warn:"m10 3 8 14H2ZM10 8v3m0 3h.01",
      danger:"M6 2h8l4 4v8l-4 4H6l-4-4V6ZM10 6v5m0 3h.01",
      fault:"m5 3 12 14M3 9a7 7 0 0 0 8 8m6-6a7 7 0 0 0-8-8",
      muted:"M10 2a8 8 0 1 0 0 16 8 8 0 0 0 0-16M7 7v6m6-6v6"
    }[tone] || "M10 2a8 8 0 1 0 0 16 8 8 0 0 0 0-16M10 9v5m0-8h.01");
    svg.appendChild(path); return svg;
  }
  function pill(host, label, tone) {
    if (!host) return;
    var old = host.querySelector(".pill:not(.pill-echo)");
    if (old && old.textContent === label && old.classList.contains("pill-" + tone)) return;
    var fresh = node("span", "pill pill-" + tone); fresh.append(icon(tone), node("span", "", label));
    host.replaceChildren(fresh);
    if (old && motionOK() && host.getClientRects().length) {
      old.classList.add("pill-echo"); old.setAttribute("aria-hidden", "true"); fresh.appendChild(old);
      old.addEventListener("animationend", function () { old.remove(); }, { once:true });
    }
  }
  function finishNumbers() {
    numbers.forEach(function (entry, el) { cancelAnimationFrame(entry.raf); el.textContent = entry.final; }); numbers.clear();
  }
  function loginOptions(form) {
    var user = form.elements.username, password = form.elements.password;
    var remember = form.querySelector("[data-remember]"), reveal = form.querySelector("[data-reveal]");
    var key = "sg-login-name";
    form.querySelector(".login-options").hidden = false;
    function mask() { password.type = "password"; reveal.checked = false; }
    mask();
    reveal.addEventListener("change", function () { password.type = reveal.checked ? "text" : "password"; });
    window.addEventListener("pagehide", mask);
    document.addEventListener("visibilitychange", function () { if (document.hidden) mask(); });
    try {
      var saved = localStorage.getItem(key);
      if (saved && !user.value) user.value = saved;
      remember.checked = !!saved && saved === user.value;
    } catch (_) { remember.parentElement.hidden = true; }
    function forget() { try { localStorage.removeItem(key); } catch (_) {} }
    remember.addEventListener("change", function () { if (!remember.checked) forget(); });
    form.addEventListener("submit", function () {
      mask();
      if (remember.checked) {
        try { localStorage.setItem(key, user.value.trim()); } catch (_) {}
      } else forget();
    });
  }
  var login = document.querySelector("form[data-login]");
  if (login) {
    loginOptions(login);
    // Event IDs can be reused after restoring an earlier database.
    store("sg-seen",{},sessionStorage);
    store("sg-acknowledged",{},sessionStorage);
  }

  function preferences() {
    var off = body.dataset.motion === "off", dark = body.dataset.theme === "dark", wall = body.dataset.wall === "on";
    document.querySelectorAll('[data-pref="motion"]').forEach(function (el) { el.checked = off; });
    document.querySelectorAll('[data-pref="theme"]').forEach(function (el) { el.checked = dark; });
    document.querySelectorAll('[data-pref="wall"]').forEach(function (el) { el.checked = wall; });
    document.querySelectorAll("[data-theme-toggle]").forEach(function (el) { el.setAttribute("aria-pressed", String(dark)); text(el, dark ? "日间模式" : "夜间模式"); });
    document.querySelectorAll("[data-wall-toggle]").forEach(function (el) { el.setAttribute("aria-pressed", String(wall)); text(el, wall ? "退出电视墙" : "电视墙"); });
    if (!motionOK()) finishNumbers();
  }
  function setPref(key, enabled) {
    body.dataset[key] = key === "theme" ? (enabled ? "dark" : "light") : key === "motion" ? (enabled ? "off" : "on") : (enabled ? "on" : "off");
    /* The theme key is versioned: a skin change must not be hidden by a stale choice. */
    store(key === "theme" ? "sg-theme-v3" : "sg-" + key, body.dataset[key], localStorage);
    preferences();
    if (key === "wall" && enabled && body.dataset.page !== "overview") announce("电视墙模式已保存，请进入总览查看。");
  }
  document.addEventListener("click", function (e) {
    if (e.target.closest("[data-theme-toggle]")) setPref("theme", body.dataset.theme !== "dark");
    if (e.target.closest("[data-wall-toggle]")) setPref("wall", body.dataset.wall !== "on");
  });
  document.addEventListener("change", function (e) { if (e.target.matches("[data-pref]")) setPref(e.target.dataset.pref, e.target.checked); });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape" && body.dataset.wall === "on") setPref("wall", false); });
  window.addEventListener("storage", function (e) {
    if (!["sg-motion", "sg-theme-v3", "sg-wall"].includes(e.key)) return;
    var key = e.key === "sg-theme-v3" ? "theme" : e.key.slice(3); body.dataset[key] = e.newValue || (key === "theme" ? "light" : key === "motion" ? "on" : "off"); preferences();
  });
  reduced.addEventListener("change", preferences);
  function countUp(el) {
    if (el.dataset.counted) return;
    el.dataset.counted = "true";
    var final = el.textContent.trim(), match = final.match(/^(\d+(?:\.\d+)?)(%)?$/);
    if (!match || !motionOK()) return;
    var visual = node("span", "", "0" + (match[2] || "")); visual.setAttribute("aria-hidden", "true");
    el.replaceChildren(node("span", "sr-only", final), visual);
    var target = Number(match[1]), decimal = (match[1].split(".")[1] || "").length;
    var start = performance.now(), entry = { final:final, raf:0 }; numbers.set(visual, entry);
    function tick(now) {
      var part = Math.min(1, (now - start) / 500);
      visual.textContent = (target * (1 - Math.pow(1 - part, 3))).toFixed(decimal) + (match[2] || "");
      if (part < 1 && motionOK() && !document.hidden) entry.raf = requestAnimationFrame(tick);
      else { visual.textContent = final; numbers.delete(visual); }
    }
    entry.raf = requestAnimationFrame(tick);
  }
  // Carry only the selected tab geometry across regular server navigations.
  // Do not intercept links, history, authentication redirects or form posts.
  function animateNavigation() {
    var bar = document.querySelector(".topbar");
    if (!bar) return;
    var key = "sg-nav-origin";
    var active = bar.querySelector(".nav > .active, .manage > summary.active");
    var prior = readJSON(key,sessionStorage);
    try { sessionStorage.removeItem(key); } catch (_) {}
    if (active) {
      var nav = active.closest(".nav");
      if (nav && nav.scrollWidth > nav.clientWidth) {
        var edge = nav.getBoundingClientRect(), tab = active.getBoundingClientRect();
        if (tab.right > edge.right || tab.left < edge.left) {
          nav.scrollLeft += tab.left - edge.left + (tab.width - edge.width) / 2;
        }
      }
      if (motionOK() && prior && prior.path === location.pathname && Date.now() - prior.time < 5000) {
        var box = active.getBoundingClientRect(), delta = prior.left - box.left;
        if (Math.abs(prior.bottom - box.bottom) < 8 && box.width > 0) {
          active.style.setProperty("--nav-x",delta + "px");
          active.style.setProperty("--nav-scale",String(prior.width / box.width));
        }
        active.classList.add("tab-arrived");
        var main = document.getElementById("main");
        main.style.setProperty("--page-x",delta > 0 ? "-20px" : "20px");
        main.classList.add("page-arrived");
        main.addEventListener("animationend",function end(e) {
          if (e.target !== main) return;
          main.classList.remove("page-arrived");
          main.removeEventListener("animationend",end);
        });
      }
    }
    bar.addEventListener("click",function (e) {
      var link = e.target.closest("a");
      if (!active || !link || !motionOK() || e.defaultPrevented || e.button ||
          e.ctrlKey || e.metaKey || e.altKey || e.shiftKey || link.target || link.origin !== location.origin) return;
      var rect = active.getBoundingClientRect();
      store(key,JSON.stringify({path:link.pathname,time:Date.now(),left:rect.left,bottom:rect.bottom,width:rect.width}),sessionStorage);
    });
  }

  // A muted local render belongs only to an idle synthetic device. Never
  // replace a camera frame, publish a detection, or start a monitoring job.
  function setupKitchenPreview(video) {
    var shell = video.closest(".preview-shell"), card = video.closest(".camera-card");
    var control = shell.querySelector(".preview-toggle");
    var vapour = shell.querySelector(".sim-vapour");
    var visible = false, blocked = false, failed = false;
    var paused = readJSON("sg-preview-paused",sessionStorage) === true;
    var pending = false;
    function sync() {
      var standby = card.dataset.running === "false" && shell.dataset.frameState === "off";
      var allowed = standby && motionOK() && !failed;
      // The original 1280x720 render is letterboxed into the stream,
      // which is then contained in the preview. Keep the pot rim aligned.
      var image = shell.querySelector(".frame-layer.is-current");
      var steaming = visible && !document.hidden && motionOK() && shell.dataset.frameState === "ready" &&
        card.dataset.heating === "true" && image && image.naturalWidth && image.naturalHeight;
      vapour.hidden = !steaming;
      if (steaming) {
        var scale = Math.min(shell.clientWidth / image.naturalWidth, shell.clientHeight / image.naturalHeight) *
          Math.min(image.naturalWidth / 1280, image.naturalHeight / 720);
        vapour.style.width = 1280 * scale + "px";
        vapour.style.height = 720 * scale + "px";
      }
      control.hidden = !allowed;
      var play = allowed && visible && !card.hidden && !document.hidden && !disposed && !paused && !blocked;
      video.classList.toggle("playing",play);
      text(control,play ? "暂停预览" : "播放预览");
      if (!play) {
        if (!video.paused) video.pause();
        return;
      }
      if (!video.paused || pending) return;
      if (!video.hasAttribute("src")) {
        var clip = video.dataset.clip;
        // Some Windows WebEngine builds omit H.264 decoding.
        if (video.canPlayType && !video.canPlayType('video/mp4; codecs="avc1.42E01E"')) {
          clip = clip.replace(/\.mp4(?=\?|$)/, ".webm");
        }
        video.src = clip;
      }
      video.muted = true;
      pending = true;
      video.play().catch(function (error) {
        if (error.name !== "AbortError") blocked = true;
      }).finally(function () {
        pending = false;
        if (blocked) sync();
      });
    }
    control.addEventListener("click",function () {
      paused = !blocked && !paused;
      blocked = false;
      store("sg-preview-paused",paused,sessionStorage);
      sync();
    });
    video.addEventListener("playing",function () { video.classList.add("has-video"); });
    video.addEventListener("error",function () { failed = true; video.classList.remove("has-video"); sync(); });
    var observer = new IntersectionObserver(function (entries) {
      visible = entries[entries.length - 1].isIntersecting;
      sync();
    });
    observer.observe(shell);
    new ResizeObserver(sync).observe(shell);
    var changes = new MutationObserver(sync);
    changes.observe(shell,{attributes:true,attributeFilter:["data-frame-state"]});
    changes.observe(card,{attributes:true,attributeFilter:["data-running","data-heating","hidden"]});
    changes.observe(body,{attributes:true,attributeFilter:["data-motion"]});
    document.addEventListener("visibilitychange",sync);
    window.addEventListener("pagehide",function () { video.pause(); });
    window.addEventListener("pageshow",sync);
    reduced.addEventListener("change",sync);
  }
  animateNavigation();
  // An already running Python process can serve older HTML with the new
  // versioned static files. Upgrade just its synthetic overview slots.
  if (body.dataset.page === "overview") {
    document.querySelectorAll('.camera-card[data-simulated="true"] .preview-shell').forEach(function (shell) {
      var video = shell.querySelector("video.kitchen-loop");
      if (!video) {
        video = node("video","kitchen-loop");
        video.dataset.clip = "/static/kitchen-loop.mp4";
        video.muted = video.loop = video.playsInline = video.disablePictureInPicture = true;
        video.preload = "none";
        video.setAttribute("aria-hidden","true");
        var control = node("button","preview-toggle","播放预览");
        control.type = "button";
        control.hidden = true;
        var vapour = node("div","sim-vapour");
        vapour.setAttribute("aria-hidden","true");
        vapour.hidden = true;
        vapour.append(node("i"),node("i"),node("i"),node("i"));
        shell.prepend(video,control,vapour);
      }
      setupKitchenPreview(video);
    });
  }

  function firstDraw() {
    document.querySelectorAll(".metric-card,.camera-card").forEach(function (el, i) {
      el.dataset.entered = "true";
      if (motionOK() && !el.closest(".page-arrived")) {
        el.style.setProperty("--stagger", Math.min(i,8) * 40 + "ms"); el.classList.add("enter-once");
        el.addEventListener("animationend", function (e) { if (e.target === el) el.classList.remove("enter-once"); });
      }
    });
    document.querySelectorAll(".metric").forEach(countUp);
    document.querySelectorAll(".chart:not(.donut)>rect").forEach(function (bar,i) { bar.style.setProperty("--stagger", Math.min(i,30) * 30 + "ms"); if (motionOK()) bar.classList.add("bar-arrived"); });
    document.querySelectorAll(".donut circle[stroke-dasharray]").forEach(function (circle) {
      circle.style.setProperty("--ring-end", circle.getAttribute("stroke-dashoffset") || "0");
      circle.style.setProperty("--ring-start", 2 * Math.PI * Number(circle.getAttribute("r")));
      if (motionOK()) circle.classList.add("donut-arrived");
    });
  }
  function loginAgain() {
    if (expired || disposed) return;
    expired = true;
    clearTimeout(pollTimer);
    controllers.forEach(function (controller) { controller.abort(); });
    frames.forEach(function (frame) { clearTimeout(frame.timer); frame.generation++; });
    // Use a fresh GET, never resubmit the last action or store any form content.
    var destination = new URL(window.location.href);
    ["err","flash","saved"].forEach(function (key) { destination.searchParams.delete(key); });
    var next = destination.pathname + destination.search + destination.hash;
    window.location.replace("/login?expired=1&next=" + encodeURIComponent(next));
  }
  function syncFailed() {
    failures++;
    if (failures > 1) return;
    body.dataset.sync = "lost";
    document.dispatchEvent(new CustomEvent("stove:sync-lost"));
    var banner = document.getElementById("alert-banner");
    var emergency = banner.dataset.level === "emergency";
    var urgent = emergency || banner.dataset.level === "warning";
    var title = urgent ? "上次" + (emergency ? "紧急" : "警示") + " · 请核查" : "状态未同步";
    var detail = (lastSync ? "上次同步 " + lastSync + "，" : "") + "自动重连中。请核查现场。";
    banner.dataset.level = emergency ? "emergency" : urgent ? "warning" : "fault";
    banner.querySelector(".banner-icon").replaceChildren(icon(emergency ? "danger" : urgent ? "warn" : "fault"));
    text(document.getElementById("alert-title"),title);
    text(document.getElementById("alert-detail"),detail);
    document.getElementById("connection-state").replaceChildren(icon("fault"),node("span","","连接中断"));
    text(document.getElementById("global-counts"),"当前显示上次状态");
    text(document.querySelector("[data-replay-status]"),"分析状态待同步");
    document.querySelectorAll("[data-monitor-label]").forEach(function (label) { text(label,"状态待同步"); });
    document.querySelectorAll("[data-monitor-detail]").forEach(function (detail) {
      text(detail,"尚未取得监测状态，请先核查现场。");
    });
    document.title = "【连接中断】" + baseTitle;
    retry.hidden = false;
    frames.forEach(function (frame) {
      clearTimeout(frame.timer); frame.timer = 0; frame.generation++; frame.suspended = true;
      if (!frame.running) return;
      text(frame.card.querySelector("[data-reason]"),"画面和检测结果为上次同步值。当前状态未知。");
      frameUnavailable(frame,"stale","连接中断，画面仅供参考");
      text(frame.shell.querySelector("[data-frame-age]"),"上次画面");
      pill(frame.card.querySelector("[data-state-pill]"),"状态待同步","fault");
    });
  }
  function syncRestored(data) {
    lastSync = new Date().toLocaleTimeString("zh-CN",{hour12:false});
    if (failures) {
      failures = 0;
      delete body.dataset.sync;
      retry.hidden = true;
      frames.forEach(function (frame) { frame.suspended = false; });
      announce("本机服务已重新连接");
    }
    // A removed source must never keep polling or show a previous live status.
    var registered = new Set(data.cameras.map(function (camera) { return String(camera.camera_id); }));
    frames.forEach(function (frame,id) {
      if (registered.has(id) || frame.suspended) return;
      frame.suspended = true; frame.running = false; frame.generation++;
      clearTimeout(frame.timer); frame.timer = 0;
      frameUnavailable(frame,"off","视频源已移除，请刷新列表");
      frame.card.dataset.running = "false";
      pill(frame.card.querySelector("[data-state-pill]"),"已移除","muted");
      text(frame.card.querySelector("[data-reason]"),"视频源已移除，请刷新列表");
    });
  }
  if (retry) retry.addEventListener("click",function () {
    if (!failures || stateRequest) return;
    clearTimeout(pollTimer); refresh();
  });
  // Requests have a finite timeout and are canceled when the document is hidden.
  async function request(url, options) {
    var controller = new AbortController(); controllers.add(controller);
    var timeout = setTimeout(function () { controller.abort(); }, url === "/api/state" ? 6000 : 12000);
    try {
      var response = await fetch(url, Object.assign({ credentials:"same-origin", cache:"no-store" }, options || {}, { signal:controller.signal }));
      if (response.status === 401 || (response.redirected && new URL(response.url).pathname === "/login")) {
        loginAgain();
        throw Error("登录已过期，请重新登录");
      }
      if (!response.ok && response.status !== 304 && url.startsWith("/api/") &&
          response.headers.get("content-type")?.includes("application/json")) {
        var failure = await response.json().catch(function () { return {}; });
        throw Error(failure.error || "请求失败（HTTP " + response.status + "）");
      }
      return response;
    } finally { clearTimeout(timeout); controllers.delete(controller); }
  }
  function closeToast(box) {
    if (box.dataset.closing === "true") return;
    box.dataset.closing = "true";
    if (box.contains(document.activeElement)) {
      var back = box._returnFocus;
      if (!back || !back.isConnected) back = document.querySelector(".hero h1") || document.getElementById("main");
      if (back) { if (!back.hasAttribute("tabindex")) back.setAttribute("tabindex","-1"); back.focus({ preventScroll:true }); }
    }
    box.classList.add("toast-leaving"); setTimeout(function () { box.remove(); }, motionOK() ? 160 : 0);
  }
  function toast(level, title, detail, eventId) {
    var host = document.getElementById("sg-toasts"); if (!host) return;
    var existing = eventId && Array.from(host.children).find(function (box) { return box.dataset.eventId === String(eventId) && box.dataset.closing !== "true"; });
    if (existing) {
      // Escalation updates the same notice, preserving its controls and focus.
      existing.className = "sg-toast " + level; existing.dataset.level = level;
      existing.setAttribute("role",level === "emergency" ? "alert" : "status");
      existing.querySelector("strong").replaceChildren(icon(level === "emergency" ? "danger" : "warn"),document.createTextNode(" " + title));
      text(existing.querySelector(".sg-toast-detail"),detail);
      return;
    }
    if (host.children.length >= 3) { var old = Array.from(host.children).find(function (x) { return !x.contains(document.activeElement); }); if (old) old.remove(); }
    var box = node("section","sg-toast " + level); box.dataset.level = level; box.setAttribute("role", level === "emergency" ? "alert" : "status"); box._returnFocus = document.activeElement;
    var heading = node("strong"); heading.append(icon(level === "emergency" ? "danger" : level === "ok" ? "ok" : "warn"), document.createTextNode(" " + title));
    box.append(heading,node("div","sg-toast-detail",detail));
    var actions = node("div","sg-toast-actions");
    if (eventId) {
      box.dataset.eventId = String(eventId);
      var ack = node("button","","已查看并确认"); ack.type = "button";
      ack.addEventListener("click",async function () {
        ack.disabled = true; ack.classList.add("is-loading"); ack.setAttribute("aria-busy","true");
        try {
          var result = await request("/api/ack", { method:"POST", headers:{ "Content-Type":"application/json", "X-Csrf":csrf }, body:JSON.stringify({ event_id:eventId }) });
          if (!result.ok) throw Error("确认失败（HTTP " + result.status + "），请重试或打开记录详情");
          if (!(await result.json()).ok) throw Error("服务器未确认成功，请重试");
          ackFeedback(String(eventId),box.dataset.level); closeToast(box);
        } catch (e) {
          var error = box.querySelector(".error") || node("p","error"); error.setAttribute("role","alert"); error.textContent = e.message || "请求失败，请重试"; box.appendChild(error);
        } finally { ack.disabled = false; ack.classList.remove("is-loading"); ack.removeAttribute("aria-busy"); }
      });
      actions.appendChild(ack);
    }
    var close = node("button","","关闭提示"); close.type = "button"; close.addEventListener("click",function () { closeToast(box); }); actions.appendChild(close);
    box.appendChild(actions);
    if (motionOK()) {
      box.classList.add("toast-enter");
      box.addEventListener("animationend", function (event) {
        if (event.animationName === "toast-in") box.classList.remove("toast-enter");
      });
    }
    host.appendChild(box);
    return box;
  }
  function reconcileEventToasts(events) {
    var host = document.getElementById("sg-toasts"); if (!host) return;
    var active = new Set(events.map(function (event) { return String(event.id); }));
    Array.from(host.children).forEach(function (box) {
      // Ending a popup never acknowledges or deletes its persisted event.
      if (box.dataset.eventId && !active.has(box.dataset.eventId) && !box.contains(document.activeElement)) closeToast(box);
    });
  }
  function ackFeedback(id,level) {
    acknowledged[id] = level || "warning"; store("sg-acknowledged",acknowledged,sessionStorage);
    document.querySelectorAll(".camera-card").forEach(function (card) {
      if (card.dataset.event !== id) return;
      card.dataset.acked = "true"; text(card.querySelector("[data-ack-status]"),"已确认 · 持续风险仍需现场处理");
      var form = card.querySelector(".ack-form");
      if (form) { if (form.contains(document.activeElement)) { card.setAttribute("tabindex","-1"); card.focus({ preventScroll:true }); } form.hidden = true; }
      // A temporary overlay confirms the action. The true risk pill, timing and border remain.
      var echo = node("span","ack-feedback","已确认 · 请处理现场风险"); echo.setAttribute("aria-hidden","true"); card.appendChild(echo);
      setTimeout(function () { echo.remove(); },motionOK() ? 960 : 0);
    });
    announce("已记录确认，静默期内暂停提醒，风险继续计时分级。");
    refresh(); lastPartialAt = 0;
  }
  function loading(form,enabled,submitter) {
    form.dataset.submitting = enabled ? "true" : "false";
    form.querySelectorAll('button[type="submit"],input[type="submit"]').forEach(function (button) {
      if (enabled) {
        button.dataset.wasDisabled = String(button.disabled); button.setAttribute("aria-disabled","true");
        if (button === submitter) { button.classList.add("is-loading"); button.setAttribute("aria-busy","true"); }
      } else {
        button.removeAttribute("aria-disabled"); button.classList.remove("is-loading"); button.removeAttribute("aria-busy"); button.disabled = button.dataset.wasDisabled === "true";
      }
    });
  }
  document.addEventListener("submit",async function (event) {
    if (event.target.id === "video-import-form") return;
    var form = event.target;
    if (event.defaultPrevented) return;
    if (form.id === "image-detection-form") {
      event.preventDefault();
      if (form.dataset.submitting === "true") return;
      await detectLocalImage(form, event.submitter); return;
    }
    if (form.dataset.submitting === "true") { event.preventDefault(); return; }
    if (form.dataset.confirm && !window.confirm(form.dataset.confirm)) { event.preventDefault(); return; }
    var submitter = event.submitter || form.querySelector('[type="submit"]');
    if (form.matches(".ack-form,.exempt-form") || form.dataset.partialForm) {
      event.preventDefault(); loading(form,true,submitter);
      try {
        if (form.matches(".ack-form,.exempt-form")) {
          // Same original endpoint, field names, csrf and URL-encoded POST body.
          var response = await request(form.action, { method:"POST", body:new URLSearchParams(new FormData(form)), headers:{ Accept:"text/html" } });
          if (!response.ok) throw Error("确认失败（HTTP " + response.status + "），请重试");
          var result = new DOMParser().parseFromString(await response.text(),"text/html");
          if (!result.querySelector(".toast-ok")) throw Error("尚未收到确认成功反馈，请到记录详情核对");
          var id = new URL(form.action).pathname.split("/")[2], card = form.closest(".camera-card");
          if (form.matches(".exempt-form")) {
            document.querySelectorAll('.sg-toast[data-event-id="' + id + '"]').forEach(closeToast);
            toast("ok","提醒已限时豁免","继续计时和分级，到期风险持续会补报。");
            var status = form.parentElement.querySelector("[data-exempt-status]");
            text(status,"提醒已豁免 " + form.elements.minutes.value + " 分钟，风险继续计时。");
            await refresh();
          } else if (card) ackFeedback(id,card.dataset.level);
          else announce(result.querySelector(".toast-ok").textContent);
          if (!card) {
            ["record-status","record-info","record-frames","record-timeline","record-response","record-deliveries"].forEach(function (id) {
              var target = document.getElementById(id), fresh = result.getElementById(id);
              if (target && fresh) {
                if (id === "record-frames") replaceFrames(target,fresh);
                else target.replaceWith(fresh);
              }
            });
            var updated = document.getElementById("record-response");
            if (updated) { updated.tabIndex = -1; updated.focus({preventScroll:true}); }
            await refresh();
          }
        } else {
          var url = new URL(form.action); url.search = new URLSearchParams(new FormData(form)).toString(); await partial(url.href,[form.dataset.partialForm],true);
        }
      } catch (e) { toast("warning","操作未完成",e.message || "请求失败，请重试"); }
      finally { loading(form,false,submitter); }
      return;
    }
    loading(form,true,submitter);
    // Native POST navigations preserve serialization and browser behavior.
    setTimeout(function () { if (form.isConnected) loading(form,false,submitter); },15000);
  });
  window.addEventListener("pageshow",function () { document.querySelectorAll('form[data-submitting="true"]').forEach(function (form) { loading(form,false); }); });
  function markRows(root) {
    root.querySelectorAll(".events-table tbody tr").forEach(function (row) {
      var link = row.querySelector('a[href^="/events/"]'); if (link) row.dataset.eventId = link.getAttribute("href").split("/")[2];
    });
  }
  async function partial(url,ids,push) {
    if (partialBusy) throw Error("正在刷新，请稍后重试");
    partialBusy = true;
    var targets = ids.map(function (id) { return document.getElementById(id); }).filter(Boolean);
    targets.forEach(function (target) { target.setAttribute("aria-busy","true"); });
    try {
      var response = await request(url,{ headers:{ Accept:"text/html" } });
      if (!response.ok) throw Error("刷新失败（HTTP " + response.status + "）");
      var parsed = new DOMParser().parseFromString(await response.text(),"text/html");
      targets.forEach(function (target) {
        var fresh = parsed.getElementById(target.id); if (!fresh) throw Error("响应缺少页面内容，请刷新页面");
        if (target.id === "record-frames") {
          replaceFrames(target,fresh);
          return;
        }
        if (!push && (target.contains(document.activeElement) ||
            (target.id === "record-response" && editingResponse(target)))) return;
        markRows(target); markRows(fresh);
        var known = new Set(Array.from(target.querySelectorAll("[data-event-id]")).map(function (row) { return row.dataset.eventId; }));
        if (target.id === "recent-events") target.style.minHeight = target.getBoundingClientRect().height + "px";
        if (target.id === "record-status") {
          target.replaceWith(fresh);
          return;
        }
        target.replaceChildren.apply(target,Array.from(fresh.childNodes));
        target.querySelectorAll("[data-event-id]").forEach(function (row) { if (!known.has(row.dataset.eventId)) row.classList.add("row-arrived"); });
        target.classList.remove("partial-arrived"); requestAnimationFrame(function () { target.classList.add("partial-arrived"); });
      });
      if (push) {
        var selector = '.filters a[href^="/api/export/"]';
        var link = document.querySelector(selector), next = parsed.querySelector(selector);
        if (link && next) link.setAttribute("href",next.getAttribute("href"));
      }
      if (push) { history.pushState(null,"",url); announce("筛选结果已更新"); }
      lastPartialAt = Date.now();
    } finally { partialBusy = false; targets.forEach(function (target) { target.removeAttribute("aria-busy"); }); }
  }
  document.addEventListener("click",async function (e) {
    var link = e.target.closest("#events-results .pager a");
    if (!link || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey || e.button !== 0) return;
    e.preventDefault();
    try {
      await partial(link.href,["events-results"],true);
      var head = document.querySelector("#events-results h2"); if (head) { head.tabIndex = -1; head.focus({ preventScroll:true }); }
    } catch (error) { toast("warning","刷新未完成",error.message); }
  });
  window.addEventListener("popstate",function () { window.location.reload(); });
  function updateReadout(card, elapsed, healthy, limits) {
    var clock = card.querySelector("[data-clock]");
    if (!clock) return;
    var remaining = "";
    card.querySelectorAll("[data-limit]").forEach(function (el) {
      var value = Number(limits[el.dataset.limit]);
      if (!value) return;
      text(el,value + " 秒");
      if (!remaining && elapsed < value) {
        remaining = "距" + el.previousElementSibling.textContent + " " + Math.ceil(value - elapsed) + " 秒";
      }
    });
    function pad(v) { return String(Math.floor(v)).padStart(2,"0"); }
    text(clock,healthy ? pad(elapsed / 60) + ":" + pad(elapsed % 60) : "—");
    text(card.querySelector("[data-next]"),healthy ? (elapsed ? remaining || "已达紧急阈值" : "未开始计时") : "暂无判定");
    var history = card.querySelector("[data-history]");
    var records = latestData.recent_events.filter(function (e) {
      return String(e.camera_id) === card.dataset.camera;
    }).slice(0,2);
    var key = JSON.stringify(records);
    if (history.dataset.key === key) return;
    history.dataset.key = key;
    history.replaceChildren();
    if (!records.length) text(history,"最近 5 条预警中暂无此设备记录");
    records.forEach(function (e) {
      var link = node("a");
      link.href = "/events/" + encodeURIComponent(e.id);
      link.append(node("time","",new Date(e.started_at).toLocaleString("zh-CN",{month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit",second:"2-digit",hour12:false})),
        node("span","",(LABEL[e.peak_level] || "预警") + (e.acked_at ? " · 已确认" : " · 待确认")));
      history.appendChild(link);
    });
  }
  // Idle library entries do not represent live cameras. Keep a card ready
  // for a replay started in another tab without polling its archived frame.
  var sourceGroup = document.querySelector(".source-switch");
  var sourceView = "all", sourceSignature = "";
  function syncSources(data) {
    if (!sourceGroup) return;
    var cameras = new Map(data.cameras.map(function (c) { return [String(c.camera_id),c]; }));
    var cards = Array.from(document.querySelectorAll(".monitor-workspace .camera-card"));
    var active = new Set((data.active_events || []).map(function (event) { return String(event.camera_id); }));
    var visible = cards.filter(function (card) {
      var c = cameras.get(card.dataset.camera);
      return card.dataset.kind !== "video" || active.has(card.dataset.camera) ||
        (c && (c.state === "fault" || (c.running && !c.playback_ended)));
    });
    function view(card) { return card.dataset.kind === "live" ? "real" : card.dataset.kind; }
    var kinds = new Set(visible.map(view));
    if (!kinds.has(sourceView)) sourceView = "all";
    var signature = sourceView + ":" + visible.map(function (c) { return c.dataset.camera; }).join(",");
    if (signature === sourceSignature) return;
    var visibleCards = new Set(visible);
    sourceSignature = signature;
    sourceGroup.hidden = kinds.size < 2;
    sourceGroup.querySelectorAll("button").forEach(function (button) {
      button.hidden = button.dataset.view !== "all" && !kinds.has(button.dataset.view);
      button.setAttribute("aria-pressed",String(button.dataset.view === sourceView));
    });
    cards.forEach(function (card) {
      var hide = !visibleCards.has(card) || (sourceView !== "all" && view(card) !== sourceView);
      if (hide && card.classList.contains("is-expanded")) setCameraExpanded(card,false);
      card.hidden = hide;
      if (!hide) scheduleFrame(frames.get(card.dataset.camera),0);
    });
    document.querySelector("[data-empty-sources]").hidden = !cards.length || visible.length > 0;
  }
  if (sourceGroup) {
    var wall = document.querySelector("[data-wall-toggle]");
    if (wall) wall.addEventListener("click",function () { sourceGroup.querySelector('[data-view="all"]').click(); });
    sourceGroup.addEventListener("click",function (e) {
      var choice = e.target.closest("[data-view]");
      if (!choice || !latestData) return;
      sourceView = choice.dataset.view;
      syncSources(latestData);
    });
  }
  var menu = document.querySelector(".manage");
  if (menu) {
    document.addEventListener("click",function (e) { if (!menu.contains(e.target)) menu.open = false; });
    menu.addEventListener("keydown",function (e) {
      if (e.key === "Escape") { menu.open = false; menu.querySelector("summary").focus(); }
    });
  }
  function initFrame(card) {
    var shell = card.querySelector(".preview-shell"), images = Array.from(shell.querySelectorAll(".frame-layer"));
    var frame = { card:card,shell:shell,images:images,index:0,stamp:0,busy:false,urls:[null,null],generation:0,running:card.dataset.running === "true",healthy:false,hasFrame:false,timer:0,interval:200,camera:null,stateAt:0,clockOffset:0,etag:null };
    frames.set(card.dataset.camera,frame);
    images[0].addEventListener("load",function () {
      if (!document.hidden && !frame.suspended && !frame.busy) { frame.hasFrame = true; paintFrameStatus(frame); updateZoneOverlay(frame); }
    });
    images[0].addEventListener("error",function () { if (!frame.hasFrame) frameUnavailable(frame,"error","首帧尚未到达，正在重试"); });
    if (images[0].complete && images[0].naturalWidth) images[0].dispatchEvent(new Event("load"));
    var zoneToggle = card.querySelector("[data-show-zones]");
    if (zoneToggle) zoneToggle.addEventListener("change",function () { updateZoneOverlay(frame); });
    return frame;
  }
  function updateZoneOverlay(frame) {
    if (!frame.card) return;
    var svg = frame.card.querySelector("[data-zone-overlay]"), toggle = frame.card.querySelector("[data-show-zones]");
    if (!svg || !toggle) return;
    var image = frame.images[frame.index], width = image.naturalWidth, height = image.naturalHeight;
    var shouldHide = !toggle.checked || !width || !height;
    svg.toggleAttribute("hidden",shouldHide);
    if (shouldHide) return;
    svg.setAttribute("viewBox","0 0 " + width + " " + height);
    var detector = (frame.camera || {}).detector || {}, any = false;
    [["stove",detector.stove_zone],["work",detector.work_zone]].forEach(function (item) {
      var polygon = svg.querySelector("[data-" + item[0] + "-polygon]"), points = (item[1] || {}).points || [];
      var valid = points.length >= 3 && points.every(function (p) { return p.length === 2 && p.every(function (n) { return Number.isFinite(n) && n >= 0 && n <= 1; }); });
      polygon.setAttribute("points",valid ? points.map(function (p) { return (p[0] * width) + "," + (p[1] * height); }).join(" ") : "");
      var label = svg.querySelector("[data-" + item[0] + "-zone-label]");
      label.toggleAttribute("hidden",!valid);
      if (valid) { label.setAttribute("x",points[0][0] * width + 5); label.setAttribute("y",Math.max(20,points[0][1] * height - 8)); label.setAttribute("font-size",Math.max(13,width / 60)); }
      if (valid) any = true;
    });
    if (!any) { svg.setAttribute("hidden",""); announce("此视频源尚未设置标定区域，请到设备管理配置。"); }
  }
  function frameUnavailable(frame,state,message) {
    frame.shell.dataset.frameState = state;
    text(frame.shell.querySelector("[data-live-label]"),state === "off" ? "未启动" : state === "paused" ? "已暂停预览" : "画面未更新");
    text(frame.shell.querySelector("[data-frame-message]"),message); frame.healthy = false;
  }
  function paintFrameStatus(frame) {
    if (frame.camera && frame.camera.playback_ended) {
      // Keep the last analysed frame on screen: the demo ends with the evidence
      // the audience is discussing, not with an empty stage.
      if (frame.hasFrame) {
        frame.shell.dataset.frameState = "ended"; frame.healthy = false;
        text(frame.shell.querySelector("[data-live-label]"),"回放已结束 · 保留最后检测帧");
        text(frame.shell.querySelector("[data-frame-message]"),"视频播放结束 · 停止检测，不代表风险解除");
      } else frameUnavailable(frame,"off","视频播放结束 · 停止检测，不代表风险解除");
      return;
    }
    if (frame.camera?.state === "fault" && (!frame.hasFrame || ["no_frame","source_unavailable","worker_error"].includes(frame.camera.fault_kind))) {
      frameUnavailable(frame,"stale",frame.camera.fault_detail || "无法取得有效画面，计时已暂停");
      return;
    }
    if (!frame.running) { frameUnavailable(frame,"off",frame.card?.dataset.simulated === "true" && frame.card.querySelector("[data-clock]") ? "三维场景预览 · 监测未启动" : "设备未启动 · 暂无监控画面"); return; }
    if (frame.camera && frame.camera.playback_paused && frame.hasFrame) {
      frame.shell.dataset.frameState = "ready";
      text(frame.shell.querySelector("[data-live-label]"),"回放已暂停 · 检测与计时暂停"); return;
    }
    if (!frame.hasFrame) {
      if (frame.camera && !frame.camera.preview_ts && frame.camera.state !== "fault") {
        frame.shell.dataset.frameState="loading";
        text(frame.shell.querySelector("[data-frame-message]"),"正在准备首帧");
      }
      return;
    }
    if (frame.stamp && Date.now() - frame.stamp > 6000) { frameUnavailable(frame,"stale","画面已过期，请核对视频源"); return; }
    if (frame.stateAt && Date.now() - frame.stateAt > 6000) { frameUnavailable(frame,"stale","状态尚未同步，画面仅供参考"); return; }
    if (frame.camera && frame.camera.state === "fault") {
      frame.shell.dataset.frameState = "fault"; frame.healthy = false;
      text(frame.shell.querySelector("[data-live-label]"),"画面更新 · 判定不可用");
    } else {
      frame.shell.dataset.frameState = "ready"; frame.healthy = true;
      text(frame.shell.querySelector("[data-live-label]"),frame.camera && frame.camera.simulated ? "三维场景回放 · 脚本" : frame.camera?.source_meta?.source === "file" ? "本地视频 · 检测中" : "LIVE · 本机画面");
    }
  }
  function scheduleFrame(frame,delay) {
    clearTimeout(frame.timer); frame.timer = 0;
    if (document.hidden || disposed || frame.suspended || frame.card?.hidden || !frame.running || !frame.camera || (frame.camera.playback_paused && frame.hasFrame)) return;
    frame.timer = setTimeout(async function () {
      frame.timer = 0; var started = Date.now();
      await loadFrame(frame); if (!frame.suspended) age(frame);
      scheduleFrame(frame,Math.max(8,frame.interval - (Date.now() - started)));
    },delay);
  }
  function frameTimestamp(frame,response) {
    var value = response.headers.get("X-Frame-Age"), ageSeconds = Number(value);
    if (value !== null && Number.isFinite(ageSeconds) && ageSeconds >= 0) frame.stamp = Date.now() - ageSeconds * 1000;
    else if (frame.camera && frame.camera.preview_ts) frame.stamp = Number(frame.camera.preview_ts) * 1000 + frame.clockOffset;
  }
  // Capture a still once on pause/EOF, also after reload or returning from
  // another tab. The last frame painted by the browser can lag the server.
  async function loadFrame(frame,stillStamp) {
    var allowed = function () {
      return stillStamp ? frame.camera?.preview_ts === stillStamp &&
        (frame.camera.playback_ended || frame.camera.playback_paused) : frame.running;
    };
    if (frame.busy || frame.suspended || document.hidden || disposed || !allowed() || !frame.camera) return;
    frame.busy = true; var generation = frame.generation, url = null, image = null, committed = false;
    try {
      var headers = { Accept:"image/jpeg" }; if (frame.etag && frame.hasFrame) headers["If-None-Match"] = frame.etag;
      var response = await request("/api/frame/" + encodeURIComponent(frame.camera.camera_id),{ headers:headers });
      if (generation !== frame.generation || document.hidden || disposed || !allowed()) return;
      if (response.status === 304) { frame.stillStamp=stillStamp; frameTimestamp(frame,response); paintFrameStatus(frame); return; }
      if (!response.ok || !(response.headers.get("Content-Type") || "").includes("image/")) throw Error("画面暂不可用");
      url = URL.createObjectURL(await response.blob());
      var next = 1 - frame.index, previous = frame.urls[next]; image = frame.images[next];
      image.src = url;
      await image.decode();
      // Both visibility changes happen in one paint, after successful decode.
      // Live frames intentionally have no opacity tween or dark midpoint.
      await new Promise(function (resolve) {
        requestAnimationFrame(function () {
          if (generation === frame.generation && !document.hidden && !disposed && allowed()) {
            frame.images[frame.index].classList.remove("is-current"); image.classList.add("is-current"); frame.index = next;
            if (previous) URL.revokeObjectURL(previous); frame.urls[next] = url; committed = true;
            frame.stillStamp=stillStamp; frame.etag = response.headers.get("ETag"); frame.hasFrame = true; frameTimestamp(frame,response); paintFrameStatus(frame);
            updateZoneOverlay(frame);
          }
          resolve();
        });
      });
    } catch (_) { if (generation === frame.generation && !frame.suspended && !document.hidden) { if (!frame.running) paintFrameStatus(frame); else frameUnavailable(frame,"stale","画面请求失败，保留最后画面"); } }
    finally {
      if (url && !committed) { URL.revokeObjectURL(url); if (image && image.getAttribute("src") === url) image.removeAttribute("src"); }
      frame.busy = false;
      // EOF or pause may have arrived while this live request was in flight.
      if (generation === frame.generation) {
        if (stillStamp) age(frame);
        else syncStill(frame);
      }
    }
  }
  function age(frame) {
    var label = frame.shell.querySelector("[data-frame-age]");
    if (frame.camera && frame.camera.playback_paused && frame.hasFrame) { text(label,"暂停定格"); return; }
    if (frame.camera && frame.camera.playback_ended && frame.hasFrame) { text(label,"末帧定格"); return; }
    if (!frame.running) { text(label,"尚无画面"); return; }
    if (!frame.stamp) { text(label,"等待首帧"); return; }
    var elapsed = Math.max(0,Math.floor((Date.now() - frame.stamp) / 1000));
    text(label,elapsed < 1 ? "刚刚更新" : elapsed + " 秒前",true);
    if (elapsed > 6) frameUnavailable(frame,"stale","画面已过期，请核对视频源");
  }
  function syncStill(frame) {
    var camera=frame.camera;
    if (!camera || !(camera.playback_ended || camera.playback_paused) || !camera.preview_ts) return;
    if (!frame.hasFrame || frame.stillStamp!==camera.preview_ts) return loadFrame(frame,camera.preview_ts);
  }
  function cameraLimits(data,camera,replayPage) {
    var monitor = data.monitor || {};
    var selected = monitor.mode === "replay" && String(monitor.camera_id) === String(camera.camera_id);
    if (selected && !replayPage && !camera.running) {
      return (camera.source_kind === "demo" ? data.simulation_thresholds : data.configured_thresholds) || {};
    }
    if (camera.thresholds && camera.thresholds.emergency_seconds) return camera.thresholds;
    return (selected && (replayPage || camera.running) ? data.replay_thresholds : data.configured_thresholds) || {};
  }
  function frameScores(boxes) {
    var labels = {flame:"火焰", person:"人体", cookware:"锅具", pot:"锅具"};
    var scores = boxes.slice(0,6).map(function (b) {
      return (labels[b.label] || b.label) + " " + (Number.isFinite(b.confidence) ? (100*b.confidence).toFixed(1) + "%" : "—");
    });
    return "最近处理帧 · " + boxes.length + " 个目标" + (scores.length ? "  ｜  " + scores.join("  ·  ") : " · 未检出不代表安全") + (boxes.length > 6 ? " …" : "");
  }
  function applyCamera(camera,serverTime) {
    var frame = frames.get(String(camera.camera_id)); if (!frame) return;
    frame.suspended = false;
    if (sourceGroup && frame.card.dataset.kind === "video" && frame.card.hidden &&
        !frame.running && !camera.running && camera.state !== "fault") return;
    if (sourceGroup && camera.playback_ended && camera.state !== "fault") {
      camera = Object.assign({},camera,{running:false, playback_ended:false, playback_paused:false, state:"init", event_id:null});
    }
    if (!camera.running && frame.running && !camera.playback_ended) {
      clearTimeout(frame.timer); frame.timer = 0; frame.generation++;
      frame.hasFrame = false; frame.etag = null; frame.stamp = 0;
      frame.images.forEach(function (image) { image.removeAttribute("src"); });
      frame.urls.forEach(function (url) { if (url) URL.revokeObjectURL(url); }); frame.urls = [null,null];
    } else if (!camera.running) {
      clearTimeout(frame.timer); frame.timer = 0;
    }
    var ended=!!camera.playback_ended, replay=body.dataset.page==="defense";
    frame.camera = camera; frame.running = !!camera.running && !ended; frame.stateAt = Date.now(); frame.clockOffset = Date.now() - serverTime;
    var videoMeta = camera.source_meta || {}, progress = frame.card.querySelector("[data-video-progress]");
    if (progress) {
      progress.hidden = videoMeta.source !== "file";
      if (!progress.hidden) text(progress,(camera.playback_ended ? "视频已结束" : "本地视频 · 实时抽帧") + " · " + seconds(videoMeta.position_seconds) + " / " + seconds(videoMeta.duration_seconds) + " · 原声音不播放");
    }
    // A 5 fps camera still polls at 200 ms, but the demo replay may be encoded
    // at 15 fps and would otherwise be clamped into a slideshow.
    frame.interval = Math.max(replay ? 60 : 200,1000 / Math.max(.2,Number(replay ? latestData?.replay_preview_fps : latestData?.preview_fps) || 5));
    var card = frame.card, state = camera.state || "init";
    if (!camera.running && state !== "fault" && !ended) state = "init";
    var level = state === "init" ? "none" : camera.level || "none";
    var oldColor = getComputedStyle(card).getPropertyValue("--state-color"), changed = card.dataset.state && (card.dataset.state !== state || card.dataset.level !== level);
    Array.from(card.classList).filter(function (name) { return name.startsWith("state-"); }).forEach(function (name) { card.classList.remove(name); });
    card.classList.add("state-" + state); card.dataset.state = state; card.dataset.level = level; card.dataset.running = String(!!camera.running);
    if (changed && motionOK()) {
      var edge = node("span","state-edge"); edge.style.borderColor = oldColor; edge.setAttribute("aria-hidden","true"); card.appendChild(edge);
      edge.addEventListener("animationend",function () { edge.remove(); },{ once:true });
    }
    var id = !ended && camera.event_id ? String(camera.event_id) : "";
    if (id !== card.dataset.event) { card.dataset.event = id; card.dataset.acked = "false"; var old = card.querySelector(".ack-form"); if (old) old.remove(); }
    var activeEvent = ((latestData || {}).active_events || []).find(function (e) { return String(e.id) === id; });
    var isAcked = !!(activeEvent && activeEvent.acked_at);
    var controls = card.querySelector("[data-exempt-controls]");
    if (controls && controls.dataset.event !== id) {
      controls.dataset.event = id; controls.replaceChildren();
      if (id) {
        var exemption = node("form","inline-form exempt-form"); exemption.method = "post"; exemption.action = "/events/" + encodeURIComponent(id) + "/exempt";
        var hidden = node("input"); hidden.type = "hidden"; hidden.name = "csrf"; hidden.value = csrf;
        var label = node("label","","提醒豁免 "), select = node("select"); select.name = "minutes"; select.setAttribute("aria-label","提醒豁免时长");
        [10,20,30].forEach(function (n) { var option = node("option","",n + " 分钟"); option.value = String(n); option.selected = n === 30; select.appendChild(option); });
        label.appendChild(select); var exemptButton = node("button","btn btn-secondary","暂时不打扰"); exemptButton.type = "submit";
        exemption.append(hidden,label,exemptButton); var exemptionStatus = node("p","muted"); exemptionStatus.dataset.exemptStatus = ""; exemptionStatus.setAttribute("role","status"); controls.append(exemption,exemptionStatus);
      }
    }
    if (controls && activeEvent) {
      var quietText = activeEvent.suppression_reason;
      var until = quietText === "限时豁免" ? activeEvent.exempt_until : activeEvent.quiet_until;
      text(controls.querySelector("[data-exempt-status]"),quietText ? quietText + "中，剩余 " + seconds((Date.parse(until) - serverTime) / 1000) + "；继续计时分级。" : "继续计时分级；豁免到期风险持续会补报。豁免不代表安全。");
    }
    if (id && !card.querySelector(".ack-form") && !isAcked) {
      var form = node("form","inline-form ack-form"); form.method = "post"; form.action = "/events/" + encodeURIComponent(id) + "/ack";
      var token = node("input"); token.type = "hidden"; token.name = "csrf"; token.value = csrf;
      var button = node("button","btn btn-warn","已查看并确认"); button.type = "submit"; form.append(token,button); card.querySelector(".camera-response").appendChild(form);
    }
    var ack = card.querySelector(".ack-form"); if (ack) ack.hidden = isAcked || !id;
    card.dataset.acked = String(isAcked); text(card.querySelector("[data-ack-status]"),isAcked ? "已确认 · 持续风险仍需现场处理" : "确认仅记录处置，不代表风险解除");
    var stateLabel = !camera.running && state === "init" ? "未启动" : STATE[state] || "状态待核对";
    if (camera.playback_ended) stateLabel = "回放结束";
    pill(card.querySelector("[data-state-pill]"),stateLabel,TONE[state] || "muted");
    pill(card.querySelector("[data-level-pill]"),level === "none" ? "无预警" : LABEL[level] || "待核对",level === "emergency" ? "danger" : RANK[level] ? "warn" : "muted");
    var limits = cameraLimits(latestData,camera,replay);
    if (limits.emergency_seconds) card.dataset.threshold = limits.emergency_seconds;
    var hasClock = camera.running || ended || camera.recovery_pending;
    var elapsed = hasClock ? Math.max(0,Number(camera.elapsed_seconds) || 0) : 0, threshold = Math.max(1,Number(card.dataset.threshold) || 240), ratio = Math.min(1,elapsed / threshold);
    text(card.querySelector("[data-elapsed]"),hasClock ? (replay ? elapsed.toFixed(1)+" 秒" : seconds(elapsed)) : "—");
    var heading=card.querySelector(".camera-inspector h3");
    if (replay) text(heading,ended ? "末帧判定 · 已停止检测" : "持续状态与处置");
    var progress = card.querySelector(".threshold-track"); progress.setAttribute("aria-valuemax",String(threshold)); progress.setAttribute("aria-valuenow",String(Math.min(elapsed,threshold))); progress.setAttribute("aria-valuetext",seconds(elapsed) + "，紧急阈值 " + seconds(threshold));
    progress.firstElementChild.style.transform = "scaleX(" + ratio + ")";
    card.querySelector(".ring-value").style.strokeDashoffset = String(100 - ratio * 100); text(card.querySelector("[data-ring-percent]"),Math.round(ratio * 100) + "%");
    card.querySelector(".threshold-ring").setAttribute("aria-label","距紧急阈值 " + seconds(threshold) + "，已离人 " + seconds(elapsed));
    var healthy = (camera.running || ended) && state !== "fault" && state !== "init";
    if (card.dataset.simulated === "true") {
      card.dataset.heating = String(!!(healthy && camera.simulated && camera.flame && camera.pot && !camera.playback_paused));
    }
    updateReadout(card,elapsed,healthy,limits);
    if (state === "fault" && (camera.recovery_pending || elapsed > 0)) {
      text(card.querySelector("[data-clock]"),String(Math.floor(elapsed / 60)).padStart(2,"0") + ":" +
        String(Math.floor(elapsed % 60)).padStart(2,"0"));
      text(card.querySelector("[data-next]"),camera.recovery_pending ? "待恢复监测" : "计时已暂停");
    }
    text(card.querySelector("[data-threshold-label]"),threshold + " 秒");
    var thresholdMode = card.querySelector("[data-threshold-mode]");
    if (thresholdMode) {
      var timing = camera.replay && (replay || camera.running) ? "视频分析 · 本段阈值" :
        card.dataset.simulated === "true" ? "仿真压缩计时" : "监测阈值";
      var rate = !camera.replay && videoMeta.speed && camera.simulated ? " · " + videoMeta.speed + " 倍速" : "";
      text(thresholdMode,timing + " · " + [limits.notice_seconds,limits.warning_seconds,limits.emergency_seconds].join(" / ") + " 秒" + rate);
    }
    text(card.querySelector("[data-flame]"),healthy ? camera.flame ? "检测到火焰" : "未检测到火焰" : "火焰待检测");
    text(card.querySelector("[data-person]"),healthy ? camera.person ? "作业区有人" : "作业区无人" : "人体待检测");
    var detectorStatus = camera.detector || {}, cookwareText;
    if (!healthy) cookwareText = "锅具待检测";
    else if (camera.pot_pending) cookwareText = "锅具确认中";
    else if (camera.pot === true) cookwareText = "检测到锅具";
    else if (camera.pot === false) cookwareText = "未检测到锅具";
    else if (detectorStatus.cookware_error) cookwareText = "锅具模型故障";
    else if (detectorStatus.cookware_weights) cookwareText = "锅具模型加载中";
    else cookwareText = "锅具模型未配置";
    text(card.querySelector("[data-pot]"),cookwareText);
    var scores = card.querySelector("[data-frame-scores]");
    if (scores) {
      scores.hidden = !healthy || camera.simulated || !Array.isArray(camera.boxes);
      if (!scores.hidden) text(scores,frameScores(camera.boxes));
    }
    var mode = detectorStatus.mode || camera.mode || "none";
    var fusion = {quad_p:"E + I + P + M", em_tta:"E + M"}[detectorStatus.flame_profile];
    if (detectorStatus.warm_weights) fusion = "R18S + R13";
    var device = detectorStatus.device === "0" ? "GPU" : detectorStatus.device || "本机";
    text(card.querySelector("[data-mode]"),ended ? "回放已结束，以下为本次检测说明" : card.dataset.simulated === "true" ? "Blender 三维场景 · 脚本驱动" : camera.running ? ({ custom:fusion ? fusion+" · "+device : replay ? "YOLO 检测 · "+device : "YOLO 火焰 + COCO 人体 · 开发模型",coco:"COCO 人体 + 暖色先验 · 不是蓝火模型",heuristic:"纯颜色先验 · 模型未就绪" }[mode] || "未加载") : "尚未推理");
    card.querySelector(".demo-label").hidden = !camera.simulated;
    var meta = camera.source_meta || {};
    text(card.querySelector("[data-demo-note]"),meta.note || "按仿真脚本运行");
    text(card.querySelector("[data-demo-time]"),Number.isFinite(meta.virtual_t) ? "脚本进度 " + meta.virtual_t.toFixed(1) + " / " + Number(meta.timeline_end || 0).toFixed(1) + " 秒" : "等待场景");
    updateZoneOverlay(frame);
    var reason = card.querySelector("[data-reason]"); reason.className = state === "fault" ? "fault-line" : "reason"; text(reason,
      healthy && !ended && camera.decision && !camera.clearance_pending ? camera.decision :
      camera.fault_detail || camera.error || camera.reason || "等待监测服务启动");
    if (camera.outage_seconds != null) {
      text(reason, "监测中断 " + camera.outage_seconds + " 秒 · 已观测离人 " +
        Math.floor(camera.elapsed_seconds || 0) + " 秒 · " + (camera.fault_detail || "等待恢复"));
    }
    paintFrameStatus(frame); age(frame);
    if (ended || camera.playback_paused) syncStill(frame);
    else if (!frame.timer && !frame.busy && (!replay || camera.preview_ts)) scheduleFrame(frame,0);
  }
  function setCameraExpanded(card,expanded) {
    if (expanded) document.querySelectorAll(".camera-card.is-expanded").forEach(function (other) {
      if (other !== card) setCameraExpanded(other,false);
    });
    card.classList.toggle("is-expanded",expanded);
    var button = card.querySelector("[data-expand-camera]");
    button.setAttribute("aria-pressed",String(expanded));
    button.setAttribute("aria-label",(expanded ? "恢复" : "放大") + card.querySelector("h2").textContent + "画面");
    text(button,expanded ? "恢复多路视图" : "放大画面");
    if (expanded) {
      body.dataset.expandedCamera = card.dataset.camera;
      requestAnimationFrame(function () { card.scrollIntoView({block:"start",behavior:"auto"}); });
    }
    else delete body.dataset.expandedCamera;
  }
  document.addEventListener("click",function (event) {
    var button = event.target.closest("[data-expand-camera]");
    if (!button) return;
    setCameraExpanded(button.closest(".camera-card"),button.getAttribute("aria-pressed") !== "true");
  });
  document.addEventListener("keydown",function (event) {
    if (event.key !== "Escape") return;
    var card = document.querySelector(".camera-card.is-expanded");
    if (card) { setCameraExpanded(card,false); card.querySelector("[data-expand-camera]").focus({preventScroll:true}); }
  });
  function updateBanner(data) {
    var cameras = data.cameras || [], events = data.active_events || [], running = cameras.filter(function (c) { return c.running && !c.replay && c.state !== "fault"; }).length, faults = cameras.filter(function (c) { return c.state === "fault"; }).length;
    var urgent = events.filter(function (e) { return (RANK[e.current_level] || RANK[e.peak_level] || 0) >= 2; }).sort(function (a,b) { return Number(b.source_kind === "live") - Number(a.source_kind === "live") || (RANK[b.current_level] || RANK[b.peak_level]) - (RANK[a.current_level] || RANK[a.peak_level]); });
    var banner = document.getElementById("alert-banner"); if (!banner) return;
    var level = urgent.length ? (urgent[0].current_level || urgent[0].peak_level) : faults ? "fault" : running ? "ok" : "none";
    var title = urgent.length ? (urgent[0].source_label || "预警") + " · " + (LABEL[level] || "警示") + (urgent[0].source_kind === "live" ? " · 请查看现场" : " · 请核对画面") : faults ? "存在监测故障" : running ? "监测服务运行中" : "尚未启动监测";
    var detail = urgent.length ? (cameraNames.get(String(urgent[0].camera_id)) || "设备") + " · " + urgent.length + " 条未结束事件" : faults ? faults + " 台设备不可用，不能据此判断安全" : running ? running + " 台运行 · 持续核对火焰与人体在位" : "监测处于待机，需开启时请进入监测开关页面。";
    if (data.monitor && data.monitor.state === "stopped" && !urgent.length && !faults) {
      level = "none"; title = "监测已停止 · 待机";
      detail = "设备监测处于待机。";
      if (["running","paused"].includes(data.monitor.replay_state)) {
        title = data.monitor.replay_state === "paused" ? "视频分析暂停" : "视频分析中";
        detail = "摄像头未启动，当前仅分析本地素材。";
      }
    }
    if (body.dataset.page === "images" && !urgent.length && !faults && !running && data.monitor?.mode !== "replay") {
      title = "本地图片检测模式"; detail = "无需摄像头，选择图片即可检测；不启动离人计时与告警。";
    }
    if (urgent.length && acknowledged[String(urgent[0].id)]) detail += " · 已记录确认，风险仍需处理";
    if (urgent.length && urgent[0].suppression_reason) detail += " · " + urgent[0].suppression_reason + "中，继续计时";
    var outage = cameras.find(function (c) { return c.outage_alert; });
    var pending = cameras.filter(function (c) { return c.recovery_pending; });
    if (outage) {
      level = "emergency"; title = "监测中断 · 请立即核查现场";
      detail = outage.name + " · 中断 " + outage.outage_seconds + " 秒 · 用火风险尚未解除";
      if (urgent.length) detail += " · 共 " + urgent.length + " 条警示及以上事件待核查";
    } else if (pending.length) {
      if (!urgent.length) { title = "监测中断 · 风险待核查"; level = "fault"; }
      detail = pending.length + " 台设备保留上次计时，请核查现场并重新启动监测";
    }
    var changed = banner.dataset.level !== level || banner.querySelector("strong").textContent !== title;
    banner.dataset.level = level; text(document.getElementById("alert-title"),title); text(document.getElementById("alert-detail"),detail);
    var tone = level === "emergency" ? "danger" : level === "fault" ? "fault" : level === "ok" ? "ok" : level === "none" ? "muted" : "warn";
    banner.querySelector(".banner-icon").replaceChildren(icon(tone));
    if (changed) { banner.classList.remove("banner-arrived"); requestAnimationFrame(function () { if (RANK[level] >= 2 && motionOK()) banner.classList.add("banner-arrived"); }); announce(title + "，" + detail); }
    document.getElementById("connection-state").replaceChildren(icon("ok"),node("span","","本机服务已连接"));
    var live = cameras.filter(function (c) { return c.source_kind === "live"; });
    var liveCount = live.filter(function (c) { return c.running && c.state !== "fault" && c.state !== "init"; }).length;
    var count = live.length ? "摄像头 " + liveCount + " / " + live.length + " 台运行" : "未登记实时摄像头";
    var other = cameras.filter(function (c) { return c.running && !c.replay && c.source_kind !== "live" && c.state !== "fault"; }).length;
    var simulations = cameras.filter(function (c) { return c.running && !c.replay && c.source_kind === "demo" && c.state !== "fault"; }).length;
    text(document.getElementById("global-counts"),count + (simulations ? " · 仿真压缩计时 " + simulations + " 路" : "") +
      (other > simulations ? " · 其他监测源 " + (other - simulations) + " 路" : "") +
      (data.monitor?.replay_state === "running" ? " · 视频分析中" : data.monitor?.replay_state === "paused" ? " · 视频已暂停" : "") + " · 故障 " + faults);
    document.title = outage ? "【监测中断】" + baseTitle : urgent.length ? "【" + (LABEL[level] || "警示") + "】" + baseTitle : baseTitle;
  }
  function editingResponse(response) {
    var note = response.querySelector('[name="note"]');
    return response.contains(document.activeElement) || (note && note.value) ||
      response.querySelector('[data-submitting="true"]');
  }
  function syncRecordClocks(events) {
    var active = new Map(events.map(function (event) { return [String(event.id),event]; }));
    var ended = false;
    document.querySelectorAll("[data-record-clock]").forEach(function (clock) {
      var event = active.get(clock.dataset.recordClock);
      if (!event) ended = true;
      if (event && Number.isFinite(event.observed_seconds)) text(clock,event.observed_seconds.toFixed(1) + " 秒");
    });
    if (ended && !partialBusy && document.getElementById("events-results")) {
      partial(window.location.href,["events-results"],false).catch(function () {});
    }
    var status = document.getElementById("record-status");
    if (!status || !status.dataset.watchRecord || partialBusy) return;
    var current = active.get(status.dataset.watchRecord);
    var revision = current ? JSON.stringify([current.peak_level,current.acked_at,current.exempt_until,current.repeat_count]) : "ended";
    if (status.dataset.revision === revision) return;
    if (!status.dataset.revision && current && !current.acked_at && !current.exempt_until &&
        status.querySelector("[data-record-clock]") && status.dataset.initialLevel === current.peak_level) {
      status.dataset.revision = revision;
      return;
    }
    var response = document.getElementById("record-response");
    var editing = response && editingResponse(response);
    var ids = ["record-status","record-info","record-frames","record-timeline","record-deliveries"];
    if (!editing) ids.push("record-response");
    else if (!current) {
      var exempt = response.querySelector(".exempt-form");
      if (exempt) exempt.hidden = true;
      text(response.querySelector("[data-exempt-status]"),"观察已结束，仍可提交处置说明。");
    }
    partial(window.location.href,ids,false).then(function () {
      var updated = document.getElementById("record-status");
      if (updated) updated.dataset.revision = revision;
    }).catch(function () { /* Retry on the next successful state poll. */ });
  }
  async function refresh() {
    if (stateRequest || expired || document.hidden || disposed || body.dataset.authenticated !== "true") return;
    stateRequest = true;
    if (retry && failures) { retry.disabled = true; text(retry,"正在重试"); }
    try {
      var response = await request("/api/state",{ headers:{ Accept:"application/json" } });
      if (!response.ok) throw Error("状态请求失败（HTTP " + response.status + "）");
      var data = await response.json();
      if (document.hidden || disposed || expired) return;
      if (!data.monitor || !Array.isArray(data.cameras)) throw Error("无效的状态数据");
      syncRestored(data);
      latestData = data;
      updateMonitorControls(data.monitor);
      syncSources(data);
      if (body.dataset.page === "defense") {
        var replay = data.monitor || {};
        text(document.querySelector("[data-analysis-live]"),replay.enabled ? "设备监测已开启" : "设备监测待机");
        var priority = document.querySelector("[data-voice-priority]");
        if (priority) priority.hidden = !(data.active_events || []).some(function (e) { return e.source_kind === "live"; });
        text(document.querySelector("[data-replay-status]"),({running:"视频分析中",paused:"视频已暂停",ended:"视频播放结束 · 可从头重新分析",fault:"回放异常，请检查素材",stopping:"正在停止回放"})[replay.replay_state] || "回放待机");
        var thresholds = data.replay_thresholds || {};
        text(document.querySelector("[data-replay-thresholds]"),replay.mode === "replay" ? (replay.compressed ? "本次分析阈值 " : "开始时的监测阈值 ") + thresholds.notice_seconds + " / " + thresholds.warning_seconds + " / " + thresholds.emergency_seconds + " 秒" : "");
        document.dispatchEvent(new CustomEvent("stove:replay-state",{detail:data}));
      }
      (data.cameras || []).forEach(function (c) { cameraNames.set(String(c.camera_id),c.name || "未命名设备"); });
      // Seed only real acknowledgement evidence from server-rendered recent records.
      (data.recent_events || []).forEach(function (e) { if (e.acked_at) acknowledged[String(e.id)] = e.peak_level; });
      (data.cameras || []).forEach(function (c) { applyCamera(c,Date.parse(data.server_time)); });
      document.querySelectorAll("[data-camera-name]").forEach(function (el) { text(el,cameraNames.get(el.dataset.cameraName) || "已移除设备"); });
      syncRecordClocks(data.active_events || []);
      updateBanner(data);
      reconcileEventToasts(data.active_events || []);
      (data.active_events || []).forEach(function (event) {
        var id = String(event.id), level = event.current_level || event.peak_level;
        var revision = level + ":" + (event.repeat_count || 0);
        if (event.suppression_reason) {
          seen[id] = revision;
          document.querySelectorAll('.sg-toast[data-event-id="' + id + '"]').forEach(closeToast);
          return;
        }
        if ((RANK[level] || 0) < 1 || seen[id] === revision) return;
        seen[id] = revision;
        toast(level,(event.source_label || "预警") + " · " + LABEL[level] + " · 灶台离人超时",(cameraNames.get(String(event.camera_id)) || "设备") + (event.source_kind === "live" ? " 的离人计时已达阈值，请核对画面并到现场处置。" : " 的离人计时已达阈值，请核对画面。"),event.id);
      });
      document.querySelectorAll("[data-outage-key]").forEach(function (box) {
        if (!(data.cameras || []).some(function (c) {
          return c.outage_alert && box.dataset.outageKey === c.camera_id + ":" + c.outage_since &&
            !(data.active_events || []).some(function (e) { return e.id === c.event_id && e.suppression_reason; });
        })) closeToast(box);
      });
      (data.cameras || []).forEach(function (c) {
        if (!c.outage_alert || (data.active_events || []).some(function (e) {
          return e.id === c.event_id && e.suppression_reason;
        })) return;
        var key = "fault-" + c.camera_id;
        if (seen[key] === c.outage_since) return;
        seen[key] = c.outage_since;
        var box = toast("emergency","监测中断 · 请立即核查",c.name + " 的用火风险尚未解除，请到现场检查。");
        if (box) box.dataset.outageKey = c.camera_id + ":" + c.outage_since;
      });
      store("sg-seen",seen,sessionStorage); store("sg-acknowledged",acknowledged,sessionStorage);
      var signature = JSON.stringify([data.recent_events,data.active_events]);
      if (!hasInitialState) {
        // This first response describes the markup already rendered by the server.
        // Do not replace it during first paint or the count-up animation.
        recentSignature = signature; hasInitialState = true; lastPartialAt = Date.now();
      } else if (document.getElementById("recent-events") && !partialBusy && signature !== recentSignature) {
        recentSignature = signature; partial(window.location.href,["recent-events","overview-metrics"],false).catch(function () { recentSignature = ""; });
      }
    } catch (e) {
      if (!expired && !document.hidden && !disposed) syncFailed();
    } finally {
      stateRequest = false;
      if (retry) { retry.disabled = false; text(retry,"立即重试"); }
      var monitor = latestData?.monitor || {};
      var playing = ["running","paused","stopping"].includes(monitor.replay_state);
      schedule(failures ? Math.min(10000,1000 * Math.pow(2, failures-1)) : playing && body.dataset.page === "defense" ? 400 : !playing && monitor.state === "stopped" ? 3000 : ["overview","defense"].includes(body.dataset.page) ? 1000 : 2500);
    }
  }
  function updateMonitorControls(monitor) {
    if (!monitor) return;
    var state = monitor.state, running = state === "running", stopping = state === "stopping";
    var shortcut = document.querySelector("[data-simulation-only]");
    if (shortcut) shortcut.hidden = state !== "stopped" || !["stopped","ended"].includes(monitor.replay_state);
    document.querySelectorAll("[data-monitor-control]").forEach(function (panel) {
      panel.dataset.monitorState = state;
      text(panel.querySelector("[data-monitor-label]"),running ? "监测运行中" : stopping ? "正在停止监测" : "监测已停止 · 待机");
      text(panel.querySelector("[data-monitor-detail]"),running ? "正在采集已启用的视频源并执行检测。" : stopping ? "正在释放视频源，完成后会自动恢复启动按钮。" : "摄像头待机，视频分析可独立运行。");
      var start = panel.querySelector("[data-monitor-start]"), stop = panel.querySelector("[data-monitor-stop]");
      if (start) start.hidden = running || stopping;
      if (stop) stop.hidden = !running && !stopping;
    });
  }
  function schedule(delay) { clearTimeout(pollTimer); if (!expired && !document.hidden && !disposed && body.dataset.authenticated === "true") pollTimer = setTimeout(refresh,delay); }
  document.addEventListener("visibilitychange",function () {
    clearTimeout(pollTimer);
    if (document.hidden) {
      controllers.forEach(function (controller) { controller.abort(); }); finishNumbers();
      frames.forEach(function (frame) {
        clearTimeout(frame.timer); frame.timer = 0; frame.generation++;
        if (!frame.suspended) frameUnavailable(frame,"paused","页面已隐藏，预览已暂停");
      });
    } else { schedule(0); }
  });
  window.addEventListener("pagehide",function () {
    disposed = true; clearTimeout(pollTimer); controllers.forEach(function (controller) { controller.abort(); });
    frames.forEach(function (frame) { clearTimeout(frame.timer); frame.timer = 0; frame.generation++; frame.etag = null; frame.hasFrame = false; frame.urls.forEach(function (url) { if (url) URL.revokeObjectURL(url); }); frame.urls = [null,null]; });
  });
  window.addEventListener("pageshow",function () { disposed = false; schedule(0); });
  document.querySelectorAll(".camera-card").forEach(function (card) {
    if (card.dataset.acked === "true" && card.dataset.event) acknowledged[card.dataset.event] = card.dataset.level;
    initFrame(card);
  });
  function replaceFrames(target,fresh) {
    var selected = target.querySelector('[data-shot][aria-pressed="true"]');
    var next = selected && fresh.querySelector('[data-shot="'+selected.dataset.shot+'"]:not(:disabled)');
    var focused = target.contains(document.activeElement);
    var zoom = focused && document.activeElement.matches("[data-enlarge]");
    target.replaceWith(fresh);
    if (next) selectShot(next);
    var focusTarget = zoom ? fresh.querySelector("[data-enlarge]") : next;
    if (focused && focusTarget) focusTarget.focus({preventScroll:true});
  }
  function selectShot(button) {
    var area = button.closest("#record-frames"), photo = area.querySelector("#event-snapshot");
    var thumb = button.querySelector("img");
    if (!thumb || !photo) return;
    area.querySelectorAll("[data-shot]").forEach(function (b) { b.setAttribute("aria-pressed",String(b===button)); });
    photo.src = thumb.src; photo.alt = button.dataset.caption; photo.hidden = false;
    area.querySelector("[data-enlarge]").hidden = false;
    text(area.querySelector(".shot-caption"),button.dataset.caption);
  }
  function missingSnapshot(photo) {
    var area = photo.closest("#record-frames");
    if (!area) return;
    var button = area.querySelector("[data-enlarge]");
    if (button) button.hidden = true;
    photo.hidden = true;
    var caption = area.querySelector(".shot-caption");
    var message = "截图暂时无法读取，可能已过保留期。其他记录仍可查看。";
    if (caption) text(caption,message);
    else photo.replaceWith(node("p","muted",message));
  }
  document.addEventListener("error",function (e) {
    if (e.target.id === "event-snapshot") missingSnapshot(e.target);
  },true);
  var snapshot = document.getElementById("event-snapshot");
  if (snapshot && snapshot.complete && !snapshot.naturalWidth) missingSnapshot(snapshot);
  document.addEventListener("click",function (event) {
    var shot = event.target.closest("[data-shot]");
    if (shot && !shot.disabled) { selectShot(shot); return; }
    var button = event.target.closest("[data-enlarge]");
    if (!button) return;
    var source = document.getElementById(button.dataset.enlarge);
    if (!source || !source.naturalWidth) return;
    var dialog = node("dialog","image-viewer"), full = node("img"), close = node("button","btn","关闭大图");
    dialog.setAttribute("aria-label",source.alt);
    full.src = source.src; full.alt = source.alt; close.type = "button";
    close.addEventListener("click",function () { dialog.close(); });
    dialog.addEventListener("click",function (e) { if (e.target === dialog) dialog.close(); });
    dialog.addEventListener("close",function () { dialog.remove(); button.focus(); });
    dialog.append(close,full); document.body.appendChild(dialog); dialog.showModal();
  });
  var imageFile = document.getElementById("detection-file"), imageURL = "";
  var compareButton = document.getElementById("image-compare"), annotatedURL = "";
  var expandImage = document.getElementById("image-expand"), drop = document.getElementById("image-drop");
  function resetComparison() {
    annotatedURL = "";
    if (compareButton) { compareButton.hidden = true; text(compareButton,"查看原图"); }
  }
  if (compareButton) compareButton.addEventListener("click",function () {
    var preview = document.getElementById("image-detection-preview");
    var showOriginal = preview.src !== imageURL;
    preview.src = showOriginal ? imageURL : annotatedURL;
    preview.alt = showOriginal ? "原图预览" : "模型检测结果，含目标框和置信度";
    text(compareButton,showOriginal ? "查看检测框" : "查看原图");
  });
  if (drop) {
    drop.addEventListener("dragover",function (e) {
      e.preventDefault();
      if (!imageFile.disabled) drop.classList.add("is-dragging");
    });
    drop.addEventListener("dragleave",function () { drop.classList.remove("is-dragging"); });
    drop.addEventListener("drop",function (e) {
      e.preventDefault(); drop.classList.remove("is-dragging");
      if (imageFile.disabled || !e.dataTransfer.files.length) return;
      if (e.dataTransfer.files.length !== 1) {
        text(document.getElementById("image-detection-status"),"一次只能选择一张图片，当前选择未更改。"); return;
      }
      imageFile.files = e.dataTransfer.files;
      imageFile.dispatchEvent(new Event("change"));
    });
    var trial = imageFile.form.querySelector('[name="image_model"]');
    if (trial) trial.addEventListener("change",function () {
      if (!imageURL) return;
      resetComparison();
      var preview = document.getElementById("image-detection-preview");
      preview.src = imageURL; preview.alt = "原图预览";
      document.getElementById("image-detection-results").replaceChildren(node("p","muted","已切换模型，请重新检测。"));
      text(document.getElementById("image-detection-status"),"点击开始检测，使用新模型复测当前图片。");
    });
  }
  function imageInputError(file) {
    if (!file) return "请选择一张图片。";
    if (file.size > 10 * 1024 * 1024) return "图片不能超过 10 MB。";
    if (!/\.(jpe?g|png|webp)$/i.test(file.name)) return "仅支持 JPG、PNG 和 WebP 图片。";
    return "";
  }
  if (imageFile) imageFile.addEventListener("change", function () {
    var preview = document.getElementById("image-detection-preview");
    if (imageURL) URL.revokeObjectURL(imageURL);
    imageURL = ""; preview.onerror = null; preview.removeAttribute("src");
    preview.hidden = true;
    document.getElementById("image-placeholder").hidden = false;
    document.getElementById("image-detection-results").replaceChildren(node("p", "muted", "等待检测当前图片。"));
    resetComparison();
    var validation = imageInputError(imageFile.files[0]);
    if (expandImage) expandImage.hidden = !!validation;
    var filename = document.getElementById("image-filename");
    if (filename) text(filename,imageFile.files[0]?.name || "尚未选择图片");
    if (!validation) {
      imageURL = URL.createObjectURL(imageFile.files[0]); preview.src = imageURL;
      preview.alt = "原图预览"; preview.hidden = false;
      document.getElementById("image-placeholder").hidden = true;
      var selectedURL = imageURL;
      preview.onerror = function () {
        if (preview.getAttribute("src") !== selectedURL) return;
        if (expandImage) expandImage.hidden = true;
        preview.hidden = true; document.getElementById("image-placeholder").hidden = false;
        text(document.getElementById("image-detection-status"), "无法预览此图片，请检查文件是否损坏或重新选择。");
      };
    }
    text(document.getElementById("image-detection-status"), validation || "已选择图片，点击开始检测。");
  });
  window.addEventListener("pagehide", function (event) { if (!event.persisted && imageURL) URL.revokeObjectURL(imageURL); });
  async function detectLocalImage(form, button) {
    var file = imageFile.files[0], status = document.getElementById("image-detection-status");
    if (form.dataset.submitting === "true") return;
    var validation = imageInputError(file);
    if (validation) { text(status, validation); return; }
    var chooser = form.querySelector('[name="image_model"]');
    if (chooser) chooser.disabled = true;
    loading(form, true, button); imageFile.disabled = true;
    var originalPreview = document.getElementById("image-detection-preview");
    resetComparison();
    if (imageURL) { originalPreview.src = imageURL; originalPreview.alt = "原图预览，等待本次检测结果"; }
    document.getElementById("image-detection-results").replaceChildren(node("p", "muted", "正在检测当前图片，请稍候。"));
    text(status, "正在加载模型并检测，请稍候。首次加载可能需要更长时间。");
    var controller = new AbortController(), timer = setTimeout(function () { controller.abort(); }, 120000);
    try {
      var encoded = await new Promise(function (resolve, reject) {
        var reader = new FileReader(); reader.onload = function () { resolve(String(reader.result).split(",")[1]); };
        reader.onerror = function () { reject(Error("无法读取本地图片")); }; reader.readAsDataURL(file);
      });
      var response = await fetch(form.action, { method:"POST", credentials:"same-origin", cache:"no-store", signal:controller.signal,
        headers:{ "Content-Type":"application/json", "X-Csrf":csrf }, body:JSON.stringify({ image_base64:encoded, image_model:chooser ? chooser.value : "current" }) });
      if (response.redirected) throw Error("登录已过期，请重新登录");
      var result = await response.json();
      if (!response.ok) throw Error(result.error || "检测失败，请重试");
      var preview = document.getElementById("image-detection-preview"), host = document.getElementById("image-detection-results");
      annotatedURL = result.image;
      if (compareButton) compareButton.hidden = !imageURL;
      if (expandImage) expandImage.hidden = false;
      document.getElementById("image-placeholder").hidden = true;
      preview.src = result.image; preview.alt = "模型检测结果，含目标框和置信度"; preview.hidden = false;
      host.replaceChildren();
      if (result.flame_model) host.appendChild(node("p","hint","本次火焰模型 · " + result.flame_model +
        (result.cookware_model ? "　锅具模型 · " + result.cookware_model : "")));
      [["火焰", "flame", result.flame], ["人体", "person", result.person], ["锅具", "cookware", result.pot]].forEach(function (item) {
        var capability = result.capabilities[item[1]], known = capability === "模型已加载" || capability === "颜色先验兜底";
        var description = !known || item[2] === null || result.error ? "结果未知" : item[2] ? "检测到" : "未检测到";
        var row = node("div", "image-signal");
        row.appendChild(node("strong","",item[0]));
        row.appendChild(node("span",description === "检测到" ? "found" : description === "结果未知" ? "unknown" : "",description));
        var matches = result.boxes.filter(function (box) {
          return (box.label === item[1] || (box.label === "pot" && item[1] === "cookware")) && Number.isFinite(box.confidence);
        });
        if (description === "检测到" && matches.length) {
          var top = matches.reduce(function (best,box) { return Math.max(best,box.confidence); },0);
          row.appendChild(node("span","score",(matches.length > 1 ? "最高 " : "") + (top*100).toFixed(1) + "%"));
        }
        row.appendChild(node("small","",capability || "状态未知"));
        host.appendChild(row);
      });
      host.appendChild(node("p", "hint", "处理尺寸 " + result.width + " × " + result.height + " · 推理耗时 " + result.elapsed_ms + " ms（首次含模型加载，非速度基准）"));
      if (result.original_size[0] !== result.width || result.original_size[1] !== result.height) host.appendChild(node("p", "hint", "原图已等比例缩小或按 EXIF 方向旋转，框坐标对应处理后图片。"));
      if (result.warnings.length) host.appendChild(node("p", "fault-line", "部分检测异常，请检查模型配置。"));
      var table = node("table", ""), head = node("thead", ""), row = node("tr", "");
      ["目标类别", "置信度", "框坐标 (x1,y1,x2,y2)"].forEach(function (label) { var th = node("th", "", label); th.scope = "col"; row.appendChild(th); });
      head.appendChild(row); table.appendChild(head);
      var tbody = node("tbody", "");
      result.boxes.forEach(function (box) { var tr = node("tr", "");
        var label = {flame:"火焰",person:"人体",cookware:"锅具",pot:"锅具"}[box.label];
        [label ? label + " · " + box.label : box.label, (box.confidence * 100).toFixed(1) + "%", box.xyxy.join(", ")].forEach(function (value) { tr.appendChild(node("td", "", value)); }); tbody.appendChild(tr); });
      table.appendChild(tbody);
      if (result.boxes.length) { var wrap = node("div", "table-wrap"), details = node("details","box-list");
        details.open = true;
        details.appendChild(node("summary","","目标明细 · " + result.boxes.length + " 个框"));
        wrap.appendChild(table); details.appendChild(wrap); host.appendChild(details); }
      else host.appendChild(node("p", "muted", "当前阈值下没有目标框，这不表示画面安全。"));
      text(status, "检测完成，共 " + result.boxes.length + " 个目标框。可重新选图或再次检测。");
    } catch (error) {
      var message = error.name === "AbortError" ? "检测超时，请稍后重试。" : error instanceof TypeError ? "无法连接检测服务，请确认本地服务仍在运行。" : error.message;
      text(status, message);
      document.getElementById("image-detection-results").replaceChildren(node("p", "fault-line", "本次检测失败，未产生有效结果。" + message));
    }
    finally { clearTimeout(timer); imageFile.disabled = false; if (chooser) chooser.disabled = false; loading(form, false, button); }
  }
  var videoImport = document.getElementById("video-import-form");
  if (videoImport) videoImport.addEventListener("submit",async function (event) {
    event.preventDefault();
    if (videoImport.dataset.busy === "true") return;
    var input = document.getElementById("video-file"), file = input.files[0], status = document.getElementById("video-import-status"), button = videoImport.querySelector("button");
    if (!file || !file.size || file.size > 256 * 1024 * 1024) { text(status,"请选择非空、256 MB 以内的视频。"); return; }
    videoImport.dataset.busy = "true"; input.disabled = true; loading(videoImport,true,button);
    text(status,"正在传入本机服务并检查视频，完成后不会自动播放。");
    var progress = document.getElementById("video-upload-progress"); progress.hidden = false; progress.value = 0;
    try {
      var result = await new Promise(function (resolve,reject) {
        var xhr = new XMLHttpRequest(); xhr.open("POST","/api/videos/import"); xhr.timeout = 300000;
        xhr.setRequestHeader("Content-Type","application/octet-stream"); xhr.setRequestHeader("X-Csrf",csrf); xhr.setRequestHeader("X-Video-Name",encodeURIComponent(file.name));
        xhr.upload.onprogress = function (event) { if (event.lengthComputable) { progress.value = Math.round(event.loaded / event.total * 100); text(status,"视频传输 " + progress.value + "% · 完成传输后还需解码检查"); } };
        xhr.upload.onload = function () { text(status,"已传入本机，正在检查解码，请稍候。"); progress.removeAttribute("value"); };
        xhr.onload = function () { try { var body = JSON.parse(xhr.responseText); if (xhr.status < 200 || xhr.status >= 300) reject(Error(body.error || "导入失败")); else resolve(body); } catch (_) { reject(Error("导入失败，请检查登录状态与本机服务")); } };
        xhr.onerror = function () { reject(Error("无法连接本机服务")); }; xhr.ontimeout = function () { reject(Error("导入超时，请重试")); }; xhr.send(file);
      });
      window.location.assign(result.next);
    } catch (error) { text(status,error.message); progress.hidden = true; }
    finally { videoImport.dataset.busy = "false"; input.disabled = false; loading(videoImport,false,button); }
  });
  preferences(); firstDraw(); markRows(document); schedule(0);
})();

(function () {
  "use strict";
  var host = document.querySelector("[data-host-resources]");
  if (!host) return;
  var timer, busy = false;
  async function sample() {
    clearTimeout(timer);
    if (document.hidden || busy) return;
    busy = true;
    var controller = new AbortController();
    var timeout = setTimeout(function () { controller.abort(); }, 4000);
    try {
      var response = await fetch("/api/resources", {cache:"no-store", signal:controller.signal});
      if (!response.ok) throw new Error();
      var data = await response.json();
      host.replaceChildren();
      [["CPU",data.cpu],["内存",data.ram],["GPU",data.gpu],["显存",data.used]].forEach(function (pair) {
        var item = document.createElement("strong");
        item.textContent = pair[0]+" · "+(pair[1] == null ? "不可用" : pair[1]+(pair[0]==="显存" ? " / "+data.total+" MiB" : "%"));
        host.appendChild(item);
      });
    } catch (_) { host.textContent = "暂时无法读取主机资源"; }
    finally {
      clearTimeout(timeout);
      busy = false;
      if (!document.hidden) timer = setTimeout(sample,5000);
    }
  }
  document.addEventListener("visibilitychange",sample);
  sample();
})();
