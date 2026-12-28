/* 灶台守护控制台：实时画面轮询 + 浏览器提示 + 本地蜂鸣。无外部依赖。 */
(function () {
  "use strict";

  var csrfMeta = document.querySelector('meta[name="csrf"]');
  var csrf = csrfMeta ? csrfMeta.content : "";
  var LEVEL_RANK = { none: 0, notice: 1, warning: 2, emergency: 3 };
  var audioCtx = null;
  var lastEmergencyBeep = 0;
  var seen = {};
  try {
    seen = JSON.parse(sessionStorage.getItem("sg-seen") || "{}") || {};
  } catch (err) {
    seen = {};
  }

  // ------------------------------------------------------------------ helpers
  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text) node.textContent = text;
    return node;
  }

  function toast(level, title, body, eventId) {
    var host = document.getElementById("sg-toasts");
    if (!host) {
      host = el("div", "");
      host.id = "sg-toasts";
      document.body.appendChild(host);
    }
    var box = el("div", "sg-toast " + level);
    box.appendChild(el("strong", "", title));
    if (body) box.appendChild(el("div", "", body));
    var actions = el("div", "sg-toast-actions");
    if (eventId) {
      var ack = el("button", "", "已查看并确认");
      ack.type = "button";
      ack.addEventListener("click", function () {
        fetch("/api/ack", {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Csrf": csrf },
          body: JSON.stringify({ event_id: eventId })
        }).then(function () {
          box.remove();
        }).catch(function () {
          box.remove();
        });
      });
      actions.appendChild(ack);
    }
    var close = el("button", "", "关闭");
    close.type = "button";
    close.addEventListener("click", function () {
      box.remove();
    });
    actions.appendChild(close);
    box.appendChild(actions);
    host.appendChild(box);
    window.setTimeout(function () {
      if (box.parentNode) box.remove();
    }, level === "emergency" ? 30000 : 12000);
  }

  function beep(level) {
    try {
      if (!audioCtx) {
        var Ctor = window.AudioContext || window.webkitAudioContext;
        if (!Ctor) return;
        audioCtx = new Ctor();
      }
      if (audioCtx.state === "suspended") audioCtx.resume();
      var patterns = {
        notice: [[880, 0.12]],
        warning: [[880, 0.14], [660, 0.14], [880, 0.14]],
        emergency: [[988, 0.18], [740, 0.18], [988, 0.18], [740, 0.18], [988, 0.26]]
      };
      var pattern = patterns[level] || patterns.notice;
      var start = audioCtx.currentTime;
      var gain = audioCtx.createGain();
      gain.gain.value = 0.22;
      gain.connect(audioCtx.destination);
      pattern.forEach(function (step) {
        var osc = audioCtx.createOscillator();
        osc.type = "sine";
        osc.frequency.value = step[0];
        osc.connect(gain);
        osc.start(start);
        osc.stop(start + step[1]);
        start += step[1] + 0.06;
      });
    } catch (err) {
      /* 浏览器禁止自动播放时忽略，页面提示仍然可见 */
    }
  }

  // -------------------------------------------------------------- confirm
  document.addEventListener("submit", function (event) {
    var form = event.target;
    if (form && form.dataset && form.dataset.confirm) {
      if (!window.confirm(form.dataset.confirm)) {
        event.preventDefault();
      }
    }
  });

  // ------------------------------------------------------------- refresh
  async function refresh() {
    var response = await fetch("/api/state", { headers: { Accept: "application/json" } });
    if (!response.ok) return;
    var data = await response.json();
    var cameras = data.cameras || [];

    cameras.forEach(function (camera) {
      var img = document.querySelector('img[data-live-frame="' + camera.camera_id + '"]');
      if (img && camera.running) {
        img.src = "/api/frame/" + encodeURIComponent(camera.camera_id) + "?t=" + Date.now();
      }
    });

    var active = data.active_events || [];
    var urgent = active.filter(function (event) {
      return LEVEL_RANK[event.peak_level] >= LEVEL_RANK.warning;
    });
    var hottest = urgent.sort(function (a, b) {
      return LEVEL_RANK[b.peak_level] - LEVEL_RANK[a.peak_level];
    })[0];
    if (hottest) {
      document.title = "【" + (hottest.peak_level === "emergency" ? "紧急" : "警示") + "】灶台守护";
    } else {
      document.title = "灶台守护";
    }

    active.forEach(function (event) {
      var key = String(event.id);
      var level = event.peak_level;
      if (seen[key] === level) return;
      if (LEVEL_RANK[level] >= LEVEL_RANK.warning) {
        var label = level === "emergency" ? "紧急" : "警示";
        toast(
          level,
          label + "：灶台可能处于离人状态",
          "摄像头 " + event.camera_id + " 的离人计时已超过阈值，请立即查看。点击「已查看并确认」可暂停非紧急提醒。",
          event.id
        );
        beep(level);
      }
      seen[key] = level;
    });

    var emergency = active.some(function (event) {
      return event.peak_level === "emergency";
    });
    var now = Date.now();
    if (emergency && now - lastEmergencyBeep > 10000) {
      lastEmergencyBeep = now;
      beep("emergency");
    }

    try {
      sessionStorage.setItem("sg-seen", JSON.stringify(seen));
    } catch (err) {
      /* 隐私模式下忽略 */
    }
  }

  window.setInterval(function () {
    refresh().catch(function () {
      /* 网络抖动时下一轮再试 */
    });
  }, 2500);

  refresh().catch(function () {});

  // 首次交互后再允许发声（浏览器自动播放策略）。
  document.addEventListener(
    "click",
    function () {
      if (audioCtx && audioCtx.state === "suspended") audioCtx.resume();
    },
    { once: true }
  );
})();
