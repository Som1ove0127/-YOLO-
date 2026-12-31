"""Fast human review of the pre-labelled frames produced by harvest.py.

Usage:
    python scripts/expand/review.py --port 8123
    then open http://127.0.0.1:8123

Controls (also shown in the page):
    A / <-      previous frame (saves current edits)
    D / ->      next frame (saves current edits)
    Space/Enter accept as-is and go next
    1 / 2       active class: 1 = flame, 2 = cookware
    drag        draw a new box of the active class
    click       select a box; Delete / X removes it
    right click remove the box under the cursor
    C           clear all boxes on this frame
    Ctrl+Z      undo last change
    E           mark frame as "no target" (saves an empty label file)

Every save rewrites the YOLO txt next to the frame and records the key in
data/processed/r19/review_state.json, so the tool can be closed and resumed.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "r19"
RAW = DATA / "raw"
STATE = DATA / "review_state.json"

LOCK = threading.Lock()


def load_state() -> dict:
    if STATE.is_file():
        return json.loads(STATE.read_text(encoding="utf-8-sig"))
    return {"reviewed": {}, "notes": {}}


def save_state(state: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")


def frame_list(mode: str = "all") -> list[dict]:
    state = load_state()
    out = []
    for line in (RAW / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        rec["reviewed"] = rec["key"] in state["reviewed"]
        out.append(rec)
    out.sort(key=lambda r: (r["key"][1:].split("_")[0].zfill(3), r["seconds"]))
    if mode == "flame":
        out = [r for r in out if r.get("flame", 0) > 0]
    elif mode == "blue":
        out = [r for r in out if "blue_flame" in r.get("video", "")]
    elif mode == "todo":
        out = [r for r in out if not r["reviewed"]]
    return out


def read_label(key: str) -> list[list[float]]:
    p = RAW / "labels" / (key + ".txt")
    boxes = []
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 5:
                boxes.append([int(parts[0]), *[float(v) for v in parts[1:]]])
    return boxes


def write_label(key: str, boxes: list[list[float]]) -> None:
    p = RAW / "labels" / (key + ".txt")
    lines = []
    for cls, cx, cy, w, h in boxes:
        cx = min(max(float(cx), 0.0), 1.0)
        cy = min(max(float(cy), 0.0), 1.0)
        w = min(max(float(w), 0.0005), 1.0)
        h = min(max(float(h), 0.0005), 1.0)
        lines.append("%d %.6f %.6f %.6f %.6f" % (int(cls), cx, cy, w, h))
    p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>扩标注人工校对</title>
<style>
 :root { color-scheme: dark; }
 body { margin:0; background:#14161a; color:#e6e8eb; font:14px/1.5 "Segoe UI","Microsoft YaHei",sans-serif; }
 header { display:flex; gap:14px; align-items:center; padding:8px 14px; background:#1c1f25; border-bottom:1px solid #2c313a; position:sticky; top:0; z-index:5; flex-wrap:wrap; }
 header b { font-size:15px; }
 .pill { padding:2px 9px; border-radius:10px; background:#252a32; }
 .pill.on { background:#2f6fed; color:#fff; }
 #bar { flex:1 1 240px; height:8px; background:#252a32; border-radius:4px; overflow:hidden; }
 #bar > i { display:block; height:100%; background:#3fb950; width:0; }
 main { display:flex; gap:14px; padding:12px 14px; align-items:flex-start; }
 #stage { position:relative; flex:0 0 auto; max-width:calc(100% - 260px); }
 canvas { display:block; width:100%; height:auto; background:#000; border-radius:6px; cursor:crosshair; }
 aside { flex:0 0 240px; background:#1c1f25; border:1px solid #2c313a; border-radius:8px; padding:10px 12px; }
 aside h3 { margin:6px 0 4px; font-size:13px; color:#9aa4b2; font-weight:600; letter-spacing:.04em; }
 kbd { background:#252a32; border:1px solid #39404b; border-bottom-width:2px; border-radius:4px; padding:0 5px; font:12px ui-monospace; }
 #meta { font:12px ui-monospace; color:#9aa4b2; white-space:pre-wrap; }
 #toast { position:fixed; left:50%; bottom:26px; transform:translateX(-50%); background:#2f6fed; color:#fff; padding:7px 14px; border-radius:8px; opacity:0; transition:.2s; pointer-events:none; }
 #toast.show { opacity:.96; }
 .k { margin:3px 0; }
</style></head><body>
<header>
  <b>扩标注人工校对</b>
  <span class="pill" id="idx">-/-</span>
  <span class="pill" id="cls-f">火焰</span>
  <span class="pill" id="cls-p">锅具</span>
  <div id="bar"><i></i></div>
  <span class="pill" id="done">已校对 0</span>
  <span class="f pill on" data-mode="all">全部 622</span>
  <span class="f pill" data-mode="flame">含火焰候选</span>
  <span class="f pill" data-mode="blue">蓝焰片段</span>
  <span class="f pill" data-mode="todo">未校对</span>
</header>
<main>
  <div id="stage"><canvas id="cv"></canvas></div>
  <aside>
    <h3>当前帧</h3>
    <div id="meta">加载中…</div>
    <h3>操作</h3>
    <div class="k"><kbd>A</kbd> <kbd>D</kbd> 上/下一帧（自动保存）</div>
    <div class="k"><kbd>空格</kbd> 原样接受，下一帧</div>
    <div class="k"><kbd>1</kbd> 火焰 · <kbd>2</kbd> 锅具</div>
    <div class="k">拖拽画框 · 点击选中</div>
    <div class="k"><kbd>Del</kbd> <kbd>X</kbd> 删除 · 右键删框下框</div>
    <div class="k"><kbd>C</kbd> 清空 · <kbd>Ctrl+Z</kbd> 撤销</div>
    <div class="k"><kbd>E</kbd> 本帧无目标</div>
  </aside>
</main>
<div id="toast"></div>
<script>
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
let list = [], pos = 0, img = null, boxes = [], sel = -1, activeCls = 0, dirty = false, undo = [];
let drag = null;

const CLASSES = [{name:'火焰', color:'#ff5c5c'}, {name:'锅具', color:'#38d67a'}];

function toast(msg){ const t=document.getElementById('toast'); t.textContent=msg; t.classList.add('show'); clearTimeout(t._t); t._t=setTimeout(()=>t.classList.remove('show'),1100); }
function cur(){ return list[pos]; }

async function boot(){
  await setMode('all');
}

let mode = 'all';
async function setMode(m){
  mode = m;
  list = await (await fetch('/api/list?mode=' + m)).json();
  const firstUn = list.findIndex(r=>!r.reviewed);
  pos = firstUn < 0 ? 0 : firstUn;
  updateHud(); await load();
}

function updateHud(){
  const r = cur();
  const done = list.filter(x=>x.reviewed).length;
  document.getElementById('idx').textContent = list.length ? (pos+1) + '/' + list.length : '0/0';
  document.getElementById('done').textContent = '已校对 ' + done;
  document.getElementById('bar').firstElementChild.style.width =
    (list.length ? 100*done/list.length : 0).toFixed(1) + '%';
  document.querySelectorAll('.f').forEach(el=>el.classList.toggle('on', el.dataset.mode === mode));
  document.getElementById('cls-f').classList.toggle('on', activeCls===0);
  document.getElementById('cls-p').classList.toggle('on', activeCls===1);
  if(!r) return;
  document.getElementById('meta').textContent =
    r.video.split('/').pop() + '\n' + r.seconds.toFixed(1) + ' s  ' + r.size[0] + '×' + r.size[1] +
    '\n预标注: 火焰 ' + r.flame + ' · 锅具 ' + r.pot + (r.reviewed ? '\n状态: 已校对' : '\n状态: 待校对');
}

async function load(){
  const r = cur(); if(!r) return;
  dirty = false; sel = -1; undo = [];
  img = new Image();
  img.onload = () => {
    const maxW = Math.min(window.innerWidth - 320, img.naturalWidth);
    cv.width = maxW; cv.height = Math.round(maxW * img.naturalHeight / img.naturalWidth);
    draw();
  };
  img.src = '/img/' + encodeURIComponent(r.key) + '.jpg';
  boxes = await (await fetch('/api/label?key=' + encodeURIComponent(r.key))).json();
  updateHud();
}

function draw(){
  if(!img || !img.complete) return;
  ctx.clearRect(0,0,cv.width,cv.height);
  ctx.drawImage(img,0,0,cv.width,cv.height);
  boxes.forEach((b,i)=>{
    const [cls,cx,cy,w,h] = b;
    const x = (cx-w/2)*cv.width, y = (cy-h/2)*cv.height, bw = w*cv.width, bh = h*cv.height;
    ctx.lineWidth = i===sel ? 3 : 2;
    ctx.strokeStyle = CLASSES[cls] ? CLASSES[cls].color : '#fff';
    ctx.strokeRect(x,y,bw,bh);
    ctx.fillStyle = 'rgba(0,0,0,.6)';
    ctx.fillRect(x, Math.max(0,y-16), 22, 16);
    ctx.fillStyle = CLASSES[cls] ? CLASSES[cls].color : '#fff';
    ctx.font = '12px ui-monospace';
    ctx.fillText(String(cls), x+3, Math.max(12,y-4));
  });
  if(drag && drag.w > 0){
    ctx.setLineDash([6,4]); ctx.strokeStyle = CLASSES[activeCls].color; ctx.lineWidth = 2;
    ctx.strokeRect(drag.x, drag.y, drag.w, drag.h); ctx.setLineDash([]);
  }
}

function hits(px, py){
  const x = px/cv.width, y = py/cv.height;
  for(let i=boxes.length-1;i>=0;i--){
    const [c,cx,cy,w,h] = boxes[i];
    if(Math.abs(x-cx) <= w/2 && Math.abs(y-cy) <= h/2) return i;
  }
  return -1;
}

cv.addEventListener('mousedown', e=>{
  const r = cv.getBoundingClientRect();
  const px = (e.clientX-r.left)*cv.width/r.width, py = (e.clientY-r.top)*cv.height/r.height;
  if(e.button === 2) return;
  const hit = hits(px, py);
  if(hit >= 0 && !e.shiftKey){ sel = hit; draw(); return; }
  drag = {x:px, y:py, w:0, h:0};
});
cv.addEventListener('mousemove', e=>{
  if(!drag) return;
  const r = cv.getBoundingClientRect();
  const px = (e.clientX-r.left)*cv.width/r.width, py = (e.clientY-r.top)*cv.height/r.height;
  drag.w = px - drag.x; drag.h = py - drag.y; draw();
});
cv.addEventListener('mouseup', e=>{
  if(!drag) return;
  const d = drag; drag = null;
  const w = Math.abs(d.w)/cv.width, h = Math.abs(d.h)/cv.height;
  if(w < 0.01 || h < 0.01){ draw(); return; }
  undo.push(JSON.parse(JSON.stringify(boxes)));
  boxes.push([activeCls, (Math.min(d.x, d.x+d.w)+Math.abs(d.w)/2)/cv.width, (Math.min(d.y, d.y+d.h)+Math.abs(d.h)/2)/cv.height, w, h]);
  sel = boxes.length-1; dirty = true; draw();
});
cv.addEventListener('contextmenu', e=>{
  e.preventDefault();
  const r = cv.getBoundingClientRect();
  const hit = hits((e.clientX-r.left)*cv.width/r.width, (e.clientY-r.top)*cv.height/r.height);
  if(hit >= 0){ undo.push(JSON.parse(JSON.stringify(boxes))); boxes.splice(hit,1); sel = -1; dirty = true; draw(); }
});

async function save(markEmpty){
  const r = cur(); if(!r) return;
  const body = {key: r.key, boxes: markEmpty ? [] : boxes};
  await fetch('/api/save', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
  r.reviewed = true; dirty = false;
}
async function go(delta){
  if(!list.length) return;
  await save(false);
  pos = Math.min(list.length-1, Math.max(0, pos + delta));
  await load();
}

document.addEventListener('keydown', async e=>{
  if(e.target.tagName === 'INPUT') return;
  const k = e.key;
  if(k === 'a' || k === 'A' || k === 'ArrowLeft'){ e.preventDefault(); await go(-1); }
  else if(k === 'd' || k === 'D' || k === 'ArrowRight'){ e.preventDefault(); await go(1); }
  else if(k === ' ' || k === 'Enter'){ e.preventDefault(); await save(false); await go(1); }
  else if(k === '1'){ activeCls = 0; updateHud(); }
  else if(k === '2'){ activeCls = 1; updateHud(); }
  else if(k === 'Delete' || k === 'x' || k === 'X'){
    if(sel >= 0){ undo.push(JSON.parse(JSON.stringify(boxes))); boxes.splice(sel,1); sel = -1; dirty = true; draw(); }
  }
  else if(k === 'c' || k === 'C'){ undo.push(JSON.parse(JSON.stringify(boxes))); boxes = []; sel = -1; dirty = true; draw(); }
  else if(k === 'e' || k === 'E'){ await save(true); await go(1); }
  else if((e.ctrlKey || e.metaKey) && (k === 'z' || k === 'Z')){ if(undo.length){ boxes = undo.pop(); sel = -1; dirty = true; draw(); } }
});
window.addEventListener('resize', ()=>{ const r=cv.width; if(img){ const maxW = Math.min(window.innerWidth-320, img.naturalWidth); cv.width=maxW; cv.height=Math.round(maxW*img.naturalHeight/img.naturalWidth); draw(); } });
document.querySelectorAll('.f').forEach(el=>{ el.style.cursor='pointer'; el.onclick=()=>setMode(el.dataset.mode); });
boot();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    server_version = "ReviewTool/1.0"

    def log_message(self, fmt, *args):  # noqa: A003
        pass

    def _send(self, code, body: bytes, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        u = urlparse(self.path)
        if u.path == "/":
            return self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        if u.path == "/api/list":
            mode = parse_qs(u.query).get("mode", ["all"])[0]
            return self._send(200, json.dumps(frame_list(mode), ensure_ascii=False).encode("utf-8"))
        if u.path == "/api/label":
            key = parse_qs(u.query).get("key", [""])[0]
            return self._send(200, json.dumps(read_label(key)).encode("utf-8"))
        if u.path == "/img" or u.path.startswith("/img/"):
            if u.path.startswith("/img/"):
                key = unquote(u.path[len("/img/"):])
                if key.endswith(".jpg"):
                    key = key[:-4]
            else:
                key = parse_qs(u.query).get("key", [""])[0]
            p = RAW / "images" / (key + ".jpg")
            if not p.is_file() or "/" in key or "\\" in key:
                return self._send(404, b"{}")
            ctype = mimetypes.guess_type(p.name)[0] or "image/jpeg"
            return self._send(200, p.read_bytes(), ctype)
        return self._send(404, b"{}")

    def do_POST(self):  # noqa: N802
        if self.path != "/api/save":
            return self._send(404, b"{}")
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n) or b"{}")
        key = str(body.get("key", ""))
        boxes = body.get("boxes") or []
        try:
            with LOCK:
                write_label(key, boxes)
                state = load_state()
                state["reviewed"][key] = len(boxes)
                save_state(state)
        except Exception as exc:  # noqa: BLE001
            print("save failed for %r: %s" % (key, exc), flush=True)
            return self._send(500, json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False).encode("utf-8"))
        return self._send(200, b'{"ok":true}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    if not (RAW / "manifest.jsonl").is_file():
        raise SystemExit("manifest.jsonl 不存在，请先运行 scripts/expand/harvest.py")
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print("review tool: http://%s:%d  (Ctrl+C 退出)" % (args.host, args.port), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
