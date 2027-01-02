/* Exercise the production preview functions with a small deterministic DOM stub. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');

const source = fs.readFileSync(path.join(__dirname, '../src/stove_guard/web/static/app.js'), 'utf8');
const previewFunctions = source.slice(source.indexOf('  function initFrame('), source.indexOf('  function applyCamera('));

function harness(state = 'monitoring') {
  const now = { value: 100000 }, timers = new Map(), requests = [], revoked = [];
  let nextId = 0, blobId = 0;
  const context = {
    document: { hidden: false }, disposed: false, frames: new Map(),
    Date: { now: () => now.value },
    text: (element, value) => { if (element) element.textContent = value; },
    URL: { createObjectURL: () => 'blob:' + (++blobId), revokeObjectURL: url => revoked.push(url) },
    requestAnimationFrame: callback => callback(),
    setTimeout: (callback, delay) => { const id = ++nextId; timers.set(id, { callback, delay }); return id; },
    clearTimeout: id => timers.delete(id),
    request: async (url, options) => { requests.push({ url, options }); return response(200, 0); }
  };
  vm.createContext(context);
  vm.runInContext(previewFunctions, context);
  function image(current) {
    const classes = new Set(current ? ['is-current'] : []);
    return { src: current ? '/api/frame/1' : '', decodes: 0,
      classList: { add: x => classes.add(x), remove: x => classes.delete(x), contains: x => classes.has(x) },
      async decode() { this.decodes++; },
      getAttribute(name) { return name === 'src' ? this.src : null; },
      removeAttribute(name) { if (name === 'src') this.src = ''; }
    };
  }
  function makeFrame(id = '1') {
    const labels = new Map();
    return { camera: { camera_id: id, state, preview_ts: 100 }, running: true, busy: false,
      hasFrame: true, generation: 0, index: 0, urls: [null, null], etag: null,
      stamp: 100000, stateAt: 100000, clockOffset: 0, interval: 200, timer: 0,
      images: [image(true), image(false)],
      shell: { dataset: {}, querySelector(selector) { if (!labels.has(selector)) labels.set(selector, { textContent: '' }); return labels.get(selector); } }
    };
  }
  return { context, now, timers, requests, revoked, frame: makeFrame(), makeFrame };
}

function response(status, age, etag = '"frame"') {
  const headers = new Map([['Content-Type', 'image/jpeg'], ['X-Frame-Age', String(age)], ['ETag', etag]]);
  return { status, ok: status === 200, headers: { get: name => headers.has(name) ? headers.get(name) : null }, blob: async () => ({}) };
}

test('fault and recovery confirmation still display successive frames with fault warning', async () => {
  const h = harness('fault');
  await h.context.loadFrame(h.frame);
  assert.equal(h.frame.index, 1);
  assert.equal(h.frame.shell.dataset.frameState, 'fault');
  assert.match(h.frame.shell.querySelector('[data-live-label]').textContent, /判定不可用/);
  await h.context.loadFrame(h.frame);
  assert.equal(h.frame.index, 0);
  assert.equal(h.requests.length, 2);
  assert.equal(h.requests[1].options.headers['If-None-Match'], '"frame"');
  assert.equal(h.frame.healthy, false);
});

test('preview timer fetches independently without a new state poll', async () => {
  const h = harness();
  h.context.scheduleFrame(h.frame, 0);
  for (let i = 0; i < 6; i++) {
    const task = h.timers.get(h.frame.timer);
    h.timers.delete(h.frame.timer);
    await task.callback();
    h.now.value += 200;
  }
  assert.equal(h.requests.length, 6);
  assert.equal(h.timers.size, 1);
  assert.equal(h.timers.get(h.frame.timer).delay, 200);
});

test('304 preserves the displayed image and its real capture age', async () => {
  const h = harness();
  h.context.request = async () => response(304, 10);
  await h.context.loadFrame(h.frame);
  assert.equal(h.frame.index, 0);
  assert.equal(h.frame.images[1].decodes, 0);
  assert.equal(h.frame.stamp, 90000);
  assert.equal(h.frame.shell.dataset.frameState, 'stale');
});

test('hidden and stopped previews do not request or schedule frames', async () => {
  const h = harness();
  h.context.document.hidden = true;
  h.context.scheduleFrame(h.frame, 0);
  await h.context.loadFrame(h.frame);
  assert.equal(h.timers.size, 0);
  assert.equal(h.requests.length, 0);
  h.context.document.hidden = false;
  h.frame.running = false;
  h.context.scheduleFrame(h.frame, 0);
  await h.context.loadFrame(h.frame);
  assert.equal(h.requests.length, 0);
});

test('cancel during image decode keeps current image and releases staged blob', async () => {
  const h = harness();
  let release;
  const started = new Promise(resolve => {
    h.frame.images[1].decode = () => { resolve(); return new Promise(done => { release = done; }); };
  });
  const loading = h.context.loadFrame(h.frame);
  await started;
  h.frame.generation++;
  release();
  await loading;
  assert.equal(h.frame.index, 0);
  assert.equal(h.frame.images[1].src, '');
  assert.deepEqual(h.revoked, ['blob:1']);
  assert.equal(h.frame.busy, false);
});

test('one failed camera does not prevent another camera updating', async () => {
  const h = harness(), second = h.makeFrame('2');
  h.context.request = async url => { if (url.endsWith('/1')) throw Error('offline'); return response(200, 0); };
  await Promise.all([h.context.loadFrame(h.frame), h.context.loadFrame(second)]);
  assert.equal(h.frame.shell.dataset.frameState, 'stale');
  assert.equal(second.shell.dataset.frameState, 'ready');
  assert.equal(second.index, 1);
});

test('fresh frames cannot mark an expired monitoring state as healthy', async () => {
  const h = harness();
  h.now.value += 7000;
  await h.context.loadFrame(h.frame);
  assert.equal(h.frame.shell.dataset.frameState, 'stale');
  assert.match(h.frame.shell.querySelector('[data-frame-message]').textContent, /状态尚未同步/);
});

test('decode failure retains an opaque current frame and recovers on next fetch', async () => {
  const h = harness();
  h.frame.images[1].decode = async () => { throw Error('bad jpeg'); };
  await h.context.loadFrame(h.frame);
  assert.equal(h.frame.index, 0);
  assert.equal(h.frame.images[0].classList.contains('is-current'), true);
  assert.equal(h.frame.images[1].classList.contains('is-current'), false);
  assert.equal(h.frame.images[1].src, '');
  h.frame.images[1].decode = async () => {};
  await h.context.loadFrame(h.frame);
  assert.equal(h.frame.index, 1);
  assert.equal(h.frame.images[0].classList.contains('is-current'), false);
  assert.equal(h.frame.images[1].classList.contains('is-current'), true);
});

test('live frame CSS forbids opacity interpolation that dims every swap', () => {
  const css = fs.readFileSync(path.join(__dirname, '../src/stove_guard/web/static/app.css'), 'utf8');
  const rules = [...css.matchAll(/\.frame-layer\s*\{([^}]+)\}/g)].map(match => match[1]);
  assert.ok(rules.length >= 1);
  assert.match(rules.at(-1), /transition\s*:\s*none/);
});

test('one event keeps one toast as it escalates and retains the focused button', () => {
  function element(tag, className = '', value = '') {
    return {tag, className, textContent:value, dataset:{}, children:[], attributes:{},
      append(...items) { this.children.push(...items); },
      appendChild(item) { this.children.push(item); },
      replaceChildren(...items) { this.children = items; },
      setAttribute(key, val) { this.attributes[key] = val; },
      addEventListener() {},
      contains(other) { return this === other || this.children.some(child => child.contains && child.contains(other)); },
      querySelector(selector) {
        for (const child of this.children) {
          if (selector === child.tag || selector.startsWith('.') && child.className.split(' ').includes(selector.slice(1))) return child;
          const found = child.querySelector && child.querySelector(selector);
          if (found) return found;
        }
        return null;
      }
    };
  }
  const closed = [], host = element('div'), context = {
    node:element, icon:() => element('svg'), motionOK:() => false,
    closeToast:box => closed.push(box),
    text:(el, value) => { el.textContent = value; },
    document:{activeElement:element('body'),getElementById:() => host,createTextNode:value => element('text','',value)}
  };
  vm.createContext(context);
  vm.runInContext(source.slice(source.indexOf('  function toast('),source.indexOf('  function ackFeedback(')),context);
  context.toast('notice','提示','first',42);
  const box = host.children[0], button = box.querySelector('button');
  context.document.activeElement = button;
  context.toast('warning','警示','second',42);
  context.toast('emergency','紧急','third',42);
  assert.equal(host.children.length,1);
  assert.equal(host.children[0],box);
  assert.equal(box.querySelector('button'),button);
  assert.equal(context.document.activeElement,button);
  assert.equal(box.dataset.level,'emergency');
  assert.equal(box.attributes.role,'alert');
  assert.equal(box.querySelector('.sg-toast-detail').textContent,'third');
  context.reconcileEventToasts([]);
  assert.equal(closed.length,0,'Do not dismiss a focused action when an event ends.');
  context.document.activeElement = element('body');
  context.reconcileEventToasts([{id:42}]);
  assert.equal(closed.length,0);
  context.reconcileEventToasts([]);
  assert.equal(closed.length,1,'Ended-event popup should leave without acknowledging the record.');
});

test('navigation carries the old tab position once, without intercepting the link', () => {
  const data = new Map(), classes = new Set(), styles = new Map();
  let left = 12, click;
  const active = {
    closest: () => null, classList: {add: x => classes.add(x)},
    style: {setProperty: (k,v) => styles.set(k,v)},
    getBoundingClientRect: () => ({left,bottom:50,width:70})
  };
  const bar = {querySelector: () => active, addEventListener: (_,fn) => {click=fn;}};
  const context = {
    document: {querySelector: () => bar, getElementById: () => ({...active,addEventListener(){}})},
    sessionStorage: {removeItem: k => data.delete(k)},
    readJSON: k => JSON.parse(data.get(k) || '{}'), store: (k,v) => data.set(k,v),
    motionOK: () => true, location: {origin:'http://localhost',pathname:'/'}
  };
  vm.createContext(context);
  vm.runInContext(source.slice(source.indexOf('  function animateNavigation('),source.indexOf('  function setupKitchenPreview(')),context);
  context.animateNavigation();
  const event = {target:{closest: () => ({origin:context.location.origin,pathname:'/images'})}};
  click({...event,ctrlKey:true});
  assert.equal(data.size,0);
  click(event);
  left = 212;
  context.location.pathname = '/images';
  context.animateNavigation();
  assert.equal(styles.get('--nav-x'),'-200px');
  assert.ok(classes.has('page-arrived'));
  assert.equal(data.size,0);
});

test('idle kitchen preview pauses offscreen, on reduced motion and during monitoring', async () => {
  let intersection, refresh, toggle, motion = true;
  const card = {dataset:{running:'false'}}, button = {addEventListener(_,fn){toggle=fn;}};
  const vapour = {}, shell = {
    dataset:{frameState:'off'},
    querySelector: selector => selector === '.preview-toggle' ? button :
      selector === '.sim-vapour' ? vapour : null
  };
  const video = {
    closest: selector => selector === '.preview-shell' ? shell : card,
    classList:{toggle(){}}, dataset:{clip:'kitchen-loop.mp4'}, paused:true,
    hasAttribute(){return !!this.src;}, addEventListener(){},
    async play(){this.paused=false;}, pause(){this.paused=true;}
  };
  const context = {
    document:{hidden:false,addEventListener(){}},window:{addEventListener(){}},
    body:{},reduced:{addEventListener(){}},disposed:false,sessionStorage:{},readJSON:()=>false,store(){},
    text:(el,value)=>{el.textContent=value;}, motionOK:()=>motion,
    IntersectionObserver:class {constructor(fn){intersection=fn;} observe(){}},
    ResizeObserver:class {observe(){}},
    MutationObserver:class {constructor(fn){refresh=fn;} observe(){}}
  };
  vm.createContext(context);
  vm.runInContext(source.slice(source.indexOf('  function setupKitchenPreview('),source.indexOf('  animateNavigation();')),context);
  context.setupKitchenPreview(video);
  assert.equal(video.src,undefined);
  intersection([{isIntersecting:true}]);
  assert.equal(video.paused,false);
  assert.equal(video.muted,true);
  await new Promise(resolve=>setImmediate(resolve));
  toggle();
  assert.equal(video.paused,true);
  toggle();
  assert.equal(video.paused,false);
  await new Promise(resolve=>setImmediate(resolve));
  intersection([{isIntersecting:false}]);
  assert.equal(video.paused,true);
  motion=false;
  intersection([{isIntersecting:true}]);
  assert.equal(video.paused,true);
  assert.equal(button.hidden,true);
  motion=true;
  refresh();
  assert.equal(video.paused,false);
  card.dataset.running='true';
  refresh();
  assert.equal(video.paused,true);
  assert.equal(button.hidden,true);
});


test('EOF restores the cached last frame after reload and then stops requesting frames', async () => {
  const h = harness();
  h.frame.running = false;
  h.frame.hasFrame = false;
  h.frame.camera.playback_ended = true;
  await h.context.syncStill(h.frame);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(h.frame.shell.dataset.frameState, 'ended');
  assert.equal(h.frame.hasFrame, true);
  assert.equal(h.frame.shell.querySelector('[data-frame-age]').textContent, '末帧定格');
  h.context.syncStill(h.frame);
  h.context.scheduleFrame(h.frame, 0);
  assert.equal(h.requests.length, 1);
  assert.equal(h.timers.size, 0);
});

test('EOF during an in-flight preview fetch still requests the final frame exactly once', async () => {
  const h = harness();
  const pending = h.context.loadFrame(h.frame);
  h.frame.running = false;
  h.frame.camera.playback_ended = true;
  h.frame.camera.preview_ts = 101;
  h.context.syncStill(h.frame);
  await pending;
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(h.frame.stillStamp, 101);
  assert.equal(h.frame.shell.dataset.frameState, 'ended');
  assert.equal(h.requests.length, 2);
  assert.equal(h.timers.size, 0);
});

test('replay limits follow the selected stream and remain on its final frame only on the player',()=>{
  const scope={};vm.runInNewContext(previewFunctions,scope);
  const data={monitor:{mode:'replay',camera_id:'4'},replay_thresholds:{emergency_seconds:8},configured_thresholds:{emergency_seconds:240}};
  assert.equal(scope.cameraLimits(data,{camera_id:4,running:true},false).emergency_seconds,8);
  assert.equal(scope.cameraLimits(data,{camera_id:2,running:true},false).emergency_seconds,240);
  assert.equal(scope.cameraLimits(data,{camera_id:4,running:false},false).emergency_seconds,240);
  assert.equal(scope.cameraLimits(data,{camera_id:4,running:false},true).emergency_seconds,8);
});

test('frame summary uses percent labels, counts all boxes and warns on empty results',()=>{
  const scope={};vm.runInNewContext(previewFunctions,scope);
  assert.match(scope.frameScores([]),/未检出不代表安全/);
  assert.match(scope.frameScores([{label:'cookware',confidence:0.723}]),/锅具 72.3%/);
  assert.match(scope.frameScores(Array(8).fill({label:'flame',confidence:.89})),/8 个目标.*…/);
});

test('overview keeps video archives off the live feed while exposing running and faulted sources',()=>{
  const cards=['live','demo','video','video'].map((kind,i)=>({dataset:{kind,camera:String(i)},classList:{contains(){return false;}}}));
  const buttons=['all','real','demo','video'].map(view=>({dataset:{view},setAttribute(){}}));
  const group={querySelectorAll:()=>buttons};
  const scope={sourceGroup:group,sourceView:'all',sourceSignature:'',frames:new Map(),scheduleFrame(){},
    document:{querySelectorAll:()=>cards,querySelector:()=>({})}};
  vm.runInNewContext(source.slice(source.indexOf('  function syncSources('),source.indexOf('  if (sourceGroup) {')),scope);
  const data={cameras:cards.map((c,i)=>({camera_id:i,running:false})),active_events:[]};
  data.cameras[2].playback_ended=true;
  scope.syncSources(data);
  assert.deepEqual(cards.map(c=>c.hidden),[false,false,true,true]);
  data.cameras[3].running=true;
  data.cameras[2].state='fault';
  scope.syncSources(data);
  assert.deepEqual(cards.map(c=>c.hidden),[false,false,false,false]);
  scope.sourceView='real';
  scope.syncSources(data);
  assert.deepEqual(cards.map(c=>c.hidden),[false,true,true,true]);
  scope.sourceView='video';
  data.cameras[3].running=false;
  data.cameras[2].state='init';
  scope.syncSources(data);
  assert.equal(scope.sourceView,'all');
  assert.deepEqual(cards.map(c=>c.hidden),[false,false,true,true]);
});

test('simulation limits survive mixed sources, replay takeover and return to standby',()=>{
  const scope={};vm.runInNewContext(previewFunctions,scope);
  const data={monitor:{mode:'replay',camera_id:'1'},replay_thresholds:{emergency_seconds:4},
    simulation_thresholds:{emergency_seconds:24},configured_thresholds:{emergency_seconds:180}};
  const camera={camera_id:1,source_kind:'demo',thresholds:data.replay_thresholds,running:false};
  assert.equal(scope.cameraLimits(data,camera,false).emergency_seconds,24);
  assert.equal(scope.cameraLimits(data,camera,true).emergency_seconds,4);
  assert.equal(scope.cameraLimits(data,{camera_id:2,thresholds:data.simulation_thresholds},false).emergency_seconds,24);
  assert.equal(scope.cameraLimits(data,{camera_id:3,thresholds:data.configured_thresholds},false).emergency_seconds,180);
});


test('record clocks use observed time and keep a draft note across escalation and closure', async () => {
  const code = source.slice(source.indexOf('  function editingResponse('), source.indexOf('  async function refresh()'));
  const clock = {dataset:{recordClock:'23'}}, note = {value:'已到现场'}, exempt = {}, hint = {};
  const status = {dataset:{watchRecord:'23', initialLevel:'notice'},querySelector:() => clock};
  const response = {contains:() => false, querySelector:sel =>
    ({'[name="note"]':note, '.exempt-form':exempt, '[data-exempt-status]':hint})[sel]};
  const calls = [];
  const context = {
    document: {querySelectorAll:() => [clock], getElementById:id =>
      ({'record-status':status,'record-response':response})[id]},
    window: {location:{href:'/events/23'}}, partialBusy:false,
    partial: async (url,ids) => calls.push({url,ids}),
    text:(el,value) => { el.textContent = value; }
  };
  vm.createContext(context);
  vm.runInContext(code, context);
  const event = {id:23,peak_level:'notice',observed_seconds:12.5};
  context.syncRecordClocks([event]);
  assert.equal(clock.textContent,'12.5 秒');
  assert.equal(calls.length,0);
  context.syncRecordClocks([{...event,peak_level:'warning',observed_seconds:18}]);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(clock.textContent,'18.0 秒');
  context.syncRecordClocks([{...event,peak_level:'warning',observed_seconds:18}]);
  assert.equal(calls.length,1);
  context.syncRecordClocks([]);
  assert.equal(calls.length,2);
  assert.ok(calls.every(c => c.ids.includes('record-status') && !c.ids.includes('record-response')));
  assert.equal(exempt.hidden,true);
  assert.match(hint.textContent,/观察已结束/);
  assert.equal(note.value,'已到现场');
});

test('suspended previews ignore a late response and never queue another frame', async () => {
  const h = harness();
  let complete;
  h.context.request = () => new Promise(resolve => { complete = resolve; });
  const pending = h.context.loadFrame(h.frame);
  h.frame.suspended = true;
  h.frame.generation++;
  complete(response(200, 0));
  await pending;
  assert.equal(h.frame.index, 0);
  h.context.scheduleFrame(h.frame, 0);
  assert.equal(h.timers.size, 0);
  h.frame.suspended = false;
  h.context.scheduleFrame(h.frame, 0);
  assert.equal(h.timers.size, 1);
});

test('login return keeps the page and filters, omits old messages and never replays actions', () => {
  const replacements = [];
  const ctx = {
    expired:false, disposed:false, controllers:new Set(), frames:new Map(),
    clearTimeout(){}, pollTimer:0, URL,
    window:{location:{href:'http://127.0.0.1/events?source=video&flash=old&err=old&saved=1#list',
                     replace:url=>replacements.push(url)}}
  };
  vm.runInNewContext(source.slice(source.indexOf('  function loginAgain('),source.indexOf('  function syncFailed(')),ctx);
  ctx.loginAgain(); ctx.loginAgain();
  assert.equal(replacements.length,1);
  const url = new URL(replacements[0], 'http://127.0.0.1');
  assert.equal(url.pathname,'/login');
  assert.equal(url.searchParams.get('next'),'/events?source=video#list');
});
