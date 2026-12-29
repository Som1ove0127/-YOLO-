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
