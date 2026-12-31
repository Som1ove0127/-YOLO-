/* Production image handlers in a deterministic DOM stub. This is NOT browser E2E. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');
const source = fs.readFileSync(path.join(__dirname, '../src/stove_guard/web/static/app.js'), 'utf8');
const handlers = source.slice(source.indexOf('  var imageFile ='), source.indexOf('  preferences(); firstDraw();'));

function harness() {
  const elements = new Map(), requests = [], revoked = [], timers = new Map();
  function element() { return {hidden:false, children:[], textContent:'', src:'',
    replaceChildren(...children) { this.children = children; },
    appendChild(child) { this.children.push(child); },
    getAttribute(name) { return this[name]; },
    removeAttribute(name) { delete this[name]; },
    addEventListener(type, handler) { this[type] = handler; }
  }; }
  ['detection-file','image-detection-preview','image-placeholder','image-detection-status','image-detection-results','image-compare','image-expand','image-filename'].forEach(id=>elements.set(id,element()));
  const file=elements.get('detection-file'); file.files=[];
  const form={action:'/api/detect-image',dataset:{},querySelector(){return null;}};
  let serial=0;
  const context={ document:{getElementById:id=>elements.get(id)},window:{addEventListener(){}},
    URL:{createObjectURL:()=>`blob:${++serial}`,revokeObjectURL:url=>revoked.push(url)},
    text:(el,value)=>{el.textContent=value;}, node:(tag,cls,text)=>Object.assign(element(),{tag,cls,textContent:text}),
    loading:(form,on)=>{form.dataset.submitting=String(on);},
    FileReader:class {readAsDataURL(){this.result='data:image/jpeg;base64,ZmFrZQ==';this.onload();}},
    AbortController, TypeError, setTimeout:fn=>{timers.set(++serial,fn);return serial;},clearTimeout:id=>timers.delete(id),
    csrf:'test',fetch:async (url,options)=>{requests.push({url,options}); return {ok:true,json:async()=>result()};}
  };
  vm.createContext(context); vm.runInContext(handlers,context);
  return {context,form,file,elements,requests,revoked,timers,
    select(name='test.jpg',size=42){file.files=[{name,size}];file.change();},
    detect(){return context.detectLocalImage(form,{});},
    status(){return elements.get('image-detection-status').textContent;},
    output(){return JSON.stringify(elements.get('image-detection-results').children);}
  };
}
function result(boxes=[]) { return {image:'data:image/jpeg;base64,result',width:640,height:480,original_size:[640,480],elapsed_ms:10,
  flame:true,person:false,pot:null,capabilities:{flame:'模型已加载',person:'模型已加载',cookware:'未配置'},warnings:[],boxes}; }

test('missing, oversized and unsupported selections never post',async()=>{
  const h=harness(); await h.detect();assert.match(h.status(),/请选择/);
  h.select('big.jpg',10*1024*1024+1);await h.detect();assert.match(h.status(),/10 MB/);
  h.select('bad.gif');await h.detect();assert.match(h.status(),/仅支持/);
  assert.equal(h.requests.length,0);
});
test('selection previews original, detects twice, and selecting another clears previous result',async()=>{
  const h=harness();h.select();assert.equal(h.elements.get('image-detection-preview').alt,'原图预览');
  await h.detect(); await h.detect();assert.equal(h.requests.length,2);assert.match(h.status(),/检测完成/);
  assert.match(h.output(),/结果未知/);assert.match(h.output(),/没有目标框/);
  h.select('second.png');assert.match(h.output(),/等待检测当前图片/);assert.equal(h.revoked.length,1);
  assert.equal(h.file.disabled,false);assert.equal(h.timers.size,0);
});
test('still image identifies both active models',async()=>{
  const h=harness();h.select();
  h.context.fetch=async()=>({ok:true,json:async()=>({...result(),flame_model:'R13',cookware_model:'R15'})});
  await h.detect();assert.match(h.output(),/火焰模型 · R13/);assert.match(h.output(),/锅具模型 · R15/);
});
test('boxes and confidence are displayed using text content',async()=>{
  const h=harness();h.select();h.context.fetch=async()=>({ok:true,json:async()=>result([{label:'cookware',confidence:.75,xyxy:[1,2,3,4]}])});
  await h.detect();assert.match(h.output(),/75.0%/);assert.match(h.output(),/cookware/);assert.match(h.output(),/1, 2, 3, 4/);
});
test('HTTP error replaces loading result and unlocks controls',async()=>{
  const h=harness();h.select();h.context.fetch=async()=>({ok:false,json:async()=>({error:'图片无效'})});
  await h.detect();assert.match(h.status(),/图片无效/);assert.match(h.output(),/本次检测失败/);
  assert.equal(h.file.disabled,false);assert.equal(h.form.dataset.submitting,'false');
});
test('expired login reports actionable message',async()=>{
  const h=harness();h.select();h.context.fetch=async()=>({redirected:true});await h.detect();assert.match(h.status(),/登录已过期/);
});
test('timeout clears busy state and a later retry succeeds',async()=>{
  const h=harness();h.select();const good=h.context.fetch;
  h.context.fetch=async()=>{const e=new Error();e.name='AbortError';throw e;};
  await h.detect();assert.match(h.status(),/超时/);assert.equal(h.file.disabled,false);
  h.context.fetch=good;await h.detect();assert.match(h.status(),/检测完成/);
});
test('double submission is ignored while the first request is pending',async()=>{
  const h=harness();h.select();let finish;let count=0;
  h.context.fetch=()=>{count++;return new Promise(resolve=>{finish=()=>resolve({ok:true,json:async()=>result()});});};
  const first=h.detect();await Promise.resolve();await h.detect();assert.equal(count,1);finish();await first;
});
test('damaged preview is hidden with a useful message',()=>{
  const h=harness();h.select();const preview=h.elements.get('image-detection-preview');preview.onerror();
  assert.equal(preview.hidden,true);assert.match(h.status(),/无法预览/);
});

test('experimental selection affects only the requested still image',async()=>{
  const h=harness(), chooser={value:'v11'};
  h.form.querySelector=()=>chooser; h.select(); await h.detect();
  assert.equal(JSON.parse(h.requests[0].options.body).image_model,'v11');
  assert.equal(chooser.disabled,false);
  chooser.value='current'; await h.detect();
  assert.equal(JSON.parse(h.requests[1].options.body).image_model,'current');
});

test('original and annotation switch locally and reset on replacement',async()=>{
  const h=harness(), compare=h.elements.get('image-compare'), preview=h.elements.get('image-detection-preview');
  h.select('first.jpg');
  const original=preview.src;
  assert.equal(compare.hidden,true);
  await h.detect();
  assert.equal(compare.hidden,false);
  compare.click(); assert.equal(preview.src,original);
  compare.click(); assert.equal(preview.src,result().image);
  assert.equal(h.requests.length,1);
  h.select('new.jpg');
  assert.equal(compare.hidden,true);
  assert.equal(h.elements.get('image-filename').textContent,'new.jpg');
  assert.notEqual(preview.src,original);
});
