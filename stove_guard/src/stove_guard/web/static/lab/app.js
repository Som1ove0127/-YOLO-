const $ = id=>document.getElementById('lab-'+id);
const root=document.getElementById('lab');
const icons={
  book:'M5 3h14v18H5z M9 3v18m3-13h4',
  reset:'M3 4v6h6 M3 10a9 9 0 1 1 1.8 8',
  cube:'M12 2 21 7v10l-9 5-9-5V7z M3 7l9 5 9-5m-9 5v10',
  full:'M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5',
  pot:'M2 9h20M5 9v8q0 2 2 2h10q2 0 2-2V9 M1 12h4m14 0h4M5 9q1-6 14 0M10 5h4',
  fire:'M12 2q6 4 5 9l2-3c6 10-4 17-11 13C0 17 5 9 8 7l.5 4Q12 8 12 2z M10 21q-3-3 2-8 5 5 2 8',
  person:'M16 7a4 4 0 1 1-8 0 4 4 0 1 1 8 0M4 21q0-6 6-6h4q6 0 6 6',
  sound:'M2 9h5l5-5v16l-5-5H2z M16 9q3 3 0 6 M19 5q6 7 0 14',
  sliders:'M3 6h4m4 0h10M3 12h11m4 0h3M3 18h3m4 0h11M7 6a2 2 0 1 1 4 0 2 2 0 1 1-4 0M14 12a2 2 0 1 1 4 0 2 2 0 1 1-4 0M6 18a2 2 0 1 1 4 0 2 2 0 1 1-4 0',
  clock:'M20 13a8 8 0 1 1-16 0 8 8 0 1 1 16 0 M12 13V8m-2-6h4m4 5 2-2',
  bell:'M5 10a7 7 0 0 1 14 0v4l2 3H3l2-3zM10 20q2 2 4 0M12 2v1',
  plus:'M4 12h16M12 4v16',minus:'M4 12h16',check:'M4 12l6 6L21 6',
  mouse:'M5 9a7 7 0 1 1 14 0v6a7 7 0 1 1-14 0z M12 6v4',
  target:'M20 12a8 8 0 1 1-16 0 8 8 0 1 1 16 0M12 2v5m0 10v5M2 12h5m10 0h5',
  play:'M7 4l13 8-13 8z', pause:'M7 5h3v14H7zM14 5h3v14h-3z'
};
function icon(el,name){
  el.dataset.icon=name;
  el.querySelector('svg')?.remove();
  el.insertAdjacentHTML('afterbegin','<svg width="21" height="21" viewBox="0 0 24 24" aria-hidden="true" fill="'+
    (['play','pause'].includes(name)?'currentColor':'none')+'" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="'+icons[name]+'"/></svg>');
}
root.querySelectorAll('[data-icon]').forEach(el=>icon(el,el.dataset.icon));
const config=JSON.parse($('config').textContent);
const csrf=document.querySelector('meta[name="csrf"]').content;
const reduced=()=>matchMedia('(prefers-reduced-motion: reduce)').matches || document.body.dataset.motion==='off';
const levels=['none','notice','warning','emergency'];
const labels=['','轻提示','警示','紧急'];
const heatNames=['关闭','小火','中火','大火'];
const choices=[heatNames,['移开','在位'],['离开','在场']];
const controls=[...root.querySelectorAll('[data-field]')];
const voice=new Audio();
voice.volume=Math.min(1,Math.max(0,config.volume/100));
voice.preload='auto';
const clock=t=>'00:'+String(Math.floor(t)).padStart(2,'0');
const message=t=>{ $('notice').textContent=t; };
const navigation=document.querySelector('.nav');
const activeNav=navigation?.querySelector('[aria-current="page"]');
if (activeNav) new ResizeObserver(()=>{
  const tab=activeNav.getBoundingClientRect(), edge=navigation.getBoundingClientRect();
  if (tab.left<edge.left || tab.right>edge.right)
    navigation.scrollLeft+=tab.left-edge.left+(tab.width-edge.width)/2;
}).observe(navigation);
const normal='仿真数据 · 按场景状态触发预警，不参与实时摄像头统计。';
let plan=config.plan, changes=config.script, t=0, playing=false, busy=false, ready=false;
let lastTime=0, frame=0, lastPaint=0, current=null, lastVoice='', render=()=>{}, saved=false;
let acks=new Map(), run=runId(), speed=1;
function runId() {
  return [...crypto.getRandomValues(new Uint8Array(16))].map(n=>n.toString(16).padStart(2,'0')).join('');
}
function stateAt(time) {
  return plan.frames.findLast(row=>row[0]<=time);
}
function failed(reason) {
  pause();ready=false;sync(true);
  $('loading').hidden=false;
  $('loading').textContent=reason+'。';
  const fallback=document.createElement('a');
  fallback.href='/defense';fallback.textContent='前往视频分析页使用场景仿真';
  $('loading').append(fallback);
}
async function send(endpoint,payload) {
  const res=await fetch('/api/simulation/'+endpoint,{method:'POST',headers:{'Content-Type':'application/json','X-Csrf':csrf},
      body:JSON.stringify(payload),signal:AbortSignal.timeout(8000)});
  if(res.redirected || res.status===401 || res.status===403) throw Error('请检查登录状态与操作权限');
  if(!res.ok) throw Error((await res.json().catch(()=>({}))).error || '请求未完成，请重试或重置场景');
  return res.json();
}
function speak(level) {
  if(!$('voice').checked || document.hidden || !playing || !voice.volume) return;
  voice.pause();voice.src='/api/simulation/voice/'+level;
  voice.play().catch(e=>{if(e.name!=='AbortError') message('语音未能播放，请检查浏览器声音权限，或重新打开语音开关。');});
}
function markers() {
  const marks=$('marks');
  marks.replaceChildren();
  let last=-Infinity,prev=null;
  for(const [at,heat,pan,person,level,away] of plan.frames) {
    const switched=prev && level!==prev[4] && level!=='none';
    const title=switched?labels[levels.indexOf(level)]:!prev?'':!heat && prev[1]?'关火':
      person!==prev[3]?(person?'人员返回':'人员离开'):!prev[1] && heat?'点火':'';
    prev=[at,heat,pan,person,level,away];
    if(!title || at<2 || at>plan.duration-2 || at-last<Math.max(4,plan.duration*40/Math.max(270,$('seek').clientWidth))) continue;
    const mark=document.createElement('button');
    mark.type='button';mark.textContent=title;mark.dataset.level=level;
    mark.style.left=100*at/plan.duration+'%';
    mark.title=clock(at)+' '+title;
    mark.onclick=()=>seek(at);
    marks.append(mark);last=at;
  }
}
function enabled() {
  const blocked=busy || !ready;
  $('play').disabled=blocked;
  $('seek').disabled=blocked;
  $('mode').disabled=blocked || saved;
  $('reset').disabled=busy;
  $('speed').disabled=blocked;
  for(const btn of root.querySelectorAll('[data-choice],.lab-tag')) btn.disabled=blocked || saved || t>=plan.duration;
  if($('save')) $('save').disabled=blocked || saved || !plan.episodes.some(ep=>ep.trigger<=t);
}
function drawState(instant=false) {
  const row=stateAt(t);
  const [,heat,pan,person,level,away]=row;
  const rank=levels.indexOf(level);
  const elapsed=away==null?0:t-away;
  const acked=rank>0 && acks.has(away) && acks.get(away)<=t;
  const finished=t>=plan.duration;
  const limit=plan.limits[2];
  const pct=100*t/plan.duration;
  const stamp=clock(t);
  if($('time').textContent!==stamp) $('time').textContent=stamp;
  $('seek').value=t;
  $('seek').parentElement.style.setProperty('--pct',pct+'%');
  $('seek').setAttribute('aria-valuetext',stamp);
  const second=clock(elapsed);
  if($('elapsed').textContent!==second) $('elapsed').textContent=second;
  root.querySelector('.lab-ring').style.setProperty('--sweep',Math.min(360,360*elapsed/limit)+'deg');
  const next=plan.limits[rank];
  const nextMessage=finished?'本段已结束，可重播或重置场景':!heat?'火焰已关闭，离人计时已清零':
    person?(playing || t>0?'人员在场，灶台正在用火':'点击播放，或调整下方场景'):
    rank===3?'灶台仍有火，请立即处理':(playing?'再过 ':'继续计时 ')+Math.ceil(next-elapsed)+' 秒将触发'+labels[rank+1];
  const tip=$('message');
  if(tip.textContent!==nextMessage) tip.textContent=nextMessage;
  const key=[row[0],level,playing,finished,acked,busy,speed,ready,saved].join(':');
  if (!instant && key===current) return;
  current=key;
  render({heat,pot:pan,person,playing,speed},instant);
  root.querySelector('.lab-risk').dataset.level=level;
  $('caption').textContent=away!=null?'已离开':!heat?'已关火':'未离人';
  $('level').textContent=rank?['','一级提示','二级警示','三级紧急'][rank]:!heat?'已关火':person?'人员在场':'计时中';
  $('state').textContent=busy?'同步中':!ready?'加载中':finished?'已结束':playing?'运行中':t?'已暂停':'待启动';
  $('state').dataset.playing=playing;
  $('burner').querySelector('span').textContent='火焰 · '+heatNames[heat];
  $('ack').disabled=!rank || acked || blockedAction();
  $('ack').lastChild.textContent=acked?'已确认 · 本次静默':'已查看并确认';
  for(const [i,item] of [...$('limits').children].entries()) {
    item.dataset.reached=i<rank;item.dataset.current=i+1===rank;
  }
  controls.forEach((el,i)=>[...el.children].forEach((btn,j)=>btn.setAttribute('aria-pressed',String(j===Number(row[i+1])))));
  const label=playing?'暂停仿真':finished?'重新播放':t?'继续仿真':'开始仿真';
  $('play').setAttribute('aria-label',label);$('play').title=label;
  icon($('play'),playing?'pause':finished?'reset':'play');
  if (!rank || acked || !playing) { voice.pause();lastVoice=''; }
  else if (lastVoice!==away+level) {lastVoice=away+level;speak(level);}
  enabled();
}
function blockedAction(){return !ready || busy || saved;}
function sync(instant=false){current=null;drawState(instant);}
function tick(now){
  if(!playing)return;
  t=Math.min(plan.duration,t+Math.max(0,now-lastTime)*speed/1000);
  lastTime=now;
  if(t>=plan.duration){seek(plan.duration);return;}
  if(now-lastPaint>=50){drawState();lastPaint=now;}
  frame=requestAnimationFrame(tick);
}
function play(){
  if(!ready || busy || playing || document.hidden) return;
  if(t>=plan.duration){
    t=0;acks.clear();saved=false;run=runId();
    $('history').href='/events?source=demo';$('history').textContent='仿真记录';
    message(changes===config.script?normal:'自主操作 · 重新播放本次操作');sync(true);
  }
  playing=true;lastTime=performance.now();sync();frame=requestAnimationFrame(tick);
}
function pause(instant=false) {
  playing=false;cancelAnimationFrame(frame);voice.pause();sync(instant);
}
function seek(at) {
  if(busy || !ready)return;
  t=at;pause(true);
}
async function change(field,value) {
  if(blockedAction() || t>=plan.duration)return;
  const resume=playing;
  const at=Math.floor(t*64)/64;
  const row=stateAt(t).slice(1,4);
  if(field>=0) row[field]=field===0?value:!!value;
  const next=changes.filter(item=>item[0]<at);
  if(next.length>=128) {message('已达本段操作上限，请重置场景。');return;}
  next.push([at,...row]);
  busy=true;pause();
  try {
    plan=await send('plan',{changes:next});
    t=at;changes=next;
    for(const [start,when] of acks) if(when>t || start>=at) acks.delete(start);
    $('mode').value='manual';markers();
    message('自主操作 · 已接管后续场景，关火或人员返回可解除预警。');
  }catch(e){message(e.message);$('mode').value=changes===config.script?'auto':'manual';}
  finally {busy=false;sync();if(resume && !$('guide').open)play();}
}
function reset(){
  if(busy)return;
  pause();t=0;plan=config.plan;changes=config.script;run=runId();acks.clear();
  saved=false;speed=1;$('speed').value='1';$('mode').value='auto';
  $('history').href='/events?source=demo';$('history').textContent='仿真记录';
  message(normal);markers();sync(true);$('home').click();
}
controls.forEach((group,i)=>choices[i].forEach((label,j)=>{
  const btn=document.createElement('button');
  btn.type='button';btn.textContent=label;btn.dataset.choice=j;
  btn.onclick=()=>change(i,j);
  group.append(btn);
}));
plan.limits.forEach((limit,i)=>{
  const item=document.createElement('li');
  item.innerHTML='<i></i>'+labels[i+1]+'<b>'+String(limit).padStart(2,'0')+' s</b>';
  $('limits').append(item);
});
$('mode').onchange=()=>{if($('mode').value==='auto')reset();else if(t>=plan.duration){reset();change(-1);}else change(-1);};
$('reset').onclick=reset;
$('play').onclick=()=>playing?pause():play();
$('speed').onchange=()=>{speed=Number($('speed').value);sync();};
$('pan').onclick=()=>change(1,0);
$('burner').onclick=()=>change(0,(stateAt(t)[1]+1)%4);
$('seek').oninput=e=>seek(Number(e.target.value));
$('voice').onchange=()=>{
  if(!$('voice').checked)voice.pause();
  else { lastVoice='';sync(); }
  if(!voice.volume)message('系统音量为零，请先在阈值与通知中调整。');
};
$('ack').onclick=()=>{
  const row=stateAt(t);
  if(row[4]==='none' || blockedAction())return;
  acks.set(row[5],Math.floor(t*64)/64);sync();
  message('已确认本次仿真预警，风险继续计时，人员返回或关火后解除。');
};
$('help').onclick=()=>{pause();$('guide').showModal();};
$('close').onclick=()=>$('guide').close();
$('full').onclick=async()=>{
  try {
    if(document.fullscreenElement) await document.exitFullscreen();
    else if($('world').requestFullscreen) await $('world').requestFullscreen();
    else $('world').classList.toggle('lab-expanded');
  }catch { $('world').classList.toggle('lab-expanded'); }
};
document.addEventListener('keydown',e=>{if(e.key==='Escape')$('world').classList.remove('lab-expanded');});
document.addEventListener('visibilitychange',()=>{if(document.hidden && playing)pause();});
window.addEventListener('pagehide',()=>pause());
if($('save')) $('save').onclick=async()=>{
  if(blockedAction())return;
  pause();
  if(!confirm('将当前进度内的预警保存为场景仿真记录？每段离人只记一次，未解除的风险将标为停止观察。'))return;
  busy=true;sync();
  try {
    const data=await send('save',{run,until:Math.floor(t*64)/64,changes,acks:[...acks.values()].filter(v=>v<=t)});
    saved=true;
    $('history').href='/events/'+data.ids.at(-1);$('history').textContent='查看记录';
    message('已保存 '+data.ids.length+' 条仿真预警。可复看本段，重置后可重新操作。');
  }catch(e){message(e.message);}
  finally{busy=false;sync();}
};
new ResizeObserver(markers).observe($('seek'));
markers();sync();
try {
  const {kitchen}=await import('./kitchen.js');
  render=await kitchen({reduced,failed});
  ready=true;$('loading').hidden=true;sync(true);
} catch(error) {
  console.error('Kitchen view',error);
  failed('无法启动三维厨房，请确认本机支持 WebGL 2 并已启用硬件加速');
}
