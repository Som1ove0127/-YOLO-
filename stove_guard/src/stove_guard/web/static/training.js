(function () {
  "use strict";
  var root = document.querySelector("[data-mv-data]");
  if (!root) return;
  var data;
  try { data = JSON.parse(root.textContent); } catch (_) { return; }
  var task = document.querySelector("[data-mv-task]");
  var run = document.querySelector("[data-mv-run]");
  var metric = document.querySelector("[data-mv-metric]");
  var split = document.querySelector("[data-mv-split]");
  var chart = document.querySelector("[data-mv-chart]");
  var title = document.querySelector("[data-mv-chart-title]");
  var epoch = document.querySelector("[data-mv-epoch]");
  var epochOut = document.querySelector("[data-mv-epoch-output]");
  var point = document.querySelector("[data-mv-point]");
  var kpis = document.querySelector("[data-mv-kpis]");
  var matrix = document.querySelector("[data-mv-matrix]");
  var table = document.querySelector("[data-mv-table]");
  var video = document.querySelector("[data-mv-video]");
  var active = document.querySelector("[data-mv-active]");
  var count = document.querySelector("[data-mv-epoch-count]");
  var colors = ["#2d6a50","#b77b2b","#b94b3f","#5b458b","#49718f"];
  var fmt = function(v){ return !Number.isFinite(v) ? "未测" : Number(v).toLocaleString("zh-CN",{style:"percent",maximumFractionDigits:1}); };
  var runsFor = function(){ return Object.values(data.runs).filter(function(r){return r.task===task.value;}); };
  function esc(s){return String(s).replace(/[&<>"']/g,function(c){return {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c];});}
  function updateRuns(){
    var wanted = data.default[task.value];
    run.replaceChildren();
    runsFor().forEach(function(r){
      var o=document.createElement("option");o.value=r.key;o.textContent=r.label;run.append(o);
    });
    run.value=wanted;
    update();
  }
  function svgChart(points,key){
    if(!points.length){ return '<div class="mv-empty">该版本没有逐轮 CSV，仅展示最终复测结果。</div>'; }
    var w=760,h=300,pad={l:44,r:18,t:18,b:34}, vals=points.map(function(p){return Number(p[key]);});
    var min=Math.min.apply(null,vals),max=Math.max.apply(null,vals); if(max===min){max=min+1;}
    if(key==="train_loss"||key==="val_loss"){ min=Math.max(0,min-(max-min)*.12); max=max+(max-min)*.08; } else {min=Math.max(0,min-(max-min)*.12);max=Math.min(1,max+(max-min)*.12);}
    var x=function(i){return pad.l+(w-pad.l-pad.r)*(i/(points.length-1||1));};
    var y=function(v){return pad.t+(h-pad.t-pad.b)*(1-(v-min)/(max-min));};
    var line=points.map(function(p,i){return (i?"L":"M")+x(i).toFixed(1)+" "+y(Number(p[key])).toFixed(1);}).join(" ");
    var last=points[points.length-1],best=(key==="train_loss"||key==="val_loss"?Math.min.apply(null,vals):Math.max.apply(null,vals));
    var bi=vals.indexOf(best);
    var dots=points.filter(function(_,i){return i===bi||i===points.length-1;}).map(function(p){var i=points.indexOf(p);return '<circle cx="'+x(i).toFixed(1)+'" cy="'+y(Number(p[key])).toFixed(1)+'" r="4" fill="'+colors[0]+'"><title>第 '+p.epoch+' 轮 · '+Number(p[key]).toFixed(3)+'</title></circle>';}).join("");
    var grid=[0,.5,1].map(function(t){var v=min+(max-min)*t;return '<line x1="'+pad.l+'" x2="'+(w-pad.r)+'" y1="'+y(v).toFixed(1)+'" y2="'+y(v).toFixed(1)+'" class="mv-gridline"/><text x="4" y="'+(y(v)+4).toFixed(1)+'">'+(key.includes("loss")?v.toFixed(2):fmt(v))+'</text>';}).join("");
    return '<svg viewBox="0 0 '+w+' '+h+'" preserveAspectRatio="none" aria-label="训练曲线"><g class="mv-axis">'+grid+'<text x="'+pad.l+'" y="'+(h-8)+'">第 1 轮</text><text x="'+(w-pad.r-48)+'" y="'+(h-8)+'">第 '+points[points.length-1].epoch+' 轮</text></g><path class="mv-line" d="'+line+'"/>'+dots+'</svg>';
  }
  function score(run){
    var selected=run[split.value], label=split.options[split.selectedIndex].textContent;
    var p=selected.precision,r=selected.recall;
    kpis.innerHTML='<div><span>mAP50</span><strong>'+fmt(selected.map50)+'</strong></div><div><span>mAP50–95</span><strong>'+fmt(selected.map50_95)+'</strong></div><div><span>精确率</span><strong>'+fmt(p)+'</strong></div><div><span>召回率</span><strong>'+fmt(r)+'</strong></div>';
    matrix.innerHTML='<div class="mv-matrix" role="group" aria-label="'+esc(label)+'固定置信度检测框计数"><div class="mv-matrix-head"><span>固定阈值框统计</span><span>'+esc(label)+' · IoU ≥ 0.5</span></div><div class="mv-matrix-cells"><div class="mv-cell mv-hit"><span>命中 TP</span><strong>'+selected.tp+'</strong><small>正确匹配目标框</small></div><div class="mv-cell mv-false"><span>误检 FP</span><strong>'+selected.fp+'</strong><small>没有对应目标的预测框</small></div><div class="mv-cell mv-miss"><span>漏检 FN</span><strong>'+selected.fn+'</strong><small>没有匹配到的标注框</small></div></div><p>标注框 '+(selected.tp+selected.fn)+' 个 · 预测框 '+(selected.tp+selected.fp)+' 个 · 不计算目标框 TN</p></div>';
    active.textContent=run.label+" · "+label;
    document.querySelector("[data-mv-provenance]").textContent =
      selected.images + " 张 · " + (run.task === "flame" ? "火焰阈值 0.45" : "锅具阈值 0.35") +
      (Number.isFinite(selected.map50) ? " · mAP 跨置信度计算" : " · 本组未记录 mAP");
    var n=run.nist;
    video.textContent=n ? run.label+" 在 NIST 片段的无可见火段命中 "+n.false_positive_frames+
      "/50 帧，大火段命中 "+n.hit_seconds.large_fire.length+"/50 帧。相邻帧相关，仅作视频回归参考。" :
      "该版本没有单独的 NIST 视频回归记录。";
  }
  function compare(){
    var rows=runsFor().map(function(r){var s=r[split.value];return '<tr><th scope="row">'+esc(r.label)+'</th><td>'+fmt(s.map50)+'</td><td>'+fmt(s.map50_95)+'</td><td>'+fmt(s.precision)+'</td><td>'+fmt(s.recall)+'</td><td>'+s.tp+' / '+s.fp+' / '+s.fn+'</td></tr>';}).join("");
    table.innerHTML='<div class="table-wrap"><table><thead><tr><th scope="col">版本</th><th scope="col">mAP50</th><th scope="col">mAP50–95</th><th scope="col">精确率</th><th scope="col">召回率</th><th scope="col">命中 / 误检 / 漏检</th></tr></thead><tbody>'+rows+'</tbody></table></div>';
  }
  function update(){
    var r=data.runs[run.value], m=data.metrics[metric.value], points=r.points;
    title.textContent=(r.key==="r13" ? "R13 插值前 · " : "训练曲线 · ")+m.label;
    document.querySelector("[data-mv-origin]").textContent = r.key==="r13" ?
      "曲线为 scale 微调日志。R13 由 V7 与 scale 权重各占 50% 插值得到，复测使用插值后的权重。" :
      r.label+" · 逐轮验证与最终权重复测分开统计。";
    count.textContent=points.length?points.length+" 轮日志":"无逐轮日志";
    chart.innerHTML=svgChart(points,metric.value);
    epoch.max=String(Math.max(1,points.length)); epoch.value=String(points.length||1); epoch.disabled=!points.length;
    score(r); compare();
    if(points.length){ var p=points[points.length-1]; epochOut.textContent="第 "+p.epoch+" 轮"; point.textContent="最后一轮 · "+m.label+" "+Number(p[metric.value]).toFixed(4)+"。图中圆点标记最高或最低点与最后一轮。"; }
    else {epochOut.textContent="—";point.textContent="该版本没有逐轮 CSV，仅展示最终复测记录。";}
  }
  task.addEventListener("change",updateRuns); run.addEventListener("change",update); metric.addEventListener("change",update); split.addEventListener("change",update);
  epoch.addEventListener("input",function(){var r=data.runs[run.value],p=r.points[Number(epoch.value)-1],m=data.metrics[metric.value];if(!p)return;epochOut.textContent="第 "+p.epoch+" 轮";point.textContent="第 "+p.epoch+" 轮 · "+m.label+" "+Number(p[metric.value]).toFixed(4)+" · 训练框损失 "+Number(p["train/box_loss"]).toFixed(4)+" · 验证框损失 "+Number(p["val/box_loss"]).toFixed(4);});
  updateRuns();
})();
