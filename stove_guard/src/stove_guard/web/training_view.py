"""Auditable, offline training curves and model comparison for the model page."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from . import html as H

EVIDENCE = Path("docs/evidence/round18")
TRIALS = {
    "r13": ("flame", "R13 · 历史基线", "round13_v2/r13v21_flame_scale.csv", "r13"),
    "r18_flame_n_42": ("flame", "R18 · YOLO11n · 种子 42", "r18_flame_n_42.csv", "r18_flame_n_42"),
    "r18_flame_s_42": ("flame", "R18 · YOLO11s · 种子 42", "r18_flame_s_42.csv", "r18_flame_s_42"),
    "r18_flame_r13_42": ("flame", "R18 · R13 微调 · 种子 42", "r18_flame_r13_42.csv", "r18_flame_r13_42"),
    "r18_flame_n_73": ("flame", "R18 · YOLO11n · 种子 73", "r18_flame_n_73.csv", "r18_flame_n_73"),
    "pot_r15": ("pot", "R15 · 默认基线", "round15/cookware.csv", "r15"),
    "r18_cookware_42": ("pot", "R18 · 锅具模型 · 种子 42", "r18_cookware_42.csv", "r18_cookware_42"),
}
METRICS = {
    "map50": ("验证 mAP50", "metrics/mAP50(B)", "higher", "0–1"),
    "map50_95": ("验证 mAP50–95", "metrics/mAP50-95(B)", "higher", "0–1"),
    "precision": ("精确率", "metrics/precision(B)", "higher", "0–1"),
    "recall": ("召回率", "metrics/recall(B)", "higher", "0–1"),
    "train_loss": ("训练损失", "train/box_loss", "lower", "epoch"),
    "val_loss": ("验证损失", "val/box_loss", "lower", "epoch"),
}
LOSS_KEYS = ("train/box_loss", "train/cls_loss", "train/dfl_loss",
             "val/box_loss", "val/cls_loss", "val/dfl_loss")


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite metric")
    return number


def _read(root: Path, task: str, key: str) -> dict:
    filename = "comparison.json" if task == "flame" else "pot_comparison.json"
    with (root / EVIDENCE / filename).open(encoding="utf-8") as source:
        payload = json.load(source)
    return payload["trials"][key]


def data_payload(root: Path) -> dict:
    runs = {}
    nist_path = root / EVIDENCE / "nist.json"
    nist = json.loads(nist_path.read_bytes())["trials"] if nist_path.is_file() else {}
    for key, (task, label, csv_name, evidence_key) in TRIALS.items():
        record = _read(root, task, evidence_key)
        points = []
        if csv_name:
            log = (root / EVIDENCE / csv_name if key.startswith("r18_")
                   else root / EVIDENCE.parent / csv_name)
            with log.open(encoding="utf-8-sig", newline="") as source:
                for row in csv.DictReader(source):
                    point = {"epoch": int(row["epoch"])}
                    for metric_key, (_label, column, _direction, _scale) in METRICS.items():
                        point[metric_key] = _finite(row[column])
                    for column in LOSS_KEYS:
                        point[column] = _finite(row[column])
                    points.append(point)
            if not points or any(a["epoch"] >= b["epoch"] for a, b in zip(points, points[1:])):
                raise ValueError(f"invalid epoch series for {key}")
        video = nist.get(key)
        if video and video["weights_sha256"] != record["best"]:
            raise ValueError("NIST weight mismatch")
        runs[key] = {
            "key": key, "task": task, "label": label, "points": points,
            "validation": record["validation"], "test": record["test"],
            "old_val": record.get("old_val"), "blue": record.get("blue"),
            "nist": video,
        }
    return {"runs": runs, "default": {"flame": "r18_flame_s_42", "pot": "pot_r15"},
            "metrics": {key: {"label": value[0], "direction": value[2], "scale": value[3]}
                        for key, value in METRICS.items()}}


def _safe_script_json(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("&", "\u0026").replace("<", "\u003c").replace(">", "\u003e")


def _pct(value) -> str:
    return f"{float(value):.1%}"


def _summary_card(label: str, value: str, note: str, icon: str) -> str:
    return (f'<article class="mv-stat"><span class="mv-stat-icon" aria-hidden="true">{icon}</span>'
            f'<span class="mv-stat-label">{H.esc(label)}</span><strong>{H.esc(value)}</strong>'
            f'<span class="mv-stat-note">{H.esc(note)}</span></article>')


def _matrix(test: dict, label: str) -> str:
    tp, fp, fn = (int(test[name]) for name in ("tp", "fp", "fn"))
    return f'''<div class="mv-matrix" role="group" aria-label="{H.esc(label)}固定置信度检测框计数">
      <div class="mv-matrix-head"><span>固定阈值框统计</span><span>{H.esc(label)} · IoU ≥ 0.5</span></div>
      <div class="mv-matrix-cells">
        <div class="mv-cell mv-hit"><span>命中 TP</span><strong>{tp}</strong><small>正确匹配目标框</small></div>
        <div class="mv-cell mv-false"><span>误检 FP</span><strong>{fp}</strong><small>没有对应目标的预测框</small></div>
        <div class="mv-cell mv-miss"><span>漏检 FN</span><strong>{fn}</strong><small>没有匹配到的标注框</small></div>
      </div><p>标注框 {tp + fn} 个 · 预测框 {tp + fp} 个 · 不计算无定义的目标框 TN 或准确率</p>
    </div>'''


def render(root: Path) -> str:
    payload = data_payload(root)
    flame = payload["runs"][payload["default"]["flame"]]["test"]
    pot = payload["runs"]["pot_r15"]["test"]
    combined = json.loads((root / EVIDENCE / "warm.json").read_bytes())
    for field, key in (("primary", "r18_flame_s_42"), ("warm", "r13")):
        if combined[field] != _read(root, "flame", key)["best"]:
            raise ValueError("Combined detector weight mismatch")
    actual = combined["test"]
    hits, total = combined["video"]["large_fire"]
    summary = ''.join((
        _summary_card("R18S 单模型 · 留出 mAP50", _pct(flame["map50"]), f"{flame['images']} 张 · 固定输入 640", "◉"),
        _summary_card("R18S 单模型 · 召回率", _pct(flame["recall"]), f"命中 {flame['tp']} / {flame['tp'] + flame['fn']} 框 · 阈值 0.45", "↗"),
        _summary_card("锅具 R15 · 留出 mAP50", _pct(pot["map50"]), f"{pot['images']} 张 · 开发留出", "▱"),
        _summary_card("锅具 R15 · 召回率", _pct(pot["recall"]), f"命中 {pot['tp']} / {pot['tp'] + pot['fn']} 框 · 阈值 0.35", "↗"),
    ))
    control = f'''<section class="mv-shell" id="training-analysis" aria-labelledby="mv-title">
      <div class="mv-heading"><div><span class="mv-eyebrow">MODEL LAB · OFFLINE EVIDENCE</span>
      <h2 id="mv-title">训练分析台</h2><p>历史单模型实验 · 初始曲线为 R18S，当前全局配置见页首。切换图表不会改变检测配置。</p></div>
      <span class="mv-local"><i></i>本地记录 · 离线可用</span></div>
      <div class="mv-stat-grid">{summary}</div>
      <p class="mv-provenance"><strong>R18S + R13 暖色复查 · 组合复测</strong>　输入 640 / 960，阈值 0.45。
        开发留出 {actual['images']} 张，精确率 {_pct(actual['precision'])}，召回率 {_pct(actual['recall'])}，误框 {actual['fp']} 个。
        NIST 大火片段检出 {hits}/{total} 帧。组合未测 mAP，以下曲线与对照表均为单模型数据。</p>
      <div class="mv-controls">
        <label>检测任务<select data-mv-task aria-label="选择检测任务"><option value="flame">火焰检测</option><option value="pot">锅具检测</option></select></label>
        <label>查看版本<select data-mv-run aria-label="选择训练版本"></select></label>
        <label>曲线指标<select data-mv-metric aria-label="选择训练曲线指标">{''.join(f'<option value="{k}">{H.esc(v[0])}</option>' for k,v in METRICS.items())}</select></label>
        <label>数据集<select data-mv-split aria-label="选择评估数据集"><option value="test">新开发留出</option><option value="validation">开发验证</option><option value="old_val">旧验证</option></select></label>
      </div>
      <div class="mv-main-grid"><div class="mv-chart-panel">
        <div class="mv-chart-head"><div><span class="mv-overline">EPOCH TRACE</span><h3 data-mv-chart-title>训练曲线 · 验证 mAP50</h3></div><span class="mv-badge" data-mv-epoch-count></span></div>
        <p class="mv-provenance" data-mv-origin></p>
        <div class="mv-chart" data-mv-chart role="img" aria-label="训练曲线图"></div>
        <label class="mv-scrubber">逐轮检查 <output data-mv-epoch-output>—</output><input type="range" min="1" max="1" value="1" data-mv-epoch aria-label="逐轮检查训练曲线数据"></label>
        <div class="mv-point-detail" data-mv-point aria-live="polite">选择一个带训练日志的版本查看每轮数据。</div>
      </div><aside class="mv-score-panel"><div class="mv-score-head"><div><span class="mv-overline">FIXED-CONFIDENCE REVIEW</span><h3 data-mv-score-title>检测框复测结果</h3></div><span class="mv-active" data-mv-active></span></div>
        <div class="mv-kpis" data-mv-kpis></div><div data-mv-matrix></div>
        <p class="mv-provenance" data-mv-provenance></p>
      </aside></div>
      <section class="mv-compare" aria-labelledby="mv-compare-title"><div class="mv-compare-head"><div><span class="mv-overline">SAME SPLIT · SAME OPERATING POINT</span><h3 id="mv-compare-title">版本横向对照</h3></div><p>所有结果均来自开发数据，不能推断家庭现场误报率</p></div><div class="mv-table-wrap" data-mv-table></div></section>
      <details class="mv-notes"><summary>视频回归与结果边界</summary><div data-mv-video></div><ul>
        <li>开发留出集此前已反复用于版本比较，属于内部回归数据，不能代表独立家庭厨房测试。</li>
        <li>mAP 跨置信度计算。精确率、召回率与 TP / FP / FN 使用火焰 0.45、锅具 0.35、IoU ≥ 0.5。</li>
        <li>训练日志曲线中的精确率、召回率是该轮验证输出，不能代替最终权重固定阈值复测结果。</li>
        <li>当前监测模型保持独立。浏览本页的实验数据不会切换正在使用的权重或启动推理。</li>
      </ul></details>
      <script type="application/json" data-mv-data>{_safe_script_json(payload)}</script>
    </section>'''
    return control
