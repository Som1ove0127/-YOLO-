"""Local experiment records and on-demand host telemetry."""

import json

from ..profiles import PRESETS, preset_key, FUSION_NAMES, FUSION_LABELS, installed_fusions, FLAME, POT, HD_REPLAY_MODELS, U2_DIM, U2_RECOVER, U2_STOVE, model_key
from . import html as H


def _comparison_chart(rows):
    """Show the same frame counts as the table, with a shared scale per column."""
    groups = []
    for index, title, direction in [(2, "蓝火命中", "越多越好"), (3, "明火命中", "越多越好"),
                                    (4, "无火误报", "越少越好")]:
        bars = []
        for row in rows:
            hits, total = (int(value) for value in row[index].split("/"))
            label = f"{H.esc(row[0])} · {H.esc(row[1])}"
            bars.append(
                f'<div><span>{label}</span><meter min="0" max="{total}" value="{hits}" '
                f'aria-label="{label} {title}" aria-valuetext="{hits} / {total}"></meter>'
                f'<b>{hits} / {total}</b></div>'
            )
        groups.append(f'<section><h3>{title}<small>{direction}</small></h3>{"".join(bars)}</section>')
    return H.card(
        "火焰检测对比",
        f'<div class="trial-bars">{"".join(groups)}</div>',
        subtitle="同一组 34 个视频检查点 · 每行标明版本和推理尺寸 · 仅用于开发对比",
        actions='<a class="link" href="#experiment-detail">查看数据表 ↓</a>',
    )


def comparison(root):
    def load(name):
        return json.loads(
            (root / "docs" / "evidence" / (name + ".json")).read_text(encoding="utf8")
        )

    try:
        flames = load("flame_refinement")["models"]
        rows = []
        for key, title in [
            ("baseline", "基线"),
            ("v6", "V6"),
            ("v7", "V7 last"),
            ("v7_best", "V7 best"),
        ]:
            data = flames[key]
            ratios = [
                " / ".join(map(str, data["counts"][label]))
                for label in ("blue", "warm", "negative")
            ]
            rows.append(
                [
                    title,
                    *map(H.esc, ratios),
                    str(int(data["test"]["counts"]["tp"])) + " / 7",
                ]
            )
        blue = load("blue_comparison")
        trials = []
        for section, key, name in [
            ("models", "v7_best", "V7 · 640"),
            ("models", "v8_best", "V8 · 640"),
            ("832", "v7_best", "V7 · 832"),
            ("low_light", "v7_best", "V7 · 暗光增强"),
        ]:
            item = blue[section][key]
            counts = item["counts"]
            trials.append(
                [
                    name,
                    f"{int(item['val']['counts']['tp'])} / 5",
                    f"{int(counts['blue'][0])} / 5",
                    f"{int(counts['warm'][0]) + int(counts['extra_warm'][0])} / 14",
                    f"{int(counts['negative'][0]) + int(counts['extra_negative'][0])} / 15",
                ]
            )
        experiment = load("composite_comparison")["models"]
        additions = []
        for key, name in [
            ("v7", "V7"),
            ("control_best", "增加实拍"),
            ("v9_best", "实拍与合成"),
        ]:
            model = experiment[key]
            stats = model["counts"]
            photos = model["intake_eval"]["counts"]
            additions.append(
                [
                    name,
                    f"{int(photos['tp'])} / 17",
                    str(int(photos["fp"])),
                    f"{int(stats['blue'][0])} / 5",
                    f"{int(stats['negative'][0]) + int(stats['extra_negative'][0])} / 15",
                    f"{int(model['test']['counts']['tp'])} / 7",
                ]
            )
        bench = load("detector_benchmark")["models"]
        measures = []
        for key, title in [
            ("flame_v7", "火焰 V7"),
            ("flame_v9", "火焰 V9"),
            ("pot_v2", "锅具 V2"),
            ("pot_v4", "锅具 V4"),
        ]:
            run = bench[key]
            test = run["test"]
            measures.append(
                [
                    title,
                    str(int(test["images"])),
                    f"{float(test['conf']):.2f}",
                    *[str(int(test["counts"][k])) for k in ("tp", "fp", "fn")],
                    *[f"{float(run['test_ap'][k]):.3f}" for k in ("map50", "map50_95")],
                ]
            )
        detail = load("flame_detail")
        detail_rows = []
        for size, section in [(640, "models"), (832, "832")]:
            for version in ("v7", "v10"):
                counts = detail[section][version]["counts"]
                detail_rows.append(
                    [
                        version.upper(),
                        str(size),
                        f"{int(counts['blue'][0])} / 5",
                        f"{int(counts['warm'][0]) + int(counts['extra_warm'][0])} / 14",
                        f"{int(counts['negative'][0]) + int(counts['extra_negative'][0])} / 15",
                    ]
                )
        context = load("flame_context")["models"]["v11"]
        counts = context["counts"]
        detail_rows.append(["V11 · 图片实验", "640", f"{counts['blue'][0]} / 5",
                            f"{counts['warm'][0] + counts['extra_warm'][0]} / 14",
                            f"{counts['negative'][0] + counts['extra_negative'][0]} / 15"])
        pots = load("pot_refinement")["models"]
        pot_rows = []
        for label, run in [
            ("V2", pots["pot_v2"]["test"]),
            ("V3", pots["pot_v3"]["test"]),
            ("V2", load("pot_precision")),
        ]:
            pot_rows.append(
                [
                    label,
                    f"{float(run['conf']):.2f}",
                    *[str(int(run["counts"][k])) for k in ("tp", "fp", "fn")],
                ]
            )
    except (OSError, ValueError, KeyError, TypeError):
        return "<p>本机缺少完整实验记录，暂不能显示对比。</p>"
    return (
        _comparison_chart(detail_rows)
        + H.card(
            "火焰 · 开发样本",
            H.table(["权重", "蓝火命中", "明火命中", "无火误报", "俯视命中"], rows)
            + "<p>阈值 0.45。视频 20 帧按框中心落入粗标区域统计，已用于选型。俯视按 IoU ≥ 0.5 匹配，同一录像 7 个原标注均未匹配，部分标注位置有疑点。不能据此估算家庭场景准确率。</p>",
        )
        + H.card(
            "暗光增强 · 选型对比",
            H.table(["方案", "夜间目标", "蓝火帧", "明火帧", "无火误报帧"], trials)
            + "<p>夜间 4 张验证图共 5 个目标。另查 20 张暗光无可见火焰图片，两种 V7 模式均未误报。视频沿用上表 20 帧，另加 14 帧，均未触发暗光增强。该轮 V8 在蓝火上退步。暗光增强仍未解决俯视漏检。</p>",
        )
        + H.card(
            "新增实拍与合成训练对照",
            H.table(
                [
                    "训练方案",
                    "照片命中",
                    "照片误框",
                    "蓝火帧",
                    "无火误报帧",
                    "俯视目标",
                ],
                additions,
            )
            + "<p>每组取 best 权重。新增 5 张实拍，合成组另加 72 张训练图。评估使用 18 张留出的真实照片和旧样本。蓝火帧命中提高，但无火误报增加，俯视仍未改善。</p>",
        )
        + H.card(
            "火焰 · 分辨率与局部训练对照",
            '<div id="experiment-detail"></div>' + H.table(
                ["模型", "推理尺寸", "蓝火命中", "明火命中", "无火误框帧"], detail_rows
            )
            + "<p>同一组 34 个视频检查点，仅比较单帧模型。V10 在 832 下训练。V11 在照片中匹配 7/17 个粗标目标，V7 为 3/17，但 V11 视频蓝火漏检更多，俯视仍为 0/7。仅供图片页切换对比。</p>",
        )
        + H.card(
            "模型复测 · 固定阈值与平均精度",
            H.table(
                ["模型", "图像", "阈值", "正确框", "误框", "漏检", "mAP50", "mAP50–95"],
                measures,
            )
            + "<p>前三项框数按固定阈值、IoU ≥ 0.5 统计。mAP 跨置信度计算。火焰集仅含同一段俯视录像的 7 个目标和 5 张负例，均已用于开发复核，不能代表家庭厨房效果。该轮锅具 V4 误框增加。</p>",
        )
        + H.card(
            "锅具 · 分组测试集",
            H.table(["权重", "阈值", "正确框", "误框", "漏检"], pot_rows)
            + "<p>1,232 张，IoU ≥ 0.5。历史 V2 对照取 0.35。调整至 0.50 可少 73 个误框，也会多漏 55 个目标。V3 仅供对比。</p>",
        )
    )


def _reviewed_results(root):
    path = root / "docs/evidence/round15/comparison.json"
    try:
        report = json.loads(path.read_text(encoding="utf8"))
        result = {}
        for task in ("flame", "cookware"):
            record = report[task]
            if (record["best"] != report["detector"][task + "_sha"]
                    or any(record["test"][k] != v for k, v in report["detector"][task].items())):
                return {}
            result[task + "_r15"] = record
        return result
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def _round14(root):
    """Show fixed development measurements independently of the active weights."""
    path = root / "docs/evidence/round14/profiles.json"
    try:
        evidence = json.loads(path.read_text(encoding="utf8"))
        ap = json.loads(path.with_name("ap.json").read_text(encoding="utf8"))
        reviewed = _reviewed_results(root)
        rows = []
        for key, label in [
            ("flame_v7", "火焰 V7 · 旧版"),
            ("flame_r13", "火焰 R13 · 历史基线"),
            ("flame_r14", "火焰 R14 · 蓝火专项"),
            ("flame_r15", "火焰 R15 · 复核微调"),
            ("cookware_v2", "锅具 V2 · 旧版"),
            ("cookware_r14", "锅具 R14 · 混合训练"),
            ("cookware_r15", "锅具 R15 · 复核微调（默认）"),
        ]:
            if key in reviewed:
                ap[key] = reviewed[key]
                new, old = reviewed[key]["test"], reviewed[key]["prior"]
            elif key in evidence:
                row = evidence[key]
                if row["sha256"] != ap[key]["sha256"]:
                    return ""
                new, old = row["new"], row["prior_single"]
            else:
                continue
            rows.append([
                label, f'{float(ap[key]["validation"]["map50"]):.2%}',
                f'{float(ap[key]["test"]["map50"]):.2%}',
                f'{float(ap[key]["test"]["map50_95"]):.2%}',
                f'{int(new["tp"])} / {int(new["tp"]) + int(new["fn"])}',
                f'{float(new["precision"]):.1%}', f'{float(new["recall"]):.1%}',
                f'{float(old["recall"]):.1%}', str(int(old["fp"])),
            ])
    except (OSError, ValueError, KeyError, TypeError):
        return ""
    return H.card(
        "新旧场景对照 · 开发集",
        H.table(["模型", "验证 mAP50", "留出 mAP50", "留出 mAP50–95", "新集检出", "新集精确率", "新集召回率", "旧集召回率", "旧集误框"], rows)
        + '<p class="hint">火焰新集 34 张、旧集 17 张，锅具新集 31 张、旧集 1,232 张。'
          '各模型使用相同的第 13 批开发留出图，未使用第 15 批封存集。mAP 跨置信度计算。精确率与召回率按单图 640、IoU ≥ 0.5、火焰阈值 0.45、锅具阈值 0.35 统计。样本已用于开发，不能推断家庭厨房误报率。</p>'
          '<p>两套融合权重均不完整时，自动发现依次尝试 R18S 配合 R13 暖色复查、R13、V7、基线。锅具优先 R15，回退至 V2。'
          '要恢复默认权重，请将火焰和锅具都设为「自动发现」。切换不会改写单模型阈值。</p>'
        + _round17(root) + _round16(root),
    )


def _round17(root):
    """Keep operating points separate from AP and from the user's live settings."""
    try:
        data = json.loads((root / "docs/evidence/round17/thresholds.json").read_bytes())
        rows = []
        for key, label in (("flame_r13", "火焰 R13"), ("cookware_r15", "锅具 R15")):
            for threshold, score in data[key]["test"].items():
                values = []
                for metric in ("precision", "recall"):
                    lo, hi = score[metric + "_ci"]
                    values.append(f"{score[metric]:.1%}（{lo:.1%}–{hi:.1%}）")
                rows.append([label, f"{float(threshold):.2f}",
                             f'{int(score["tp"])} / {int(score["fp"])} / {int(score["fn"])}',
                             *values])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return ""
    return (
        '<details class="model-notes"><summary>降低阈值的影响 · 命中与误框</summary>'
        + H.table(["模型", "阈值", "命中 / 误框 / 漏检", "精确率（95% 区间）", "召回率（95% 区间）"], rows)
        + '<p class="hint">新场景开发留出集含 25 个火焰目标、27 个锅具目标。括号内为 Wilson 参考区间，'
          '同一画面或序列中的目标可能相关。误框数与实际预警次数不同。这些固定记录不会改动检测阈值。</p></details>'
    )


def _round16(root):
    """Paired training results, separate from the selectable live weights."""
    try:
        report = json.loads((root / "docs/evidence/round16/comparison.json").read_bytes())
        rows = []
        for key, label in [("r13", "R13 起点"), ("real", "原图曝光增强"),
                           ("transfer", "蓝火合成"), ("pot", "仅锅底合成 · 追加")]:
            row = report["trials"][key] if key == "r13" else report["means"][key]
            hits = row["blue"]["tp"] if key == "r13" else row["blue_mean_tp"]
            metrics = row["test"]
            rows.append([
                label, f'{row["validation"]["map50"]:.2%}', f'{metrics["map50"]:.2%}',
                f'{metrics["map50_95"]:.2%}', f'{metrics["precision"]:.2%}',
                f'{metrics["recall"]:.2%}', f'{hits:g} / 23',
                f'{row["prior"]["map50"]:.2%}',
            ])
    except (OSError, KeyError, TypeError, ValueError):
        return ""
    return (
        '<details class="model-notes"><summary>蓝火合成实验 · 与 R13 对照</summary>'
        + H.table(["增强方式", "验证 mAP50", "留出 mAP50", "留出 mAP50–95", "精确率",
                   "召回率", "蓝火平均命中", "旧集 mAP50"], rows)
        + '<p class="hint">三组均从 R13 开始，展示各组两次训练的均值。每组 265 张，合成图分别为 0、54、15 张。'
          '合成图仅用于训练。留出集 34 张，其中蓝火 22 张、23 个目标，旧集 17 张。'
          '精确率和召回率按置信度 0.45 计算。仅合成锅底火焰时，留出 mAP50 最高，'
          '但召回率和蓝火命中数仍低于 R13。追加实验已参考前两组留出结果，仅供开发分析，未采用 R16 权重。</p></details>'
    )


def _presets(req, root, config):
    installed = set(installed_fusions(root))
    parts = []
    for key, (mode, name, help_text) in PRESETS.items():
        ready = key in installed if key in FUSION_NAMES else (root / FLAME[key]).is_file()
        selected = key == preset_key(config)
        action = H.pill("当前配置" if ready else "缺少权重", "ok" if ready else "muted")
        if ready and not selected:
            action = ("<span>可用</span>" if not req.is_admin else
                      f'<form method="post" action="/models/select">'
                      f'<input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">'
                      f'<input type="hidden" name="weights_path" value="{key}">'
                      + "".join(f'<input type="hidden" name="{field}" value="keep">'
                                for field in ("cookware_weights_path", "confidence", "lighting", "stove_zoom"))
                      + f'<button class="btn btn-small" type="submit">切换到{mode}</button></form>')
        parts.append(f'<section class="inference-preset" data-selected="{str(selected and ready).lower()}">'
                     f'<h3>{mode}</h3><strong>{name}</strong><p>{help_text}</p>{action}</section>')
    return ('<div class="inference-presets">' + "".join(parts) + '</div>'
            '<p class="hint">模式名表示计算取向。不同场景的精度需分别验证。快捷切换仅指定全局火焰权重，'
            '保留原有阈值设置和设备、视频单独配置。单模型允许局部复查。下方可恢复自动发现。</p>')


def panel(req, root, config, requested=False):
    selection = ""
    if req.is_admin:
        controls = []
        candidates = {
            ("火焰", U2_DIM): "U2-DIM · F 组弱光增强（候选）",
            ("火焰", U2_RECOVER): "U2-RECOVER · E 组锅底补标（候选）",
            ("火焰", U2_STOVE): "U2-STOVE · B 组灶火补样（候选）",
            ("火焰", "r19-u2-640"): "U2-640 · 定位基线",
            ("火焰", "r19-u2-960"): "U2-960 · 高分辨率候选",
            ("火焰", "r18s"): "R18S · YOLO11s / 42",
            ("火焰", "r13"): "R13 · 历史基线",
            ("火焰", "r14"): "R14 · 蓝火专项候选",
            ("锅具", "r14"): "R14 · 混合训练候选",
            ("火焰", "r15"): "R15 · 火焰复核候选",
            ("锅具", "r15"): "R15 · 锅具复核（默认）",
        }
        for key, label, catalog in [
            ("weights_path", "火焰", FLAME),
            ("cookware_weights_path", "锅具", POT),
        ]:
            opts = [("keep", "保持当前"), ("auto", "自动发现")] + [
                (k, candidates.get((label, k), k.upper())) for k, path in catalog.items() if (root / path).is_file()
            ]
            if key == "weights_path":
                opts[2:2] = [(k, FUSION_LABELS[k]) for k in installed_fusions(root)]
            controls.append(H.field(label, key, "keep", kind="select", options=opts))
        controls.append(
            H.field(
                "锅具阈值",
                "confidence",
                "keep",
                kind="select",
                options=[
                    ("keep", "保持当前"),
                    ("0.35", "0.35 · 均衡"),
                    ("0.50", "0.50 · 减少误框"),
                ],
            )
        )
        controls.append(
            H.field(
                "暗光增强",
                "lighting",
                "keep",
                kind="select",
                options=[
                    ("keep", "保持当前"),
                    ("auto", "暗画面升至 832"),
                    ("off", "关闭"),
                ],
            )
        )
        controls.append(
            H.field(
                "灶台局部复查",
                "stove_zoom",
                "keep",
                kind="select",
                options=[
                    ("keep", "保持当前"),
                    ("on", "开启 · 实验性"),
                    ("off", "关闭"),
                ],
            )
        )
        selection = f'<form class="row" method="post" action="/models/select"><input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">{"".join(controls)}<button class="btn btn-primary">应用配置</button></form>'
    flame = FUSION_NAMES.get(config.flame_profile, model_key(config.weights, FLAME).upper())
    summary = f"<p>火焰 {flame} · {config.flame_conf:.4f}　锅具 {model_key(config.cookware_weights, POT).upper()} · {config.cookware_conf:.2f}</p>"
    zoom_state = "开启" if config.stove_zoom else "关闭"
    blue = (
        "主模型弱信号由 V9 核对位置和蓝色特征，其余漏检尝试局部放大。"
        if config.blue_weights
        else "仅局部放大，V9 辅助未配置。"
    )
    overview = summary + '<p class="hint">已标定灶台的监测和视频分析中，锅具在区内连续 3 帧位置吻合才显示。单图直接检测。锅具状态不控制离人计时。</p>'
    if config.flame_profile:
        overview += '<p class="hint">融合方案使用固定视角与阈值，不叠加暗光增强、颜色辅助或局部放大。切换后对图片、视频和摄像头生效。</p>'
    elif model_key(config.weights, FLAME) in HD_REPLAY_MODELS:
        overview += '<p class="hint">基础输入为 640 且视频宽度达到 960 像素时，火焰检测输入提高到 960。请结合难例分析中的漏检和误检数选择模型。</p>'
    if config.warm_weights:
        overview += '<p class="hint">R18S 未检出区域内火焰时，R13 复查暖色明火。基础输入为 640 时，宽度达到 960 的图像或设备使用 960 火焰输入。该复查与下方局部放大独立。</p>'
    summary = f"<p>灶台局部复查 · {zoom_state}。仅用于标定了灶台的单模型监测和回放。{blue}复查需连续 3 帧位置吻合，主模型可确认同位置的连续候选。区域过大或过小会跳过，开启会增加耗时和显存占用。</p>"
    state = "开启" if config.low_light else "未生效" if requested else "关闭"
    summary += f"<p>暗光增强 · {state}。仅对 V7 且基础分辨率为 640 时生效。暗画面可能增加推理耗时。</p>"
    instruction = "停止监测和回放后可切换。" if req.is_admin else "当前为只读视图，配置由管理员调整。"
    return (
        H.card(
            "全局检测配置",
            overview + _presets(req, root, config)
            + f'<details class="model-notes"><summary>灶台局部复查 · {zoom_state}　暗光增强 · {state}</summary>{summary}</details>'
            + selection
            + f'<p class="hint">{instruction}设备单独指定的火焰权重优先。下方为固定实验记录，切换配置不会重新评测。</p>',
        )
        + H.card(
            "主机资源",
            '<div class="resource-values" data-host-resources>正在读取本机负载…</div>',
            subtitle="整机占用 · GPU 0 · 页面可见时每 5 秒采样",
        )
        + _round14(root)
        + comparison(root)
    )
