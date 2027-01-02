"""Model and dataset diagnostics. Rendering reads local evidence only."""

from __future__ import annotations

import json
from pathlib import Path

from ..profiles import FUSIONS, FUSION_LABELS, FUSION_NAMES, installed_fusions, FLAME, POT, model_key
from ..storage import source_kind
from . import html as H
from .flame_evidence import frozen_holdout, render as render_flame_evidence
from .http import Request
from .model_panel import panel
from .training_view import render as render_training_view


def models_body(req: Request, site, code_root: Path) -> str:
    dataset_root = site.root / "data" / "raw" / "gc_kitchen_annotation_v6_yolov8"
    dataset_yaml = dataset_root / "data.yaml"
    if not dataset_yaml.is_file():
        packaged_dataset = code_root / "data" / "raw" / "gc_kitchen_annotation_v6_yolov8"
        if (packaged_dataset / "data.yaml").is_file():
            dataset_root = packaged_dataset
            dataset_yaml = dataset_root / "data.yaml"
    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    split_rows: list[list[str]] = []
    class_names: list[str] = []
    license_name = "—"
    source_url = "https://universe.roboflow.com/sojib-ldk6u/gc_kitchen_annotation/dataset/6"
    dataset_ready = dataset_yaml.is_file()
    parse_error = ""
    if dataset_ready:
        try:
            import yaml

            metadata = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8")) or {}
            raw_names = metadata.get("names", [])
            if isinstance(raw_names, dict):
                class_names = [str(raw_names[key]) for key in sorted(raw_names, key=lambda value: int(value))]
            elif isinstance(raw_names, list):
                class_names = [str(value) for value in raw_names]
            roboflow = metadata.get("roboflow", {}) or {}
            license_name = str(roboflow.get("license") or "未在 data.yaml 中声明")
            source_url = str(roboflow.get("url") or source_url)
            for split in ("train", "valid", "test"):
                image_dir = dataset_root / split / "images"
                count = sum(1 for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in image_suffixes) if image_dir.is_dir() else 0
                split_rows.append([split, str(count), "已找到" if image_dir.is_dir() else "目录缺失"])
        except Exception as exc:  # noqa: BLE001 - status page should remain available
            parse_error = f"{type(exc).__name__}: {exc}"
            dataset_ready = False

    runtime = site.service.status()
    class_rows = [[str(index), name] for index, name in enumerate(class_names)]
    split_table = H.table(["数据划分", "图像数", "状态"], split_rows) if dataset_ready else H.empty_state("尚未在 data/raw 中发现已审计的 gc_kitchen_annotation v6 数据集。")
    classes_table = H.table(["类别编号", "原始类别"], class_rows) if class_rows else H.empty_state("没有可读取的类别定义。")
    dataset_status = H.pill("本地数据已就位", "ok") if dataset_ready else H.pill("未就绪", "warn")
    dataset_detail = f"Roboflow Universe · v6 · {H.esc(license_name)} · {dataset_status}"
    if parse_error:
        dataset_detail += f'<p class="fault-line">读取数据集元信息失败：{H.esc(parse_error)}</p>'
    dataset_detail += f'<p><a href="{H.esc(source_url)}" target="_blank" rel="noopener">查看数据来源与许可</a></p>'

    prepared_root = site.root / "data" / "processed" / "gc_kitchen_stove_state_v2"
    if not (prepared_root / "data.yaml").is_file():
        packaged_prepared = code_root / "data" / "processed" / "gc_kitchen_stove_state_v2"
        if (packaged_prepared / "data.yaml").is_file():
            prepared_root = packaged_prepared
    prepared_manifest = prepared_root / "preparation_manifest.json"
    if (prepared_root / "data.yaml").is_file() and prepared_manifest.is_file():
        try:
            prepared_data = json.loads(prepared_manifest.read_text(encoding="utf-8"))
            split_counts = []
            for split_name in ("train", "val", "test"):
                split_report = prepared_data.get("splits", {}).get(split_name, {})
                kept = int(split_report.get("images", {}).get("images_included", 0))
                split_counts.append(f"{split_name} {kept}")
            prepared_status = (
                f'<p>{H.pill("已生成", "ok")} 三类灶火状态数据准备集</p>'
                f'<p class="muted">保留样本：{H.esc(" · ".join(split_counts))}</p>'
                '<p class="muted">公开 test 只可用于探索性诊断，不能作为独立场景泛化结果。</p>'
            )
        except (OSError, ValueError, TypeError) as exc:
            prepared_status = f'<p class="fault-line">准备清单读取失败：{H.esc(exc)}</p>'
    else:
        prepared_status = '<p>尚未生成灶火状态训练准备集。</p><p class="muted">可运行 <code>python scripts/prepare_gc_kitchen.py</code> 生成带逐图映射清单的数据副本。</p>'

    settings = site.service.settings
    config = site.service.detector_profile({}, project_root=code_root)
    configured_weights = config.weights or ""
    weights_path = Path(configured_weights) if configured_weights else None
    weights_exists = bool(weights_path and weights_path.is_file())
    flame_status = (
        f'<p>当前火焰权重</p><p class="muted"><code>{H.esc(configured_weights)}</code></p>'
        if weights_exists
        else "尚未发现可用的专用火焰权重。当前仿真或 COCO 路径不代表已训练灶火模型。"
    )
    installed = installed_fusions(code_root)
    if config.flame_profile:
        flame_status = "".join(
            f"<p>{'已安装' if (code_root / name).is_file() else '缺失'} · <code>{H.esc(name)}</code></p>"
            for name in FUSIONS[config.flame_profile]
        )
    coco_path = Path(config.coco_model) if config.coco_model else None
    person_status = (
        "本机已找到配置的 COCO 权重，可作为 person 类基线；仍需在本机灶台视角验证。"
        if coco_path and coco_path.is_file()
        else "本机未找到配置的 COCO 权重文件。当前不能确认 person 检测已可运行。"
    )
    custom_detectors = [
        item.get("detector") or {}
        for item in runtime.get("cameras", [])
        if source_kind(item.get("source")) != "demo" and str((item.get("detector") or {}).get("mode")) == "custom"
    ]
    if custom_detectors:
        person_available = all(
            bool(detector.get("person_backend_loaded"))
            or any(str(name).casefold() == "person" for name in detector.get("class_names", []))
            for detector in custom_detectors
        )
        person_status = (
            "自定义火焰模型与 person 检测模型均已加载；仍需用目标灶台视角验证人员区域判定。"
            if person_available
            else "自定义模型当前未显示可用的 person 类检测后端，人体在位不能判为已验证。"
        )

    cookware_data_root = code_root / "data/processed/kitchen_safety_pot_v2_grouped"
    cookware_split_rows = []
    cookware_data_ready = (cookware_data_root / "data.yaml").is_file()
    if cookware_data_ready:
        for split_name in ("train", "val", "test"):
            image_dir = cookware_data_root / "images" / split_name
            image_count = sum(1 for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in image_suffixes) if image_dir.is_dir() else 0
            cookware_split_rows.append([split_name, str(image_count), "已找到" if image_dir.is_dir() else "目录缺失"])
    cookware_path = config.cookware_weights or "未发现锅具权重"
    cookware_exists = bool(config.cookware_weights and Path(cookware_path).is_file())
    cookware_detectors = [item.get("detector") or {} for item in runtime.get("cameras", [])]
    cookware_loaded = any(bool(item.get("cookware_backend_loaded")) for item in cookware_detectors)
    cookware_errors = [str(item.get("cookware_error")) for item in cookware_detectors if item.get("cookware_error")]
    if cookware_loaded:
        cookware_model_status = f'<p>{H.pill("后端已加载", "ok")} 单类 cookware 检测</p>'
    elif cookware_errors:
        cookware_model_status = f'<p>{H.pill("加载异常", "danger")} {H.esc(cookware_errors[0])}</p>'
    elif cookware_exists:
        cookware_model_status = f'<p>{H.pill("权重已找到", "ok")} 等待监测服务加载</p>'
    else:
        cookware_model_status = f'<p>{H.pill("未配置", "muted")} 请在设置中指定权重文件。</p>'
    cookware_model_status += f'<p class="muted"><code>{H.esc(str(cookware_path))}</code></p>'
    cookware_model_status += '<p class="muted">锅具检测只表示画面中是否检测到可见锅具，不判断锅内液位或干烧。</p>'
    cookware_dataset_status = (
        f'<p>{H.pill("数据已就位", "ok")} 单类 cookware，train / val / test 按来源组拆分</p>'
        if cookware_data_ready
        else '<p>本机未找到已准备的 Kitchen Safety v9 分组数据集。</p>'
    )
    cookware_dataset_status += (
        H.table(["划分", "图像数", "状态"], cookware_split_rows)
        if cookware_split_rows
        else ""
    )

    detector_rows = []
    for camera in runtime.get("cameras", []):
        if source_kind(camera.get("source")) == "demo":
            detector_rows.append([camera["name"], "场景仿真 · 无模型推理", "脚本", "脚本", "—"])
            continue
        detector = camera.get("detector") or {}
        names = {str(name).casefold() for name in detector.get("class_names", [])}
        mode = str(detector.get("mode") or "unknown")
        flame_state = ("加载异常" if detector.get("error") else "等待加载" if not detector.get("loaded") else
                       "火焰权重已加载" if mode == "custom" and names.intersection({"flame","gas-stove-flame","flame-under-pot"}) else
                       "等待加载" if mode in {"none", "unknown", "unloaded", "custom"} else "颜色先验兜底" if mode == "heuristic" else "COCO 模式")
        if detector.get("weights"):
            name = FUSION_NAMES.get(detector.get("flame_profile"), model_key(detector["weights"], FLAME).upper())
            flame_state = name + " · " + flame_state
        if detector.get("warm_calls") or detector.get("warm_error"):
            flame_state += f" · R13 暖色复查 {detector['warm_calls']} 次，补检 {detector['warm_hits']} 帧"
            if detector.get("warm_error"):
                flame_state += " · 暖色复查异常"
        person_state = "已加载" if detector.get("person_backend_loaded") or "person" in names else "未确认"
        if detector.get("cookware_backend_loaded"):
            pot_state = "已加载"
        elif detector.get("cookware_error"):
            pot_state = "加载异常"
        elif detector.get("cookware_weights"):
            pot_state = "等待加载"
        else:
            pot_state = "未配置"
        zoom_info = ""
        if detector.get("stove_zoom"):
            zoom_info = f" · 局部复查 {detector.get('zoom_calls', 0)} 次（V9 {detector.get('blue_calls', 0)} 次），失败 {detector.get('zoom_errors', 0)} 次" if detector.get("stove_zone") else " · 未标定灶台"
            if detector.get("blue_failed"):
                zoom_info += " · V9 异常，已停用辅助模型"
        detector_rows.append([
            camera.get("name") or camera.get("camera_id"),
            flame_state + (f" · {detector['flame_input_size']} px" if detector.get("flame_input_size") else "") + zoom_info,
            person_state,
            model_key(detector["cookware_weights"], POT).upper() + " · " + pot_state if detector.get("cookware_weights") else pot_state,
            detector.get("cookware_weights") or "—",
        ])
    if not detector_rows:
        detector_rows = [["当前无运行摄像头", "—", "—", "—", str(cookware_path) if cookware_exists else "—"]]
    try:
        training_html = render_training_view(code_root)
    except (OSError, ValueError, KeyError, TypeError):
        training_html = '<section class="card"><h2>训练分析台</h2><p class="muted">本机未找到可核对的完整训练证据。部署包可继续使用模型配置与历史说明。</p></section>'

    def configured_name(path, catalog=None):
        if not path:
            return "未配置"
        name = model_key(path, catalog).upper() if catalog else path.stem
        if name == "CUSTOM":
            name = "自定义 " + path.name
        return H.esc(name) + ("" if path.is_file() else "（文件缺失）")

    active = FUSION_NAMES.get(config.flame_profile, configured_name(weights_path, FLAME))
    if config.flame_profile and config.flame_profile not in installed:
        active += "（权重缺失，无法运行）"
    selection_mode = "手动指定" if settings.get("weights_path") else "自动发现"
    device = "GPU 0" if config.device == "0" else H.esc(config.device.upper())
    choices = "　".join(f"{label} · {'已安装' if k in installed else '缺少权重'}"
                       for k, label in FUSION_LABELS.items())
    body = f"""
<section class="hero"><div><h1>模型与数据</h1>
<p class="muted"><strong>当前全局检测配置</strong>　火焰 {active}{" + R13 暖色复查" if config.warm_weights else ""}　·　锅具 {configured_name(Path(cookware_path) if config.cookware_weights else None, POT)}　·　人体 {configured_name(coco_path)}　·　{selection_mode}　·　{device}</p>
<p class="hint">{choices}</p>
<p class="hint">自动模式按首选、次选顺序使用完整组合，均缺失时沿用旧版单模型或暖色复查配置。设备单独指定的权重优先。<a href="#backend-status">查看各设备加载状态</a></p></div></section>
{panel(req, code_root, config, settings.get("low_light"))}
{frozen_holdout(code_root)}
{render_flame_evidence(code_root)}
{training_html}<script src="{H.asset('training.js')}" defer></script>
<section class="grid grid-2">
  {H.card("厨房火焰数据集", dataset_detail, subtitle="gc_kitchen_annotation v6")}
  {H.card("专用火焰权重", flame_status, subtitle="部署状态")}
</section>
<section class="grid grid-2">{H.card("训练准备集", prepared_status, subtitle="火焰 / 反光 / 无火状态 pilot")}</section>
<section class="grid grid-2">
  {H.card("锅具数据集", cookware_dataset_status, subtitle="Kitchen Safety System v9 · 单类映射")}
  {H.card("锅具模型", cookware_model_status, subtitle="独立 cookware 后端")}
</section>
<section class="grid grid-2" id="backend-status">
  {H.card("各检测系统运行状态", H.table(["设备", "火焰", "人体", "锅具", "锅具权重路径"], detector_rows), subtitle="各后端独立加载和显示")}
  {H.card("人员在位能力", f'<p>{person_status}</p><p class="muted">公开 v6 数据没有 person 类。当前视觉逻辑也不能判断锅内是否无水、温度是否过高或真实干烧。</p>')}
</section>
<section class="grid grid-2">
  {H.card("原始类别", classes_table, subtitle="数据源标签保持原样")}
  {H.card("数据划分", split_table, subtitle="按本地文件实际计数")}
</section>
<section class="card"><h2>评估边界</h2>
<p>该版本的文件完整性检查已通过，但近似图像跨越 train、valid、test 的风险较高。公开 test 划分暂不作为独立场景泛化结果。后续应记录按采集场次划分的测试数据；数据集本身没有人员、锅内干烧或无人时长真值。</p>
<p>早期火焰基线在跨来源蓝色灶火样例上存在漏检。另一公开数据的 fire 标签中还发现瓷盘等语义问题，不能直接合并标签重训或当作真实误报率依据。旧权重保留供对比，数据复核、跨来源诊断和失败样例见 <code>docs/火焰数据复核与跨来源评估.md</code>。</p>
<p class="muted">完整审计见 <code>docs/dataset_audit_gc_kitchen_v6.md</code>。训练映射和逐图记录见本地准备清单。人员检测继续使用单独的 person 基线。</p></section>
"""
    return body
