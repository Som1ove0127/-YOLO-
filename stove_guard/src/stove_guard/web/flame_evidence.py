"""Render only like-for-like development evaluations, independent of deployment settings."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import re

from . import html as H

DEV = [754, 273, 374, "b8f297c3e9f1fc7f787620195f383fc2aef7b55abeaa6a8d0caaab454ea7e4bf"]
EXTERNAL = [35, 25, 31, "c762bb9fe7e53fd883d346b4e834b2324e5cc0fb713de755cc428cce55bf703d"]
RING = [39, 15, 33, "3c239530532b7db9e3dd4d2a96e559de34d478ad335b5d7a3b88b19f097a168d"]
START = "ca9edd1ef4a50c6333700c6498a22c5d841580e96bcfe0941e95d5a7fb838371"
STOVE = "4a4eb0122460e4975b04648db379b2bcf59bf5c96a1d57d48a83fc6fc3922b30"
FOCUS = {"recover": "E · 补标锅底火焰", "dim": "F · 弱光与小目标增强"}
R18S = "bd0c46cc4d43d3da8a33321371345b778db415c8e4d1804632229f8df6355eed"
DIM = "eee3d00289bc78d7f2ede07153076b67529573d8bd58ba89bf785a4d36354954"
MEDIUM = "d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95"
GROUP_SHA = "71689a8b33c9e58b3184480362ef4457b505006526baa53000bc9d727a159e33"
EXTENDED = "f34971c1ba7edcc273055320bc10d1988d163b50b352c02642d606792e0d3a7b"
I_CHECKPOINT = "3ac8b567078b20a908251120cffe80b66d2f262e52ea4f7fd99bc8547a9dc9af"
K_CHECKPOINT = "4004850e7db9a1c6062addf4c2f43add7b8ab00fa52e71ac93849bd39efba7ec"
COCO_SMALL = "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"
Q_SPLIT = [1473, 1093, 1539, "a642b2d8cd548eea95df0873c76c9904ab4f0e377ddcea992fc7e121faddc225"]
N_SPLIT = [2448, 1544, 2153, "af59af88217d8ae8fe37ab46c0d830cc6746c8067afb6891049a56959606dcd1"]
FAMILY_SPLIT = [1722, 1112, 1598, "f8a5c5e04fed72ee6c4d7ae449a0ff4188e39e8669acd27cab334b5216ccd0db"]
PARENTS = {"family": COCO_SMALL, "independent": COCO_SMALL, "screened": COCO_SMALL, "overlap": EXTENDED, "transfer": I_CHECKPOINT, "oriented": K_CHECKPOINT,
           "burner": EXTENDED, "warm": EXTENDED, **dict.fromkeys(FOCUS, STOVE), "rectangle": DIM, "extended": DIM, "medium": MEDIUM}
RUNS = {
    "reference": {"r18s": "R18S · 单模型"},
    "flame_ab_0101": {"u2_640": "U2-640 · 基线", "u2_960": "U2-960 · 统一输入",
                      "control": "A · 清洗训练集", "stove": "B · 增加灶火样本"},
    "flame_localize_0101": {"relabel": "C · 修订训练框", "box_dfl": "D · 加强定位损失"},
    "flame_focus_0101": FOCUS,
    "flame_precision_0101": {"rectangle": "G · 矩形批次微调"},
    "flame_expand_0101": {"extended": "H · 明火和灯光补样"},
    "flame_medium_0101": {"medium": "I · YOLO11m 迁移训练"},
    "flame_warm_0101": {"warm": "J · 明火扩充与去重"},
    "flame_burner_0101": {"burner": "K · 双灶漏标复核"},
    "flame_transfer_next": {"transfer": "L · 中型模型补标微调"},
    "flame_oriented_next": {"oriented": "M · 补样与旋转增强"},
    "flame_family_stage4": {"family": "S · 同源变体限额训练"},
    "flame_screened_stage3": {"screened": "N · 同场景筛查后训练"},
    "flame_independent_stage3": {"independent": "Q · COCO 初始化对照"},
    "flame_overlap_stage2": {"overlap": "P · 加强高重叠框定位"},
}
VAL = dict(split="val", imgsz=640, batch=4, conf=.001, iou=.70, rect=True, half=False, device=0)


def read_record(path: Path, key: str) -> dict:
    protocol = json.loads((path.parent / "protocol.json").read_bytes())
    row = json.loads(path.read_bytes())
    if (protocol["splits"]["dev"] != DEV or protocol["start_sha256"] != PARENTS.get(key, START)
            or any(protocol["val"][k] != v for k, v in VAL.items())
            or protocol["ultralytics"] != "8.4.262" or protocol["torch"] != "2.14.1+cu130"):
        raise ValueError("Different validation protocol")
    if (row["model"] != key or row["split"] != "dev" or row["counts"] != DEV[:3]
            or row["split_sha256"] != DEV[3] or not re.fullmatch("[a-f0-9]{64}", row["sha256"])
            or (key == "u2_640" and row["sha256"] != START)
            or (key == "stove" and row["sha256"] != STOVE)
            or (key == "r18s" and row["sha256"] != R18S)):
        raise ValueError("Different validation inputs")
    controls = {"screened": N_SPLIT, "independent": Q_SPLIT, "family": FAMILY_SPLIT}
    if key in controls and protocol["splits"][key] != controls[key]:
        raise ValueError("Unexpected COCO control training set")
    if key == "overlap" and (protocol["splits"]["overlap"] != Q_SPLIT
            or protocol["loss"] != "1-CIoU+0.5*(IoU-IoU^3); unchanged DFL"):
        raise ValueError("Unexpected localization experiment")
    _validate_scores(row, .45)
    return row


def _validate_scores(row, conf, split=DEV):
    aps = row["ap_by_iou"]
    if not isinstance(aps, list) or len(aps) != 10 or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in aps):
        raise ValueError("Invalid AP curve")
    for metric, value in (("map50", aps[0]), ("map75", aps[5]), ("map50_95", sum(aps) / 10)):
        if not math.isclose(row[metric], value, abs_tol=1e-8):
            raise ValueError("AP summary mismatch")
    op = row["operating_point"]
    counts = [op[k] for k in ("tp", "fp", "fn", "negative_images", "false_positive_images")]
    if (op["conf"] != conf or op["match_iou"] != .5 or any(type(n) is not int or n < 0 for n in counts)
            or op["tp"] + op["fn"] != split[2] or op["negative_images"] != split[0] - split[1]
            or op["false_positive_images"] > min(op["negative_images"], op["fp"])):
        raise ValueError("Fixed operating point mismatch")


def _curves(root: Path, accepted: dict) -> str:
    """Show complete epoch logs only for the matching frozen checkpoints."""
    base = root / "docs/evidence/flame_trials"
    series = []
    for folder, models in RUNS.items():
        for key, label in models.items():
            if key not in accepted or key in ("r18s", "u2_640", "u2_960"):
                continue
            try:
                saved = read_record(base / folder / f"{key}_dev.json", key)
                if saved["sha256"] != accepted[key][1]:
                    continue
                with (base / folder / f"{key}.csv").open(encoding="utf-8-sig", newline="") as f:
                    rows = list(csv.DictReader(f))
                epochs = {"recover": 5, "dim": 5, "rectangle": 5, "extended": 8,
                          "medium": 26, "warm": 8, "burner": 5, "transfer": 9, "oriented": 6, "overlap": 5,
                          "independent": 24, "screened": 24, "family": 24}.get(key, 12)
                if not 2 <= epochs <= 26:
                    continue
                if [int(r["epoch"]) for r in rows] != list(range(1, epochs + 1)):
                    continue
                values = [float(r["metrics/mAP50-95(B)"]) for r in rows]
                if all(0 <= v <= 1 for v in values):
                    series.append((label, values))
            except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, csv.Error):
                continue
    if not series:
        return ""
    low = max(0, min(math.floor(min(v) * 100) for _, v in series) - 1)
    high = min(100, max(math.ceil(max(v) * 100) for _, v in series) + 1)
    lines = []
    for label, values in series:
        points = [(4 + i * 220 / (len(values)-1), 60 - (v * 100 - low) * 56 / (high - low)) for i, v in enumerate(values)]
        best = values.index(max(values))
        coords = " ".join(f"{x},{y:.2f}" for x, y in points)
        numbers = "、".join(f"{v:.2%}" for v in values)
        chart = (
            f'<svg width="228" height="64" viewBox="0 0 228 64" role="img" aria-label="第 1 至 {len(values)} 轮 {numbers}">'
            f'<title>{numbers}</title><polyline fill="none" stroke="currentColor" stroke-width="2" points="{coords}"/>'
            f'<circle cx="{points[best][0]}" cy="{points[best][1]:.2f}" r="4" fill="currentColor"/></svg>')
        lines.append([f"{label} · {len(values)} 轮", H.TrustedHTML(chart), f"{values[0]:.2%}", f"第 {best + 1} 轮 · {values[best]:.2%}", f"{values[-1]:.2%}"])
    return (
        '<details class="model-notes" data-flame-curves><summary>微调曲线 · 各组逐轮表现</summary>'
        f'<p>纵轴统一为 {low}% 至 {high}%，圆点标出最高值。曲线取自训练日志，每轮验证的批量与上表独立复测不同。</p>'
        + H.table(["组别", "逐轮 mAP50–95", "起始", "峰值", "末轮"], lines) + '</details>')


def _views(root: Path, accepted: dict, *, ring=False, external=False) -> str:
    """Separate multi-pass scores and their calibrated display threshold from the single-pass table."""
    rows = []
    best = 0.0
    split, counts, protocol = ("ring39", RING, dict(VAL, device="cpu")) if ring else ("dev", DEV, VAL)
    if external:
        split, counts = "external35", EXTERNAL
    groups = () if ring or external else (("pot", 127), ("weak", 54), ("small", 33))
    ensembles = {"balanced": ("E + I", [2, 1], None), "triple": ("E + I + J", [2, 1, 1], "warm"),
                 "equal_k": ("E + I + K", [1, 1, 1], "burner"),
                 "quad": ("E + I + K + M", [1, 1, 1, 1], "burner"),
                 "quad_p": ("E + I + P + M", [1, 1, 1, 1], "overlap"),
                 "quad_q": ("E + I + P + Q", [1, 1, 1, 1], "overlap")}
    singles = ("burner", "overlap", "independent", "screened", "family")
    keys = ((*singles, "equal_k", "quad", "quad_p", "quad_q") if external else
            ("recover", "extended", "medium", *singles, *ensembles))
    for key in keys:
        primary = "recover" if key in ensembles else key
        if primary not in accepted:
            continue
        path = root / "docs/evidence/flame_trials/views" / f"{key}_{split}.json"
        try:
            item = json.loads(path.read_bytes())
            if (item["model"] != key or item["split"] != split or item["counts"] != counts[:3]
                    or item["split_sha256"] != counts[3] or item["sha256"] != accepted[primary][1]
                    or (groups and item["group_sha256"] != GROUP_SHA)
                    or any(item["val"][k] != v for k, v in protocol.items())):
                continue
            if key in ensembles:
                title, weights, third = ensembles[key]
                if ("medium" not in accepted or item["secondary_sha256"] != accepted["medium"][1]
                        or item["weights"] != weights or item["passes"] != 4 * len(weights)
                        or (third and (third not in accepted or item["third_sha256"] != accepted[third][1]))):
                    continue
                fourth = "independent" if key == "quad_q" else "oriented"
                if len(weights) == 4 and (fourth not in accepted or item["fourth_sha256"] != accepted[fourth][1]):
                    continue
                label = f"{title} · {4 * len(weights)} 次推理"
            else:
                label = accepted[key][0] + " · 4 次"
            _validate_scores(item, .30, counts)
            point = item["operating_point"]
            hits = [str(point["tp"])] if ring or external else []
            for name, n in groups:
                group = item["groups"][name]
                if group["images"] != n or type(group["hits"]) is not int or not 0 <= group["hits"] <= n:
                    raise ValueError("Different group")
                hits.append(f'{group["hits"]}/{n}')
            best = max(best, item["map50_95"])
            rows.append([label, f'{item["map50"]:.2%}', f'{item["map75"]:.2%}',
                         H.TrustedHTML(f'<strong>{item["map50_95"]:.2%}</strong>'), *hits,
                         f'{point["fp"]} / {point["fn"]}'])
        except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError):
            continue
    if not rows:
        return ""
    if external:
        return (
            '<details class="model-notes" data-external-views><summary>外部图片复核 · 35 张历史样本</summary>'
            '<p>共 25 张有火图、10 张空标注图、31 个框。该批图片已用于历史对比，样本量小，'
            '不能代替独立现场验证。请将下表与开发集分开解读。</p>'
            + H.table(["版本", "mAP50", "AP75", "mAP50–95", "命中框", "误检 / 漏检"], rows)
            + '<p>同一批原图，GPU 输入 640，批量 4。误检与漏检按融合分数 0.30、IoU 0.50 统计。</p></details>')
    if ring:
        return (
            '<details class="model-notes" data-ring-views><summary>灶具图片专项复查 · 39 张小样本</summary>'
            '<p>15 张有火，24 张无火，共 33 个火焰框。样本经过初筛与重新标注，仅作专项检查。'
            '不计入 754 张开发图的达标判断，也不代表实时监测效果。</p>'
            + H.table(["版本", "专项 mAP50", "专项 mAP75", "专项 mAP50–95", "命中框", "误检 / 漏检"], rows)
            + '<p>CPU 推理，输入 640，融合分数 0.30，匹配 IoU 0.50。AP 使用完整候选排序。</p></details>')
    return (
        f'<details class="model-notes" data-flame-views><summary>图片多尺度复查 · 最高 mAP50–95 {best:.2%}</summary>'
        '<p>同一批 754 张开发图。将原图、水平镜像、缩小和放大后的结果映射回同一坐标系，'
        '对位置一致的框加权。每个模型推理 4 次。E + I 权重为 2∶1，E + I + J 为 2∶1∶1，其余组合均为等权。</p>'
        '<p>部分训练图与开发图含同一厨房的不同画面。N 组筛查相似场景，S 组进一步排除同视频片段并按来源文件名限额。各组只供开发比较，不能据此判断新厨房的识别效果。</p>'
        + H.table(["版本", "mAP50", "mAP75", "mAP50–95", "锅底遮挡", "弱蓝火", "小目标", "误检 / 漏检"], rows)
        + '<p>每个视图的候选置信度下限为 0.001。命中数、误检框和漏检框按融合分数 0.30 统计。'
          '含 N、Q 或 S 的方案仅供研究对照。图片检测可选项以已安装的模型为准。实际监测方案见上方全局检测配置。</p></details>')


def _focus(root: Path, accepted: dict) -> str:
    """Keep subset hit counts distinct from full-set AP and include only paired checkpoints."""
    keys = ("stove", "recover", "dim")
    if not all(k in accepted for k in keys):
        return ""
    lines = []
    for size in (640, 960):
        path = root / "docs/evidence/flame_trials/flame_focus_0101" / f"groups_{size}.json"
        try:
            data = json.loads(path.read_bytes())
            if (data["split_sha256"] != DEV[3] or data["group_sha256"] != GROUP_SHA
                    or any(data["val"][k] != v for k, v in dict(VAL, imgsz=size, conf=.45).items())):
                continue
            block = []
            for key in keys:
                item = data["models"][key]
                op = item["counts"]
                if (item["sha256"] != accepted[key][1] or op["tp"] + op["fn"] != DEV[2]
                        or op["conf"] != .45 or op["match_iou"] != .5 or op["negative_images"] != 481
                        or any(type(op[k]) is not int or op[k] < 0 for k in ("tp", "fp", "fn"))):
                    raise ValueError("Unexpected model or operating point")
                line = [accepted[key][0], str(size)]
                for name, n in (("pot", 127), ("weak", 54), ("small", 33)):
                    sample = item["groups"][name]
                    hits = sample["hits"]
                    if sample["images"] != n or type(hits) is not int or not 0 <= hits <= n:
                        raise ValueError("Unexpected group counts")
                    line.append(f"{hits} / {n}")
                block.append([*line, str(op["fp"]), str(op["fn"])])
            lines.extend(block)
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            continue
    if not lines:
        return ""
    return (
        '<details class="model-notes" data-focus-groups><summary>难例分析 · 锅底遮挡、弱蓝火与小目标</summary>'
        '<p>下表按单目标图片统计命中数，置信度 0.45，匹配 IoU 0.50。最后两列覆盖全部 754 张图。</p>'
        + H.table(["版本", "输入", "锅底遮挡", "弱蓝火", "小目标", "全组误检框", "全组漏检框"], lines)
        + '<p>锅底遮挡和弱蓝火由视觉模型复核，小目标指按长边缩放至 640 后框短边不足 32 像素。'
          '各组有重叠，不能相加。960 输入用于分辨率对照，未计入上方 640 的排名。</p></details>')


def _supplement(root: Path, accepted: dict) -> str:
    """Only show frozen stress and clip results for the matching checkpoint."""
    checks = root / "docs/evidence/flame_trials/checks"
    expected = dict(accepted)
    expected["r18s"] = ("R18S", R18S)
    rows = []
    for key, (label, weight) in expected.items():
        try:
            row = json.loads((checks / f"{key}.json").read_bytes())
            replay = row["replay"]
            hashes = replay["sha256"]
            if (row["model"] != key or row["weight_sha256"] != weight or hashes["weights"] != weight
                    or row["manifest_sha256"] != RING[3]
                    or row["video_sha256"] != "540b1b326beca0d6f5c8e41a48ab27f38158e6c49b72d73fa1a943675c53460d"
                    or replay["flame"] != key or replay["warm"] != (key == "r18s")
                    or replay["flame_size"] != 960 or replay["cookware"] != "r15"
                    or not replay["zoom"] or replay["counts"]["frames"] != 125):
                continue
            hits = replay["counts"]["frame_flame"]
            op = row["fixed"]
            events = replay["frame_guard"]["changes"]
            if (not all(0 <= row[k] <= 1 for k in ("map50", "map50_95"))
                    or not all(type(v) is int and v >= 0 for v in [hits, op["tp"], op["fp"], op["fn"]])
                    or hits > 125 or op["tp"] + op["fn"] != 33):
                continue
            stages = [next((f"{t:.2f}" for t, k in events if k == level and 0 <= t <= 25), "—")
                      for level in ("notice", "warning", "emergency")]
            rows.append([label, f'{row["map50"]:.2%}', f'{row["map50_95"]:.2%}',
                         f'{op["tp"]} / {op["fp"]} / {op["fn"]}', f"{hits} / 125", " / ".join(stages)])
        except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError):
            continue
    if not rows:
        return ""
    table = H.table(["版本", "专项 mAP50", "专项 mAP50–95", "命中 / 误检 / 漏检",
                     "有火帧", "轻提示 / 警示 / 紧急（秒）"], rows)
    return (
        '<details class="model-notes"><summary>专项复核 · 39 张灶具图与 25 秒视频</summary>'
        '<p>图像检查含 15 张有火图、24 张无火图，共 33 个重新标注的火焰框。来源曾做过初筛，'
        '样本少，结果不计入上方 754 张开发图的目标判断。图片统一输入 640，均使用单模型。</p>'
        + table +
        '<p>视频每秒取 5 帧，火焰输入 960，开启灶台局部复查。R18S 回放额外启用 R13。'
        '预警阈值临时设为 2、5、8 秒。表中时间从视频开头算起，有火帧是模型检出数，未逐帧核对真值。</p>'
        '</details>')



def _edge_review(root: Path, accepted: dict) -> str:
    """Only render the matched continuations and the unchanged P input-size check together."""
    if "overlap" not in accepted:
        return ""
    folder = root / "docs/evidence/flame_trials/flame_edges_stage5"
    parent = accepted["overlap"][1]
    try:
        by_src = json.loads((folder / "sources.json").read_bytes())
        sizes = json.loads((folder / "sizes.json").read_bytes())
        if (by_src["dev"] != DEV or sizes["dev"] != DEV or sizes["sha256"] != parent
                or sizes["group_sha256"] != GROUP_SHA or by_src["ring_sha256"] != RING[3]
                or any(by_src["val"][k] != v for k, v in VAL.items())):
            return ""
        summary = []
        training = None
        for key, title in (("original", "原标注续训"), ("revised", "修订标注续训")):
            record = json.loads((folder / key / f"{key}_dev.json").read_bytes())
            protocol = json.loads((folder / key / "protocol.json").read_bytes())
            expected = FAMILY_SPLIT if key == "original" else [
                1722, 1116, 1603, "e25c4fa27daf31b54c5422d54bf76b7e20ab3115dad61063f8e79ff3878bfff0"]
            if (protocol["start_sha256"] != parent or protocol["splits"] != {"dev": DEV, key: expected}
                    or protocol["val"] != by_src["val"] or record["split_sha256"] != DEV[3]
                    or record["counts"] != DEV[:3] or record["model"] != key or record["split"] != "dev"
                    or by_src["models"][key]["sha256"] != record["sha256"]
                    or not math.isclose(by_src["models"][key]["full"], record["map50_95"], abs_tol=1e-6)
                    or protocol["train"]["epochs"] != 3 or (training and training != protocol["train"])):
                return ""
            training = protocol["train"]
            _validate_scores(record, .45)
            op = record["operating_point"]
            summary.append([title, f'{record["map50"]:.2%}', f'{record["map75"]:.2%}',
                            f'{record["map50_95"]:.2%}', str(op["fp"]), str(op["fn"])])
        reference = by_src["models"]["overlap"]
        if reference["sha256"] != parent or not math.isclose(
                reference["full"], sizes["sizes"]["640"]["map50_95"], abs_tol=1e-6):
            return ""
        resolution = []
        for size in (640, 800, 960):
            row = sizes["sizes"][str(size)]
            if row["val"] != dict(by_src["val"], imgsz=size):
                return ""
            _validate_scores(row, .45)
            hits = []
            for group, count in (("small", 33), ("weak", 54)):
                item = row["groups"][group]
                n = item["hits"]
                if item["images"] != count or type(n) is not int or not 0 <= n <= count:
                    return ""
                hits.append(f"{n} / {count}")
            op = row["operating_point"]
            resolution.append([str(size), f'{row["map50"]:.2%}', f'{row["map50_95"]:.2%}',
                               *hits, f'{op["fp"]} / {op["fn"]}'])
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError):
        return ""
    return (
        '<details class="model-notes" data-flame-edges><summary>火焰框边界与小目标 · P 模型对照</summary>'
        '<p>固定 P 权重，仅改变输入尺寸。小目标和弱蓝火列为置信度 0.45 时的命中图数，分组可重叠。主表使用 640。</p>'
        + H.table(["输入尺寸", "mAP50", "mAP50–95", "小目标", "弱蓝火", "误检 / 漏检"], resolution)
        + '<p>从 P 分别续训 3 轮。两组均用同样的 1722 张图。修订组将 160 个大框收紧到可见火焰，另补 5 个漏标。</p>'
        + H.table(["训练标签", "mAP50", "AP75", "mAP50–95", "误检框", "漏检框"], summary)
        + '<p>开发集保持原标注，部分来源将锅和灶具一起框入。修订组的误检减少，漏检增加。以上实验未改变实时监测配置。</p></details>')


def _short_side(folder, control, original):
    path = folder.parent/"flame_short_side_stage6"
    try:
        report = json.loads((path/"focus.json").read_bytes())
        protocol = json.loads((path/"protocol.json").read_bytes())
        row = json.loads((path/"narrow_dev.json").read_bytes())
        loss = "CIoU and DFL weights *= 1+clip(1-short_side_px/64,0,1), normalized per batch"
        if (protocol != dict(control, loss=loss, splits={"narrow": FAMILY_SPLIT, "dev": DEV})
                or row["model"] != "narrow" or row["split"] != "dev" or row["counts"] != DEV[:3]
                or row["split_sha256"] != DEV[3] or report["split_sha256"] != DEV[3]
                or report["group_sha256"] != GROUP_SHA or report["val"] != dict(control["val"], conf=.45)):
            return ""
        _validate_scores(row, .45)
        results = []
        for label, item in (("标准损失", original), ("短边加权", row)):
            data = report["models"][item["model"]]
            if data["sha256"] != item["sha256"] or data["counts"] != item["operating_point"]:
                return ""
            scores = []
            for group, n in (("small", 33), ("weak", 54), ("pot", 127)):
                g = data["groups"][group]
                if g["images"] != n or type(g["hits"]) is not int or not 0 <= g["hits"] <= n:
                    return ""
                scores.append(f'{g["hits"]} / {n}')
            results.append([label, f'{item["map50"]:.2%}', f'{item["map50_95"]:.2%}', *scores])
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError):
        return ""
    return ('<p data-flame-narrow>另用原标注对照，仅提高短边不足 64 像素的框在定位损失中的相对权重。'
            '后三列是置信度 0.45 时的命中图数，各组可重叠。</p>'
            + H.table(["定位训练", "mAP50", "mAP50–95", "小目标", "弱蓝火", "锅底遮挡"], results))


def _kitchen_review(root, accepted):
    if "overlap" not in accepted:
        return ""
    folder = root / "docs/evidence/flame_trials/flame_kitchen_stage6"
    arms = {
        "original": ("原标注", FAMILY_SPLIT),
        "missing": ("补标 4 框", [1722, 1112, 1602, "aa4b4f84ac2fc3088ef6d1c50499498473a5023b69ea358c7e4267127472cc4b"]),
        "boundary": ("调整 13 框", [1722, 1112, 1598, "23c6cf21567b242b8f4ecda248fa6940ceb950b220b33dcb8a312a752acbf642"]),
        "spurious": ("去除 1 个误标", [1722, 1112, 1597, "d2cd199ab072d126622603e2e924347f8b9a18d91920628d9b08b1176de6a955"]),
    }
    rows = []
    try:
        paired = json.loads((folder/"paired.json").read_bytes())
        if (paired["dev"] != DEV or paired["unit"] != "image" or paired["draws"] != 1000
                or paired["metric"] != "map50_95" or paired["percentiles"] != [2.5, 50, 97.5]
                or paired["models"]["overlap"]["sha256"] != accepted["overlap"][1]):
            return ""
        control = json.loads((folder.parent/"flame_edges_stage5/original/protocol.json").read_bytes())
        if (control["start_sha256"] != accepted["overlap"][1] or control["train"]["epochs"] != 3
                or any(control["val"][k] != v for k, v in VAL.items())):
            return ""
        for key, (title, expected) in arms.items():
            path = (folder.parent/"flame_edges_stage5" if key == "original" else folder)/key
            spec = json.loads((path/"protocol.json").read_bytes())
            data = json.loads((path/f"{key}_dev.json").read_bytes())
            if key == "original":
                original = data
            pair = paired["models"][key]
            lo, mid, hi = pair["delta_vs_original"]
            if (spec != dict(control, splits={"dev": DEV, key: expected}, review_sha256=spec["review_sha256"])
                    or data["split_sha256"] != DEV[3] or data["counts"] != DEV[:3]
                    or data["model"] != key or data["split"] != "dev" or pair["sha256"] != data["sha256"]
                    or not -1 <= lo <= mid <= hi <= 1 or (key == "original" and (lo or hi))):
                return ""
            _validate_scores(data, .45)
            op = data["operating_point"]
            interval = "参照" if key == "original" else f"{lo*100:+.2f} 至 {hi*100:+.2f}"
            rows.append([title, f'{data["map50"]:.2%}', f'{data["map75"]:.2%}', f'{data["map50_95"]:.2%}',
                         interval, f'{op["fp"]} / {op["fn"]}'])
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError):
        return ""
    return (
        '<details class="model-notes" data-flame-kitchen><summary>训练标注复核 · 补标、修框与去除误标</summary>'
        '<p>各组从 P 续训 3 轮，使用同一批 1722 张图，每次只改一类标注。均在原有 754 张开发图上复测。</p>'
        + H.table(["训练标签", "mAP50", "AP75", "mAP50–95", "差值区间（百分点）", "误检 / 漏检"], rows)
        + '<p>差值为各组 mAP50–95 减去原标注续训结果。按图片配对重采样 1000 次，取中间 95% 的范围。'
          '区间包含 0 时，尚不能确认改动有稳定收益。同一厨房的画面可能相关。</p>'
        + _short_side(folder, control, original) + '</details>')


def _blue_pair(root, accepted):
    if "family" not in accepted:
        return ""
    trials = root / "docs/evidence/flame_trials"
    pair = trials / "flame_blue_pair_stage4"
    rows = []
    try:
        plan = json.loads((pair / "plan.json").read_bytes())
        focus = json.loads((pair / "focus.json").read_bytes())
        if (focus["group_sha256"] != GROUP_SHA or focus["split_sha256"] != DEV[3]
                or any(focus["val"][k] != v for k, v in dict(VAL, conf=.45).items())
                or plan["dev"] != DEV or plan["unchanged"] != FAMILY_SPLIT or plan["changed"] != 113
                or plan["muted"][:3] != FAMILY_SPLIT[:3] or plan["train"]["epochs"] != 3):
            return ""
        for key, label in (("family", "S · 续训前"), ("unchanged", "原图续训"), ("muted", "局部减弱蓝色后续训")):
            if key == "family":
                result = read_record(trials / "flame_family_stage4/family_dev.json", key)
                if result["sha256"] != accepted[key][1]:
                    return ""
            else:
                spec = json.loads((pair / key / "protocol.json").read_bytes())
                result = json.loads((pair / key / f"{key}_dev.json").read_bytes())
                if (spec["start_sha256"] != accepted["family"][1] or spec["train"] != plan["train"]
                        or spec["splits"] != {key: plan[key], "dev": DEV}
                        or any(spec["val"][k] != v for k, v in VAL.items())
                        or result["split_sha256"] != DEV[3] or result["model"] != key
                        or result["counts"] != DEV[:3] or result["split"] != "dev"):
                    return ""
                _validate_scores(result, .45)
            item = focus["models"][key]
            if item["sha256"] != result["sha256"] or item["counts"] != result["operating_point"]:
                return ""
            hits = []
            for group, size in (("weak", 54), ("pot", 127), ("small", 33)):
                entry = item["groups"][group]
                n = entry["hits"]
                if entry["images"] != size or type(n) is not int or not 0 <= n <= size:
                    return ""
                hits.append(f"{n} / {size}")
            rows.append([label, f'{result["map50"]:.2%}', f'{result["map50_95"]:.2%}', *hits])
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError):
        return ""
    return (
        '<details class="model-notes" data-blue-pair><summary>弱蓝火对照 · 同一起点续训 3 轮</summary>'
        '<p>两组各 1722 张训练图，标签相同。实验组在 113 张图的火焰框内略微降低已有蓝色的亮度和饱和度。</p>'
        + H.table(["版本", "mAP50", "mAP50–95", "弱蓝火", "锅底遮挡", "小目标"], rows)
        + '<p>单次检测，后三列为置信度 0.45 下的命中数。分组可重叠。两次续训都未超过 S 组的 mAP50–95，保留原配置。</p></details>')


def render(root: Path) -> str:
    rows, excluded, accepted = [], [], {}
    for run, labels in RUNS.items():
        for key, title in labels.items():
            path = root / "models/runs" / run / f"{key}_dev.json"
            if not path.is_file():
                path = root / "docs/evidence/flame_trials" / run / path.name
            if not path.is_file():
                continue
            try:
                row = read_record(path, key)
            except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError):
                excluded.append(title)
                continue
            rows.append((title, row))
            accepted[key] = (title, row["sha256"])
    if not rows and not excluded:
        return ""
    note = ""
    if excluded:
        note = '<p class="hint">记录不完整或评测条件不一致，已略过 ' + H.esc("、".join(excluded)) + "。</p>"
    if not rows:
        return H.card("火焰定位复测", note)

    title, top = max(rows, key=lambda item: item[1]["map50_95"])
    lines = []
    for label, data in rows:
        point = data["operating_point"]
        lines.append([label, f'{data["map50"]:.2%}', f'{data["map75"]:.2%}',
                      H.TrustedHTML(f'<strong>{data["map50_95"]:.2%}</strong>'), str(point["fp"]), str(point["fn"]),
                      f'{point["false_positive_images"]} / {point["negative_images"]}', data["sha256"][:10]])
    table = H.table(["训练版本", "mAP50", "mAP75", "mAP50–95", "误检框", "漏检框", "负图误检", "权重摘要"], lines)
    body = (
        f'<p><strong>{title} · {top["map50_95"]:.2%}</strong>。主表列出单次推理，图片多尺度复查单独列出。</p>'
        + table + note + _views(root, accepted) + _focus(root, accepted) + _blue_pair(root, accepted)
        + _edge_review(root, accepted) + _kitchen_review(root, accepted)
        + _curves(root, accepted) + _views(root, accepted, ring=True) + _views(root, accepted, external=True) + _supplement(root, accepted) +
        '<details class="model-notes"><summary>查看评测条件与数据范围</summary>'
        '<p>固定开发集含 273 张正图、481 张负图，共 374 个标注框。输入 640，批量 4，GPU FP32，'
        '置信度下限 0.001，NMS IoU 0.70。误检和漏检另按置信度 0.45、匹配 IoU 0.50 统计。</p>'
        '<p>负图误检表示至少检出一个火焰框的无火图片数。权重摘要取 SHA-256 前 10 位。'
        '原 50 张验证图与 R18 训练图片重叠，未计入本表。本组结果只用于开发选型，不能代表家庭现场表现。</p>'
        '</details>')
    return H.card("火焰定位复测", body, subtitle="历史开发集 · 754 张开发图 · 不改变当前检测配置")


def frozen_holdout(root: Path) -> str:
    """Only display the archived report with its matching protocol and weights."""
    path = root / "docs/evidence/flame_trials/eipm_frozen/holdout_results.json"
    try:
        raw = path.read_bytes().replace(b"\r\n", b"\n")
    except OSError:
        return ""
    if hashlib.sha256(raw).hexdigest() != "01196a9a269a04a8dee1a6c739852ca88fd682ba89178e22b2fd2442d8a42c6d":
        return ""
    report = json.loads(raw)
    test = report["test"]
    row = test["results"][report["protocol"]["primary"]]
    values = [f"{row[k]:.2%}" for k in ("map50", "map50_95", "precision", "recall")]
    return H.card("E + M · 冻结测试集",
        H.table(["方案", "mAP50", "mAP50–95", "精确率", "召回率"], [["双模型 · 6 次推理", *values]])
        + f'<p class="muted">精确率与召回率取报告阈值 {row["threshold"]:.4f}，命中 {row["tp"]} 框、误检 {row["fp"]} 框、漏检 {row["fn"]} 框。'
        '仅对应冻结版本的 E + M，与下方开发集的权重和数据不同，不可直接排名或作为当前现场表现。</p>',
        subtitle=f'历史测试记录 · {test["images"]} 张图 · {test["targets"]} 个火焰框')
