"""Local experiment records and on-demand host telemetry."""

import json
import subprocess
import threading
import time

from ..profiles import FLAME, POT, model_key
from . import html as H

_lock = threading.Lock()
_sample = {}
_expires = 0


def resources():
    global _sample, _expires
    with _lock:
        if time.monotonic() < _expires:
            return _sample
        result = {}
        try:
            import psutil

            result["cpu"] = psutil.cpu_percent(interval=0.12)
            result["ram"] = psutil.virtual_memory().percent
        except (ImportError, OSError):
            pass
        try:
            command = [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
                "-i",
                "0",
            ]
            raw = subprocess.check_output(
                command,
                timeout=2,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            gpu, used, total = map(int, raw.strip().split(b","))
            result.update(gpu=gpu, used=used, total=total)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        _sample, _expires = result, time.monotonic() + 4
        return result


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
    return H.card(
        "火焰 · 开发样本",
        H.table(["权重", "蓝火命中", "明火命中", "无火误报", "俯视命中"], rows)
        + "<p>阈值 0.45。视频 20 帧按框中心落入粗标区域统计，已用于选型。俯视按 IoU ≥ 0.5 匹配，同一录像的 7 个目标全部漏检。不能据此估算家庭场景准确率。</p>",
    ) + H.card(
        "锅具 · 分组测试集",
        H.table(["权重", "阈值", "正确框", "误框", "漏检"], pot_rows)
        + "<p>1,232 张，IoU ≥ 0.5。默认 V2 取 0.35。调整至 0.50 可少 73 个误框，也会多漏 55 个目标。V3 仅供对比。</p>",
    )


def panel(req, root, config):
    selection = ""
    if req.is_admin:
        controls = []
        for key, label, catalog in [
            ("weights_path", "火焰", FLAME),
            ("cookware_weights_path", "锅具", POT),
        ]:
            opts = [("keep", "保持当前"), ("auto", "自动发现")] + [
                (k, k.upper()) for k, path in catalog.items() if (root / path).is_file()
            ]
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
        selection = f'<form class="row" method="post" action="/models/select"><input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">{"".join(controls)}<button class="btn btn-primary">应用配置</button></form>'
    summary = f"<p>火焰 {model_key(config.weights, FLAME).upper()} · {config.flame_conf:.2f}　锅具 {model_key(config.cookware_weights, POT).upper()} · {config.cookware_conf:.2f}</p>"
    return (
        H.card(
            "全局检测配置",
            summary
            + selection
            + "<p>停止监测和回放后可切换。设备单独指定的火焰权重优先。下方为固定实验记录，切换配置不会重新评测。</p>",
        )
        + H.card(
            "主机资源",
            '<div class="resource-values" data-host-resources>正在读取本机负载…</div>',
            subtitle="整机占用 · GPU 0 · 页面可见时每 5 秒采样",
        )
        + comparison(root)
    )
