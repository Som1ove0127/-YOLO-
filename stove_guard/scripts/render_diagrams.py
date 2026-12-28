"""把 `docs/架构与图.md` 中的图渲染成 PNG，供论文直接插图。

用法::

    .\\.venv\\Scripts\\python.exe scripts\\render_diagrams.py
    .\\.venv\\Scripts\\python.exe scripts\\render_diagrams.py --out docs/diagrams

只依赖 matplotlib（已在 requirements.txt 中）。图为手绘式示意，坐标是手工排的；
内容与 `docs/架构与图.md` 的 Mermaid 源保持一致，若改了实现请同时改两处。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

BG = "#fbf8f3"
INK = "#2b2622"
ACCENT = "#e2661f"
SOFT = "#f3e6d6"
WARN = "#b03a2e"
COOL = "#3d6b8c"
GREY = "#6f6a64"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _canvas(width: float, height: float):
    fig, ax = plt.subplots(figsize=(width, height), dpi=200)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def _box(ax, x, y, w, h, title, lines=(), *, face=SOFT, edge=ACCENT, title_size=9.4, body_size=7.2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.35,rounding_size=1.2",
        linewidth=1.1, edgecolor=edge, facecolor=face, zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h - 1.8, title, ha="center", va="top",
            fontsize=title_size, color=INK, fontweight="bold", zorder=3)
    for i, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 4.2 - i * 2.3, line, ha="center", va="top",
                fontsize=body_size, color="#4a423b", zorder=3)


def _arrow(ax, start, end, label="", *, color=ACCENT, style="-|>", rad=0.0,
           label_at=0.5, label_shift=(0.0, 1.2), size=7.0):
    arrow = FancyArrowPatch(
        start, end, arrowstyle=style, mutation_scale=11,
        linewidth=1.15, color=color, connectionstyle=f"arc3,rad={rad}", zorder=1,
    )
    ax.add_patch(arrow)
    if label:
        mx = start[0] + (end[0] - start[0]) * label_at + label_shift[0]
        my = start[1] + (end[1] - start[1]) * label_at + label_shift[1]
        ax.text(mx, my, label, ha="center", va="bottom", fontsize=size, color=color, zorder=4)


def render_architecture(path: Path) -> None:
    fig, ax = _canvas(11.4, 7.4)
    ax.text(50, 98, "系统架构（当前实现）", ha="center", va="top",
            fontsize=14, fontweight="bold", color=INK)

    # 第一层：输入与前端处理
    _box(ax, 3, 77, 25, 14, "视频源", ("USB / 视频文件", "MJPEG / 合成演示"), face="#f7efe4")
    _box(ax, 34, 77, 28, 14, "取帧与画面健康", ("帧龄 · 空帧 · 黑屏", "冻结 · 分辨率异常"))
    _box(ax, 69, 77, 28, 14, "检测与区域判定", ("火焰（权重 / 暖色先验）", "人体 COCO · 多边形"))

    # 第二层：去抖与状态机
    _box(ax, 15, 55, 30, 13, "双路投票去抖", ("火焰 1 s / 0.6 · 人体 2 s / 0.5", "最少 3 帧"))
    _box(ax, 58, 55, 32, 13, "五态风险状态机", ("INIT · MONITORING · AWAY_TIMER", "RISK_ALERT · FAULT · 60/120/240 s"))

    # 第三层：事件、通知、存储
    _box(ax, 3, 33, 26, 14, "事件与证据", ("events / event_actions", "截图 · 规则/模型/区域版本"))
    _box(ax, 34, 33, 26, 14, "通知", ("页面 + 标题 + 提示音", "webhook / 邮件（未联调）"), face="#fdeee6", edge=WARN)
    _box(ax, 68, 33, 29, 14, "存储", ("SQLite 10 张表", "截图目录 · 运行日志"), face="#e9eef3", edge=COOL)

    # 第四层：Web 与账号
    _box(ax, 3, 11, 34, 15, "Web 控制台（本地 HTTP）", ("总览 / 事件 / 统计 / 设备", "设置 / 用户 / 账号 / 帮助"), face="#e9eef3", edge=COOL)
    _box(ax, 45, 11, 26, 15, "账号与权限", ("admin / user", "PBKDF2 · 会话 · CSRF"), face="#e9eef3", edge=COOL)
    _box(ax, 75, 11, 22, 15, "本地输出", ("outputs/ 下 DB、截图、日志", "不保存整段视频"), face="#f1f1ee", edge=GREY)

    # 层内箭头
    _arrow(ax, (28, 84), (34, 84))
    _arrow(ax, (62, 84), (69, 84))
    _arrow(ax, (48, 77), (38, 68), "帧 + 健康标志")
    _arrow(ax, (80, 77), (52, 68), "检测结果", rad=0.08)
    _arrow(ax, (45, 61.5), (58, 61.5), "投票后布尔")

    # 状态机 → 事件 / 通知 / 存储
    _arrow(ax, (62, 55), (22, 47), "事件 / 等级", rad=-0.08)
    _arrow(ax, (70, 55), (50, 47), "通知载荷", rad=-0.04)
    _arrow(ax, (84, 55), (84, 47), "记录 / 投递")

    # 事件与存储 → Web
    _arrow(ax, (16, 33), (16, 26), "页面数据")
    _arrow(ax, (72, 33), (38, 26), "查询 / 统计", rad=0.18, color=COOL)
    _arrow(ax, (45, 18.5), (37, 18.5), "会话 / 权限", color=COOL)

    ax.text(50, 3.0, "任一环节不可用（空帧 / 断流 / 过期）时进入 FAULT，不作安全判断；通知通道中 webhook 与邮件尚未联调。",
            ha="center", va="bottom", fontsize=7.6, color=GREY)
    fig.savefig(path, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def render_state_machine(path: Path) -> None:
    fig, ax = _canvas(11.0, 7.0)
    ax.text(50, 98, "风险状态机（五态）", ha="center", va="top",
            fontsize=14, fontweight="bold", color=INK)

    _box(ax, 4, 76, 22, 11, "INIT", ("启动 / reset()",))
    _box(ax, 37, 76, 26, 11, "MONITORING", ("健康帧 · 有火 · 有人",))
    _box(ax, 72, 76, 24, 11, "AWAY_TIMER", ("有火 · 区内无人",))
    _box(ax, 10, 44, 26, 13, "FAULT", ("空帧 / 黑屏 / 冻结", "过期 / 分辨率异常"), face="#efeeea", edge=GREY)
    _box(ax, 44, 44, 30, 13, "RISK_ALERT", ("离人计时 ≥ 60/120/240 s", "事件内逐级升级"), face="#fdeee6", edge=WARN)

    _arrow(ax, (26, 81.5), (37, 81.5), "首个健康帧")
    _arrow(ax, (63, 81.5), (72, 81.5), "人离开")
    _arrow(ax, (82, 76), (70, 57), "计时超阈值", rad=-0.08)
    _arrow(ax, (74, 76), (64, 81.5), "人返回 / 火灭", rad=0.35, color=COOL, label_at=0.55, label_shift=(2.0, 1.0))
    _arrow(ax, (52, 57), (52, 76), "火灭 或 人稳定返回(3 s)", color=COOL, label_at=0.5, label_shift=(10.0, 0.0))

    # 故障进入与恢复
    _arrow(ax, (42, 76), (28, 57), "任一状态帧不可用", color=GREY, rad=-0.05, label_shift=(0.0, 1.4))
    _arrow(ax, (36, 50), (43, 76), "连续 3 s 健康", color=COOL, rad=-0.12, label_at=0.45, label_shift=(-11.0, 0.0))

    ax.text(50, 29, "故障期间：冻结离人计时、保留已触发告警；恢复只解除“监测不可用”，不等于“安全”。",
            ha="center", va="top", fontsize=8.6, color="#4a423b",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#ffffff", edgecolor="#d8cbb8"))
    ax.text(50, 15, "一次离人过程只建一条事件：首次跨过 notice 建事件并置 triggered；后续只升级等级（level_up），\n"
                    "不重复建事件；火灭或人员稳定返回才 close，并写 end_reason。",
            ha="center", va="top", fontsize=8.6, color="#4a423b")
    fig.savefig(path, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def render_er(path: Path) -> None:
    fig, ax = _canvas(12.0, 7.2)
    ax.text(50, 98, "数据库关系（SQLite，10 张表）", ha="center", va="top",
            fontsize=14, fontweight="bold", color=INK)

    tables = {
        "users": (2, 74, 21, 15, ("id PK · username UQ", "role · disabled", "password_hash")),
        "sessions": (2, 55, 21, 11, ("token PK · user_id FK", "expires_at")),
        "cameras": (2, 30, 21, 15, ("id PK · name · source", "zone_stove / zone_work", "enabled · inference_fps")),
        "events": (32, 66, 30, 23, ("id PK · camera_id FK", "started/triggered/ended_at", "current/peak_level", "acked_by · quiet_until", "rule/model/zone_version", "snapshot_path")),
        "event_actions": (32, 45, 30, 12, ("id PK · event_id FK", "action · user · detail · ts")),
        "notification_targets": (70, 74, 28, 15, ("id PK · name · channel", "contact · min_level", "priority")),
        "notification_deliveries": (70, 53, 28, 14, ("id PK · event_id FK", "target_id FK · channel", "status · error · created_at")),
        "camera_health": (70, 33, 28, 12, ("camera_id · ts · kind", "detail")),
        "settings": (32, 19, 30, 13, ("key PK · value", "阈值 / 置信度 / 音量 / 保留期")),
        "system_logs": (2, 9, 24, 12, ("id · ts · level", "message · detail")),
    }
    for name, (x, y, w, h, lines) in tables.items():
        face = "#e9eef3" if name in {"users", "sessions", "settings"} else SOFT
        _box(ax, x, y, w, h, name, lines, face=face, title_size=8.6, body_size=6.8)

    # 1 : N 关系（线段 + 标签）
    _arrow(ax, (23, 81), (32, 81), "1:N", color=COOL, style="-", size=6.4, label_shift=(0.0, 0.9))
    _arrow(ax, (23, 60), (2, 79), "N:1", color=COOL, style="-", rad=-0.15, size=6.4, label_shift=(1.0, 0.0))
    _arrow(ax, (23, 37), (32, 70), "1:N", color=COOL, style="-", size=6.4, label_shift=(1.0, 0.4))
    _arrow(ax, (47, 45), (47, 66), "1:N", color=COOL, style="-", size=6.4, label_shift=(2.2, 0.5))
    _arrow(ax, (62, 72), (70, 58), "1:N", color=COOL, style="-", size=6.4, label_shift=(1.2, 1.2))
    _arrow(ax, (84, 74), (84, 67), "1:N", color=COOL, style="-", size=6.4, label_shift=(2.4, 0.2))
    _arrow(ax, (23, 33), (70, 39), "1:N", color=COOL, style="-", rad=-0.12, size=6.4, label_at=0.55, label_shift=(0.0, 1.0))

    ax.text(50, 2.5, "全部表由 storage.py 建表；时间统一存 ISO 8601 UTC 字符串；截图路径相对 outputs/ 保存。",
            ha="center", va="bottom", fontsize=7.4, color=GREY)
    fig.savefig(path, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="渲染架构图、状态图、ER 图为 PNG")
    parser.add_argument("--out", default="docs/diagrams", help="输出目录（默认 docs/diagrams）")
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    render_architecture(out / "architecture.png")
    render_state_machine(out / "state_machine.png")
    render_er(out / "er.png")
    for name in ("architecture.png", "state_machine.png", "er.png"):
        path = out / name
        print(f"已生成 {path}（{path.stat().st_size} 字节）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
