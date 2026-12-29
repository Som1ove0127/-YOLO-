"""Server-side SVG charts: no JavaScript chart library, no CDN, works offline."""

from __future__ import annotations

from html import escape
from typing import Sequence

PALETTE = ("#e2661f", "#2f8f6b", "#c2413b", "#3d6f9e", "#a37b3c", "#7a5ea8")


def _fmt(value: float) -> str:
    if value >= 100:
        return f"{value:.0f}"
    if value >= 10:
        return f"{value:.1f}".rstrip("0").rstrip(".")
    return f"{value:.2f}".rstrip("0").rstrip(".")


def bar_chart(
    labels: Sequence[str],
    values: Sequence[float],
    *,
    title: str = "",
    color: str = "#e2661f",
    height: int = 200,
    empty_text: str = "暂无数据",
) -> str:
    """Vertical bar chart with a light grid; used for daily event counts."""
    if not values or all(float(v) <= 0 for v in values):
        return f'<div class="chart-empty">{escape(empty_text)}</div>'
    width = 720
    pad_left, pad_right, pad_top, pad_bottom = 44, 12, 16, 34
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom
    peak = max(float(v) for v in values) or 1.0
    n = len(values)
    slot = plot_w / max(1, n)
    bar_w = min(46.0, slot * 0.62)
    parts: list[str] = []
    ticks = 4
    for index in range(ticks + 1):
        y = pad_top + plot_h * index / ticks
        value = peak * (ticks - index) / ticks
        parts.append(f'<line x1="{pad_left}" y1="{y:.1f}" x2="{width - pad_right}" y2="{y:.1f}" class="grid"/>')
        parts.append(
            f'<text x="{pad_left - 6}" y="{y + 4:.1f}" text-anchor="end" class="axis">{_fmt(value)}</text>'
        )
    label_step = max(1, n // 10)
    for index, (label, value) in enumerate(zip(labels, values)):
        value = float(value)
        bar_h = plot_h * (value / peak) if peak else 0
        x = pad_left + slot * index + (slot - bar_w) / 2
        y = pad_top + plot_h - bar_h
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{max(bar_h, 1):.1f}" rx="3" fill="{color}">'
            f"<title>{escape(label)}：{_fmt(value)}</title></rect>"
        )
        if value > 0:
            parts.append(
                f'<text x="{x + bar_w / 2:.1f}" y="{y - 4:.1f}" text-anchor="middle" class="value">{_fmt(value)}</text>'
            )
        if index % label_step == 0 or index == n - 1:
            parts.append(
                f'<text x="{x + bar_w / 2:.1f}" y="{height - 10}" text-anchor="middle" class="axis">'
                f"{escape(label)}</text>"
            )
    caption = f"<title>{escape(title)}</title>" if title else ""
    return (
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title or "柱状图")}" '
        f'preserveAspectRatio="xMidYMid meet">{caption}{"".join(parts)}</svg>'
    )


def donut_chart(
    parts: Sequence[tuple[str, float, str]],
    *,
    title: str = "",
    size: int = 180,
    empty_text: str = "暂无数据",
) -> str:
    """Donut chart with an HTML legend; proportions are of the total."""
    total = sum(max(0.0, float(value)) for _, value, _ in parts)
    if total <= 0:
        return f'<div class="chart-empty">{escape(empty_text)}</div>'
    radius = 62.0
    stroke = 26.0
    circumference = 2 * 3.141592653589793 * radius
    center = (size / 2, size / 2)
    offset = 0.0
    segments: list[str] = []
    for label, value, color in parts:
        value = max(0.0, float(value))
        if value <= 0:
            continue
        length = circumference * value / total
        segments.append(
            f'<circle cx="{center[0]}" cy="{center[1]}" r="{radius}" fill="none" stroke="{color}" '
            f'stroke-width="{stroke}" stroke-dasharray="{length - 2:.2f} {circumference - length + 2:.2f}" '
            f'stroke-dashoffset="{-offset:.2f}" transform="rotate(-90 {center[0]} {center[1]})">'
            f"<title>{escape(label)}：{_fmt(value)}（{_fmt(value / total * 100)}%）</title></circle>"
        )
        offset += length
    legend = "".join(
        f'<li><span class="dot" style="background:{color}"></span><span class="legend-label">{escape(label)}</span>'
        f'<span class="legend-value">{_fmt(float(value))}（{_fmt(float(value) / total * 100)}%）</span></li>'
        for label, value, color in parts
        if float(value) > 0
    )
    caption = f"<title>{escape(title)}</title>" if title else ""
    return (
        f'<div class="donut-wrap"><svg class="chart donut" viewBox="0 0 {size} {size}" role="img" '
        f'aria-label="{escape(title or "环形图")}">{caption}'
        f'<circle cx="{center[0]}" cy="{center[1]}" r="{radius - stroke / 2 - 6}" fill="none" stroke="#f1ece4" stroke-width="1"/>'
        f'{"".join(segments)}'
        f'<text x="{center[0]}" y="{center[1] - 2}" text-anchor="middle" class="donut-total">{_fmt(total)}</text>'
        f'<text x="{center[0]}" y="{center[1] + 16}" text-anchor="middle" class="axis">总次数</text>'
        f"</svg><ul class=\"legend\">{legend}</ul></div>"
    )
