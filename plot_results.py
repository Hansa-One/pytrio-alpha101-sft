#!/usr/bin/env python3
"""Render the three archived-result figures with only the Python standard library.

Run ``python plot_results.py`` from the standalone bundle root. No remote access,
installed plotting package, raw prices, or model checkpoints are required.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from html import escape
from pathlib import Path


ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT = 1200, 800
INK = "#22333d"
MUTED = "#60717b"
GRID = "#dfe5e7"
TEAL = "#137e87"
OCHRE = "#a56b25"
SLATE = "#7b8796"
PAPER = "#fffefa"
LEFT, RIGHT, TOP, BOTTOM = 114, 1100, 252, 608


def number(value: object, label: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label}: expected a finite number, got {value!r}")
    return result


def read_json(relative: str) -> dict:
    with (ROOT / relative).open(encoding="utf-8") as stream:
        result = json.load(stream)
    if not isinstance(result, dict):
        raise ValueError(f"{relative}: expected a JSON object")
    return result


def compact(value: float) -> str:
    return f"{value:.4g}"


def nice_step(span: float, target: int = 5) -> float:
    raw = span / target
    magnitude = 10 ** math.floor(math.log10(raw))
    for factor in (1, 2, 2.5, 5, 10):
        if factor * magnitude >= raw:
            return factor * magnitude
    raise AssertionError("unreachable tick interval")


def linear_ticks(low: float, high: float) -> list[float]:
    step = nice_step(high - low)
    first = math.floor(low / step)
    last = math.ceil(high / step)
    return [index * step for index in range(first, last + 1)]


class SVG:
    """Small SVG writer: searchable text, native tooltips, and file provenance."""

    def __init__(self, title: str, description: str, sources: tuple[str, ...]):
        provenance = []
        for source in sources:
            provenance.append({
                "path": source,
                "sha256": hashlib.sha256((ROOT / source).read_bytes()).hexdigest(),
            })
        self.parts = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" '
            f'height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" '
            'role="img" aria-labelledby="chart-title chart-desc" xml:lang="zh-CN">',
            f'<title id="chart-title">{escape(title)}</title>',
            f'<desc id="chart-desc">{escape(description)}</desc>',
            f'<metadata>{escape(json.dumps(provenance, ensure_ascii=False, sort_keys=True))}</metadata>',
            '<style>text{font-family:sans-serif;font-variant-numeric:tabular-nums}'
            '.tick{fill:#60717b;font-size:17px}'
            '.note{fill:#60717b;font-size:17px}</style>',
        ]
        self.rect(0, 0, WIDTH, HEIGHT, PAPER)
        self.line(64, 40, 108, 40, TEAL, 4)
        self.text(64, 88, title, size=34, weight=700)

    def text(self, x: float, y: float, content: str, *, size: int = 19,
             fill: str = INK, anchor: str = "start", weight: int = 400,
             css: str = "") -> None:
        self.parts.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}" '
            f'class="{css}">{escape(content)}</text>'
        )

    def line(self, x1: float, y1: float, x2: float, y2: float,
             color: str = GRID, width: float = 1, dash: str = "") -> None:
        self.parts.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>'
        )

    def rect(self, x: float, y: float, width: float, height: float,
             color: str, title: str = "") -> None:
        self.parts.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" '
            f'height="{height:.2f}" fill="{color}">'
            f'<title>{escape(title)}</title></rect>'
        )

    def dot(self, x: float, y: float, color: str, title: str) -> None:
        self.parts.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.5" fill="{color}" '
            f'stroke="{PAPER}" stroke-width="1.5"><title>{escape(title)}</title></circle>'
        )

    def legend(self, items: list[tuple[str, str]], *, y: int = 182) -> None:
        x = 114
        for label, color in items:
            self.rect(x, y - 14, 20, 14, color)
            self.text(x + 30, y, label, size=18)
            # Chinese and Latin labels need different horizontal allowances.
            x += 56 + sum(18 if ord(char) > 127 else 10 for char in label)

    def horizontal_axis(self, ticks: list[float], mapping, label: str,
                        *, signed: bool = False) -> None:
        self.text(LEFT, TOP - 24, label, size=17, fill=MUTED)
        for tick in ticks:
            y = mapping(tick)
            self.line(LEFT, y, RIGHT, y, INK if tick == 0 else GRID,
                      1.5 if tick == 0 else 1)
            value = f"{tick:+g}" if signed and tick else f"{tick:g}"
            self.text(LEFT - 18, y + 6, value, size=17, anchor="end", css="tick")

    def footer(self, explanation: str, source: str, caveat: str) -> None:
        self.line(64, 682, 1136, 682)
        self.text(64, 714, explanation, size=18)
        self.text(64, 744, caveat, size=17, fill=MUTED)
        self.text(64, 774, f"来源：{source}", size=14, fill=MUTED)

    def save(self, filename: str) -> Path:
        path = ROOT / "figures" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.parts + ["</svg>", ""]), encoding="utf-8")
        return path


def training_figure() -> SVG:
    source = "curves/training.csv"
    # The cloud archive is authoritative; never substitute local-loss placeholders.
    read_json("curves/source.json")
    with (ROOT / source).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"step", "train/loss"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{source}: required columns: step, train/loss")
        points = [(number(row["step"], "step"), number(row["train/loss"], "train/loss"))
                  for row in reader]
    if len(points) != 18:
        raise ValueError(f"{source}: expected the complete 18-step cloud archive, got {len(points)}")
    if any(loss <= 0 for _, loss in points):
        raise ValueError(f"{source}: logarithmic loss values must be positive")
    if any(a[0] >= b[0] for a, b in zip(points, points[1:])):
        raise ValueError(f"{source}: steps must be strictly increasing")
    losses = [loss for _, loss in points]
    description = (
        f"云端 SwanLab 的 {len(points)} 个训练 step，纵轴为以 10 为底的对数刻度。"
        "数据为原始批次训练损失 train/loss，不是验证损失；未平滑，未插值。"
        + "；".join(f"step {step:g}: {loss:.8g}" for step, loss in points)
    )
    svg = SVG("云端训练损失：完整 step 轨迹", description,
              (source, "curves/source.json"))
    svg.text(64, 126, f"SwanLab 归档 · {len(points)} 个 step · 原始 batch loss · 对数纵轴", fill=MUTED)
    svg.legend([("原始 train/loss（未平滑）", TEAL)])
    svg.text(RIGHT, 182,
             f"首步 {compact(losses[0])}  →  末步 {compact(losses[-1])}",
             size=19, anchor="end", weight=600)
    low_log, high_log = math.log10(min(losses)), math.log10(max(losses))
    padding = max((high_log - low_log) * 0.09, 0.08)
    low_log -= padding
    high_log += padding
    map_y = lambda value: BOTTOM - (math.log10(value) - low_log) / (high_log - low_log) * (BOTTOM - TOP)
    map_x = lambda step: LEFT + (step - points[0][0]) / (points[-1][0] - points[0][0]) * (RIGHT - LEFT)
    ticks = [factor * 10.0 ** exponent
             for exponent in range(math.floor(low_log), math.ceil(high_log) + 1)
             for factor in (1, 2, 5)
             if low_log <= math.log10(factor * 10.0 ** exponent) <= high_log]
    if len(ticks) < 3:
        # For a narrow range, evenly spaced log coordinates remain a true log axis.
        ticks = [10 ** (low_log + index * (high_log - low_log) / 4) for index in range(5)]
    svg.text(LEFT, TOP - 24, "原始批次训练损失（log₁₀ 刻度）", size=17, fill=MUTED)
    for tick in ticks:
        y = map_y(tick)
        svg.line(LEFT, y, RIGHT, y)
        svg.text(LEFT - 18, y + 6, compact(tick), size=17, anchor="end", css="tick")
    svg.line(LEFT, BOTTOM, RIGHT, BOTTOM, MUTED)
    for step, _ in points:
        x = map_x(step)
        svg.line(x, BOTTOM, x, BOTTOM + 6, MUTED)
        svg.text(x, BOTTOM + 30, f"{step:g}", size=16, anchor="middle", css="tick")
    svg.text(RIGHT, BOTTOM + 58, "训练 step", size=17, anchor="end", fill=MUTED)
    coordinates = " ".join(f"{map_x(step):.2f},{map_y(loss):.2f}" for step, loss in points)
    svg.parts.append(f'<polyline points="{coordinates}" fill="none" stroke="{TEAL}" '
                     'stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>')
    for step, loss in points:
        svg.dot(map_x(step), map_y(loss), TEAL, f"step {step:g} · train/loss {loss:.8g}")
    svg.footer("每个圆点对应一条云端记录；连线只帮助阅读，不表示额外观测。",
               "curves/training.csv · curves/source.json",
               "这是原始 batch loss，不是验证损失；短训练轨迹不能独立证明泛化或收益提升。")
    return svg


def blind_figure() -> SVG:
    source = "examples/blind-27b-base-e1/report.json"
    report = read_json(source)
    models = [("base", "Base"), ("lora", "LoRA")]
    criteria = [("strict_correct_values", "严格口径", TEAL),
                ("body_correct_values", "仅去除代码围栏", OCHRE)]
    groups = []
    for key, label in models:
        scores = report["frozen_scores"][key]["all"]
        total = number(scores["total"], f"{key}.total")
        values = [number(scores[field], f"{key}.{field}") for field, _, _ in criteria]
        if total <= 0 or total != int(total) or any(value < 0 or value > total or value != int(value) for value in values):
            raise ValueError(f"{source}: invalid integer counts for {key}")
        groups.append((label, total, values))
    if groups[0][1] != groups[1][1]:
        raise ValueError(f"{source}: paired evaluation requires equal sample totals")
    description = "同一批冻结盲测题；每根柱为回答正确的题数。" + "；".join(
        f"{label}：总计 {total:g} 题，严格正确 {values[0]:g}，仅去除代码围栏后正确 {values[1]:g}"
        for label, total, values in groups
    )
    svg = SVG("配对盲测：格式与语义分开看", description, (source,))
    svg.text(64, 126, f"同一批冻结盲测题 · 每模型 {groups[0][1]:g} 题 · 同时展示正确数与比例", fill=MUTED)
    svg.legend([(label, color) for _, label, color in criteria])
    ticks = linear_ticks(0, max(total for _, total, _ in groups))
    top_value = ticks[-1]
    map_y = lambda value: BOTTOM - value / top_value * (BOTTOM - TOP)
    svg.horizontal_axis(ticks, map_y, "正确回答数（题）")
    group_width = (RIGHT - LEFT) / len(groups)
    for index, (model, total, values) in enumerate(groups):
        center = LEFT + group_width * (index + 0.5)
        for criterion_index, (value, (_, criterion, color)) in enumerate(zip(values, criteria)):
            x = center + (criterion_index - 0.5) * 140 - 54
            y = map_y(value)
            svg.rect(x, y, 108, BOTTOM - y, color,
                     f"{model} · {criterion}: {value:g}/{total:g} ({value / total:.1%})")
            svg.text(x + 54, y - 15, f"{value:g} / {total:g}", size=22,
                     anchor="middle", weight=600)
            if BOTTOM - y >= 36:
                svg.text(x + 54, y + 29, f"{value / total:.1%}", size=18,
                         fill=PAPER, anchor="middle", weight=600)
        svg.text(center, BOTTOM + 38, model, size=23, anchor="middle", weight=600)
    svg.footer("严格口径检查原始输出；正文口径只去除外围代码围栏，再按相同 DSL 规则评分。",
               source,
               "没有修复表达式、补写答案或增加采样；正文正确不等于原始输出格式合格。")
    return svg


def autumn_figure() -> SVG:
    source = "examples/alpha-active-autumn/comparison.json"
    comparison = read_json(source)
    years = sorted(comparison["years"])
    if len(years) != 3:
        raise ValueError(f"{source}: expected three archived autumn windows")
    models = [("base", "Base", SLATE), ("lora", "LoRA", TEAL),
              ("script", "脚本基线", OCHRE)]
    rows = []
    for year in years:
        values = []
        for key, _, _ in models:
            result = comparison["years"][year][key]
            if result["status"] != "submitted_scored":
                raise ValueError(f"{source}: {year}/{key} has no scored result")
            values.append(100 * number(result["net_active"], f"{year}.{key}.net_active"))
        rows.append((year, values))
    description = "三个独立秋季窗口的净超额收益，单位为百分点；零线表示与基准持平。" + "；".join(
        f"{year}：" + "，".join(f"{model}: {value:+.4f} 个百分点" for (_, model, _), value in zip(models, values))
        for year, values in rows
    )
    svg = SVG("秋季窗口：净超额收益并非年年占优", description, (source,))
    svg.text(64, 126, "按年并排比较 · net_active × 100 · 正负柱共用零基线", fill=MUTED)
    svg.legend([(label, color) for _, label, color in models])
    values = [value for _, row in rows for value in row]
    low, high = min(0, min(values)), max(0, max(values))
    padding = max((high - low) * 0.12, 0.5)
    ticks = linear_ticks(low - padding, high + padding)
    map_y = lambda value: BOTTOM - (value - ticks[0]) / (ticks[-1] - ticks[0]) * (BOTTOM - TOP)
    svg.horizontal_axis(ticks, map_y, "净超额收益（百分点）", signed=True)
    zero = map_y(0)
    group_width = (RIGHT - LEFT) / len(rows)
    for index, (year, row) in enumerate(rows):
        center = LEFT + group_width * (index + 0.5)
        for model_index, ((_, model, color), value) in enumerate(zip(models, row)):
            x = center + (model_index - 1) * 87 - 34
            y = map_y(value)
            svg.rect(x, min(y, zero), 68, abs(y - zero), color,
                     f"{year} · {model}: {value:+.4f} 个百分点")
            svg.text(x + 34, y - 14 if value >= 0 else y + 27,
                     f"{value:+.2f}", size=19, anchor="middle", weight=600)
        svg.text(center, BOTTOM + 38, f"{year} 秋季", size=22, anchor="middle", weight=600)
    svg.footer("net_active = strategy_net − benchmark_net；1 个百分点对应原始值 0.01。",
               source,
               "各柱是对应秋季窗口的净超额，不是全年收益或年化收益；三个窗口不构成统计显著性结论。")
    return svg


def main() -> None:
    # Parse all inputs before writing: incomplete archives cannot produce partial figures.
    figures = [
        ("training_loss.svg", training_figure()),
        ("blind_strict_vs_strip_fence.svg", blind_figure()),
        ("autumn_net_active.svg", autumn_figure()),
    ]
    for filename, figure in figures:
        print(figure.save(filename).relative_to(ROOT))


if __name__ == "__main__":
    main()
