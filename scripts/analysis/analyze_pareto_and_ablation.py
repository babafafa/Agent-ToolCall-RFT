#!/usr/bin/env python3
"""
Environment: CPU-only (Zero third-party dependency — pure Python stdlib SVG generator)
Path:        scripts/analysis/analyze_pareto_and_ablation.py
Description: 1) Parse multiple EvalScope `outputs/eval/<EXP_ID>` directories to compute
                Micro/Macro Accuracy, Positive vs Irrelevance Tool Call Rate (exposing
                `tool_linear_reward` reward dilution & SFT refusal tax), average output
                tokens/chars, and `<think>` length ratio.
             2) Render a Markdown ablation comparison table + publication-grade vector
                SVG scatter plot (`accuracy_tokens_pareto.svg`) showing the Accuracy vs.
                Generation Length / Latency Pareto frontier across Base, Raw SFT, RFT SFT,
                GRPO (Linear / Hard-Gated / Soft-Gated), Model Soup, and Official Qwen3-4B.

Usage:
    # Mode A: Scan real EvalScope work_dirs after running on AutoDL
    python scripts/analysis/analyze_pareto_and_ablation.py \
        --eval-dirs outputs/eval/ref_qwen3_4b_nothink_20261127 \
                    outputs/eval/ref_qwen3_4b_thinking_20261208 \
                    outputs/eval/grpo_qwen3_4b_ctrl_linear_rm_20261208 \
                    outputs/eval/grpo_qwen3_4b_v5_soft_gated_20261130 \
        --output-dir reports/figures

    # Mode B: Render historical milestone Pareto SVG from verified experiment ledger
    python scripts/analysis/analyze_pareto_and_ablation.py \
        --use-recorded-milestones \
        --output-dir reports/figures
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from classify_errors import (  # noqa: E402
    discover_jsonl_files,
    extract_ground_truth,
    extract_prediction,
    infer_subset_name,
    is_record_passed,
)

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)

# Verified historical milestones from completed BFCL-v3 (3,433 samples) runs
RECORDED_MILESTONES: List[Dict[str, Any]] = [
    {
        "label": "Raw SFT v1 (0% Irrel)",
        "micro_acc": 58.32,
        "macro_acc": 66.54,
        "pos_call_rate": 99.8,
        "irrel_overcall_rate": 90.8,
        "avg_tokens": 180.9,
        "avg_think_chars": 1.0,
        "group": "sft",
    },
    {
        "label": "RFT SFT v1 (1.6k)",
        "micro_acc": 79.03,
        "macro_acc": 82.98,
        "pos_call_rate": 97.3,
        "irrel_overcall_rate": 21.1,
        "avg_tokens": 173.5,
        "avg_think_chars": 0.0,
        "group": "sft",
    },
    {
        "label": "SFT v2 Clean (3.4k)",
        "micro_acc": 80.95,
        "macro_acc": 83.74,
        "pos_call_rate": 90.8,
        "irrel_overcall_rate": 8.0,
        "avg_tokens": 209.3,
        "avg_think_chars": 658.0,
        "group": "sft",
    },
    {
        "label": "GRPO Linear Ctrl",
        "micro_acc": 81.24,
        "macro_acc": 84.18,
        "pos_call_rate": 92.9,
        "irrel_overcall_rate": 8.0,
        "avg_tokens": 184.9,
        "avg_think_chars": 572.0,
        "group": "grpo",
    },
    {
        "label": "GRPO v4 (Hard-E4)",
        "micro_acc": 80.75,
        "macro_acc": 83.95,
        "pos_call_rate": 92.6,
        "irrel_overcall_rate": 8.9,
        "avg_tokens": 182.7,
        "avg_think_chars": 566.0,
        "group": "grpo",
    },
    {
        "label": "GRPO v5 (Soft-E4 v1)",
        "micro_acc": 81.44,
        "macro_acc": 84.62,
        "pos_call_rate": 93.4,
        "irrel_overcall_rate": 9.1,
        "avg_tokens": 182.3,
        "avg_think_chars": 565.0,
        "group": "champion",
    },
    {
        "label": "GRPO v6 (Soft-E4 v2 Best)",
        "micro_acc": 81.53,
        "macro_acc": 84.65,
        "pos_call_rate": 93.0,
        "irrel_overcall_rate": 8.5,
        "avg_tokens": 186.0,
        "avg_think_chars": 577.0,
        "group": "champion",
    },
    {
        "label": "Model Soup (SFTv1+GRPOv4)",
        "micro_acc": 81.36,
        "macro_acc": 85.31,
        "pos_call_rate": 95.8,
        "irrel_overcall_rate": 14.9,
        "avg_tokens": 93.5,
        "avg_think_chars": 258.0,
        "group": "champion",
    },
    {
        "label": "Model Soup (SFTv1+GRPOv5)",
        "micro_acc": 81.30,
        "macro_acc": 85.05,
        "pos_call_rate": 95.8,
        "irrel_overcall_rate": 14.8,
        "avg_tokens": 95.1,
        "avg_think_chars": 264.0,
        "group": "champion",
    },
    {
        "label": "Official Qwen3-4B (nothink)",
        "micro_acc": 82.73,
        "macro_acc": 85.48,
        "avg_tokens": 68.0,
        "group": "reference",
    },
]


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    # Conservative token heuristic (~3.6 chars/token for mixed JSON + English CoT)
    return max(1, int(round(len(text) / 3.6)))


def summarize_eval_dir(eval_dir: Path) -> Dict[str, Any]:
    """Compute accuracy, call-rate diagnostics, and token/think length stats for one eval_dir."""
    jsonl_files = discover_jsonl_files(eval_dir)
    if not jsonl_files:
        raise FileNotFoundError(f"No EvalScope JSONL files found in {eval_dir}")

    total = 0
    passed = 0
    pos_total = 0
    pos_called = 0
    irrel_total = 0
    irrel_called = 0
    total_est_tokens = 0
    total_think_chars = 0
    subset_counts: Dict[str, List[int]] = defaultdict(lambda: [0, 0])  # [pass, tot]

    for jf in jsonl_files:
        with jf.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                ok = is_record_passed(rec)
                if ok is None:
                    continue
                subset = infer_subset_name(jf, rec)
                pred_calls, _, raw_pred = extract_prediction(rec)
                gt_calls = extract_ground_truth(rec)

                total += 1
                if ok:
                    passed += 1
                    subset_counts[subset][0] += 1
                subset_counts[subset][1] += 1

                is_irrel = ("irrelevance" in subset.lower()) or (len(gt_calls) == 0)
                if is_irrel:
                    irrel_total += 1
                    if len(pred_calls) > 0:
                        irrel_called += 1
                else:
                    pos_total += 1
                    if len(pred_calls) > 0:
                        pos_called += 1

                total_est_tokens += _estimate_tokens(raw_pred)
                m = THINK_RE.search(raw_pred or "")
                if m:
                    total_think_chars += len(m.group(1).strip())

    micro_acc = (passed / total * 100.0) if total else 0.0
    sub_accs = [(p / t * 100.0) for p, t in subset_counts.values() if t > 0]
    macro_acc = (sum(sub_accs) / len(sub_accs)) if sub_accs else 0.0
    pos_call_rate = (pos_called / pos_total * 100.0) if pos_total else 0.0
    irrel_overcall_rate = (irrel_called / irrel_total * 100.0) if irrel_total else 0.0
    avg_tokens = (total_est_tokens / total) if total else 0.0
    avg_think_chars = (total_think_chars / total) if total else 0.0

    return {
        "label": eval_dir.name,
        "total": total,
        "micro_acc": round(micro_acc, 2),
        "macro_acc": round(macro_acc, 2),
        "pos_call_rate": round(pos_call_rate, 2),
        "irrel_overcall_rate": round(irrel_overcall_rate, 2),
        "avg_tokens": round(avg_tokens, 1),
        "avg_think_chars": round(avg_think_chars, 1),
        "group": "champion" if ("v5" in eval_dir.name or "v6" in eval_dir.name or "soup" in eval_dir.name) else "grpo",
    }


def compute_pareto_frontier(points: List[Dict[str, Any]], y_key: str = "macro_acc") -> List[Dict[str, Any]]:
    """Return non-dominated Pareto frontier minimizing `avg_tokens` and maximizing `y_key`."""
    sorted_pts = sorted(points, key=lambda d: (float(d["avg_tokens"]), -float(d[y_key])))
    frontier: List[Dict[str, Any]] = []
    best_y = -1e9
    for pt in sorted_pts:
        y = float(pt[y_key])
        if y > best_y:
            frontier.append(pt)
            best_y = y
    return frontier


def render_pareto_svg(
    points: List[Dict[str, Any]],
    y_key: str = "macro_acc",
    title: str = "BFCL-v3 Accuracy vs. Output Token Cost (Pareto Frontier)",
) -> str:
    """Render clean standalone vector SVG scatter plot without external plotting libraries."""
    width, height = 860, 520
    pad_l, pad_r, pad_t, pad_b = 80, 180, 65, 70
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    xs = [float(p["avg_tokens"]) for p in points] or [50.0, 250.0]
    ys = [float(p[y_key]) for p in points] or [60.0, 90.0]
    x_min = max(0.0, min(xs) - 25.0)
    x_max = max(xs) + 35.0
    y_min = max(0.0, min(ys) - 3.5)
    y_max = min(100.0, max(ys) + 2.5)
    if x_max <= x_min:
        x_max = x_min + 50.0
    if y_max <= y_min:
        y_max = y_min + 10.0

    def sx(x: float) -> float:
        return pad_l + (x - x_min) / (x_max - x_min) * plot_w

    def sy(y: float) -> float:
        return pad_t + plot_h - (y - y_min) / (y_max - y_min) * plot_h

    colors = {
        "sft": "#64748b",
        "grpo": "#2563eb",
        "champion": "#dc2626",
        "reference": "#059669",
    }

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'style="font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif; background:#ffffff;">',
        f'<text x="{width / 2:.1f}" y="34" text-anchor="middle" font-size="17" font-weight="700" fill="#0f172a">{html.escape(title)}</text>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>',
    ]

    # Grid lines & ticks
    for i in range(6):
        xv = x_min + (x_max - x_min) * i / 5.0
        xp = sx(xv)
        svg.append(f'<line x1="{xp:.1f}" y1="{pad_t}" x2="{xp:.1f}" y2="{pad_t + plot_h}" stroke="#e2e8f0" stroke-dasharray="4,4"/>')
        svg.append(f'<text x="{xp:.1f}" y="{pad_t + plot_h + 22}" text-anchor="middle" font-size="12" fill="#475569">{xv:.0f}</text>')

        yv = y_min + (y_max - y_min) * i / 5.0
        yp = sy(yv)
        svg.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{pad_l + plot_w}" y2="{yp:.1f}" stroke="#e2e8f0" stroke-dasharray="4,4"/>')
        svg.append(f'<text x="{pad_l - 10}" y="{yp + 4:.1f}" text-anchor="end" font-size="12" fill="#475569">{yv:.1f}%</text>')

    y_axis_title = "BFCL-v3 Macro Accuracy (%)" if y_key == "macro_acc" else "BFCL-v3 Micro Accuracy (%)"
    svg.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 18}" text-anchor="middle" font-size="13" font-weight="600" fill="#1e293b">'
        "Average Output Length (Tokens / Query — Lower = Faster Inference)</text>"
    )
    svg.append(
        f'<text transform="translate(24,{pad_t + plot_h / 2:.1f}) rotate(-90)" text-anchor="middle" font-size="13" font-weight="600" fill="#1e293b">'
        f"{html.escape(y_axis_title)}</text>"
    )

    # Pareto frontier polyline (among our trained models, excluding official reference)
    our_pts = [p for p in points if p.get("group") != "reference"]
    frontier = compute_pareto_frontier(our_pts or points, y_key=y_key)
    if len(frontier) >= 2:
        poly_coords = " ".join(f"{sx(float(p['avg_tokens'])):.1f},{sy(float(p[y_key])):.1f}" for p in frontier)
        svg.append(f'<polyline points="{poly_coords}" fill="none" stroke="#ef4444" stroke-width="2.2" stroke-dasharray="6,4"/>')

    # Data points & smart vertical label anti-collision
    placed_ys: List[float] = []
    for p in sorted(points, key=lambda d: float(d[y_key]), reverse=True):
        px = sx(float(p["avg_tokens"]))
        py = sy(float(p[y_key]))
        col = colors.get(str(p.get("group", "grpo")), "#2563eb")
        radius = 7.0 if p.get("group") in ("champion", "reference") else 5.5
        svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{radius}" fill="{col}" stroke="#ffffff" stroke-width="1.8"/>')

        ly = py - 9.0
        for prev_y in placed_ys:
            if abs(ly - prev_y) < 14.0:
                ly = prev_y + 15.0
        placed_ys.append(ly)
        lbl = f"{p['label']} ({p[y_key]:.2f}%)"
        svg.append(f'<text x="{px + 10:.1f}" y="{ly:.1f}" font-size="11.5" font-weight="600" fill="#1e293b">{html.escape(lbl)}</text>')

    # Legend
    legend_items = [
        ("SFT Baselines", colors["sft"]),
        ("GRPO Ablations", colors["grpo"]),
        ("Our Best (GRPO v5 / Soup)", colors["champion"]),
        ("Official Qwen3-4B Ref", colors["reference"]),
    ]
    lx, ly0 = width - pad_r + 16, pad_t + 16
    for idx, (name, col) in enumerate(legend_items):
        cy = ly0 + idx * 24
        svg.append(f'<circle cx="{lx}" cy="{cy}" r="5.5" fill="{col}"/>')
        svg.append(f'<text x="{lx + 12}" y="{cy + 4}" font-size="11.5" fill="#334155">{html.escape(name)}</text>')

    svg.append("</svg>\n")
    return "\n".join(svg)


def render_markdown_table(rows: List[Dict[str, Any]]) -> str:
    lines = [
        "# GRPO 奖励消融与 Accuracy-Latency 帕累托对比表",
        "",
        "| 实验 / 模型 | Micro Acc | Macro Acc | 正样本调用率 (Pos Call%) | 拒答题误调率 (Irrel OverCall%) | 平均输出 Tokens | 平均 `<think>` 字符数 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        pos_cr = f"{r['pos_call_rate']:.1f}%" if "pos_call_rate" in r else "-"
        irr_cr = f"{r['irrel_overcall_rate']:.1f}%" if "irrel_overcall_rate" in r else "-"
        th_ch = f"{r['avg_think_chars']:.0f}" if "avg_think_chars" in r else "-"
        lines.append(
            f"| `{r['label']}` | {r['micro_acc']:.2f}% | {r['macro_acc']:.2f}% | "
            f"{pos_cr} | {irr_cr} | {r['avg_tokens']:.1f} | {th_ch} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze GRPO reward ablations and plot Accuracy-Latency Pareto SVG.")
    parser.add_argument("--eval-dirs", nargs="*", type=Path, default=[], help="EvalScope work_dir paths to analyze.")
    parser.add_argument(
        "--use-recorded-milestones",
        action="store_true",
        help="Include verified project milestones to generate Pareto SVG immediately on CPU.",
    )
    parser.add_argument("--y-metric", choices=["macro_acc", "micro_acc"], default="macro_acc")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()

    rows: List[Dict[str, Any]] = []
    if args.use_recorded_milestones:
        rows.extend(RECORDED_MILESTONES)
    for d in args.eval_dirs:
        rows.append(summarize_eval_dir(d))

    if not rows:
        raise ValueError("Provide --eval-dirs <dir...> or --use-recorded-milestones.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    md_path = args.output_dir / "pareto_ablation_summary.md"
    svg_path = args.output_dir / "accuracy_tokens_pareto.svg"

    md_path.write_text(render_markdown_table(rows), encoding="utf-8")
    svg_path.write_text(render_pareto_svg(rows, y_key=args.y_metric), encoding="utf-8")
    print(f"[pareto] Wrote summary table : {md_path}")
    print(f"[pareto] Wrote vector SVG    : {svg_path}")


if __name__ == "__main__":
    main()
