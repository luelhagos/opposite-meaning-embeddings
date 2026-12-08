"""Charts of the fine-tuning results.

Usage:
    python scripts/plot_runs.py

Reads results/summary.json and writes three files to results/:
    runs_by_direction.png    accuracy per direction: flipped negatives, random negatives, baseline
    runs_by_edit_type.png    the same per edit type, over all directions
    runs_differences.png     paired differences from the baseline and from the control
Run scripts/summarize_runs.py first.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from common import EDIT_TYPES, RESULTS_DIR

LANG_NAMES = {"eng_Latn": "English", "tir_Ethi": "Tigrinya", "arb_Arab": "Arabic"}
DIRECTIONS = [("eng_Latn", "tir_Ethi"), ("arb_Arab", "tir_Ethi"), ("eng_Latn", "arb_Arab"), ("tir_Ethi", "arb_Arab")]
ALL = "all"
# One row per set of training sentences: (run trained on flips, its control, row label).
# The negation run has no control of its own; the control of both languages is shown.
ROWS = [
    ("tigrinya", "control_tigrinya", "Tigrinya"),
    ("arabic", "control_arabic", "Arabic"),
    ("both", "control", "Both languages"),
    ("negation", "control", "Both languages,\nnegation only"),
]
CONTROL_LABELS = {
    "control_tigrinya": "Tigrinya (control)",
    "control_arabic": "Arabic (control)",
    "control": "Both languages (control)",
}
NOTE = "The negation-only condition is compared with the control trained on both languages."
# multilingual-E5 keeps its color from the baseline chart; controls are gray and
# square, so the two groups differ in shape as well as in color.
FLIPS = {"color": "#f47230", "marker": "o", "label": "flipped negatives"}
CONTROL = {"color": "#9c9c9c", "marker": "s", "label": "random negatives (control)"}
INK, INK_SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LANE = 0.17  # vertical offset of the two marks of one row


def mark(ax, x, y, style, low=None, high=None):
    """A range line with a marker on it. The white ring keeps overlapping markers apart."""
    if low is not None:
        ax.plot([low, high], [y, y], color=style["color"], linewidth=2, solid_capstyle="round", zorder=2)
    ax.plot(
        x, y, marker=style["marker"], markersize=8.5, color=style["color"],
        markeredgecolor="white", markeredgewidth=1.5, linestyle="none", zorder=3,
    )


def style_axis(ax, rows):
    ax.set_ylim(-0.6, rows - 0.4)
    ax.tick_params(length=0, labelsize=9.5, labelcolor=INK_SECONDARY)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)


def legend_handle(style):
    return Line2D(
        [], [], marker=style["marker"], markersize=8, color=style["color"], linestyle="none", label=style["label"]
    )


def top_space(subtitle):
    """Inches taken by the title, the subtitle, the legend and the panel titles."""
    return 1.72 + 0.215 * subtitle.count("\n")


def heading(fig, axes_left, title, subtitle, handles):
    """Title, subtitle and legend above the panels; a label above the row names; a note below."""
    height, left = fig.get_figheight(), 0.3 / fig.get_figwidth()
    top = top_space(subtitle)
    fig.text(left, 1 - 0.3 / height, title, color=INK, fontsize=13, fontweight="bold", ha="left", va="top")
    fig.text(
        left, 1 - 0.66 / height, subtitle, color=INK_SECONDARY, fontsize=10, ha="left", va="top", linespacing=1.4
    )
    fig.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(left - 0.006, 1 - (top - 0.76) / height),
        ncol=len(handles), frameon=False, fontsize=9.5, labelcolor=INK_SECONDARY, handlelength=1.2,
        columnspacing=1.6, borderaxespad=0,
    )
    fig.text(
        axes_left - 0.012, 1 - (top - 0.1) / height, "Training data", color=INK_SECONDARY, fontsize=9,
        ha="right",
    )
    fig.text(left, 0.16 / height, NOTE, color=INK_SECONDARY, fontsize=8.5, ha="left")


def accuracy_chart(summary, panels, title, subtitle, out, columns):
    """Small multiples: one panel per direction or edit type, one row per set of training sentences."""
    accuracy = {(r["model"], r["query_lang"], r["candidate_lang"], r["edit_type"]): r for r in summary["accuracy"]}
    rows = [row for row in ROWS if (row[0], ALL, ALL, ALL) in accuracy]
    values = [accuracy[("baseline", *key)]["mean"] for _, key in panels]
    for run, control, _ in rows:
        for model in (run, control):
            for _, key in panels:
                if (model, *key) in accuracy:
                    values += [accuracy[(model, *key)]["min"], accuracy[(model, *key)]["max"]]
    low = math.floor((min(values) - 0.01) * 20) / 20  # the next 5% step below the lowest value

    lines = math.ceil(len(panels) / columns)
    top = top_space(subtitle)
    height = top + 2.1 * lines + 0.55 * (lines - 1) + 0.95
    fig, axes = plt.subplots(lines, columns, figsize=(9, height), dpi=200, sharex=True, squeeze=False)
    fig.subplots_adjust(
        left=0.16, right=0.965, top=1 - top / height, bottom=0.95 / height, wspace=0.17, hspace=0.55 / 2.1
    )
    for index, (ax, (name, key)) in enumerate(zip(axes.flat, panels)):
        style_axis(ax, len(rows))
        baseline = accuracy[("baseline", *key)]
        ax.axvline(baseline["mean"], color=INK_SECONDARY, linewidth=1, zorder=1)
        for i, (run, control, _) in enumerate(rows):
            y = len(rows) - 1 - i
            for model, style, lane in ((run, FLIPS, LANE), (control, CONTROL, -LANE)):
                stats = accuracy.get((model, *key))
                if stats:
                    mark(ax, stats["mean"], y + lane, style, stats["min"], stats["max"])
        ax.set_xlim(low, 1.0)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_yticks(range(len(rows)), [row[2] for row in reversed(rows)])
        if index % columns:
            ax.tick_params(labelleft=False)
        ax.set_title(name, loc="left", color=INK, fontsize=10.5, fontweight="bold", pad=7)
        ax.set_title(f"{baseline['n']} triplets", loc="right", color=INK_SECONDARY, fontsize=9, pad=7)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)

    heading(
        fig, 0.16, title, subtitle,
        [
            legend_handle(FLIPS),
            legend_handle(CONTROL),
            Line2D([], [], color=INK_SECONDARY, linewidth=1, label="baseline (no fine-tuning)"),
        ],
    )
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


def difference_chart(summary, out):
    """Paired differences over all test triplets, with their 95% intervals."""
    overall = [
        r
        for r in summary["comparisons"]
        if r["query_lang"] == ALL and r["candidate_lang"] == ALL and r["edit_type"] == ALL
    ]
    comparisons = {(r["model"], r["against"]): r for r in overall}
    if len(comparisons) != len(overall):
        raise SystemExit("summary.json has more than one overall comparison for a pair of conditions")
    against_baseline = [(run, "baseline", label.replace("\n", " "), FLIPS) for run, _, label in ROWS]
    against_baseline += [(model, "baseline", label, CONTROL) for model, label in CONTROL_LABELS.items()]
    against_control = [(run, control, label.replace("\n", " "), FLIPS) for run, control, label in ROWS]
    groups = [
        ("Each condition minus the baseline", [row for row in against_baseline if row[:2] in comparisons]),
        ("Flipped negatives minus random negatives", [row for row in against_control if row[:2] in comparisons]),
    ]
    groups = [group for group in groups if group[1]]
    bounds = [100 * v for _, rows in groups for row in rows for v in comparisons[row[:2]]["ci95"]]
    low, high = math.floor(min(bounds + [0]) - 0.5), math.ceil(max(bounds) + 0.5)

    triplets = summary["run"]["settings"]["triplets"]
    subtitle = f"All {triplets} test triplets, mean over the seeds. Lines show the 95% bootstrap interval."
    counts = [len(rows) for _, rows in groups]
    top = top_space(subtitle)
    height = top + 0.37 * sum(counts) + 0.75 * (len(groups) - 1) + 1.15
    fig, axes = plt.subplots(
        len(groups), 1, figsize=(8, height), dpi=200, sharex=True, squeeze=False,
        gridspec_kw={"height_ratios": counts},
    )
    fig.subplots_adjust(left=0.29, right=0.9, top=1 - top / height, bottom=1.15 / height, hspace=0.38)
    for ax, (name, rows) in zip(axes.flat, groups):
        style_axis(ax, len(rows))
        ax.axvline(0, color=INK_SECONDARY, linewidth=1, zorder=1)
        for i, (model, against, _, style) in enumerate(rows):
            entry = comparisons[(model, against)]
            y = len(rows) - 1 - i
            mark(ax, 100 * entry["difference"], y, style, 100 * entry["ci95"][0], 100 * entry["ci95"][1])
            ax.text(
                1.015, y, f"{100 * entry['difference']:+.1f}".replace("-", "−"), color=INK_SECONDARY, fontsize=9.5,
                va="center", ha="left", transform=ax.get_yaxis_transform(),
            )
        ax.set_xlim(low, high)
        ax.set_yticks(range(len(rows)), [row[2] for row in reversed(rows)])
        ax.set_title(name, loc="left", color=INK, fontsize=10.5, fontweight="bold", pad=7)
    axes.flat[-1].xaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{v:+.0f}".replace("-", "−") if v else "0")
    )
    axes.flat[-1].set_xlabel(
        "difference in triplet accuracy, percentage points", color=INK_SECONDARY, fontsize=9, labelpad=7
    )

    heading(
        fig, 0.29, "Paired differences in triplet accuracy", subtitle,
        [legend_handle(FLIPS), legend_handle(CONTROL)],
    )
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summary", type=Path, default=RESULTS_DIR / "summary.json")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    if not args.summary.exists():
        sys.exit(f"{args.summary} not found. Run: python scripts/summarize_runs.py")
    with open(args.summary, encoding="utf-8") as f:
        summary = json.load(f)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    seeds = max(len(model["seeds"]) for model in summary["models"].values())
    spread = f"Markers show the mean of {seeds} seeds; lines span the lowest and the highest value across seeds."
    accuracy_chart(
        summary,
        [(f"{LANG_NAMES[q]} → {LANG_NAMES[c]}", (q, c, ALL)) for q, c in DIRECTIONS],
        "Triplet accuracy after fine-tuning, by direction",
        f"Test set, by language of the query → language of the two candidates.\n{spread}",
        args.out_dir / "runs_by_direction.png",
        columns=2,
    )
    accuracy_chart(
        summary,
        [(edit_type.capitalize(), (ALL, ALL, edit_type)) for edit_type in EDIT_TYPES],
        "Triplet accuracy after fine-tuning, by edit type",
        f"Test set, all four directions.\n{spread}",
        args.out_dir / "runs_by_edit_type.png",
        columns=3,
    )
    difference_chart(summary, args.out_dir / "runs_differences.png")


if __name__ == "__main__":
    main()
