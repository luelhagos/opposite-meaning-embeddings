"""Bar chart of the Step 1 triplet accuracy, for the slides.

Usage:
    python scripts/plot_baseline.py

Reads results/baseline_triplets.json and writes results/baseline_accuracy.png.
Run scripts/baseline_triplets.py first.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.ticker import FuncFormatter

from common import RESULTS_DIR

LANG_NAMES = {"eng_Latn": "English", "tir_Ethi": "Tigrinya", "arb_Arab": "Arabic"}
# Each model keeps its colour in every chart, whatever else is plotted.
MODEL_STYLE = {
    "sentence-transformers/LaBSE": ("LaBSE", "#257de0"),
    "intfloat/multilingual-e5-base": ("multilingual-E5", "#f47230"),
}
INK, INK_SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BAR_WIDTH, BAR_GAP = 0.14, 0.012  # in x-axis units; one direction is 1 unit wide
CORNER_POINTS = 3  # radius of the rounded top of each bar


def rounded_top_bar(ax, left, width, height, color):
    """A bar that is square at the baseline and rounded at the data end."""
    to_data = ax.transData.inverted()
    radius_px = CORNER_POINTS * ax.figure.dpi / 72
    (x0, y0), (x1, y1) = to_data.transform([(0, 0), (radius_px, radius_px)])
    rx, ry = min(x1 - x0, width / 2), min(y1 - y0, height)
    right = left + width
    vertices = [
        (left, 0),
        (left, height - ry),
        (left, height),
        (left + rx, height),
        (right - rx, height),
        (right, height),
        (right, height - ry),
        (right, 0),
        (left, 0),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.LINETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(MplPath(vertices, codes), facecolor=color, edgecolor="none", zorder=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=RESULTS_DIR / "baseline_triplets.json")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "baseline_accuracy.png")
    args = parser.parse_args()

    if not args.results.exists():
        sys.exit(f"{args.results} not found. Run: python scripts/baseline_triplets.py")
    with open(args.results, encoding="utf-8") as f:
        results = json.load(f)["results"]

    directions, models = [], []
    for r in results:
        direction = (r["query_lang"], r["candidate_lang"])
        if direction not in directions:
            directions.append(direction)
        if r["model"] not in models:
            models.append(r["model"])
    by_key = {(r["model"], r["query_lang"], r["candidate_lang"]): r for r in results}

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    fig.subplots_adjust(left=0.09, right=0.89, top=0.76, bottom=0.17)
    ax.set_xlim(-0.5, len(directions) - 0.5)
    ax.set_ylim(0, 1.0)

    group_width = len(models) * BAR_WIDTH + (len(models) - 1) * BAR_GAP
    for d, (query_lang, candidate_lang) in enumerate(directions):
        for m, model in enumerate(models):
            r = by_key.get((model, query_lang, candidate_lang))
            if r is None:
                continue
            left = d - group_width / 2 + m * (BAR_WIDTH + BAR_GAP)
            rounded_top_bar(ax, left, BAR_WIDTH, r["accuracy"], MODEL_STYLE[model][1])
            low, high = r["accuracy_ci95"]
            ax.errorbar(
                left + BAR_WIDTH / 2,
                r["accuracy"],
                yerr=[[r["accuracy"] - low], [high - r["accuracy"]]],
                fmt="none",
                ecolor=INK_SECONDARY,
                elinewidth=1,
                capsize=3,
                capthick=1,
                zorder=3,
            )

    # Recessive grid; the 50% line is the level a model reaches by guessing.
    for y in (0.25, 0.75, 1.0):
        ax.axhline(y, color=GRID, linewidth=0.8, zorder=0)
    ax.axhline(0.5, color=AXIS, linewidth=1, zorder=0)
    ax.text(
        1.005, 0.5, "guessing", color=INK_SECONDARY, fontsize=9, va="center",
        transform=ax.get_yaxis_transform(),
    )

    ax.set_xticks(
        range(len(directions)),
        [f"{LANG_NAMES[q]} → {LANG_NAMES[c]}" for q, c in directions],
    )
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.tick_params(length=0, labelsize=10, labelcolor=INK_SECONDARY)
    ax.set_xlabel(
        "language of the query → language of the two candidates",
        color=INK_SECONDARY, fontsize=9, labelpad=8,
    )
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)

    counts = {r["n"] for r in results}
    sentences = f"{counts.pop()} test sentences" if len(counts) == 1 else "the test sentences"
    fig.text(
        0.09, 0.93, "Does the model pick the true sentence over the flipped one?",
        color=INK, fontsize=13, fontweight="bold", ha="left",
    )
    fig.text(
        0.09, 0.875,
        f"Triplet accuracy on {sentences} per direction. Thin lines show the 95% interval.",
        color=INK_SECONDARY, fontsize=10, ha="left",
    )
    ax.legend(
        handles=[Patch(facecolor=MODEL_STYLE[m][1], label=MODEL_STYLE[m][0]) for m in models],
        loc="lower left", bbox_to_anchor=(0, 1.02), ncol=len(models), frameon=False,
        fontsize=10, labelcolor=INK_SECONDARY, handlelength=1, handleheight=1,
        borderaxespad=0, columnspacing=1.6,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, facecolor="white")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
