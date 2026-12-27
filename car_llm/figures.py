"""Draws the two pictures of the results from results/: docs/risk_coverage.png and docs/twins.png.

    python -m car_llm.figures
"""

from __future__ import annotations

import json

import matplotlib
from matplotlib import pyplot as plt
from matplotlib.patches import Patch

from car_llm.collect import SETTINGS
from car_llm.metrics import risk_coverage, summary, with_threshold
from car_llm.report import OURS, SCORES, exists, read_rows
from car_llm.settings import REPO

matplotlib.use("Agg")
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
LINES = {OURS: ("My model (4 bit)", "#257de0"), "embed": ("Sentence vectors + classifier", "#f47230"),
         "granite-1b": ("Ready-made Granite 1B", "#00b894")}
PANELS = (("t1", "de", "German (T1)"), ("t1", "en", "English (T1)"), ("t2b", "de", "German (T2b)"),
          ("t2b", "bar", "The same in Bavarian (T2b)"))
PAIRS = {"argument removed": ("how do i get to the mall", "how do i get to"),
         "room at home": ("schalte vorne den ventilator ein", "schalte im wohnzimmer den ventilator ein"),
         "Bavarian": ("German", "the same in Bavarian")}
SHARES = {"both right": ("both right", "#257de0"), "only the first right": ("only the first right", "#a9cdf5"),
          "only the second right": ("only the second right", "#f8bd98"), "none right": ("none right", "#d5d5d5")}


def _style() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK, "axes.labelcolor": SOFT,
                         "xtick.color": SOFT, "ytick.color": SOFT})


def draw_curves(settings: dict) -> None:
    """False actions against coverage: every point of a line is another threshold for the confidence."""
    figure, axes = plt.subplots(1, len(PANELS), figsize=(11.5, 3.7), sharey=True)
    for axis, (test, language, title) in zip(axes, PANELS):
        for name, (label, color) in LINES.items():
            name = name if name in settings and exists(name, test) else f"{name} without examples"
            if name not in settings or not exists(name, test):
                continue
            rows = [r for r in read_rows(name, test, settings[name]["confidence"]) if r["lang"] == language]
            points = [(0.0, 0.0), *((100 * share, 100 * false) for _, share, false, _ in risk_coverage(rows))]
            axis.plot(*zip(*points), color=color, lw=2, solid_joinstyle="round", solid_capstyle="round", label=label, zorder=3)
            chosen = summary(with_threshold(rows, settings[name]["threshold"]))
            axis.plot(100 * chosen["coverage"], 100 * chosen["false action"], "o", ms=9, color=color, mec="white", mew=2,
                      zorder=4)
        if exists("rules", test):
            point = summary([r for r in read_rows("rules", test) if r["lang"] == language])
            axis.plot(100 * point["coverage"], 100 * point["false action"], "D", ms=7, color=SOFT, mec="white", mew=1.5,
                      ls="none", label="Rules (no confidence)", zorder=4)
        axis.set_title(title, loc="left", fontsize=10.5, color=INK)
        axis.set_xlim(0, 101)
        axis.grid(color=GRID, lw=0.8)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
        axis.tick_params(length=0)
        axis.set_xlabel("commands carried out (%)")
    axes[0].set_ylim(0, None)                                               # after all lines, because the panels share it
    axes[0].set_ylabel("false actions (%)")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="upper left", ncol=4, frameon=False, bbox_to_anchor=(0.045, 1.0))
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    figure.savefig(REPO / "docs" / "risk_coverage.png", dpi=150, facecolor="white")
    plt.close(figure)


def draw_twins(pairs: dict) -> None:
    """The three paired tests: how often are both sentences handled correctly, or only one of them?"""
    systems = {"rules": "Rules", "embed": "Vectors + classifier", OURS: "My model"}
    figure, axes = plt.subplots(1, 3, figsize=(11.5, 3.0), sharey=True)
    for axis, (name, (first, second)) in zip(axes, PAIRS.items()):
        for row, system in enumerate(systems):
            found, start = pairs[system][name], 0.0
            for key, (_, color) in SHARES.items():
                width = 100 * found[key] / found["pairs"]
                axis.barh(row, width, left=start, height=0.62, color=color, edgecolor="white", linewidth=1.6)
                if key == "both right":
                    axis.text(start + width / 2, row, f"{width:.0f} %", ha="center", va="center", color="white", fontsize=9.5)
                start += width
        axis.set_title(f"1st: {first}\n2nd: {second}", loc="left", fontsize=9.5, color=INK)
        axis.set_yticks(range(len(systems)), systems.values())
        axis.set_xlim(0, 100)
        axis.set_xlabel(f"% of {pairs[OURS][name]['pairs']} pairs")
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0)
    axes[0].invert_yaxis()
    handles = [Patch(color=color, label=label) for label, color in SHARES.values()]
    figure.legend(handles=handles, loc="upper left", ncol=4, frameon=False, bbox_to_anchor=(0.1, 1.02))
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    figure.savefig(REPO / "docs" / "twins.png", dpi=150, facecolor="white")
    plt.close(figure)


def main() -> None:
    scores = json.loads(SCORES.read_text(encoding="utf-8"))
    _style()
    draw_curves(json.loads(SETTINGS.read_text(encoding="utf-8"))["systems"])
    draw_twins(scores["pairs"])
    print("docs/risk_coverage.png and docs/twins.png")


if __name__ == "__main__":
    main()
