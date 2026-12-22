"""Design diagram (not a data plot) for subsections 4.8.2-4.8.3: the GFC
scoring-window timeline, the per-target within-window scoring formula, the
objective/penalty construction, and the CMA-ES search configuration.

Compact version: merges related steps into fewer, denser boxes so the
figure fits on a normal page rather than needing standalone [p] placement.

Verified against source before drawing:
  - Stagnation rule (8 generations, <1% best-objective improvement):
    07_ABM/cuda_backend/calibration.py lines ~1160-1177.
  - 48 candidates x 12 seeds = 576 replicas/generation, 101/110 generations
    completed: confirmed elsewhere this session against
    01_data/.../restart_51/generation_summary.csv.

Run from the repository root:
    python 07_ABM/31_plot_empirical_targets_design.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = REPO_ROOT / "02_figures" / "37_empirical_targets_design.png"

WINDOW_COLORS = {
    "Pre-crisis baseline": "#3B6FA0",
    "Build-up": "#D9A441",
    "Acute scoring window": "#B0413E",
    "First-year recovery gate": "#3B7A3B",
    "Extended recovery": "#5B3A8E",
}
WINDOWS = [
    ("Pre-crisis baseline", "2006-01-03", "2006-12-29"),
    ("Build-up", "2007-01-01", "2008-09-12"),
    ("Acute scoring window", "2008-09-15", "2009-03-09"),
    ("First-year recovery gate", "2009-03-10", "2010-03-09"),
    ("Extended recovery", "2010-03-10", "2011-12-30"),
]


def box(ax, xy, w, h, text, facecolor, textcolor="white", fontsize=9.6, weight="normal"):
    x, y = xy
    patch = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.04",
                            linewidth=1.2, edgecolor="black", facecolor=facecolor, zorder=3)
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=textcolor,
             zorder=4, linespacing=1.3, fontweight=weight)


def arrow(ax, start, end, color="#555555", lw=1.3):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13,
                                  color=color, linewidth=lw, zorder=2))


def main() -> None:
    fig = plt.figure(figsize=(8.7, 9.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 2.85], hspace=0.26)

    # ---- panel 1: scoring-window timeline ----
    ax_t = fig.add_subplot(gs[0])
    for i, (label, start, end) in enumerate(WINDOWS):
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        ax_t.barh(i, (e - s).days, left=s, height=0.55, color=WINDOW_COLORS[label], edgecolor="black")
        ax_t.text(pd.Timestamp("2012-04-01"), i, label, ha="left", va="center", fontsize=8.8, color="black")
    ax_t.set_yticks([])
    ax_t.set_xlim(pd.Timestamp("2005-10-01"), pd.Timestamp("2014-06-01"))
    ax_t.set_ylim(-0.8, len(WINDOWS) - 0.2)
    ax_t.xaxis.set_major_locator(mdates.YearLocator())
    ax_t.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_t.tick_params(axis="x", labelsize=8.5)
    ax_t.spines[["top", "right", "left"]].set_visible(False)
    ax_t.set_title("GFC scoring-window timeline (sole estimation event)", fontsize=12, pad=10)
    ax_t.text(0.5, -0.2, "Each target scored at its own within-window extreme, not a shared date",
              transform=ax_t.transAxes, ha="center", va="top", fontsize=8.3, style="italic")

    # ---- panel 2: scoring formula, objective, cma-es config (condensed) ----
    ax = fig.add_subplot(gs[1])
    ax.set_xlim(0, 8.9)
    ax.set_ylim(-0.3, 8.7)
    ax.axis("off")

    box(ax, (4.45, 7.95), 8.6, 1.15,
        r"$\hat y_{j,s}=\frac{\min_{t\in A}X_{j,s,t}}{\mathrm{mean}_{t\in B}X_{j,s,t}}-1$"
        r"$\quad\quad\hat y_{E,s}=1-\frac{\min_{t\in A}E_{s,t}}{\mathrm{mean}_{t\in B}E_{s,t}}$",
        "#3B6FA0", fontsize=9.3)
    ax.text(4.45, 7.15, "contraction targets (secured-fin., assets, leverage)  ·  equity depletion  ·  $B$=baseline, $A$=acute",
            ha="center", va="top", fontsize=8, style="italic", color="#333333")

    box(ax, (4.45, 6.15), 8.6, 1.0,
        r"$e_j=\frac{\hat y_j-y^{obs}_j}{\sigma^{tar}_j}\quad\rightarrow\quad$"
        r"$\mathrm{NRMSE}_{tar}=\sqrt{\frac{1}{4}\sum_{j=1}^{4}e_j^2}$",
        "#8A2E2E", fontsize=10)
    arrow(ax, (4.45, 6.85), (4.45, 6.65))

    box(ax, (4.45, 4.4), 8.6, 1.85,
        "Penalised objective $\\mathcal{L}(\\vartheta)$ adds: 30% fit floor ($|e_j|\\leq1.204$) ·\n"
        "failure/invariant penalties · soft dynamic-path penalty (leverage\n"
        "overshoot, <25% recovery-gap closure -- a hard test in final validation)\n"
        "Diagnostic only: $MF^{tar}_j=100\\exp(-|e_j|)$ (not a probability)",
        "#333333", fontsize=8.9)
    arrow(ax, (4.45, 5.65), (4.45, 5.325))

    box(ax, (4.45, 1.55), 8.6, 2.05,
        "CMA-ES search (current CUDA device)\n"
        "48 candidates x 12 seeds = 576 tensorised replicas/generation,\n"
        "common random numbers, prior incumbent carried as candidate 1\n"
        "stops at generation/time limit, or after 8 generations with\n"
        "<1% best-objective improvement\n"
        "archived run: 101 of 110 requested generations completed",
        "#2E5C3E", fontsize=8.9)
    arrow(ax, (4.45, 3.475), (4.45, 2.6))

    fig.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Generated PNG: {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
