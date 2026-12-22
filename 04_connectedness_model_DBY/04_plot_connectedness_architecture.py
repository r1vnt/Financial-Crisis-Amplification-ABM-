"""Design/architecture diagram (not a data plot) for the connectedness
methodology subsection: category indices -> standardisation -> rolling
VAR(1) -> GFEVD -> TCI/directional/net/pairwise outputs -> ABM constraint
conditioning, with the bilateral exposure graph shown as a deliberately
separate pipeline (agent liabilities/capacities -> exact max-flow), NOT fed
by connectedness -- the distinction the text is explicit about.

Purely structural: no computed numbers are plotted here (see
03_plot_connectedness_summary.py for the real TCI series and the
specification-sensitivity check).

Run from the repository root:
    python 04_connectedness_model_DBY/04_plot_connectedness_architecture.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = REPO_ROOT / "02_figures" / "34_connectedness_architecture.png"

STAGE_COLOR = "#3B6FA0"
OUTPUT_COLOR = "#2E5C3E"
TCI_COLOR = "#8A2E2E"
ABM_COLOR = "#5B3A8E"
SIDE_COLOR = "#B0B0B0"
EXCLUDED_COLOR = "#D0D0D0"


def box(ax, xy, w, h, text, facecolor, textcolor="white", fontsize=9.5, linestyle="solid", alpha=1.0, weight="normal"):
    x, y = xy
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        linewidth=1.3, edgecolor="black", facecolor=facecolor,
        linestyle=linestyle, alpha=alpha, zorder=3,
    )
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=textcolor,
             zorder=4, linespacing=1.25, fontweight=weight)
    return (x, y)


def arrow(ax, start, end, color="#555555", style="-|>", lw=1.4, ls="solid"):
    patch = FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=14,
                             color=color, linewidth=lw, linestyle=ls, zorder=2)
    ax.add_patch(patch)


def main() -> None:
    fig, ax = plt.subplots(figsize=(13.5, 9.5))
    ax.set_xlim(-1.7, 13.5)
    ax.set_ylim(-0.85, 12.5)
    ax.axis("off")

    # main connectedness pipeline (left/centre column).
    c1 = box(ax, (4.2, 11.6), 5.6, 0.85,
             "8 FundSI category indices", STAGE_COLOR)
    c2 = box(ax, (4.2, 10.1), 5.9, 1.0,
             "Business-daily changes, point-in-time\nstandardised (252-obs rolling, min. 60)", STAGE_COLOR)
    c3 = box(ax, (4.2, 8.5), 5.6, 1.0,
             "Rolling VAR(1)\n(252-day window)", STAGE_COLOR)
    side1 = box(ax, (10.7, 8.5), 4.4, 1.0,
                "If dynamically unstable:\nridge regularisation +\ncoefficient shrinkage\n(companion-matrix stability bound)",
                SIDE_COLOR, textcolor="black", fontsize=8.5, linestyle="dashed", alpha=0.85)
    arrow(ax, (7.0, 8.5), (8.5, 8.5), color="#888888", ls="dashed")

    c4 = box(ax, (4.2, 6.9), 6.4, 1.05,
             r"10-step GFEVD $\rightarrow\ \theta^{(H)}_{uv,t}$"+"\n(8x8, each row sums to 100)", STAGE_COLOR)

    arrow(ax, (4.2, 11.175), (4.2, 10.6))
    arrow(ax, (4.2, 9.6), (4.2, 9.0))
    arrow(ax, (4.2, 8.0), (4.2, 7.425))

    # four retained connectedness outputs.
    out_y = 5.3
    out_w, out_h = 2.9, 1.0
    out_xs = [1.9, 4.9, 7.9, 10.9]
    out_labels = [
        r"TCI$_t$" + "\n(total, 0-100)",
        "Directional\nTO",
        "Directional\nFROM",
        "Net &\npairwise",
    ]
    for x, lbl in zip(out_xs, out_labels):
        color = TCI_COLOR if "TCI" in lbl else OUTPUT_COLOR
        box(ax, (x, out_y), out_w, out_h, lbl, color, fontsize=9.5)
        arrow(ax, (4.2 + (x - 6.4) * 0.18, 6.375), (x, out_y + 0.5), color="#777777")

    # abm conditioning (what connectedness does feed).
    abm = box(ax, (4.2, 3.4), 8.6, 1.15,
              "Conditions: ABM channel-risk weights,\nlending-capacity multipliers, cross-asset spillovers",
              ABM_COLOR, fontsize=10)
    for x in out_xs:
        arrow(ax, (x, out_y - 0.5), (4.2 + (x - 6.4) * 0.1, 3.975), color="#777777")

    # bilateral exposure graph: explicitly separate pipeline.
    ex1 = box(ax, (11.3, 3.4), 3.9, 1.0,
              "Agent funding liabilities\n+ lender capacities", SIDE_COLOR, textcolor="black", fontsize=8.8)
    ex2 = box(ax, (11.3, 1.8), 3.9, 0.9,
              "Exact max-flow allocation", SIDE_COLOR, textcolor="black", fontsize=8.8)
    ex3 = box(ax, (11.3, 0.4), 3.9, 0.9,
              "Bilateral exposure graph", "#7A7A7A", fontsize=9.5, weight="bold")
    arrow(ax, (11.3, 2.9), (11.3, 2.25))
    arrow(ax, (11.3, 1.35), (11.3, 0.85))

    # explicit "does not feed" cross-link.
    arrow(ax, (8.5, 3.4), (9.3, 3.4), color="#B0413E", ls="dashed", lw=1.6)
    ax.text(8.9, 3.75, "does NOT\ndetermine", ha="center", va="bottom", fontsize=8, color="#B0413E", fontweight="bold")
    ax.plot([8.85, 9.35], [3.55, 3.25], color="#B0413E", linewidth=2.2, zorder=5)
    ax.plot([8.85, 9.35], [3.25, 3.55], color="#B0413E", linewidth=2.2, zorder=5)

    # excluded / not-implemented models.
    box(ax, (11.3, 6.9), 3.9, 1.3,
        "NOT in production:\nTVP-VAR, quantile VAR\n(not presented as\ncompleted robustness tests)",
        EXCLUDED_COLOR, textcolor="black", fontsize=8.5, linestyle="dashed", alpha=0.9)

    # sensitivity annotation near the var/gfevd stages.
    ax.text(-1.6, 8.5, "Sensitivity\nchecked over:\nwindow $\\in$ {126,252,504}\nlag $\\in$ {1,2,5}\nhorizon $\\in$ {5,10,20}",
            ha="left", va="center", fontsize=8, color="#444444", style="italic")

    ax.text(6.75, -0.65, "Reduced-form predictive association -- not interpreted as causal contagion",
            ha="center", va="bottom", fontsize=9.5, style="italic", color="#333333")

    ax.set_title("Dynamic connectedness: pipeline design and its deliberate separation from the bilateral exposure graph",
                  fontsize=12.5, pad=14)

    fig.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Generated PNG: {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
