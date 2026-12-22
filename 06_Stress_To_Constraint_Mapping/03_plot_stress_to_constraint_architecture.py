"""Design/architecture diagram (not a data plot) for the Stress-to-Constraint
Mapping methodology subsection: the one-tick lag, the stress-score and
connectedness-amplifier formulas, their combination into the bounded
pressure psi_t, the ten monotone response channels it drives, the
agent-/asset-class heterogeneity layer that stops every institution
reacting identically, and the specific CUDA-backend effects of lending
capacity, hoarding pressure and forced-sale pressure.

Formulas verified against 06_Stress_To_Constraint_Mapping/01_build_stress_to_constraints.py:
compute_stress_intensity_score (0.55/0.45 weights, clip 0-1),
compute_connectedness_amplifier (1 + 0.55*TCI + 0.25*velocity, clip 1-1.8),
compute_constraint_intensity (stress * amplifier, clip 0-1.5).

Sized narrow and tall (8.5 x 12.5in) with large fonts specifically so it
stays legible after LaTeX shrinks it to A4 \\textwidth -- the original wide
14x11in / small-font version was unreadable once scaled down to print
width.

Run from the repository root:
    python 06_Stress_To_Constraint_Mapping/03_plot_stress_to_constraint_architecture.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = REPO_ROOT / "02_figures" / "35_stress_to_constraint_architecture.png"

INPUT_COLOR = "#3B6FA0"
PRESSURE_COLOR = "#8A2E2E"
CHANNEL_COLOR = "#2E5C3E"
HETERO_COLOR = "#5B3A8E"
CALLOUT_COLOR = "#B0B0B0"


def box(ax, xy, w, h, text, facecolor, textcolor="white", fontsize=11, linestyle="solid", alpha=1.0, weight="normal"):
    x, y = xy
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        linewidth=1.3, edgecolor="black", facecolor=facecolor,
        linestyle=linestyle, alpha=alpha, zorder=3,
    )
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=textcolor,
             zorder=4, linespacing=1.35, fontweight=weight)


def arrow(ax, start, end, color="#555555", lw=1.5, ls="solid"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15,
                                  color=color, linewidth=lw, linestyle=ls, zorder=2))


def main() -> None:
    fig, ax = plt.subplots(figsize=(8.7, 14.2))
    ax.set_xlim(0, 8.7)
    ax.set_ylim(-4.5, 13.6)
    ax.axis("off")

    # one-tick lag banner.
    box(ax, (4.35, 13.0), 8.4, 0.85,
        r"Empirical state at tick $t$" + "\n" + r"$\longrightarrow$ affects the simulation at tick $t+1$",
        "#333333", fontsize=11.5)

    # two inputs, stacked to keep each one wide enough to stay legible.
    q = box(ax, (4.35, 11.55), 8.4, 1.55,
            r"Stress score:  $q^{stress}_t=\mathrm{clip}[0.55\max(\mathrm{FundSI}_t/4,0)+0.45\,p^C_t,\ 0,\,1]$",
            INPUT_COLOR, fontsize=11.5)
    a = box(ax, (4.35, 9.75), 8.4, 1.75,
            r"Connectedness amplifier:  $a^{con}_t=\mathrm{clip}[1+0.55\,\mathrm{TCI}_t/100+0.25\,v_t/2,\ 1,\,1.8]$" + "\n" +
            r"($v_t$ = clipped 5-day TCI-velocity score, $[0,2]$)",
            INPUT_COLOR, fontsize=11)

    psi = box(ax, (4.35, 7.85), 8.4, 1.15,
              r"Combined pressure:  $\psi_t=\mathrm{clip}(q^{stress}_t\cdot a^{con}_t,\ 0,\,1.5)$",
              PRESSURE_COLOR, fontsize=13)
    arrow(ax, (4.35, 10.775), (4.35, 10.625))
    arrow(ax, (4.35, 8.875), (4.35, 8.425))

    # ten monotone response channels, wrapped across three shorter lines.
    box(ax, (4.35, 5.9), 8.4, 1.85,
        "Monotone, bounded response functions:\n"
        "funding costs · collateral haircuts · leverage limits\n"
        "margin requirements · market depth · cash-buffer requirements\n"
        "rollover conditions · lending capacity · hoarding · forced-sale pressure",
        CHANNEL_COLOR, fontsize=10.8)
    arrow(ax, (4.35, 7.275), (4.35, 6.825))

    # heterogeneity layer.
    box(ax, (4.35, 4.1), 8.4, 1.35,
        "× agent-class and asset-class multipliers\n"
        "preserve heterogeneous funding, hoarding, leverage,\n"
        "cash-buffer, haircut, margin and liquidation responses",
        HETERO_COLOR, fontsize=10.8)
    arrow(ax, (4.35, 4.975), (4.35, 4.775))
    ax.text(4.35, 3.15, "System-wide pressure does not make every institution behave identically",
            ha="center", va="top", fontsize=10, style="italic", color="#333333")

    # three callouts, stacked (one per row) instead of side-by-side so each
    # stays wide enough to read after shrinking.
    c_y = [1.85, 0.15, -1.45]
    callouts = [
        ("Lending capacity (channel-level, not just its cross-sectional mean)\n"
         "affects: bilateral rollover · max active exposure per lender ·\n"
         "new/replacement secured lending · post-resolution recovery"),
        ("Liquidity-hoarding pressure multiplies each agent's own\n"
         "endogenous response (does not impose a shared level)"),
        ("Forced-sale pressure reallocates sale demand; does not itself\n"
         "create a sale absent an agent-level need or constraint breach"),
    ]
    arrow(ax, (4.35, 3.425), (4.35, 2.375), color="#777777")
    for y, text in zip(c_y, callouts):
        box(ax, (4.35, y), 8.4, 1.3, text, CALLOUT_COLOR, textcolor="black", fontsize=10)
    for y0, y1 in zip(c_y[:-1], c_y[1:]):
        arrow(ax, (4.35, y0 - 0.65), (4.35, y1 + 0.65), color="#777777")

    # footer.
    footer_y = -3.35
    footer_half_h = 0.775
    box(ax, (4.35, footer_y), 8.4, 2 * footer_half_h,
        "These response coefficients are reduced-form mappings: a transparent,\n"
        "bounded transmission mechanism, not individually identified causal\n"
        "elasticities. Assessed via calibration, sensitivity analysis,\n"
        "invariant checks and event validation.",
        "#333333", fontsize=10.3)
    arrow(ax, (4.35, c_y[-1] - 0.65), (4.35, footer_y + footer_half_h), color="#777777")

    ax.set_title("Stress-to-constraint mapping", fontsize=15, pad=10)

    fig.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Generated PNG: {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
