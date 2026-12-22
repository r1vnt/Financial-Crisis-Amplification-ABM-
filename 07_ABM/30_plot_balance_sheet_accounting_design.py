"""Design diagram (not a data plot) for the Agent-Based Balance-Sheet Model
subsection 4.7.1 (Initial Accounting and Bilateral Funding): a T-account
view of the reconciled balance-sheet identity, and a schematic of the
directed, capacity-constrained bilateral repo/interbank network.

Sized narrow and tall, with large fonts, so it stays legible once LaTeX
shrinks it to A4 \\textwidth (see 06_Stress_To_Constraint_Mapping's
architecture figure for why: a wide, small-font figure becomes unreadable
once scaled down to print width).

Run from the repository root:
    python 07_ABM/30_plot_balance_sheet_accounting_design.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = REPO_ROOT / "02_figures" / "36_balance_sheet_accounting_design.png"

ASSET_COLOR = "#3B6FA0"
LIAB_COLOR = "#8A2E2E"
EQUITY_COLOR = "#5B3A8E"
NODE_COLOR = "#2E5C3E"
REPO_COLOR = "#3B6FA0"
IB_COLOR = "#B0413E"


def box(ax, xy, w, h, text, facecolor, textcolor="white", fontsize=11, weight="normal", align="center"):
    x, y = xy
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        linewidth=1.3, edgecolor="black", facecolor=facecolor, zorder=3,
    )
    ax.add_patch(patch)
    ax.text(x, y, text, ha=align, va="center", fontsize=fontsize, color=textcolor,
             zorder=4, linespacing=1.4, fontweight=weight)


def row(ax, x, y, w, label, value_tex, fontsize=10.6):
    ax.text(x - w / 2 + 0.15, y, label, ha="left", va="center", fontsize=fontsize, color="black")
    ax.text(x + w / 2 - 0.15, y, value_tex, ha="right", va="center", fontsize=fontsize, color="black")


def arrow(ax, start, end, color="#444444", lw=1.6, ls="solid", curve=0.0):
    style = f"arc3,rad={curve}" if curve else None
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15,
                                  color=color, linewidth=lw, linestyle=ls, zorder=2,
                                  connectionstyle=style))


def main() -> None:
    fig, ax = plt.subplots(figsize=(8.7, 13.5))
    ax.set_xlim(0, 8.7)
    ax.set_ylim(-4.6, 13.6)
    ax.axis("off")

    ax.set_title("Initial accounting and bilateral funding", fontsize=15, pad=10)

    # ---- t-account: assets column ----
    ax.text(2.2, 12.7, "Assets  $A_{i,t}$", ha="center", va="center", fontsize=13, fontweight="bold", color=ASSET_COLOR)
    asset_frame = FancyBboxPatch((0.2, 6.7), 4.0, 5.75, boxstyle="round,pad=0.02,rounding_size=0.04",
                                  linewidth=1.3, edgecolor=ASSET_COLOR, facecolor="#EAF1F8", zorder=2)
    ax.add_patch(asset_frame)
    asset_rows = [
        ("Cash", r"$C_{i,t}$"),
        ("Posted margin", r"$M_{i,t}$"),
        ("Marked-to-market portfolio", r"$\sum_a q_{i,a,t}P_{a,t}$"),
        ("Reverse-repo lending", r"$RR_{i,t}$"),
        ("Interbank lending", r"$IBL_{i,t}$"),
        ("less: credit-loss reserve", r"$-RCL_{i,t}$"),
    ]
    for k, (label, val) in enumerate(asset_rows):
        row(ax, 2.2, 11.85 - 0.85 * k, 3.8, label, val)

    # ---- t-account: liabilities + equity column ----
    ax.text(6.5, 12.7, "Liabilities  $L_{i,t}$", ha="center", va="center", fontsize=13, fontweight="bold", color=LIAB_COLOR)
    liab_frame = FancyBboxPatch((4.5, 8.1), 4.0, 4.35, boxstyle="round,pad=0.02,rounding_size=0.04",
                                 linewidth=1.3, edgecolor=LIAB_COLOR, facecolor="#F6E7E6", zorder=2)
    ax.add_patch(liab_frame)
    liab_rows = [
        ("Long-term debt", r"$DLT_{i,t}$"),
        ("Repo borrowing", r"$Repo_{i,t}$"),
        ("Interbank borrowing", r"$IB_{i,t}$"),
        ("Wholesale funding", r"$W_{i,t}$"),
        ("Other liabilities", r"$O_{i,t}$"),
    ]
    for k, (label, val) in enumerate(liab_rows):
        row(ax, 6.5, 11.85 - 0.85 * k, 3.8, label, val)

    box(ax, (6.5, 7.35), 4.0, 0.85, r"Equity:  $E_{i,t}=A_{i,t}-L_{i,t}$", EQUITY_COLOR, fontsize=11.5)

    box(ax, (4.35, 6.1), 8.4, 0.85, r"Leverage:  $\lambda_{i,t}=A_{i,t}\,/\,E_{i,t}$", "#333333", fontsize=12.5)

    ax.text(4.35, 5.35,
            "Asset holdings reconcile quantities and prices; repo borrowing reconciles with\n"
            "reverse-repo claims; interbank borrowing reconciles with interbank loan assets.",
            ha="center", va="top", fontsize=9.8, style="italic", color="#333333")

    # ---- bilateral network schematic ----
    ax.text(4.35, 4.05, "Directed bilateral repo / interbank networks", ha="center", va="center",
            fontsize=13, fontweight="bold")

    node_positions = {
        "A": (1.6, 2.7), "B": (4.35, 3.15), "C": (7.1, 2.7),
        "D": (2.9, 1.15), "E": (5.8, 1.15),
    }
    for name, (x, y) in node_positions.items():
        box(ax, (x, y), 1.05, 0.65, name, NODE_COLOR, fontsize=11)

    repo_edges = [("A", "B"), ("B", "C"), ("D", "B"), ("B", "E")]
    ib_edges = [("A", "D"), ("C", "E"), ("D", "E")]
    for u, v in repo_edges:
        x0, y0 = node_positions[u]
        x1, y1 = node_positions[v]
        arrow(ax, (x0, y0), (x1, y1), color=REPO_COLOR, curve=0.12)
    for u, v in ib_edges:
        x0, y0 = node_positions[u]
        x1, y1 = node_positions[v]
        arrow(ax, (x0, y0), (x1, y1), color=IB_COLOR, curve=-0.12)

    legend_y = 0.15
    ax.add_patch(FancyArrowPatch((0.5, legend_y), (1.1, legend_y), arrowstyle="-|>", mutation_scale=13,
                                  color=REPO_COLOR, linewidth=1.8))
    ax.text(1.25, legend_y, "Repo (collateralised, no rehypothecation)", ha="left", va="center", fontsize=9.5)
    ax.add_patch(FancyArrowPatch((0.5, legend_y - 0.55), (1.1, legend_y - 0.55), arrowstyle="-|>", mutation_scale=13,
                                  color=IB_COLOR, linewidth=1.8))
    ax.text(1.25, legend_y - 0.55, "Interbank (unsecured)", ha="left", va="center", fontsize=9.5)

    box(ax, (4.35, -2.0), 8.4, 2.35,
        "No self-links. System funding stocks are allocated exactly,\n"
        "subject to lender capacity. Maturities range from overnight\n"
        "to multi-month tenors, with channel- and maturity-specific\n"
        "baseline rollover behaviour.",
        "#333333", fontsize=10.8)
    arrow(ax, (4.35, legend_y - 0.75), (4.35, -0.825), color="#777777")

    fig.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Generated PNG: {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
