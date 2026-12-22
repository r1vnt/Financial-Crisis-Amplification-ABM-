"""Plots the connectedness methodology described in the Methodology chapter:
the total connectedness index (TCI) over the full historical sample, with
crisis regime periods shaded, and the specification-sensitivity check
(rolling window, VAR lag order, GFEVD horizon) that shows the index's level
is stable in order of magnitude across all tested specifications.

Reads directly from the real, committed pipeline output:
  - 01_data/funding_stress_index_inputs/26_total_connectedness_index.csv
  - 01_data/funding_stress_index_inputs/35_connectedness_specification_sensitivity.csv

Run from the repository root:
    python 04_connectedness_model_DBY/03_plot_connectedness_summary.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
TCI_PATH = REPO_ROOT / "01_data" / "funding_stress_index_inputs" / "26_total_connectedness_index.csv"
SENSITIVITY_PATH = REPO_ROOT / "01_data" / "funding_stress_index_inputs" / "35_connectedness_specification_sensitivity.csv"
OUTPUT_PATH = REPO_ROOT / "02_figures" / "33_connectedness_summary.png"

TCI_COLOR = "#3B6FA0"
CRISIS_SHADE = "#B0413E"
WINDOW_COLORS = {126: "#B0413E", 252: "#3B7A3B", 504: "#3B6FA0"}


def shade_crisis_periods(ax, df: pd.DataFrame) -> None:
    is_crisis = df["threshold_regime"] == "crisis"
    in_run = False
    start = None
    for date, crisis in zip(df["Dates"], is_crisis):
        if crisis and not in_run:
            start, in_run = date, True
        elif not crisis and in_run:
            ax.axvspan(start, date, color=CRISIS_SHADE, alpha=0.15, linewidth=0)
            in_run = False
    if in_run:
        ax.axvspan(start, df["Dates"].iloc[-1], color=CRISIS_SHADE, alpha=0.15, linewidth=0)


def main() -> None:
    tci = pd.read_csv(TCI_PATH, parse_dates=["Dates"])
    sensitivity = pd.read_csv(SENSITIVITY_PATH)

    fig, (ax_tci, ax_sens) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.7, 1]})

    ax_tci.plot(tci["Dates"], tci["total_connectedness_index"], color=TCI_COLOR, linewidth=0.8)
    shade_crisis_periods(ax_tci, tci)
    ax_tci.axhline(tci["total_connectedness_index"].mean(), color="black", linewidth=0.8, linestyle="--",
                   label=f"Sample mean ({tci['total_connectedness_index'].mean():.1f})")
    ax_tci.set_ylabel("Total connectedness index (0-100)")
    ax_tci.set_title("TCI, full sample, production specification\n(252-day window, VAR(1), 10-step GFEVD)")
    ax_tci.legend(fontsize=8.5, loc="upper right")
    ax_tci.spines[["top", "right"]].set_visible(False)
    handle = plt.Rectangle((0, 0), 1, 1, color=CRISIS_SHADE, alpha=0.15, label="Crisis regime (threshold classifier)")
    ax_tci.legend(handles=[ax_tci.lines[-1], handle], fontsize=8, loc="upper right")

    window_sizes = sorted(sensitivity["window_size"].unique())
    box_data = [sensitivity.loc[sensitivity["window_size"] == w, "mean_total_connectedness"] for w in window_sizes]
    bp = ax_sens.boxplot(box_data, tick_labels=[f"{w}d" for w in window_sizes], patch_artist=True, widths=0.5)
    for patch, w in zip(bp["boxes"], window_sizes):
        patch.set_facecolor(WINDOW_COLORS.get(w, "#888888"))
        patch.set_alpha(0.7)
    ax_sens.set_xlabel("Rolling window size")
    ax_sens.set_ylabel("Mean TCI across (lag, horizon, input-variant) specifications")
    ax_sens.set_title(f"Specification sensitivity\n({len(sensitivity)} (window x lag x horizon x variant) combinations)")
    ax_sens.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Dynamic connectedness: production TCI series and cross-specification stability", fontsize=12)
    fig.tight_layout()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Generated PNG: {OUTPUT_PATH.resolve()}")
    print(f"TCI sample: {tci['Dates'].min().date()} to {tci['Dates'].max().date()}, "
          f"mean={tci['total_connectedness_index'].mean():.2f}, "
          f"range=[{tci['total_connectedness_index'].min():.2f}, {tci['total_connectedness_index'].max():.2f}]")


if __name__ == "__main__":
    main()
