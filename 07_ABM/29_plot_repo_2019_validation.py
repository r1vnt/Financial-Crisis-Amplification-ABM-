"""Plots the September 2019 Repo Disruption external-validation subsection:
magnitude fit across all six repo-2019 series (two primary, four
supporting), and the correlation/peak-timing contrast between the two
primary series that the text discusses directly.

Loads output/repo_2019_validation_results.json, itself read from the real
strictly-post-estimation external validation run -- see that file's
"_provenance" field for exactly which run this is (and which one it is
NOT: restart_45's older, different candidate).

Run from the repository root:
    python 07_ABM/29_plot_repo_2019_validation.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = Path(__file__).resolve().parent / "output" / "repo_2019_validation_results.json"
OUTPUT_PATH = REPO_ROOT / "02_figures" / "32_repo_2019_validation.png"

PRIMARY_COLOR = "#3B6FA0"
SUPPORTING_COLOR = "#8FA9C4"
TIMING_COLOR = "#B0413E"


def main() -> None:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    series = data["series"]
    series_sorted = sorted(series, key=lambda s: s["accuracy_pct"], reverse=True)

    fig, (ax_acc, ax_primary) = plt.subplots(1, 2, figsize=(13.5, 5), gridspec_kw={"width_ratios": [1.5, 1]})

    labels = [s["label"] for s in series_sorted]
    values = [s["accuracy_pct"] for s in series_sorted]
    colors = [PRIMARY_COLOR if s["primary"] else SUPPORTING_COLOR for s in series_sorted]
    y = np.arange(len(series_sorted))[::-1]
    ax_acc.barh(y, values, color=colors, edgecolor="black", linewidth=0.6)
    for yi, v in zip(y, values):
        ax_acc.annotate(f"{v:.2f}%", (v, yi), xytext=(4, 0), textcoords="offset points",
                         va="center", fontsize=8.5)
    ax_acc.set_yticks(y)
    ax_acc.set_yticklabels(labels, fontsize=9)
    ax_acc.set_xlabel("Magnitude-fit score")
    ax_acc.set_xlim(0, 100)
    ax_acc.set_title("Repo-2019: magnitude fit across all six series")
    ax_acc.spines[["top", "right"]].set_visible(False)
    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color=PRIMARY_COLOR, label="Primary (SOFR rate, SOFR volume)"),
        plt.Rectangle((0, 0), 1, 1, color=SUPPORTING_COLOR, label="Supporting series"),
    ]
    ax_acc.legend(handles=legend_handles, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.0, -0.12),
                  ncol=2, frameon=False)

    primary = [s for s in series if s["primary"]]
    p_labels = [s["label"] for s in primary]
    p_corr = [s["correlation"] for s in primary]
    p_timing = [s["peak_timing_error_days"] for s in primary]

    x = np.arange(len(primary))
    ax_corr = ax_primary
    bars = ax_corr.bar(x, p_corr, width=0.5, color=PRIMARY_COLOR)
    for i, v in enumerate(p_corr):
        ax_corr.annotate(f"r={v:.3f}", (x[i], v), xytext=(0, 4), textcoords="offset points",
                          ha="center", fontsize=9, fontweight="bold")
    ax_corr.set_ylabel("Correlation $r$", color=PRIMARY_COLOR)
    ax_corr.set_ylim(0, 0.85)
    ax_corr.set_xticks(x)
    ax_corr.set_xticklabels(p_labels, fontsize=9)
    ax_corr.set_title("Primary series: correlation vs. peak-timing error")
    ax_corr.spines[["top", "right"]].set_visible(False)

    ax_timing = ax_corr.twinx()
    ax_timing.plot(x, p_timing, marker="D", markersize=9, color=TIMING_COLOR, linewidth=1.5, linestyle="--")
    for i, v in enumerate(p_timing):
        ax_timing.annotate(f"{v} day{'s' if v != 1 else ''} late", (x[i], v), xytext=(10, -3),
                            textcoords="offset points", fontsize=9, color=TIMING_COLOR, fontweight="bold")
    ax_timing.set_ylabel("Peak-timing error (calendar days)", color=TIMING_COLOR)
    ax_timing.set_ylim(-5, 30)
    ax_timing.spines["right"].set_color(TIMING_COLOR)
    ax_timing.tick_params(axis="y", colors=TIMING_COLOR)

    fig.suptitle("September 2019 repo disruption: path-level robustness, not a general crisis detector", fontsize=11.5)
    fig.tight_layout()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Generated PNG: {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
