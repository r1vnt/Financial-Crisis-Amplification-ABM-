"""Plots the Stock-Versus-Flow Measurement Test reported in the Results
chapter: NRMSE and correlation for the existing funding-stock proxy versus
the gross rollover-flow diagnostic (runner.rollover_funding's
rolled_repo_value/rolled_interbank_value outputs), across the four observed
transaction-volume/value series it was tested against.

Loads the recorded comparison from output/stock_flow_comparison_results.json
(see that file's "_provenance" field) rather than recomputing live -- the
underlying scoring run depends on the full external-validation pipeline.

Run from the repository root:
    python 07_ABM/27_plot_stock_flow_comparison.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = Path(__file__).resolve().parent / "output" / "stock_flow_comparison_results.json"
OUTPUT_PATH = REPO_ROOT / "02_figures" / "27_stock_flow_comparison.png"

STOCK_COLOR = "#3B6FA0"
FLOW_COLOR = "#B0413E"


def main() -> None:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    comparisons = data["comparisons"]
    labels = [c["label"] for c in comparisons]
    stock_nrmse = [c["stock_nrmse"] for c in comparisons]
    flow_nrmse = [c["flow_nrmse"] for c in comparisons]
    stock_r = [c["stock_r"] for c in comparisons]
    flow_r = [c["flow_r"] for c in comparisons]

    x = np.arange(len(labels))
    width = 0.35

    fig, (ax_nrmse, ax_r) = plt.subplots(1, 2, figsize=(13, 5))

    ax_nrmse.bar(x - width / 2, stock_nrmse, width, label="Stock proxy", color=STOCK_COLOR)
    ax_nrmse.bar(x + width / 2, flow_nrmse, width, label="Gross rollover-flow diagnostic", color=FLOW_COLOR)
    for i in range(len(labels)):
        ax_nrmse.annotate(f"{stock_nrmse[i]:.4f}", (x[i] - width / 2, stock_nrmse[i]),
                           ha="center", va="bottom", fontsize=8)
        ax_nrmse.annotate(f"{flow_nrmse[i]:.4f}", (x[i] + width / 2, flow_nrmse[i]),
                           ha="center", va="bottom", fontsize=8)
    ax_nrmse.set_ylabel("NRMSE (lower = closer magnitude fit)")
    ax_nrmse.set_title("Magnitude fit: stock vs. flow")
    ax_nrmse.set_xticks(x)
    ax_nrmse.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax_nrmse.legend(fontsize=8.5)
    ax_nrmse.spines[["top", "right"]].set_visible(False)

    ax_r.axhline(0, color="black", linewidth=0.8, zorder=1)
    ax_r.bar(x - width / 2, stock_r, width, label="Stock proxy", color=STOCK_COLOR)
    ax_r.bar(x + width / 2, flow_r, width, label="Gross rollover-flow diagnostic", color=FLOW_COLOR)
    for i in range(len(labels)):
        ax_r.annotate(f"{stock_r[i]:+.3f}", (x[i] - width / 2, stock_r[i]),
                       ha="center", va="bottom" if stock_r[i] >= 0 else "top", fontsize=8)
        ax_r.annotate(f"{flow_r[i]:+.3f}", (x[i] + width / 2, flow_r[i]),
                       ha="center", va="bottom" if flow_r[i] >= 0 else "top", fontsize=8)
    ax_r.set_ylabel("Correlation $r$")
    ax_r.set_title("Correlation: stock vs. flow")
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax_r.legend(fontsize=8.5)
    ax_r.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Stock-versus-flow measurement test: existing stock proxy retained", fontsize=12)
    fig.tight_layout()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Generated PNG: {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
