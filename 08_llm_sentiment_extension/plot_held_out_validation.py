"""Plots the Held-Out Validation section reported in the Results chapter
(Tables tab:sentiment_holdout and tab:sentiment_per_target): the per-target
magnitude-fit breakdown at sensitivity 0.00 vs 0.40, and the generalisation
check -- held-out NRMSE improvement (17.88%) versus the development-seed
improvement it was searched on (~15.89%), the reverse of the pattern that
led to the v12 rejection.

Loads output/sentiment_calibration_results.json rather than hardcoding
numbers -- see that file's "_provenance" field.

Run from the repository root:
    python 08_llm_sentiment_extension/plot_held_out_validation.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = Path(__file__).resolve().parent / "output" / "sentiment_calibration_results.json"
OUTPUT_PATH = REPO_ROOT / "02_figures" / "30_held_out_validation.png"

BASELINE_COLOR = "#3B6FA0"
APPLIED_COLOR = "#B0413E"
DEV_COLOR = "#B0B0B0"
HOLDOUT_COLOR = "#3B7A3B"

TARGET_LABELS = {
    "leverage_contraction": "Leverage\ncontraction",
    "equity_depletion": "Equity\ndepletion",
    "aggregate_asset_contraction": "Aggregate-asset\ncontraction",
    "secured_financing_contraction": "Secured-financing\ncontraction",
}
# fixed order matching table tab:sentiment_per_target (largest improvement first).
TARGET_ORDER = [
    "leverage_contraction", "equity_depletion",
    "aggregate_asset_contraction", "secured_financing_contraction",
]


def main() -> None:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    per_target = data["held_out_per_target_magnitude_fit_pct"]
    dev_grid = {row["sensitivity"]: row["nrmse"] for row in data["dev_grid"]}
    held_out = data["held_out_validation"]

    dev_improvement_pct = 100.0 * (dev_grid[0.0] - dev_grid[0.4]) / dev_grid[0.0]
    held_out_improvement_pct = held_out["held_out_nrmse_improvement_pct"]

    fig, (ax_target, ax_gen) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})

    labels = [TARGET_LABELS[t] for t in TARGET_ORDER]
    baseline = [per_target[t]["sensitivity_0.00"] for t in TARGET_ORDER]
    applied = [per_target[t]["sensitivity_0.40"] for t in TARGET_ORDER]
    change = [per_target[t]["change_pp"] for t in TARGET_ORDER]

    x = np.arange(len(TARGET_ORDER))
    width = 0.35
    ax_target.bar(x - width / 2, baseline, width, label=r"$\alpha_{sent}=0.00$ (v11 baseline)", color=BASELINE_COLOR)
    ax_target.bar(x + width / 2, applied, width, label=r"$\alpha_{sent}=0.40$ (accepted)", color=APPLIED_COLOR)
    for i in range(len(TARGET_ORDER)):
        top = max(baseline[i], applied[i])
        sign_color = "#2E5C3E" if change[i] >= 0 else "#8A2E2E"
        ax_target.annotate(f"{change[i]:+.2f}pp", (x[i], top + 2), ha="center", va="bottom",
                            fontsize=9, fontweight="bold", color=sign_color)
    ax_target.set_ylabel("Held-out magnitude fit")
    ax_target.set_title("Per-target breakdown (16 disjoint validation seeds)")
    ax_target.set_xticks(x)
    ax_target.set_xticklabels(labels, fontsize=8.5)
    ax_target.set_ylim(0, 105)
    ax_target.legend(fontsize=8.5, loc="upper left")
    ax_target.spines[["top", "right"]].set_visible(False)

    gen_labels = ["Development seeds\n(4 seeds, searched on)", "Held-out seeds\n(16 disjoint seeds)"]
    gen_values = [dev_improvement_pct, held_out_improvement_pct]
    gen_colors = [DEV_COLOR, HOLDOUT_COLOR]
    bars = ax_gen.bar(gen_labels, gen_values, color=gen_colors, width=0.55)
    for bar, val in zip(bars, gen_values):
        ax_gen.annotate(f"+{val:.2f}%", (bar.get_x() + bar.get_width() / 2, val), xytext=(0, 4),
                         textcoords="offset points", ha="center", fontsize=10, fontweight="bold")
    ax_gen.set_ylabel("NRMSE improvement over baseline")
    ax_gen.set_title("Generalised, not overfit")
    ax_gen.set_ylim(0, max(gen_values) * 1.3)
    ax_gen.spines[["top", "right"]].set_visible(False)

    fig.suptitle(r"Held-out validation of $\alpha_{sent}=0.40$: larger improvement on unseen seeds than on the search itself",
                 fontsize=11.5)
    fig.tight_layout()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Generated PNG: {OUTPUT_PATH.resolve()}")
    print(f"Dev-grid improvement: {dev_improvement_pct:.2f}% | Held-out improvement: {held_out_improvement_pct:.2f}%")


if __name__ == "__main__":
    main()
