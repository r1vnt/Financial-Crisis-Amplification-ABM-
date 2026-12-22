"""Plots the Cross-Event Transfer Check reported in the Results chapter
(Table 28): the GFC-fixed sentiment sensitivity (0.40) applied unmodified to
each external event's own real sentiment series, and the live-mechanism
verification evidence that rules out this being a silent wiring bug.

Loads output/sentiment_calibration_results.json (the same file behind the
viva-demo loader script) rather than hardcoding numbers -- see that file's
"_provenance" field.

Run from the repository root:
    python 08_llm_sentiment_extension/plot_cross_event_transfer.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = Path(__file__).resolve().parent / "output" / "sentiment_calibration_results.json"
OUTPUT_PATH = REPO_ROOT / "02_figures" / "29_cross_event_transfer.png"

BASELINE_COLOR = "#3B6FA0"
APPLIED_COLOR = "#B0413E"

EVENT_LABELS = {
    "euro_area": "Euro-area stress",
    "repo_2019": "September 2019 repo",
    "covid": "COVID-19",
}


def main() -> None:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    transfer = data["cross_event_transfer_pct_change_under_sensitivity_0.40"]
    verification = data["live_mechanism_verification"]

    events = [k for k in transfer if k != "note"]
    labels = [EVENT_LABELS[e] for e in events]
    baseline = [transfer[e]["sensitivity_0.00"] for e in events]
    applied = [transfer[e]["sensitivity_0.40"] for e in events]
    change = [transfer[e]["change_pp"] for e in events]

    fig, (ax_bar, ax_verify) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})

    x = np.arange(len(events))
    width = 0.35
    ax_bar.bar(x - width / 2, baseline, width, label=r"$\alpha_{sent}=0.00$ (baseline)", color=BASELINE_COLOR)
    ax_bar.bar(x + width / 2, applied, width, label=r"$\alpha_{sent}=0.40$ (own real sentiment)", color=APPLIED_COLOR)
    for i in range(len(events)):
        ax_bar.annotate(f"{baseline[i]:.2f}%", (x[i] - width / 2, baseline[i]), ha="center", va="bottom", fontsize=8)
        ax_bar.annotate(f"{applied[i]:.2f}%", (x[i] + width / 2, applied[i]), ha="center", va="bottom", fontsize=8)
        top = max(baseline[i], applied[i])
        ax_bar.annotate(f"{change[i]:+.2f}pp", (x[i], top + 3), ha="center", va="bottom",
                         fontsize=9, fontweight="bold", color="black")
    ax_bar.set_ylabel("Mean magnitude-fit score")
    ax_bar.set_title("Cross-event transfer: GFC-fixed sensitivity on each event's own sentiment")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, fontsize=9)
    ax_bar.set_ylim(0, max(baseline + applied) * 1.25)
    ax_bar.legend(fontsize=8.5, loc="upper right")
    ax_bar.spines[["top", "right"]].set_visible(False)

    # verification panel: log-scale comparison of the genuine tick-level
    # effect size against the gpu floating-point noise floor, showing the
    # null transfer result is a real property of the mechanism, not silent
    # zero-effect noise.
    noise_floor = verification["gpu_float_noise_floor_relative"]
    diff_low, diff_high = verification["raw_diagnostic_relative_difference_range"]
    bars_y = ["GPU float\nnoise floor", "Sentiment mechanism\nraw effect (range)"]
    bar_low = [noise_floor, diff_low]
    bar_high = [noise_floor, diff_high]
    y_pos = np.arange(len(bars_y))
    ax_verify.barh(y_pos[0], bar_low[0], color="#888888", height=0.5)
    ax_verify.barh(y_pos[1], diff_high - diff_low, left=diff_low, color="#2E5C3E", height=0.5)
    ax_verify.set_xscale("log")
    ax_verify.set_yticks(y_pos)
    ax_verify.set_yticklabels(bars_y, fontsize=9)
    ax_verify.set_xlabel("Relative difference (log scale)")
    ax_verify.set_title("Mechanism verified live at tick level")
    ax_verify.annotate(f"~{noise_floor:.0e}", (noise_floor, y_pos[0]), xytext=(5, 0),
                        textcoords="offset points", va="center", fontsize=8)
    ax_verify.annotate(f"{diff_low:.0e}–{diff_high:.0e}", (diff_high, y_pos[1]), xytext=(5, 0),
                        textcoords="offset points", va="center", fontsize=8)
    ax_verify.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Sentiment extension: cross-event transfer is a verified null result, not a silent bug", fontsize=11.5)
    fig.tight_layout()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Generated PNG: {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
