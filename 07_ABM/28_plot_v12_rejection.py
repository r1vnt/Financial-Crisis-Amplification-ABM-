"""Plots the Rejected COVID-Policy Extension section reported in the Results
chapter (Table 24): the held-out validation comparison between the inactive
v11 baseline and the calibrated-but-rejected balance_sheet_v12_covid_policy
candidate, emphasising the funding-rate correlation sign reversal that drove
the rejection.

Loads output/v12_rejection_results.json rather than hardcoding numbers --
see that file's "_provenance" field.

Run from the repository root:
    python 07_ABM/28_plot_v12_rejection.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = Path(__file__).resolve().parent / "output" / "v12_rejection_results.json"
OUTPUT_PATH = REPO_ROOT / "02_figures" / "31_v12_rejection.png"

BASELINE_COLOR = "#3B6FA0"
V12_COLOR = "#B0413E"

CORR_METRICS = [
    ("mean_primary_correlation", "Mean primary\ncorrelation"),
    ("funding_rate_correlation", "Funding-rate\ncorrelation"),
]
PCT_METRICS = [
    ("covid_mean_magnitude_fit_pct", "COVID mean\nmagnitude fit"),
    ("crisis_recall_pct", "Crisis\nrecall"),
    ("crisis_precision_pct", "Crisis\nprecision"),
    ("crisis_f1_pct", "Crisis\nF1"),
]


def main() -> None:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    metrics = data["metrics"]

    fig, (ax_corr, ax_pct) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.4]})

    # correlation panel -- the headline sign-reversal.
    labels = [lbl for _, lbl in CORR_METRICS]
    baseline = [metrics[k]["v11_policy_off"] for k, _ in CORR_METRICS]
    v12 = [metrics[k]["calibrated_v12"] for k, _ in CORR_METRICS]
    x = np.arange(len(CORR_METRICS))
    width = 0.35
    ax_corr.axhline(0, color="black", linewidth=0.8, zorder=1)
    ax_corr.bar(x - width / 2, baseline, width, label="v11 (policy off)", color=BASELINE_COLOR)
    ax_corr.bar(x + width / 2, v12, width, label="Calibrated v12 (rejected)", color=V12_COLOR)
    for i in range(len(CORR_METRICS)):
        ax_corr.annotate(f"{baseline[i]:+.3f}", (x[i] - width / 2, baseline[i]),
                          ha="center", va="bottom" if baseline[i] >= 0 else "top", fontsize=8.5)
        ax_corr.annotate(f"{v12[i]:+.3f}", (x[i] + width / 2, v12[i]),
                          ha="center", va="bottom" if v12[i] >= 0 else "top", fontsize=8.5)
    ax_corr.annotate("sign reversal", xy=(1, metrics["funding_rate_correlation"]["calibrated_v12"]),
                      xytext=(1.15, -0.45), fontsize=9, fontweight="bold", color="#8A2E2E",
                      arrowprops=dict(arrowstyle="->", color="#8A2E2E"))
    ax_corr.set_ylabel("Correlation")
    ax_corr.set_title("Correlation metrics: the reason for rejection")
    ax_corr.set_xticks(x)
    ax_corr.set_xticklabels(labels, fontsize=9)
    ax_corr.set_ylim(-0.3, 0.9)
    ax_corr.legend(fontsize=8.5, loc="upper left")
    ax_corr.spines[["top", "right"]].set_visible(False)

    # percentage-metric panel.
    labels2 = [lbl for _, lbl in PCT_METRICS]
    baseline2 = [metrics[k]["v11_policy_off"] for k, _ in PCT_METRICS]
    v122 = [metrics[k]["calibrated_v12"] for k, _ in PCT_METRICS]
    x2 = np.arange(len(PCT_METRICS))
    ax_pct.bar(x2 - width / 2, baseline2, width, label="v11 (policy off)", color=BASELINE_COLOR)
    ax_pct.bar(x2 + width / 2, v122, width, label="Calibrated v12 (rejected)", color=V12_COLOR)
    for i in range(len(PCT_METRICS)):
        ax_pct.annotate(f"{baseline2[i]:.2f}", (x2[i] - width / 2, baseline2[i]), ha="center", va="bottom", fontsize=8)
        ax_pct.annotate(f"{v122[i]:.2f}", (x2[i] + width / 2, v122[i]), ha="center", va="bottom", fontsize=8)
    ax_pct.set_ylabel("Percent")
    ax_pct.set_title("Magnitude-fit and crisis-classification metrics")
    ax_pct.set_xticks(x2)
    ax_pct.set_xticklabels(labels2, fontsize=9)
    ax_pct.set_ylim(0, 100)
    ax_pct.legend(fontsize=8.5, loc="upper right")
    ax_pct.spines[["top", "right"]].set_visible(False)

    gate = metrics["formal_event_gate"]
    fig.suptitle(
        f"Rejected COVID-policy extension: formal event gate = {gate['v11_policy_off']} "
        f"(v11) / {gate['calibrated_v12']} (v12) -- {data['candidate']['registry_status']}",
        fontsize=11.5,
    )
    fig.tight_layout()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Generated PNG: {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
