"""Plots the sentiment-scoring reliability summary reported in the Results
chapter: the GFC corpus's hand-audited sign-correctness breakdown, alongside
the three external corpora shown as not independently audited to the same
standard (used only for the cross-event transfer check).

Loads output/sentiment_audit_results.json rather than hardcoding numbers --
see that file's "_provenance" field for exactly what is and isn't a script
output here (the audit itself was a manual review, not computed).

Run from the repository root:
    python 08_llm_sentiment_extension/plot_sentiment_audit_summary.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = Path(__file__).resolve().parent / "output" / "sentiment_audit_results.json"
OUTPUT_PATH = REPO_ROOT / "02_figures" / "28_sentiment_audit_summary.png"

CORRECT_COLOR = "#3B7A3B"
DEBATABLE_COLOR = "#D9A441"
WRONG_COLOR = "#B0413E"
UNAUDITED_COLOR = "#B0B0B0"


def main() -> None:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    gfc = data["gfc_audit"]
    external = data["external_corpora_not_independently_audited"]

    rows = [f"GFC ({gfc['total_events']} events, hand-audited)"]
    rows += [f"{e['label']} ({e['total_events']} events, not audited)" for e in external]

    fig, ax = plt.subplots(figsize=(10, 3.2))
    y = range(len(rows))[::-1]

    gfc_y = list(y)[0]
    left = 0
    for cat in gfc["categories"]:
        color = {"Clearly correct sign": CORRECT_COLOR,
                 "Debatable": DEBATABLE_COLOR,
                 "Wrong sign": WRONG_COLOR}[cat["label"]]
        ax.barh(gfc_y, cat["count"], left=left, color=color, edgecolor="black", linewidth=0.6,
                label=f"{cat['label']} ({cat['pct']}%)")
        if cat["count"] >= 5:
            ax.text(left + cat["count"] / 2, gfc_y, str(cat["count"]),
                     ha="center", va="center", fontsize=9, color="white")
        left += cat["count"]

    for i, e in enumerate(external):
        row_y = list(y)[i + 1]
        ax.barh(row_y, e["total_events"], color=UNAUDITED_COLOR, edgecolor="black", linewidth=0.6,
                 label="Not independently audited" if i == 0 else None)
        ax.text(e["total_events"] / 2, row_y, str(e["total_events"]),
                 ha="center", va="center", fontsize=9, color="black")

    ax.set_yticks(list(y))
    ax.set_yticklabels(rows, fontsize=9.5)
    ax.set_xlabel("Number of dated news events in corpus")
    ax.set_title("Sentiment corpus audit status: GFC hand-audited sign-correctness vs. external corpora")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.9)

    fig.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Generated PNG: {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
