import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

N_AGENTS = 6
BASELINE_RISK_APPETITE = 1.0
REVERSION_SPEED = 0.25
SENTIMENT_SENSITIVITY = 0.35
AGENT_BASE_DEMAND = 5.0
PRICE_IMPACT = 0.015
SEED = 7


def load_sentiment_series(csv_path: Path) -> tuple[list[str], np.ndarray]:
    with Path(csv_path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    dates = [row["date"] for row in rows]
    scores = np.array([float(row["stress_score"]) for row in rows])
    return dates, scores


def run_simulation(stress_scores: np.ndarray, starting_price: float, rng: np.random.Generator) -> np.ndarray:
    n_ticks = len(stress_scores)
    idiosyncratic_sensitivity = rng.uniform(0.7, 1.3, size=N_AGENTS)
    risk_appetite = np.full(N_AGENTS, BASELINE_RISK_APPETITE)
    price = np.empty(n_ticks + 1)
    price[0] = starting_price

    for t in range(n_ticks):
        risk_appetite = risk_appetite + REVERSION_SPEED * (BASELINE_RISK_APPETITE - risk_appetite)
        risk_appetite = risk_appetite - SENTIMENT_SENSITIVITY * stress_scores[t] * idiosyncratic_sensitivity
        risk_appetite = np.clip(risk_appetite, 0.0, 2.0)

        agent_demand = (risk_appetite - BASELINE_RISK_APPETITE) * AGENT_BASE_DEMAND
        aggregate_excess_demand = agent_demand.sum() / N_AGENTS
        price[t + 1] = price[t] * (1.0 + PRICE_IMPACT * aggregate_excess_demand)

    return price


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-name", required=True, help="Human-readable label, e.g. 'GFC (2008-2009)'")
    parser.add_argument("--sentiment-csv", required=True, type=Path)
    parser.add_argument("--output-figure", required=True, type=Path)
    parser.add_argument("--output-summary", required=True, type=Path)
    parser.add_argument("--starting-price", type=float, default=100.0)
    args = parser.parse_args()

    dates, llm_stress_scores = load_sentiment_series(args.sentiment_csv)
    flat_stress_scores = np.zeros_like(llm_stress_scores)

    rng_on = np.random.default_rng(SEED)
    rng_off = np.random.default_rng(SEED)
    price_sentiment_on = run_simulation(llm_stress_scores, args.starting_price, rng_on)
    price_sentiment_off = run_simulation(flat_stress_scores, args.starting_price, rng_off)

    fig, (ax_price, ax_sentiment) = plt.subplots(
        2, 1, figsize=(10, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )

    tick_labels = ["start"] + dates
    ax_price.plot(range(len(price_sentiment_on)), price_sentiment_on, marker="o", label="Sentiment channel ON (LLM-scored real events)")
    ax_price.plot(range(len(price_sentiment_off)), price_sentiment_off, marker="o", linestyle="--", label="Sentiment channel OFF (flat, ablated)")
    ax_price.set_ylabel("Synthetic asset price")
    ax_price.set_title(f"Toy sentiment-augmented simulation: {args.event_name}")
    ax_price.legend()
    ax_price.grid(alpha=0.3)

    bar_colors = ["firebrick" if s >= 0 else "seagreen" for s in llm_stress_scores]
    ax_sentiment.bar(range(1, len(llm_stress_scores) + 1), llm_stress_scores, color=bar_colors)
    ax_sentiment.axhline(0.0, color="black", linewidth=0.8)
    ax_sentiment.set_ylabel("LLM stress score")
    ax_sentiment.set_ylim(-1.05, 1.05)
    ax_sentiment.set_xticks(range(len(tick_labels)))
    ax_sentiment.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=8)
    ax_sentiment.grid(alpha=0.3)

    fig.tight_layout()
    args.output_figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_figure, dpi=150)
    plt.close(fig)

    final_on = float(price_sentiment_on[-1])
    final_off = float(price_sentiment_off[-1])
    peak_drawdown_on = float((price_sentiment_on.min() - args.starting_price) / args.starting_price * 100)
    peak_drawdown_off = float((price_sentiment_off.min() - args.starting_price) / args.starting_price * 100)

    summary_lines = [
        f"Event: {args.event_name}",
        f"Ticks: {len(llm_stress_scores)}  Starting price: {args.starting_price:.2f}",
        f"Final price, sentiment ON:  {final_on:.4f}",
        f"Final price, sentiment OFF: {final_off:.4f}",
        f"Difference attributable to the sentiment channel: {final_off - final_on:+.4f} price units",
        f"Peak drawdown, sentiment ON:  {peak_drawdown_on:+.4f}%",
        f"Peak drawdown, sentiment OFF: {peak_drawdown_off:+.4f}%",
        f"Mean |stress score|: {np.abs(llm_stress_scores).mean():.4f}",
        f"Max stress score: {llm_stress_scores.max():+.4f} on {dates[int(llm_stress_scores.argmax())]}",
        f"Min stress score: {llm_stress_scores.min():+.4f} on {dates[int(llm_stress_scores.argmin())]}",
    ]
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print(f"Wrote {args.output_figure}")
    print(f"Wrote {args.output_summary}")
    for line in summary_lines:
        print(f"  {line}")


if __name__ == "__main__":
    main()
