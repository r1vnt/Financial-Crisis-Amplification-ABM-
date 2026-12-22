"""Generalisation of build_daily_gfc_sentiment.py's attack-fast/decay-slow
interpolation for the three newly-sourced event corpora (Euro-area,
repo_2019, COVID), producing the daily CSVs registered in runner.py's
AI_SENTIMENT_EVENT_REGISTRY."""
import csv
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DECAY_HALF_LIFE_DAYS = 10.0

# (input scored-events csv, output daily csv, window_start, window_end) --
# windows match each event's own compiled tensor's full date range exactly,
# same as runner.ai_sentiment_event_registry.
JOBS = [
    (
        HERE / "events" / "euro_area_extended" / "euro_area_master_2010_2013_sentiment.csv",
        HERE / "output" / "euro_area_ai_sentiment_daily.csv",
        "2010-01-04", "2013-07-26",
    ),
    (
        HERE / "events" / "repo_2019_extended" / "repo_2019_master_2019_sentiment.csv",
        HERE / "output" / "repo_2019_ai_sentiment_daily.csv",
        "2019-06-03", "2019-12-31",
    ),
    (
        HERE / "events" / "covid_extended" / "covid_master_2019_2021_sentiment.csv",
        HERE / "output" / "covid_ai_sentiment_daily.csv",
        "2019-10-14", "2021-12-31",
    ),
]


def build_one(input_csv: Path, output_csv: Path, window_start: str, window_end: str) -> None:
    with input_csv.open(newline="", encoding="utf-8") as handle:
        raw_events = {row["date"]: float(row["stress_score"]) for row in csv.DictReader(handle)}

    events: dict[str, float] = {}
    for date_str, score in raw_events.items():
        timestamp = pd.Timestamp(date_str)
        if timestamp.dayofweek >= 5:
            timestamp = timestamp + pd.offsets.BDay(1)
        events[timestamp.strftime("%Y-%m-%d")] = score

    business_days = pd.bdate_range(start=window_start, end=window_end)
    decay_rate = 0.5 ** (1.0 / DECAY_HALF_LIFE_DAYS)

    level = 0.0
    rows = []
    for day in business_days:
        date_str = day.strftime("%Y-%m-%d")
        if date_str in events:
            level = events[date_str]
        else:
            level *= decay_rate
        rows.append({"date": date_str, "sentiment_score": round(level, 6)})

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["date", "sentiment_score"])
        writer.writeheader()
        writer.writerows(rows)

    matched = sum(1 for r in rows if r["date"] in events)
    print(f"Wrote {len(rows)} daily rows to {output_csv}")
    print(f"{matched} of {len(events)} sourced events landed on a business day in range")
    nonzero = [r for r in rows if abs(r["sentiment_score"]) > 1e-6]
    print(f"{len(nonzero)} of {len(rows)} days have a non-negligible signal ({len(nonzero)/len(rows)*100:.1f}%)")


def main() -> None:
    for input_csv, output_csv, window_start, window_end in JOBS:
        print(f"\n=== {input_csv.stem} ===")
        build_one(input_csv, output_csv, window_start, window_end)


if __name__ == "__main__":
    main()
