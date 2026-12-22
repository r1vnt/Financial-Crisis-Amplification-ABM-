import csv
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
INPUT_CSV = HERE / "events" / "gfc_extended" / "gfc_master_2006_2011_sentiment.csv"
OUTPUT_CSV = HERE / "output" / "gfc_ai_sentiment_daily.csv"

WINDOW_START = "2006-01-03"
WINDOW_END = "2011-12-30"
DECAY_HALF_LIFE_DAYS = 10.0


def main() -> None:
    with INPUT_CSV.open(newline="", encoding="utf-8") as handle:
        raw_events = {row["date"]: float(row["stress_score"]) for row in csv.DictReader(handle)}

    # a handful of sourced event dates fall on a weekend (news breaks any
    # day; markets do not trade). shift those to the next business day
    # rather than silently dropping them from the interpolated signal.
    events: dict[str, float] = {}
    for date_str, score in raw_events.items():
        timestamp = pd.Timestamp(date_str)
        if timestamp.dayofweek >= 5:
            timestamp = timestamp + pd.offsets.BDay(1)
        events[timestamp.strftime("%Y-%m-%d")] = score

    business_days = pd.bdate_range(start=WINDOW_START, end=WINDOW_END)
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

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["date", "sentiment_score"])
        writer.writeheader()
        writer.writerows(rows)

    matched = sum(1 for r in rows if r["date"] in events)
    print(f"Wrote {len(rows)} daily rows to {OUTPUT_CSV}")
    print(f"{matched} of {len(events)} sourced events landed on a business day in range")
    nonzero = [r for r in rows if abs(r["sentiment_score"]) > 1e-6]
    print(f"{len(nonzero)} of {len(rows)} days have a non-negligible signal ({len(nonzero)/len(rows)*100:.1f}%)")


if __name__ == "__main__":
    main()
