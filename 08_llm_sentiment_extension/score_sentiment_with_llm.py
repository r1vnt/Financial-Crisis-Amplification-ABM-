import argparse
import os
import sys
import time
from pathlib import Path

import anthropic

from sentiment_common import (
    SYSTEM_PROMPT,
    clamp_stress_score,
    extract_json_object,
    load_events,
    write_scored_events,
)

MODEL = "claude-haiku-4-5-20251001"


def score_event(client: anthropic.Anthropic, event_summary: str) -> dict:
    response = client.messages.create(
        model=MODEL,
        max_tokens=300,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": event_summary}],
    )
    return extract_json_object(response.content[0].text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print(
            "ANTHROPIC_API_KEY is not set in this process's environment. "
            "Set it as a persistent user environment variable and open a "
            "new shell before running this script.",
            file=sys.stderr,
        )
        sys.exit(1)

    client = anthropic.Anthropic()
    rows = load_events(args.input)

    scored_rows = []
    for row in rows:
        print(f"Scoring {row['date']} ({args.input.stem})...", flush=True)
        result = score_event(client, row["event_summary"])
        scored_rows.append({
            "date": row["date"],
            "tick": row["tick"],
            "event_summary": row["event_summary"],
            "stress_score": clamp_stress_score(result["stress_score"]),
            "rationale": result.get("rationale", ""),
            "model": f"api:{MODEL}",
        })
        time.sleep(0.4)

    write_scored_events(args.output, scored_rows)
    print(f"\nWrote {len(scored_rows)} scored events to {args.output}")
    for row in scored_rows:
        print(f"  {row['date']}  stress_score={row['stress_score']:+.2f}  {row['rationale']}")


if __name__ == "__main__":
    main()
