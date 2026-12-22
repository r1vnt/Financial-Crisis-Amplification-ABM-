"""Score the Euro-area/repo_2019/COVID extended event corpora with the local
LLM in one process (loads the model once, unlike calling
score_sentiment_with_local_llm.py three times separately)."""
from pathlib import Path

from score_sentiment_with_local_llm import DEFAULT_MODEL, load_model, score_event
from sentiment_common import clamp_stress_score, load_events, write_scored_events

HERE = Path(__file__).resolve().parent
LOCAL_MODEL_PATH = HERE / "local_models" / "Qwen2.5-3B-Instruct"

JOBS = [
    (HERE / "events" / "euro_area_extended" / "euro_area_master_2010_2013.csv",
     HERE / "events" / "euro_area_extended" / "euro_area_master_2010_2013_sentiment.csv"),
    (HERE / "events" / "repo_2019_extended" / "repo_2019_master_2019.csv",
     HERE / "events" / "repo_2019_extended" / "repo_2019_master_2019_sentiment.csv"),
    (HERE / "events" / "covid_extended" / "covid_master_2019_2021.csv",
     HERE / "events" / "covid_extended" / "covid_master_2019_2021_sentiment.csv"),
]


def main() -> None:
    model_name = str(LOCAL_MODEL_PATH) if LOCAL_MODEL_PATH.exists() else DEFAULT_MODEL
    tokenizer, model, device = load_model(model_name)

    for input_path, output_path in JOBS:
        rows = load_events(input_path)
        print(f"\n=== Scoring {input_path.name} ({len(rows)} events) ===", flush=True)
        scored_rows = []
        for row in rows:
            print(f"Scoring {row['date']}...", flush=True)
            try:
                result = score_event(tokenizer, model, device, row["event_summary"])
                stress_score = clamp_stress_score(result["stress_score"])
                rationale = result.get("rationale", "")
            except (ValueError, KeyError) as error:
                print(f"  WARNING: could not parse model output ({error}); scoring as 0.0", flush=True)
                stress_score = 0.0
                rationale = "unparseable local-model output, defaulted to neutral"
            print(f"  stress_score={stress_score:+.2f}", flush=True)
            scored_rows.append({
                "date": row["date"],
                "tick": row["tick"],
                "event_summary": row["event_summary"],
                "stress_score": stress_score,
                "rationale": rationale,
                "model": f"local:{model_name}",
            })
        write_scored_events(output_path, scored_rows)
        print(f"Wrote {len(scored_rows)} scored events to {output_path}")

    print("\nAll done.")


if __name__ == "__main__":
    main()
