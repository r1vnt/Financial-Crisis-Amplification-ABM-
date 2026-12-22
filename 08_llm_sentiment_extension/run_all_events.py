import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYTHON = str((HERE.parent / ".venv-cuda314" / "Scripts" / "python.exe"))

EVENTS = [{"key": "gfc_2008_2009", "name": "Global Financial Crisis (2008-2009)", "starting_price": 100.0,},
          {"key": "euro_area_2010_2013","name": "Euro-area sovereign funding stress (2010-2013)", "starting_price": 100.0,},
          {"key": "repo_2019", "name": "September 2019 US repo disruption", "starting_price": 100.0,},
          {"key": "covid_2020", "name": "COVID-19 (March 2020 onset)", "starting_price": 100.0,},]


def run(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"Command failed with exit code {result.returncode}: {' '.join(cmd)}", file=sys.stderr)
        sys.exit(result.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["local", "api"], default="local")
    parser.add_argument("--local-model", default=None, help="Override the local model name")
    args = parser.parse_args()

    scorer_script = "score_sentiment_with_local_llm.py" if args.backend == "local" else "score_sentiment_with_llm.py"

    for event in EVENTS:
        events_csv = HERE / "events" / f"{event['key']}.csv"
        sentiment_csv = HERE / "output" / f"{event['key']}_sentiment_{args.backend}.csv"
        figure_path = HERE / "output" / f"{event['key']}_sentiment_on_vs_off.png"
        summary_path = HERE / "output" / f"{event['key']}_summary.txt"

        score_cmd = [PYTHON, str(HERE / scorer_script), "--input", str(events_csv), "--output", str(sentiment_csv)]
        if args.backend == "local" and args.local_model:
            score_cmd += ["--model", args.local_model]
        run(score_cmd)

        run([
            PYTHON, str(HERE / "sentiment_augmented_toy_simulation.py"),
            "--event-name", event["name"],
            "--sentiment-csv", str(sentiment_csv),
            "--output-figure", str(figure_path),
            "--output-summary", str(summary_path),
            "--starting-price", str(event["starting_price"]),
        ])

    print("\nAll four events scored and simulated.")


if __name__ == "__main__":
    main()
