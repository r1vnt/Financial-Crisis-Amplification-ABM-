import csv
import json
import re
from pathlib import Path

SYSTEM_PROMPT = (
    "You are an experienced financial-markets analyst scoring historical "
    "news event summaries for their likely effect on short-term investor "
    "risk appetite at the time they broke.\n\n"
    "First reason step by step in one or two short sentences: identify "
    "whether the event is primarily bad news (losses, defaults, crashes, "
    "panic, forced selling), primarily good news (rescues, rate cuts, "
    "rallies, resolution, reassurance), or genuinely mixed, and how severe "
    "or mild it is relative to an ordinary trading day.\n\n"
    "Then, on a new line, output strict JSON and nothing else, in the form "
    '{"stress_score": <float>, "rationale": "<one sentence>"}.\n\n'
    "stress_score must be a float between -1.0 and 1.0 using the FULL "
    "range, not just the endpoints:\n"
    "  -1.0 = major reassuring/calming event (e.g. a huge rescue or rally)\n"
    "  -0.5 = mildly reassuring\n"
    "   0.0 = neutral or genuinely mixed\n"
    "  +0.5 = mildly stressful\n"
    "  +1.0 = major panic-inducing event (e.g. a historic crash or default)\n\n"
    "Use intermediate values such as 0.3, 0.6 or -0.4 whenever the event is "
    "not the most extreme possible case. Reserve +1.0 and -1.0 for the "
    "single most severe events only. A large single-day stock market "
    "decline confirming a bear market is a STRESSFUL event and must score "
    "positive; a rescue package, rate cut or market rally is CALMING and "
    "must score negative."
)

CSV_FIELDNAMES = ["date", "tick", "event_summary", "stress_score", "rationale", "model"]


def load_events(csv_path: Path) -> list[dict]:
    with Path(csv_path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_scored_events(csv_path: Path, rows: list[dict]) -> None:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


_LEADING_PLUS_SIGN = re.compile(r"([:\s])\+(\d)")


def _strip_invalid_leading_plus(text: str) -> str:
    """JSON numbers may not have a leading '+' (only '-' is valid), but the
    model sometimes writes {"stress_score": +0.8, ...} echoing the prompt's
    own human-readable "+0.5 = mildly stressful" scale examples. That is
    invalid JSON and json.loads correctly rejects it; strip the stray '+'
    rather than silently losing the event to a parse failure."""
    return _LEADING_PLUS_SIGN.sub(r"\1\2", text)


def extract_json_object(raw_text: str) -> dict:
    """Parse a {...} JSON object out of model output, tolerating markdown
    code fences, a stray '+' before a positive number, or minor surrounding
    text that some models add despite being instructed to return JSON
    only."""
    text = _strip_invalid_leading_plus(raw_text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError as error:
            raise ValueError(f"Could not parse JSON from model output: {raw_text!r}") from error
    raise ValueError(f"No JSON object found in model output: {raw_text!r}")


def clamp_stress_score(value: float) -> float:
    return max(-1.0, min(1.0, float(value)))
