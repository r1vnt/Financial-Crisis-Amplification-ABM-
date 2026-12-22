import argparse
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from sentiment_common import (SYSTEM_PROMPT, clamp_stress_score, extract_json_object, load_events, write_scored_events,)

DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"


def load_model(model_name: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {model_name} on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="cuda" if device == "cuda" else None,
        low_cpu_mem_usage=True,
    )
    model.eval()
    return tokenizer, model, device


def score_event(tokenizer, model, device, event_summary: str) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": event_summary},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=250,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = output_ids[0][inputs["input_ids"].shape[1]:]
    raw_text = tokenizer.decode(generated, skip_special_tokens=True)
    return extract_json_object(raw_text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    tokenizer, model, device = load_model(args.model)
    rows = load_events(args.input)

    scored_rows = []
    for row in rows:
        print(f"Scoring {row['date']} ({args.input.stem})...", flush=True)
        started = time.time()
        try:
            result = score_event(tokenizer, model, device, row["event_summary"])
            stress_score = clamp_stress_score(result["stress_score"])
            rationale = result.get("rationale", "")
        except (ValueError, KeyError) as error:
            print(f"  WARNING: could not parse model output ({error}); scoring as 0.0", flush=True)
            stress_score = 0.0
            rationale = "unparseable local-model output, defaulted to neutral"
        elapsed = time.time() - started
        print(f"  stress_score={stress_score:+.2f} ({elapsed:.1f}s)", flush=True)

        scored_rows.append({
            "date": row["date"],
            "tick": row["tick"],
            "event_summary": row["event_summary"],
            "stress_score": stress_score,
            "rationale": rationale,
            "model": f"local:{args.model}",
        })

    write_scored_events(args.output, scored_rows)
    print(f"\nWrote {len(scored_rows)} scored events to {args.output}")


if __name__ == "__main__":
    main()
