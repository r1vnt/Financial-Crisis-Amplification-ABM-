# LLM sentiment extension (illustrative prototype)

## What this is

A standalone demonstration that a real large-language-model sentiment
signal can be wired into agent behaviour and produce a measurably
different simulated outcome than an identical run with that signal
switched off, run across all four crisis windows used elsewhere in the
dissertation: the 2008-2009 Global Financial Crisis, the 2010-2013
Euro-area sovereign funding stress episode, the September 2019 US repo
disruption, and the March 2020 COVID onset. It was built in response to a
supervisor request to add LLM-driven agent behaviour to the project.

Pipeline, in order:

1. `events/*.csv` -- 45 dated, factually verified event summaries across
   the four crises (12 GFC, 15 Euro-area, 9 repo-2019, 9 COVID), drawn
   from well-documented reporting (Reuters, Bloomberg, CNBC, BBC, the
   Federal Reserve, the ECB, the NY Fed and others), not invented
   headlines. Each row carries a source-confidence note.
2. `score_sentiment_with_local_llm.py` -- scores each event with a
   locally-run, open-weight model (Qwen2.5-3B-Instruct, Apache 2.0),
   loaded from `local_models/` once downloaded, no API key and no network
   access required at scoring time. `score_sentiment_with_llm.py` is a
   drop-in equivalent using the hosted Anthropic API instead, for when an
   API key is available; both share `sentiment_common.py` for the prompt
   and output format so they are interchangeable.
3. `sentiment_augmented_toy_simulation.py` -- a six-agent toy simulation
   per event, in which each agent's risk appetite reverts toward a
   neutral baseline each tick but is pushed by the LLM stress score, which
   then moves a single synthetic asset price through a linear
   price-impact rule. Runs twice per event, once with the real LLM
   sentiment series and once flattened to zero (ablated), and plots both
   paths plus the sentiment series itself.
4. `run_all_events.py` -- orchestrates 2 and 3 across all four events.

## Results (Qwen2.5-3B-Instruct, local backend)

| Event | Ticks | Mean \|stress\| | Sentiment-ON final price | Sentiment-OFF final price | Peak drawdown (ON) |
|---|---|---|---|---|---|
| GFC (2008-2009) | 12 | 0.9333 | 86.8638 | 100.0000 | -20.4325% |
| Euro-area (2010-2013) | 15 | 0.7467 | 107.0362 | 100.0000 | -4.4918% |
| repo-2019 | 9 | 0.5222 | 104.2564 | 100.0000 | -7.8597% |
| COVID (March 2020) | 9 | 0.9778 | 70.7421 | 100.0000 | -29.2579% |

Sign-correctness (does the score's direction match the event's real,
independently-known market impact) was checked by hand against all 45
events, not just spot-checked:

- GFC: 12/12 sign-correct.
- repo-2019: 9/9 sign-correct, and the pattern is coherent -- only the
  initial rate spike (17 September) scores as stressful; every subsequent
  Fed operation and rate cut correctly scores as calming, matching the
  real narrative of a single acute shock followed by an extended
  reassuring policy response.
- COVID: 9/9 sign-correct.
- Euro-area: the clearest and most convincing single result is Mario
  Draghi's 26 July 2012 "whatever it takes" speech, independently
  regarded by the literature review's own sources as the turning point of
  the crisis, scoring as the single strongest calming event of the whole
  window (-1.00). Two calls are genuinely debatable rather than clearly
  right or wrong: the initial Greek bailout (2 May 2010) scores as mildly
  stressful rather than calming, and the March 2013 Cyprus deposit levy
  (the eurozone's first depositor bail-in, which caused real panic at the
  time) scores as calming, likely because the model weighted the
  "bailout agreed" framing over the alarming bail-in mechanism. Recorded
  here rather than hidden.

## Model selection: what did not work, and why

Two smaller/faster configurations were tried first and rejected on
quality grounds rather than convenience:

- Qwen2.5-1.5B-Instruct with a simple, non-reasoning prompt: nearly every
  score saturated at exactly +1.00 or -1.00 with no gradation.
- Qwen2.5-1.5B-Instruct with an improved, chain-of-reasoning prompt (the
  same prompt used for the final results): still got 5 of 9 COVID events
  sign-wrong, including scoring the 12 March 2020 "worst single-day drop
  since Black Monday 1987" as calming.

Qwen2.5-3B-Instruct with the same improved prompt corrected every one of
those sign errors. This is recorded because a smaller local model would
have downloaded and run faster, and it would have been easy to ship the
faster option without checking whether its output was actually right.

## What this is not

This prototype is deliberately kept separate from, and does not modify,
read from, or write to, any file under `03_funding_stress_index/`,
`04_connectedness_model_DBY/`, `05_HMM_regime_detection/`,
`06_Stress_To_Constraint_Mapping/` or `07_ABM/`. It does not touch
`main.py`. Its output is not part of any figure, table or calibration run
reported in the Results, Analysis and Evaluation chapter, and the
calibrated `balance_sheet_v11` benchmark and all reported evaluation
figures are completely unaffected by its existence.

Specifically, it is not:

- **Tensorised or GPU-batched.** The production ABM evaluates thousands of
  candidate-seed replicas per generation via CUDA tensor operations. An
  LLM call per agent, per tick, per replica, per seed at that scale is not
  currently practical, and no attempt is made here to reach that scale.
  Six agents over up to fifteen ticks per event make at most 15 total LLM
  calls per event, once, on a fixed historical event series.
- **Calibrated.** The behavioural-response parameters (reversion speed,
  sentiment sensitivity, price impact) are illustrative constants shared
  across all four events, not fitted to any empirical target the way the
  thirteen `balance_sheet_v11` parameters were fitted to the four GFC
  moments.
- **Validated.** There is no held-out test, no comparison against an
  economic baseline, and no claim that any resulting price path resembles
  the real historical price path in magnitude or timing. The
  demonstration is that the mechanism is wired up, causally active, and
  directionally sensible across four independent historical episodes --
  not that it is quantitatively accurate.

## What would be required to integrate this properly

Following the same standard applied to the `balance_sheet_v12` extension
elsewhere in this project: define the sentiment channel as a new, bounded,
optionally-off parameter in the empirical-conditioning layer (alongside
`FundSI_t`, `p^C_t`, `TCI_t`); source a genuine historical news/sentiment
dataset with an appropriate licence covering the full GFC, Euro-area,
repo-2019 and COVID windows at daily frequency, not 45 hand-picked days;
batch LLM scoring offline as a precomputed, cached signal rather than a
live per-tick call inside the CUDA loop; add the channel to the CMA-ES
search space; and subject the resulting calibrated candidate to the same
disjoint-seed, full-window held-out validation that correctly rejected
`balance_sheet_v12`. None of this was attempted in this illustrative
prototype, given the remaining time before submission.

**This was subsequently attempted for real**, on 2026-08-04/05, as
`balance_sheet_v11_AI` -- a new, additive, tensorised parameter
(`ai_sentiment_sensitivity`) wired directly into `07_ABM/cuda_backend/`
against a genuine 79-event, daily-interpolated GFC sentiment series
(2006-2011, not the 12 hand-picked GFC days used above), calibrated via a
1D grid search and validated on a disjoint 16-seed held-out set exactly as
described here. Unlike `balance_sheet_v12`, it generalised: see
[`BALANCE_SHEET_V11_AI_RESULTS.md`](BALANCE_SHEET_V11_AI_RESULTS.md) for
the full honest write-up, and
`07_ABM/empirical_parameter_registry.csv` (`ai_sentiment_sensitivity` row)
for the parameter-level record.

## Engineering notes

The local model runs from `local_models/Qwen2.5-3B-Instruct/`, downloaded
directly via `curl` with resume, retry and stall-detection flags rather
than through the `huggingface_hub` Python downloader, because the
standard downloader (with or without its optional `hf_xet` fast-transfer
backend) repeatedly stalled indefinitely on this network with no error or
timeout. `curl`'s `--speed-time`/`--speed-limit` flags abort and retry a
connection that stops making progress, which the Python path did not do.
Model loading uses `device_map="cuda"` rather than a manual
`model.from_pretrained(...).to(device)` call, which crashed
non-deterministically partway through weight loading on this machine.

## Running it

```powershell
# from 08_llm_sentiment_extension/
& "..\.venv-cuda314\Scripts\python.exe" run_all_events.py --backend local --local-model "local_models\Qwen2.5-3B-Instruct"

# or, with ANTHROPIC_API_KEY set as a persistent environment variable and a
# fresh shell opened after setting it:
& "..\.venv-cuda314\Scripts\python.exe" run_all_events.py --backend api
```
