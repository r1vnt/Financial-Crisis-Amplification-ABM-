"""Deterministic and stochastic batched CUDA simulation runner."""

from __future__ import annotations
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import time
import torch

from .invariants import check_invariants
from .kernels import (
    apply_deleveraging_repayments, apply_funding_costs, apply_price_impact, compute_and_settle_margin,
    compute_margin_calls, detect_constraint_breaches, detect_defaults, generate_orders,
    propagate_default_cascade, recompute_balance_sheets, settle_batch, settle_margin_calls,
    replenish_stabilising_capacity, rollover_funding, update_beliefs, update_constraints,
    apply_government_bailout_reentry, restore_channel_lending,
    apply_repo_collateral_haircuts, apply_credit_loss_write_downs,
    apply_emergency_liquidity_facility,
    apply_recovery_balance_sheet_rebuilding,
    apply_policy_driven_balance_sheet_expansion,
    update_policy_support_level,
    policy_adjusted_deleveraging_speed,
    policy_adjusted_credit_loss_intensity,
    ai_sentiment_effective_mechanism_weight,
)
from .schema import AgentFeature as A, AssetFeature as J, ExposureFeature as E
from .state import CUDAState
from .empirical_moments import (
    EmpiricalMomentInputs,
    empirical_moments as compute_empirical_moments,
    load_included_targets,
    named_empirical_loss,
)

MINIMUM_TARGET_ACCURACY_PCT = 30.0
MINIMUM_TARGET_ACCURACY_ERROR = 1.2039728043259361
TARGET_FLOOR_BASE_PENALTY = 1_000.0
TARGET_FLOOR_EXCESS_WEIGHT = 1_000.0


PARAMETER_NAMES = (
    "crisis_entry_return_scale", "stressed_daily_return_scale",
    "mean_reversion_scale", "recovery_multiplier_scale",
    "annual_fundamental_growth_scale", "stabilising_participation_rate",
    "capacity_recovery_rate", "reentry_sensitivity",
    "secured_funding_withdrawal_sensitivity", "target_leverage_adjustment_speed",
    "forced_liquidation_intensity", "equity_buffer_sensitivity",
    "market_depth_price_impact_scale",
    "credit_loss_write_down_intensity", "deleveraging_execution_speed",
    "acute_secured_rollover_floor", "balance_sheet_recovery_rate",
    "policy_support_strength", "acute_liquidity_facility_sensitivity",
    "haircut_sensitivity", "recapitalisation_intensity",
    "policy_expansion_intensity",
    "policy_loss_guarantee_coverage", "policy_support_decay_speed",
    "ai_sentiment_sensitivity",
)
PARAMETER_BOUNDS = torch.tensor([
    [0.75, 1.25], [0.75, 1.25], [0.50, 2.00], [0.25, 2.00],
    [0.50, 1.50], [0.05, 0.40], [0.00, 0.01], [0.00, 0.30],
    [0.00, 1.00], [0.005, 1.25], [0.00, 3.00], [0.00, 0.02],
    [0.05, 1.25], [0.00, 0.004], [0.00, 0.35], [0.60, 0.98],
    [0.00, 0.005],
    [0.00, 1.00], [0.00, 1.00],
    [0.50, 30.00],
    [0.00, 1.00],
    [0.00, 0.02],
    [0.00, 1.00], [0.00, 0.05],
    [0.00, 0.50],
], dtype=torch.float64)
BASELINE_PHYSICAL_PARAMETERS = torch.tensor(
    [1.0, 1.0, 1.0, 1.0, 1.0, 0.20, 0.002, 0.15, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.15, 0.85, 0.002,
     0.0, 0.0, 1.0, 1.0, 0.0,
     0.0, 0.01,
     0.0],
    dtype=torch.float64,
)
CALIBRATION_MOMENT_NAMES = (
    "crisis_drawdown",
    "time_to_trough",
    "recovery_half_life",
    "post_crisis_return",
    "depth_recovery",
    "forced_sale_duration",
    "holdings_recovery",
)

REGIME_CALM = 0
REGIME_BUILDUP = 1
REGIME_CRISIS = 2
REGIME_RECOVERY = 3
REGIME_NAMES = ("calm", "buildup", "crisis", "recovery")
EMPIRICAL_TARGET_AGGREGATE_INDEX = {
    "secured_financing_contraction": 0,
    "aggregate_asset_contraction": 1,
    "equity_depletion": 2,
    "leverage_contraction": 3,
}


def regime_mechanism_weight(
    stage: torch.Tensor,
    confidence: torch.Tensor,
    age: torch.Tensor,
) -> torch.Tensor:
    """Continuous behavioural intensity for a detected market regime."""
    confidence = confidence.to(torch.float64).clamp(0.0, 1.0)
    age = age.to(torch.float64).clamp_min(0.0)
    calm = torch.zeros_like(confidence)
    buildup = 0.08 + 0.37 * confidence
    crisis = 0.55 + 0.45 * confidence
    recovery = (
        0.30
        * torch.exp(-age / 40.0)
        * (0.25 + 0.75 * confidence)
    )
    return torch.where(
        stage.eq(REGIME_CALM),
        calm,
        torch.where(
            stage.eq(REGIME_BUILDUP),
            buildup,
            torch.where(stage.eq(REGIME_CRISIS), crisis, recovery),
        ),
    ).clamp(0.0, 1.0)


def regime_volatility_multiplier(stage: torch.Tensor) -> torch.Tensor:
    """Stage-specific diffusion scale for the discrete GBM price process."""
    one = torch.ones_like(stage, dtype=torch.float64)
    return torch.where(
        stage.eq(REGIME_BUILDUP),
        1.50 * one,
        torch.where(
            stage.eq(REGIME_CRISIS),
            2.50 * one,
            torch.where(stage.eq(REGIME_RECOVERY), 1.25 * one, one),
        ),
    )


def geometric_brownian_return(
    standard_normal: torch.Tensor,
    sigma: torch.Tensor,
) -> torch.Tensor:
    """Convert Gaussian innovations to one-step multiplicative GBM returns."""
    while sigma.ndim < standard_normal.ndim:
        sigma = sigma.unsqueeze(-1)
    log_return = standard_normal * sigma - 0.5 * sigma.square()
    return torch.expm1(log_return)


def add_aligned_tick_date_axis(
    axis,
    dates,
    tick_count: int,
    *,
    maximum_labels: int = 6,
    start_tick: int = 0,
    end_tick: int | None = None,
) -> None:
    """Label a time-series axis with both simulation tick and calendar date.

    The tick remains the numerical x coordinate used by the ABM.  Each shown
    tick label carries the causally aligned historical date on its second
    line, avoiding a visually ambiguous second scale or any date
    interpolation between observations.
    """
    usable = min(int(tick_count), len(dates))
    start = max(0, min(int(start_tick), max(usable - 1, 0)))
    stop = min(
        usable,
        usable if end_tick is None else max(start + 1, int(end_tick)),
    )
    span = stop - start
    if usable <= 0 or span <= 0:
        axis.set_xlabel("Simulation tick")
        return
    label_count = min(max(int(maximum_labels), 2), span)
    if label_count == 1:
        positions = [start]
    else:
        positions = sorted({
            start
            + int(round(index * (span - 1) / (label_count - 1)))
            for index in range(label_count)
        })
    labels = [
        f"{position}\n{str(dates[position])[:10]}"
        for position in positions
    ]
    axis.set_xticks(positions, labels)
    axis.set_xlim(start, max(start + 1, stop - 1))
    axis.set_xlabel("Simulation tick\nAligned historical date")
    axis.tick_params(axis="x", labelsize=7)


def covid_policy_date_eligibility(
    compiled_dates, tick_count: int, *, eligible_from: str = "2020-02-24",
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Per-tick [0.0, 1.0] eligibility mask for the balance_sheet_v12 COVID
    policy block: 1.0 for dates on/after ``eligible_from``, else 0.0.

    ``compiled_dates`` is always sliced to ``tick_count`` first, so this is
    correct whether the caller runs the full compiled window or truncates it
    (e.g. a calibration search scoring only a development sub-window) --
    the truncated case is exactly what a prior bug got wrong (comparing the
    full, untruncated date array's length against tick_count silently
    zeroed this mechanism out for any truncated run). Missing/absent/
    mismatched-length dates default to ineligible everywhere.
    """
    dates = compiled_dates[:tick_count]
    if len(dates) == tick_count:
        return torch.tensor(
            [1.0 if str(date) >= eligible_from else 0.0 for date in dates],
            dtype=torch.float64, device=device,
        )
    return torch.zeros(tick_count, dtype=torch.float64, device=device)


_AI_SENTIMENT_OUTPUT_ROOT = (
    Path(__file__).resolve().parents[2]
    / "08_llm_sentiment_extension" / "output"
)
DEFAULT_AI_SENTIMENT_DAILY_CSV = _AI_SENTIMENT_OUTPUT_ROOT / "gfc_ai_sentiment_daily.csv"
_AI_SENTIMENT_DAILY_CACHE: dict[str, dict[str, float]] = {}


def _load_daily_sentiment_lookup(csv_path: Path) -> dict[str, float]:
    key = str(csv_path)
    if key in _AI_SENTIMENT_DAILY_CACHE:
        return _AI_SENTIMENT_DAILY_CACHE[key]
    lookup: dict[str, float] = {}
    if csv_path.exists():
        import csv as _csv
        with csv_path.open(newline="", encoding="utf-8") as handle:
            for row in _csv.DictReader(handle):
                lookup[row["date"]] = float(row["sentiment_score"])
    _AI_SENTIMENT_DAILY_CACHE[key] = lookup
    return lookup


GFC_AI_SENTIMENT_WINDOW = ("2006-01-03", "2011-12-30")

# the compiled gfc tensor's own first date (empirical_gfc_2006-01-03_2011-12-30_fixed.pt).
# used as an identity check, not a calendar-range check -- see the docstring below for
# why a range alone cannot distinguish the gfc tensor from other events.
GFC_AI_SENTIMENT_TENSOR_START_DATE = "2006-01-03"

# balance_sheet_v11_ai originally covered gfc only. extended to all four
# dissertation events: each entry is keyed by that event's own compiled
# tensor's first date (the same identity-gate principle as the gfc-only
# version, generalised) and maps to that event's own precomputed daily
# sentiment csv and calendar window. because the key is the tensor's own
# start date, not a date range, one event's dates can never accidentally
# read another event's sentiment file even where calendar windows overlap
# (e.g. gfc's tail overlaps euro-area's start) -- each event is gated to
# read only its own row in this table.
AI_SENTIMENT_EVENT_REGISTRY: dict[str, dict[str, object]] = {
    GFC_AI_SENTIMENT_TENSOR_START_DATE: {
        "csv_path": DEFAULT_AI_SENTIMENT_DAILY_CSV,
        "window": GFC_AI_SENTIMENT_WINDOW,
    },
    "2010-01-04": {
        "csv_path": _AI_SENTIMENT_OUTPUT_ROOT / "euro_area_ai_sentiment_daily.csv",
        "window": ("2010-01-04", "2013-07-26"),
    },
    "2019-06-03": {
        "csv_path": _AI_SENTIMENT_OUTPUT_ROOT / "repo_2019_ai_sentiment_daily.csv",
        "window": ("2019-06-03", "2019-12-31"),
    },
    "2019-10-14": {
        "csv_path": _AI_SENTIMENT_OUTPUT_ROOT / "covid_ai_sentiment_daily.csv",
        "window": ("2019-10-14", "2021-12-31"),
    },
}


def ai_sentiment_daily_signal(
    compiled_dates, tick_count: int, *,
    csv_path: Path | None = None,
    window: tuple[str, str] | None = None,
    tensor_start_date: str | None = None,
    event_registry: dict[str, dict[str, object]] = AI_SENTIMENT_EVENT_REGISTRY,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Per-tick AI-sentiment signal for balance_sheet_v11_AI, in [-1, 1].

    Reads a precomputed daily lookup built offline by
    08_llm_sentiment_extension/build_daily_gfc_sentiment.py (or its
    per-event generalisation) from real, dated news events scored by a
    local LLM (an attack-fast/decay interpolation between sparse dated
    events -- see that script for the construction method).

    Two calling modes:

    1. **Registry mode (default, used by the simulation loop)** --
       ``csv_path``/``window``/``tensor_start_date`` are all left ``None``.
       ``compiled_dates[0]`` (the tensor's own first date, evaluated BEFORE
       truncating to tick_count) is looked up in ``event_registry``; if it
       matches a known event, that event's own csv_path/window are used;
       otherwise the signal is entirely zero. This is an identity check,
       not a calendar-range check -- necessary, not just belt-and-braces,
       because e.g. Euro-area's compiled window (2010-01-04 to 2013-07-26)
       overlaps the tail of the GFC window (through 2011-12-30) by about
       two years, so a per-date range check alone cannot tell "this is the
       GFC tensor" apart from "this is some other event whose dates happen
       to fall in the same calendar span." Keying by each tensor's own
       start date means one event can never read another event's file.
    2. **Explicit single-event mode (used by tests)** -- passing
       ``csv_path`` explicitly bypasses the registry entirely and checks
       only against the given ``window``/``tensor_start_date`` (defaulting
       to the GFC values if not given), for isolated unit testing of the
       gating logic without depending on the registry's contents.

    Dates with no entry in the lookup, outside the gated window, with a
    non-matching tensor identity, or with the lookup file entirely absent,
    default to 0.0 (neutral) -- combined with ai_sentiment_sensitivity's own
    zero-baseline, this makes the channel a structural no-op for any run
    that does not have the relevant file available, exactly like a fresh
    clone of this repository before that script has been run. The
    unmodified balance_sheet_v11 specification never reads this function at
    all.
    """
    if csv_path is not None:
        resolved_csv_path = csv_path
        resolved_window = window if window is not None else GFC_AI_SENTIMENT_WINDOW
        resolved_tensor_start_date = (
            tensor_start_date if tensor_start_date is not None
            else GFC_AI_SENTIMENT_TENSOR_START_DATE
        )
        if not compiled_dates or str(compiled_dates[0]) != resolved_tensor_start_date:
            return torch.zeros(tick_count, dtype=torch.float64, device=device)
    else:
        if not compiled_dates:
            return torch.zeros(tick_count, dtype=torch.float64, device=device)
        event_config = event_registry.get(str(compiled_dates[0]))
        if event_config is None:
            return torch.zeros(tick_count, dtype=torch.float64, device=device)
        resolved_csv_path = event_config["csv_path"]
        resolved_window = event_config["window"]

    dates = compiled_dates[:tick_count]
    if len(dates) != tick_count:
        return torch.zeros(tick_count, dtype=torch.float64, device=device)
    lookup = _load_daily_sentiment_lookup(resolved_csv_path)
    window_start, window_end = resolved_window
    return torch.tensor(
        [
            lookup.get(str(date), 0.0)
            if window_start <= str(date) <= window_end else 0.0
            for date in dates
        ],
        dtype=torch.float64, device=device,
    )


def _window_slice(compiled: dict, section: str) -> slice:
    config = Path(__file__).resolve().parents[1] / "empirical_calibration_windows.json"
    if not config.exists():
        return slice(0, 0)
    windows = json.loads(config.read_text(encoding="utf-8"))["windows"]
    if section not in windows:
        return slice(0, 0)
    dates = compiled.get("dates", [])
    start, end = windows[section]["start"], windows[section]["end"]
    indexes = [i for i, date in enumerate(dates) if start <= str(date) <= end]
    if not indexes:
        return slice(0, 0)
    return slice(min(indexes), max(indexes) + 1)


def dated_recovery_support_indicator(
    compiled: dict,
    detected_recovery_indicator: torch.Tensor,
    section: str = "early_recovery_evaluation",
) -> torch.Tensor:
    """Keep balance-sheet repair active for the full dated recovery window.

    Crisis-stage detection controls behaviour at each tick, but a detector can
    correctly return to ``calm`` before damaged balance sheets have finished
    rebuilding.  Post-crisis repair is therefore supported during either a
    detected recovery state or the pre-registered first recovery year.  Events
    that do not contain that dated window retain their original indicator.
    """
    if detected_recovery_indicator.ndim != 1:
        raise ValueError(
            "detected_recovery_indicator must be a one-dimensional tick path."
        )
    supported = detected_recovery_indicator.clone()
    window = _window_slice(compiled, section)
    start = max(int(window.start or 0), 0)
    stop = (
        supported.shape[0]
        if window.stop is None
        else min(max(int(window.stop), 0), supported.shape[0])
    )
    if stop > start:
        supported[start:stop] = torch.maximum(
            supported[start:stop],
            torch.ones_like(supported[start:stop]),
        )
    return supported


def empirical_target_scored_ticks(
    aggregate_paths: torch.Tensor,
    target_names: list[str] | tuple[str, ...],
    crisis_slice: slice,
) -> torch.Tensor:
    """Return each path's actual acute-window scoring tick for every target.

    The four funding/balance-sheet moments are based on the minimum raw level
    reached inside the dated acute-crisis window. Equity depletion uses the
    same raw equity minimum and reverses its sign only when the moment value is
    calculated. Consequently the targets need not be scored on the same date.
    """
    if aggregate_paths.ndim != 3 or aggregate_paths.shape[2] < 4:
        raise ValueError(
            "aggregate_paths must have shape [paths, ticks, at least 4]."
        )
    unknown = [
        name for name in target_names
        if name not in EMPIRICAL_TARGET_AGGREGATE_INDEX
    ]
    if unknown:
        raise KeyError(
            f"No aggregate scoring series is defined for targets: {unknown}"
        )
    start = max(int(crisis_slice.start or 0), 0)
    stop = min(
        int(crisis_slice.stop or aggregate_paths.shape[1]),
        aggregate_paths.shape[1],
    )
    if stop <= start:
        raise ValueError(
            "The acute-crisis scoring window is empty for these paths."
        )
    indexes = torch.tensor(
        [EMPIRICAL_TARGET_AGGREGATE_INDEX[name] for name in target_names],
        dtype=torch.int64,
        device=aggregate_paths.device,
    )
    selected = aggregate_paths[:, start:stop, :].index_select(2, indexes)
    return selected.argmin(dim=1) + start


def dynamic_recovery_plausibility_penalty(
    aggregate_paths: torch.Tensor,
    baseline_slice: slice,
    acute_slice: slice,
    recovery_slice: slice,
    *,
    minimum_gap_closure: float = 0.25,
    maximum_realised_leverage_peak: float = 1.25,
    leverage_peak_tolerance: float = 0.10,
    terminal_window_ticks: int = 20,
) -> torch.Tensor:
    """Reject endpoint-only fits that do not produce a plausible recovery.

    The four empirical targets are acute-window extrema and need not occur on
    the same tick. In particular, the observed asset contraction and equity
    depletion can mechanically imply a large temporary realised-leverage
    increase. The old +25% acute cap was therefore internally incompatible
    with the target vector. This gate instead:

    * permits a crisis-bottom leverage spike up to +125% of its pre-crisis
      baseline;
    * requires each balance-sheet gap to close by at least 25% during the
      first post-March-2009 recovery year; and
    * measures leverage recovery from its post-score peak, rather than from
      the brief negative leverage target used by the endpoint objective.

    The returned penalty uses the same dimensionless scale as the balanced
    normalised RMSE. Before recovery observations exist, only the genuine
    leverage-explosion component is active.
    """
    if aggregate_paths.ndim != 3 or aggregate_paths.shape[2] < 4:
        raise ValueError(
            "aggregate_paths must have shape [paths, ticks, at least 4]."
        )
    recovery_start = max(int(recovery_slice.start or 0), 0)
    requested_recovery_stop = (
        aggregate_paths.shape[1]
        if recovery_slice.stop is None
        else max(int(recovery_slice.stop), 0)
    )
    # a dated recovery window may be absent from a shorter or differently
    # dated robustness event.  in that case _window_slice returns slice(0, 0).
    # treat it as "not applicable"; using ``stop or path_length`` here would
    # accidentally turn that empty window into the whole event.
    if requested_recovery_stop <= recovery_start:
        return torch.zeros(
            aggregate_paths.shape[0],
            dtype=aggregate_paths.dtype,
            device=aggregate_paths.device,
        )
    baseline = aggregate_paths[:, baseline_slice, :]
    acute_start = max(int(acute_slice.start or 0), 0)
    acute_stop = min(
        int(acute_slice.stop or aggregate_paths.shape[1]),
        aggregate_paths.shape[1],
    )
    # a recovery interval is meaningful only when it follows the event's
    # acute-scoring interval.  a differently dated robustness event can
    # overlap the tail of the gfc recovery dates even though that interval
    # occurs before its own crisis.  treat that overlap as not applicable
    # instead of attempting a post-score reduction over an empty tensor.
    if (
        baseline.shape[1] == 0
        or acute_stop <= acute_start
        or requested_recovery_stop <= acute_stop
    ):
        return torch.zeros(
            aggregate_paths.shape[0],
            dtype=aggregate_paths.dtype,
            device=aggregate_paths.device,
        )
    baseline_level = baseline.mean(dim=1).clamp_min(1e-12)
    leverage_change = (
        aggregate_paths[:, :, 3] / baseline_level[:, None, 3] - 1.0
    )
    acute_leverage = leverage_change[:, acute_start:acute_stop]
    score_index = acute_leverage.argmin(dim=1)
    positions = torch.arange(
        leverage_change.shape[1], device=aggregate_paths.device
    )[None, :]
    absolute_score_index = score_index + acute_start
    recovery_stop = min(
        requested_recovery_stop,
        aggregate_paths.shape[1],
    )
    post_score = (
        (positions >= absolute_score_index[:, None])
        & (positions < recovery_stop)
    )
    post_score_peak = torch.where(
        post_score,
        leverage_change,
        torch.full_like(leverage_change, -torch.inf),
    ).amax(dim=1)
    peak_excess = (
        post_score_peak - float(maximum_realised_leverage_peak)
    ).clamp_min(0.0)
    penalty = peak_excess / max(float(leverage_peak_tolerance), 1e-12)

    if recovery_stop <= recovery_start:
        return penalty
    metrics = recovery_plausibility_metrics(
        aggregate_paths,
        baseline_slice,
        acute_slice,
        slice(recovery_start, recovery_stop),
        terminal_window_ticks=terminal_window_ticks,
    )
    closure = metrics["gap_closure"]
    closure_deficit = (
        float(minimum_gap_closure) - closure
    ).clamp_min(0.0)
    return penalty + closure_deficit.mean(dim=1) / max(
        float(minimum_gap_closure), 1e-12
    )


def recovery_plausibility_metrics(
    aggregate_paths: torch.Tensor,
    baseline_slice: slice,
    acute_slice: slice,
    recovery_slice: slice,
    *,
    terminal_window_ticks: int = 20,
) -> dict[str, torch.Tensor | int]:
    """Measure normalisation and leverage stability after the GFC trough."""
    target_names = tuple(EMPIRICAL_TARGET_AGGREGATE_INDEX)
    score_ticks = empirical_target_scored_ticks(
        aggregate_paths,
        target_names,
        acute_slice,
    )
    recovery_start = max(int(recovery_slice.start or 0), 0)
    recovery_stop = min(
        int(recovery_slice.stop or aggregate_paths.shape[1]),
        aggregate_paths.shape[1],
    )
    if recovery_stop <= recovery_start:
        raise ValueError("The post-GFC recovery window is empty.")
    baseline = aggregate_paths[:, baseline_slice, :].mean(
        dim=1, keepdim=True
    ).clamp_min(1e-12)
    changes = aggregate_paths / baseline - 1.0
    path_index = torch.arange(
        aggregate_paths.shape[0], device=aggregate_paths.device
    )[:, None]
    variable_index = torch.arange(
        4, device=aggregate_paths.device
    )[None, :]
    scored_changes = changes[
        path_index, score_ticks, variable_index
    ]
    terminal_start = max(
        recovery_start,
        recovery_stop - max(int(terminal_window_ticks), 1),
    )
    terminal_changes = changes[
        :, terminal_start:recovery_stop, :
    ].mean(dim=1)
    gap_closure = (
        1.0
        - terminal_changes.abs()
        / scored_changes.abs().clamp_min(1e-6)
    )
    leverage_peaks = []
    for path in range(aggregate_paths.shape[0]):
        start = int(score_ticks[path, 3].item())
        leverage_peaks.append(
            changes[path, start:recovery_stop, 3].max()
        )
    leverage_peaks = torch.stack(leverage_peaks)
    leverage_reference = torch.where(
        leverage_peaks.gt(0.0),
        leverage_peaks,
        scored_changes[:, 3].abs(),
    ).clamp_min(1e-6)
    gap_closure[:, 3] = (
        1.0
        - terminal_changes[:, 3].abs() / leverage_reference
    )
    return {
        "score_ticks": score_ticks,
        "scored_changes": scored_changes,
        "terminal_changes": terminal_changes,
        "gap_closure": gap_closure,
        "post_score_leverage_peaks": leverage_peaks,
        "recovery_start_tick": recovery_start,
        "recovery_stop_tick": recovery_stop,
        "terminal_start_tick": terminal_start,
    }


def denormalise_parameters(normalised: torch.Tensor) -> torch.Tensor:
    bounds = PARAMETER_BOUNDS.to(normalised.device)
    return bounds[:, 0] + normalised.clamp(0, 1) * (bounds[:, 1] - bounds[:, 0])


def baseline_candidate(*, device: str | torch.device = "cpu") -> torch.Tensor:
    """Normalised vector mapping to unit scales and zero stochastic shocks."""
    physical = BASELINE_PHYSICAL_PARAMETERS.to(device)
    bounds = PARAMETER_BOUNDS.to(physical.device)
    return (physical - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])


def common_random_shocks(seeds: list[int], ticks: int, assets: int, *, device: torch.device) -> torch.Tensor:
    # generated on cpu with independent generators for stable seed semantics,
    # then transferred once. candidates share the same seed shocks.
    rows = []
    for seed in seeds:
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        rows.append(torch.randn((ticks, assets), generator=generator, dtype=torch.float64))
    return torch.stack(rows).to(device)


def calibration_moments(
    state: CUDAState,
    initial_prices: torch.Tensor,
    initial_holdings: torch.Tensor,
    initial_depth: torch.Tensor,
    price_path: torch.Tensor,
    forced_sale_ticks: torch.Tensor,
) -> torch.Tensor:
    """Calculate recovery moments on-device without retaining agent histories."""

    tick_count = price_path.shape[1]
    drawdown = (
        1.0 - price_path / initial_prices[:, None].clamp_min(1e-12)
    ).clamp_min(0.0)
    crisis_drawdown = drawdown.amax(dim=(1, 2))
    trough_index = price_path.argmin(dim=1)
    trough_price = price_path.gather(1, trough_index[:, None, :]).squeeze(1)
    time_to_trough = (trough_index.to(torch.float64) + 1.0).mean(1) / max(tick_count, 1)

    recovery_target = trough_price + 0.5 * (
        state.asset[..., J.FUNDAMENTAL_PRICE] - trough_price
    ).clamp_min(0.0)
    tick_index = torch.arange(tick_count, device=price_path.device)[None, :, None]
    after_trough = tick_index >= trough_index[:, None, :]
    recovered = after_trough & (price_path >= recovery_target[:, None, :])
    sentinel = torch.full_like(tick_index.expand_as(price_path), tick_count)
    first_recovery = torch.where(recovered, tick_index.expand_as(price_path), sentinel).amin(1)
    half_life = (first_recovery - trough_index).clamp_min(0).to(torch.float64)
    recovery_half_life = half_life.mean(1) / max(tick_count, 1)

    post_crisis_return = (
        state.asset[..., J.PRICE] / trough_price.clamp_min(1e-12) - 1.0
    ).mean(1)
    depth_recovery = (
        state.asset[..., J.MARKET_DEPTH] / initial_depth.clamp_min(1e-12)
    ).mean(1)
    # cuda reduction order can otherwise leave replica-identical values apart
    # by one float64 ulp; canonicalise this reporting moment only.
    depth_recovery = torch.round(depth_recovery * 1e14) / 1e14
    forced_sale_duration = forced_sale_ticks / max(tick_count, 1)
    holdings_recovery = (
        state.holdings.sum(1) / initial_holdings.clamp_min(1e-12)
    ).mean(1)
    holdings_recovery = torch.round(holdings_recovery * 1e14) / 1e14
    return torch.stack((
        crisis_drawdown,
        time_to_trough,
        recovery_half_life,
        post_crisis_return,
        depth_recovery,
        forced_sale_duration,
        holdings_recovery,
    ), dim=1)


@dataclass
class BatchResult:
    moments: torch.Tensor
    loss: torch.Tensor | None
    failed: torch.Tensor
    violations: torch.Tensor
    state: CUDAState
    snapshots: torch.Tensor | None = None
    full_snapshots: dict[str, torch.Tensor] | None = None
    activation_diagnostics: torch.Tensor | None = None
    activation_names: tuple[str, ...] = ()
    replica_loss: torch.Tensor | None = None
    moment_names: tuple[str, ...] = CALIBRATION_MOMENT_NAMES
    loss_diagnostics: object | None = None
    aggregate_snapshots: torch.Tensor | None = None
    diagnostic_snapshots: torch.Tensor | None = None
    diagnostic_names: tuple[str, ...] = ()
    class_diagnostic_snapshots: torch.Tensor | None = None
    class_names: tuple[str, ...] = ()
    class_diagnostic_metric_names: tuple[str, ...] = (
        "total_assets", "equity", "leverage", "cash",
        "repo_borrowing", "default_rate",
    )


@dataclass
class ChunkedBatchResult:
    moments: torch.Tensor
    loss: torch.Tensor | None
    replica_loss: torch.Tensor | None
    failed: torch.Tensor
    violations: torch.Tensor
    activation_diagnostics: torch.Tensor | None = None
    activation_names: tuple[str, ...] = ()
    moment_names: tuple[str, ...] = CALIBRATION_MOMENT_NAMES
    aggregate_snapshots: torch.Tensor | None = None
    diagnostic_snapshots: torch.Tensor | None = None
    diagnostic_names: tuple[str, ...] = ()
    class_diagnostic_snapshots: torch.Tensor | None = None
    class_names: tuple[str, ...] = ()
    class_diagnostic_metric_names: tuple[str, ...] = (
        "total_assets", "equity", "leverage", "cash",
        "repo_borrowing", "default_rate",
    )


def _save_live_tick_dashboard(
    *,
    compiled: dict,
    price_history: list[torch.Tensor],
    aggregate_history: dict[str, list[torch.Tensor]],
    diagnostic_history: dict[str, list[torch.Tensor]],
    class_diagnostic_history: list[torch.Tensor],
    asset_diagnostic_history: list[torch.Tensor],
    conditions: torch.Tensor,
    completed_ticks: int,
    candidate_index: int,
    seed_count: int,
    target_table,
    provisional_seed_targets: torch.Tensor | None,
    progress_label: str,
    figure_dir: str | Path,
    data_dir: str | Path,
) -> tuple[Path, Path]:
    """Overwrite a dashboard using paths already produced by the GPU run."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    figure_root, data_root = Path(figure_dir), Path(data_dir)
    figure_root.mkdir(parents=True, exist_ok=True)
    data_root.mkdir(parents=True, exist_ok=True)
    figure_path = figure_root / "live_tick_dashboard.png"
    data_path = data_root / "live_tick_dashboard.csv"
    replica_slice = slice(candidate_index * seed_count, (candidate_index + 1) * seed_count)
    prices = torch.stack(
        [value[replica_slice] for value in price_history], dim=1
    ).detach().cpu().numpy()
    keys = ("secured_financing", "aggregate_assets", "aggregate_equity", "aggregate_leverage")
    aggregates = {
        key: torch.stack(
            [value[replica_slice] for value in aggregate_history[key]], dim=1
        ).detach().cpu().numpy()
        for key in keys
    }
    severe = torch.stack(
        [value[replica_slice] for value in aggregate_history["severe_distress_share"]],
        dim=1,
    ).detach().cpu().numpy()
    crisis = conditions[:completed_ticks, 6].detach().cpu().numpy()
    behavioural_crisis = torch.stack(
        [
            value[replica_slice]
            for value in diagnostic_history["behavioural_crisis_intensity"]
        ],
        dim=1,
    ).detach().cpu().numpy()
    systemic_default_gate = torch.stack(
        [
            value[replica_slice]
            for value in diagnostic_history["systemic_default_gate"]
        ],
        dim=1,
    ).detach().cpu().numpy()
    detected_regime = torch.stack(
        [
            value[replica_slice]
            for value in diagnostic_history["detected_regime_code"]
        ],
        dim=1,
    ).detach().cpu().numpy()
    mechanism_weight = torch.stack(
        [
            value[replica_slice]
            for value in diagnostic_history["regime_mechanism_weight"]
        ],
        dim=1,
    ).detach().cpu().numpy()
    ticks = np.arange(completed_ticks)
    dates = list(compiled.get("dates", []))[:completed_ticks]
    asset_ids = [str(value) for value in compiled.get("asset_ids", [])]
    indexed_prices = prices / np.clip(prices[:, :1, :], 1e-12, None) * 100.0
    crisis_regime_values = compiled.get("crisis_indicator")
    crisis_regime_tick = None
    if crisis_regime_values is not None:
        crisis_indexes = torch.where(
            torch.as_tensor(crisis_regime_values, dtype=torch.bool)
        )[0]
        if crisis_indexes.numel():
            crisis_regime_tick = int(crisis_indexes[0])
    acute_window = _window_slice(compiled, "acute_crisis")
    early_recovery_window = _window_slice(
        compiled, "early_recovery_evaluation"
    )
    event_markers = (
        (crisis_regime_tick, "#8c6d31", "--"),
        (
            int(acute_window.start)
            if acute_window.start is not None and acute_window.stop
            else None,
            "#b2182b",
            "-.",
        ),
        (
            int(acute_window.stop - 1)
            if acute_window.stop is not None and acute_window.stop > 0
            else None,
            "#2166ac",
            ":",
        ),
        (
            int(early_recovery_window.stop - 1)
            if (
                early_recovery_window.stop is not None
                and early_recovery_window.stop > 0
            )
            else None,
            "#1b7837",
            "--",
        ),
    )

    def add_event_markers(ax) -> None:
        """Mark classified onset, acute onset and calibration endpoint."""
        for marker_tick, colour, style in event_markers:
            if marker_tick is not None and marker_tick < completed_ticks:
                ax.axvline(
                    marker_tick,
                    color=colour,
                    linestyle=style,
                    linewidth=1.0,
                    alpha=0.70,
                    zorder=0,
                )

    rows: list[dict] = []
    for asset_index, asset_name in enumerate(asset_ids):
        values = indexed_prices[:, :, asset_index]
        mean, q25, q75 = values.mean(0), *np.quantile(values, [0.25, 0.75], axis=0)
        for tick in ticks:
            rows.append({
                "tick": int(tick), "date": dates[tick] if tick < len(dates) else "",
                "panel": "simulated_asset_price", "series": asset_name,
                "mean": float(mean[tick]), "q25": float(q25[tick]), "q75": float(q75[tick]),
            })
    for key, values in aggregates.items():
        changes = values / np.clip(values[:, :1], 1e-12, None) - 1.0
        mean, q25, q75 = changes.mean(0), *np.quantile(changes, [0.25, 0.75], axis=0)
        for tick in ticks:
            rows.append({
                "tick": int(tick), "date": dates[tick] if tick < len(dates) else "",
                "panel": "balance_sheet_change", "series": key,
                "mean": float(mean[tick]), "q25": float(q25[tick]), "q75": float(q75[tick]),
            })
    distress_mean = severe.mean(0)
    distress_q25, distress_q75 = np.quantile(severe, [0.25, 0.75], axis=0)
    for tick in ticks:
        rows.extend((
            {
                "tick": int(tick), "date": dates[tick] if tick < len(dates) else "",
                "panel": "stress_diagnostics", "series": "severe_distress_share",
                "mean": float(distress_mean[tick]), "q25": float(distress_q25[tick]),
                "q75": float(distress_q75[tick]),
            },
            {
                "tick": int(tick), "date": dates[tick] if tick < len(dates) else "",
                "panel": "stress_diagnostics", "series": "observed_crisis_forcing",
                "mean": float(crisis[tick]), "q25": float(crisis[tick]),
                "q75": float(crisis[tick]),
            },
            {
                "tick": int(tick), "date": dates[tick] if tick < len(dates) else "",
                "panel": "stress_diagnostics", "series": "detected_regime_code",
                "mean": float(detected_regime[:, tick].mean()),
                "q25": float(np.quantile(detected_regime[:, tick], 0.25)),
                "q75": float(np.quantile(detected_regime[:, tick], 0.75)),
            },
            {
                "tick": int(tick), "date": dates[tick] if tick < len(dates) else "",
                "panel": "stress_diagnostics", "series": "mechanism_weight",
                "mean": float(mechanism_weight[:, tick].mean()),
                "q25": float(np.quantile(mechanism_weight[:, tick], 0.25)),
                "q75": float(np.quantile(mechanism_weight[:, tick], 0.75)),
            },
        ))
    if provisional_seed_targets is not None and target_table is not None:
        target_values = provisional_seed_targets[candidate_index].detach().cpu().numpy()
        target_mean = target_values.mean(0)
        target_q25, target_q75 = np.quantile(target_values, [0.25, 0.75], axis=0)
        target_names = target_table["target_name"].astype(str).tolist()
        aggregate_tensor = torch.as_tensor(
            np.stack(
                [aggregates[key] for key in keys],
                axis=2,
            ),
            dtype=torch.float64,
        )
        effective_acute_window = slice(
            acute_window.start,
            min(
                int(acute_window.stop or completed_ticks),
                completed_ticks,
            ),
        )
        scored_ticks = empirical_target_scored_ticks(
            aggregate_tensor,
            target_names,
            effective_acute_window,
        ).cpu().numpy()
        scored_tick_q25, scored_tick_median, scored_tick_q75 = np.quantile(
            scored_ticks, [0.25, 0.50, 0.75], axis=0
        )
        for target_index, target_name in enumerate(
            target_names
        ):
            median_tick = int(round(scored_tick_median[target_index]))
            rows.append({
                "tick": int(completed_ticks), "date": dates[-1] if dates else "",
                "panel": "provisional_target_fit", "series": target_name,
                "mean": float(target_mean[target_index]),
                "q25": float(target_q25[target_index]),
                "q75": float(target_q75[target_index]),
                "scoring_statistic": (
                    "pre_crisis_mean_to_acute_window_minimum"
                ),
                "scored_tick_q25": float(scored_tick_q25[target_index]),
                "scored_tick_median": float(scored_tick_median[target_index]),
                "scored_tick_q75": float(scored_tick_q75[target_index]),
                "scored_date_median": (
                    dates[median_tick]
                    if 0 <= median_tick < len(dates)
                    else ""
                ),
            })
    scoring_columns = (
        "scoring_statistic",
        "scored_tick_q25",
        "scored_tick_median",
        "scored_tick_q75",
        "scored_date_median",
    )
    for row in rows:
        for column in scoring_columns:
            row.setdefault(column, "")
    with data_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(2, 2, figsize=(17, 11))
    for asset_index, asset_name in enumerate(asset_ids):
        values = indexed_prices[:, :, asset_index]
        mean = values.mean(0)
        q25, q75 = np.quantile(values, [0.25, 0.75], axis=0)
        line = axes[0, 0].plot(ticks, mean, lw=1.4, label=asset_name)[0]
        axes[0, 0].fill_between(ticks, q25, q75, color=line.get_color(), alpha=0.10)
    axes[0, 0].set(title="Simulated price paths under observed GFC conditions",
                   ylabel="Price index (start = 100)")
    axes[0, 0].legend(fontsize=7, ncol=2, frameon=False)

    labels = {
        "secured_financing": "Secured financing", "aggregate_assets": "Aggregate assets",
        "aggregate_equity": "Equity", "aggregate_leverage": "Leverage",
    }
    for key, values in aggregates.items():
        changes = values / np.clip(values[:, :1], 1e-12, None) - 1.0
        mean = changes.mean(0)
        q25, q75 = np.quantile(changes, [0.25, 0.75], axis=0)
        line = axes[0, 1].plot(ticks, mean, lw=1.5, label=labels[key])[0]
        axes[0, 1].fill_between(ticks, q25, q75, color=line.get_color(), alpha=0.12)
    axes[0, 1].set(title="Provisional balance-sheet paths", ylabel="Change from start")
    axes[0, 1].legend(fontsize=8, frameon=False)

    axes[1, 0].plot(ticks, distress_mean, label="Severe-distress share")
    axes[1, 0].fill_between(ticks, distress_q25, distress_q75, alpha=0.18)
    axes[1, 0].plot(ticks, crisis, "--", label="Observed crisis forcing")
    axes[1, 0].plot(
        ticks,
        behavioural_crisis.mean(0),
        "-.",
        label="Effective behavioural stress",
    )
    axes[1, 0].step(
        ticks,
        systemic_default_gate.mean(0),
        where="post",
        linewidth=1.0,
        label="Systemic-default gate",
    )
    axes[1, 0].step(
        ticks,
        detected_regime.mean(0) / max(len(REGIME_NAMES) - 1, 1),
        where="post",
        linewidth=1.2,
        label="Detected stage (code / 3)",
    )
    axes[1, 0].plot(
        ticks,
        mechanism_weight.mean(0),
        linewidth=1.4,
        label="Stage mechanism weight",
    )
    axes[1, 0].set(title="Observed stress forcing and endogenous distress",
                   xlabel="Simulation tick", ylabel="Share / intensity")
    axes[1, 0].legend(frameon=False)

    ax = axes[1, 1]
    if provisional_seed_targets is not None and target_table is not None:
        values = provisional_seed_targets[candidate_index].detach().cpu().numpy()
        mean = values.mean(0)
        q25, q75 = np.quantile(values, [0.25, 0.75], axis=0)
        observed = target_table["observed_value"].to_numpy(dtype=float)
        names = target_table["target_name"].astype(str).tolist()
        aggregate_tensor = torch.as_tensor(
            np.stack(
                [aggregates[key] for key in keys],
                axis=2,
            ),
            dtype=torch.float64,
        )
        effective_acute_window = slice(
            acute_window.start,
            min(
                int(acute_window.stop or completed_ticks),
                completed_ticks,
            ),
        )
        score_ticks = empirical_target_scored_ticks(
            aggregate_tensor,
            names,
            effective_acute_window,
        ).cpu().numpy()
        median_score_ticks = np.median(score_ticks, axis=0)
        x = np.arange(len(names))
        yerr = np.clip(np.vstack((mean - q25, q75 - mean)), a_min=0.0, a_max=None)
        ax.errorbar(x, mean, yerr=yerr,
                    fmt="o", capsize=6,
                    label="Current scored mean and IQR")
        ax.scatter(x, observed, marker="D", color="#c23b33",
                   label="Observed acute-window target", zorder=4)
        target_labels = {
            "secured_financing_contraction": "Secured\nfinancing",
            "aggregate_asset_contraction": "Aggregate\nassets",
            "equity_depletion": "Equity\ndepletion",
            "leverage_contraction": "Leverage",
        }
        displayed_labels = []
        for index, name in enumerate(names):
            score_tick = int(round(median_score_ticks[index]))
            score_date = (
                str(dates[score_tick])[:10]
                if 0 <= score_tick < len(dates)
                else "date unavailable"
            )
            displayed_labels.append(
                f"{target_labels.get(name, name.replace('_', chr(10)))}"
                f"\nscored t={score_tick}\n{score_date}"
            )
        ax.set_xticks(x, displayed_labels)
        ax.legend(frameon=False)
    else:
        ax.text(0.5, 0.5, "Endpoint scoring begins in the acute-crisis window",
                ha="center", va="center", transform=ax.transAxes)
    ax.set(
        title="Provisional empirical-target fit at actual scored tick/date",
        ylabel="Crisis outcome",
    )

    # event markers belong only on time-series panels. applying tick-valued
    # vertical lines to the four-category target panel expanded its x-axis to
    # 830 and crushed all target points and labels into the left margin.
    for time_axis in (axes[0, 0], axes[0, 1], axes[1, 0]):
        add_event_markers(time_axis)
        add_aligned_tick_date_axis(
            time_axis, dates, completed_ticks
        )
    for panel_axis in axes.flat:
        panel_axis.grid(alpha=0.25)
    fig.suptitle(
        f"Live CUDA calibration dashboard - {progress_label} - tick {completed_ticks}",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    diagnostic = {
        key: torch.stack(
            [value[replica_slice] for value in history], dim=1
        ).detach().cpu().numpy()
        for key, history in diagnostic_history.items()
    }
    diagnostic_rows = []
    for key, values in diagnostic.items():
        mean = values.mean(0)
        q25, q75 = np.quantile(values, [0.25, 0.75], axis=0)
        for tick in ticks:
            diagnostic_rows.append({
                "tick": int(tick), "date": dates[tick] if tick < len(dates) else "",
                "series": key, "mean": float(mean[tick]),
                "q25": float(q25[tick]), "q75": float(q75[tick]),
            })
    diagnostic_path = data_root / "live_mechanism_diagnostics.csv"
    with diagnostic_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(diagnostic_rows[0]))
        writer.writeheader()
        writer.writerows(diagnostic_rows)

    def plot_band(ax, key: str, label: str | None = None, *, normalise=False):
        values = diagnostic[key]
        if normalise:
            values = values / np.clip(values[:, :1], 1e-12, None)
        mean = values.mean(0)
        q25, q75 = np.quantile(values, [0.25, 0.75], axis=0)
        line = ax.plot(ticks, mean, label=label or key.replace("_", " "))[0]
        ax.fill_between(ticks, q25, q75, color=line.get_color(), alpha=0.14)

    funding_path = figure_root / "live_funding_network_dashboard.png"
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    plot_band(axes[0, 0], "repo_stock", "Repo stock", normalise=True)
    plot_band(axes[0, 0], "interbank_stock", "Interbank stock", normalise=True)
    axes[0, 0].set(title="Funding stocks", ylabel="Index (first tick = 1)")
    plot_band(axes[0, 1], "active_repo_edges", "Active repo relationships")
    plot_band(axes[0, 1], "active_interbank_edges", "Active interbank relationships")
    axes[0, 1].set(title="Active bilateral relationships", ylabel="Edges")
    plot_band(axes[1, 0], "funding_shortfall", "Current funding shortfall")
    plot_band(axes[1, 0], "cumulative_funding_withdrawal", "Cumulative withdrawal")
    axes[1, 0].set(title="Funding withdrawal and unmet repayment", ylabel="Value")
    plot_band(axes[1, 1], "new_default_count", "New defaults")
    plot_band(axes[1, 1], "bailout_reentry_count", "Bailout re-entry")
    axes[1, 1].set(title="Network exits and re-entry", ylabel="Agents")
    for ax in axes.flat:
        add_event_markers(ax)
        add_aligned_tick_date_axis(ax, dates, completed_ticks)
        ax.grid(alpha=0.25); ax.legend(frameon=False)
    fig.suptitle(f"Live funding-network dashboard - {progress_label} - tick {completed_ticks}")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(funding_path, dpi=180, bbox_inches="tight"); plt.close(fig)

    constraints_path = figure_root / "live_default_constraints_dashboard.png"
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    plot_band(axes[0, 0], "default_share", "Default share")
    severe_values = severe
    mean = severe_values.mean(0)
    q25, q75 = np.quantile(severe_values, [0.25, 0.75], axis=0)
    line = axes[0, 0].plot(ticks, mean, label="Severe-distress share")[0]
    axes[0, 0].fill_between(ticks, q25, q75, color=line.get_color(), alpha=0.14)
    axes[0, 0].set(title="Default and severe distress", ylabel="Agent share")
    plot_band(axes[0, 1], "leverage_breach_share", "Leverage")
    plot_band(axes[0, 1], "cash_breach_share", "Cash buffer")
    plot_band(axes[0, 1], "margin_breach_share", "Margin")
    axes[0, 1].set(title="Constraint breaches", ylabel="Agent share")
    plot_band(axes[1, 0], "new_default_count", "New defaults")
    plot_band(axes[1, 0], "bailout_reentry_count", "Bailout re-entry")
    axes[1, 0].set(title="Default flow and government re-entry", ylabel="Agents")
    plot_band(axes[1, 1], "funding_shortfall", "Funding shortfall")
    plot_band(axes[1, 1], "deleveraging_repayment_target", "Deleveraging target")
    axes[1, 1].set(title="Liquidity and deleveraging pressure", ylabel="Value")
    for ax in axes.flat:
        add_event_markers(ax)
        add_aligned_tick_date_axis(ax, dates, completed_ticks)
        ax.grid(alpha=0.25); ax.legend(frameon=False)
    fig.suptitle(f"Live default-and-constraint dashboard - {progress_label} - tick {completed_ticks}")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(constraints_path, dpi=180, bbox_inches="tight"); plt.close(fig)

    asset_diag = torch.stack(
        [value[replica_slice] for value in asset_diagnostic_history], dim=1
    ).detach().cpu().numpy()
    asset_rows = []
    asset_metric_names = (
        "market_depth_multiplier", "collateral_haircut",
        "margin_requirement", "price_return", "sell_order_value",
    )
    for asset_index, asset_name in enumerate(asset_ids):
        for metric_index, metric_name in enumerate(asset_metric_names):
            values = asset_diag[:, :, asset_index, metric_index]
            mean = values.mean(0)
            q25, q75 = np.quantile(values, [0.25, 0.75], axis=0)
            for tick in ticks:
                asset_rows.append({
                    "tick": int(tick), "date": dates[tick] if tick < len(dates) else "",
                    "asset": asset_name, "metric": metric_name,
                    "mean": float(mean[tick]), "q25": float(q25[tick]),
                    "q75": float(q75[tick]),
                })
    asset_data_path = data_root / "live_asset_mechanism_diagnostics.csv"
    with asset_data_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(asset_rows[0]))
        writer.writeheader(); writer.writerows(asset_rows)

    equity_market_path = figure_root / "live_equity_market_mechanisms_dashboard.png"
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    plot_band(axes[0, 0], "credit_loss_reserve", "Credit-loss reserve")
    plot_band(axes[0, 0], "cumulative_default_losses", "Counterparty/default losses")
    plot_band(axes[0, 0], "cumulative_funding_costs", "Funding costs")
    axes[0, 0].set(title="Accumulated balance-sheet loss channels", ylabel="Value")
    for asset_index, asset_name in enumerate(asset_ids):
        axes[0, 1].plot(
            ticks, asset_diag[:, :, asset_index, 0].mean(0),
            label=asset_name,
        )
    axes[0, 1].set(title="Market depth by asset", ylabel="Multiplier")
    for asset_index, asset_name in enumerate(asset_ids):
        axes[1, 0].plot(
            ticks, asset_diag[:, :, asset_index, 1].mean(0),
            label=f"{asset_name} haircut",
        )
        axes[1, 0].plot(
            ticks, asset_diag[:, :, asset_index, 2].mean(0),
            linestyle="--", label=f"{asset_name} margin",
        )
    axes[1, 0].set(title="Collateral haircuts and margin requirements", ylabel="Rate")
    plot_band(axes[1, 1], "forced_sale_value", "Forced-sale value")
    plot_band(axes[1, 1], "deleveraging_repayment_target", "Repayment target")
    axes[1, 1].set(title="Liquidation and deleveraging", ylabel="Value")
    for ax in axes.flat:
        add_event_markers(ax)
        add_aligned_tick_date_axis(ax, dates, completed_ticks)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, ncol=2, frameon=False)
    fig.suptitle(f"Live equity-and-market-mechanism dashboard - {progress_label} - tick {completed_ticks}")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(equity_market_path, dpi=180, bbox_inches="tight"); plt.close(fig)

    class_diag = torch.stack(
        [value[replica_slice] for value in class_diagnostic_history], dim=1
    ).detach().cpu().numpy()
    class_names_by_index = {
        value: key for key, value in compiled["category_indexes"]["agent_class"].items()
    }
    class_rows = []
    class_metrics = ("assets", "equity", "leverage", "cash", "repo_borrowing", "default_share")
    for class_index in range(class_diag.shape[2]):
        class_name = class_names_by_index[class_index]
        for metric_index, metric_name in enumerate(class_metrics):
            values = class_diag[:, :, class_index, metric_index]
            mean = values.mean(0)
            q25, q75 = np.quantile(values, [0.25, 0.75], axis=0)
            for tick in ticks:
                class_rows.append({
                    "tick": int(tick), "date": dates[tick] if tick < len(dates) else "",
                    "agent_class": class_name, "metric": metric_name,
                    "mean": float(mean[tick]), "q25": float(q25[tick]),
                    "q75": float(q75[tick]),
                })
    class_data_path = data_root / "live_agent_class_diagnostics.csv"
    with class_data_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(class_rows[0]))
        writer.writeheader(); writer.writerows(class_rows)

    class_path = figure_root / "live_agent_class_dashboard.png"
    nclasses = class_diag.shape[2]
    fig, axes = plt.subplots(2, int(np.ceil(nclasses / 2)), figsize=(18, 10), squeeze=False)
    for class_index, ax in enumerate(axes.flat):
        if class_index >= nclasses:
            ax.set_visible(False); continue
        class_name = class_names_by_index[class_index]
        assets = class_diag[:, :, class_index, 0]
        equity = class_diag[:, :, class_index, 1]
        repo = class_diag[:, :, class_index, 4]
        defaults = class_diag[:, :, class_index, 5]
        for values, label in ((assets, "Assets"), (equity, "Equity"), (repo, "Repo")):
            indexed = values / np.clip(values[:, :1], 1e-12, None)
            ax.plot(ticks, indexed.mean(0), label=label)
        ax.plot(ticks, defaults.mean(0), linestyle="--", label="Default share")
        add_event_markers(ax)
        ax.set(title=class_name, ylabel="Index / share")
        add_aligned_tick_date_axis(ax, dates, completed_ticks)
        ax.grid(alpha=0.25); ax.legend(fontsize=8, frameon=False)
    fig.suptitle(f"Live agent-class dashboard - {progress_label} - tick {completed_ticks}")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(class_path, dpi=180, bbox_inches="tight"); plt.close(fig)
    return figure_path, data_path


@torch.no_grad()
def run_batch(
    compiled: dict,
    candidates: torch.Tensor,
    seeds: list[int],
    *,
    ticks: int | None = 10,
    device: str | torch.device = "cuda",
    stochastic: bool = True,
    targets: torch.Tensor | None = None,
    target_weights: torch.Tensor | None = None,
    empirical_target_manifest: str | None = None,
    stochastic_scale: float = 0.001,
    capture_snapshots: bool = False,
    capture_full_state: bool = False,
    capture_diagnostics: bool = False,
    invariant_frequency: int = 1,
    enable_bailout_reentry: bool = True,
    bailout_recapitalisation_ratio: float = 0.08,
    enable_systemic_resolution: bool = True,
    systemic_resolution_capital_ratio: float = 0.025,
    progress_interval_ticks: int | None = None,
    progress_label: str = "CUDA simulation",
    live_figure_dir: str | Path | None = None,
    live_data_dir: str | Path | None = None,
    live_update_interval_ticks: int = 100,
    early_stop_catastrophic_rmse: float | None = None,
    baseline_slice: slice | None = None,
    crisis_slice: slice | None = None,
) -> BatchResult:
    dev = torch.device(device)
    target_table = load_included_targets(empirical_target_manifest) if empirical_target_manifest is not None else None
    candidates = candidates.to(dev, dtype=torch.float64)
    parameters = denormalise_parameters(candidates)
    count, seed_count = len(candidates), len(seeds)
    batch = count * seed_count
    state = CUDAState.from_compiled(compiled, batch_size=batch, device=dev)
    params = parameters[:, None, :].expand(count, seed_count, -1).reshape(batch, -1)
    initial_prices = state.asset[..., J.PRICE].clone()
    initial_holdings = state.holdings.sum(1).clone()
    initial_depth = state.asset[..., J.MARKET_DEPTH].clone()
    requested_ticks = len(compiled["condition"]) if ticks is None else int(ticks)
    shocks = common_random_shocks(seeds, requested_ticks, state.asset.shape[1], device=dev)
    shocks = shocks[None].expand(count, -1, -1, -1).reshape(batch, requested_ticks, -1)
    conditions = compiled["condition"].to(dev, non_blocking=True)
    tick_count = min(requested_ticks, len(conditions))
    public_probability = conditions[:tick_count, 6].clamp(0.0, 1.0)
    crisis_source = compiled.get("crisis_indicator")
    legacy_crisis = (
        public_probability.ge(0.80)
        if crisis_source is None
        else crisis_source[:tick_count].to(
            dev, dtype=torch.bool, non_blocking=True
        )
    )
    recovery_source = compiled.get("recovery_regime")
    legacy_recovery = (
        torch.zeros(tick_count, dtype=torch.bool, device=dev)
        if recovery_source is None
        else recovery_source[:tick_count].to(
            dev, dtype=torch.bool, non_blocking=True
        )
    )
    stage_source = compiled.get("regime_stage")
    if stage_source is None:
        regime_stage = torch.where(
            legacy_recovery,
            torch.full_like(public_probability, REGIME_RECOVERY, dtype=torch.int64),
            torch.where(
                legacy_crisis,
                torch.full_like(public_probability, REGIME_CRISIS, dtype=torch.int64),
                torch.where(
                    public_probability.ge(0.10),
                    torch.full_like(
                        public_probability, REGIME_BUILDUP, dtype=torch.int64
                    ),
                    torch.full_like(
                        public_probability, REGIME_CALM, dtype=torch.int64
                    ),
                ),
            ),
        )
    else:
        regime_stage = stage_source[:tick_count].to(
            dev, dtype=torch.int64, non_blocking=True
        ).clamp(REGIME_CALM, REGIME_RECOVERY)
    confidence_source = compiled.get("regime_confidence")
    regime_confidence = (
        public_probability
        if confidence_source is None
        else confidence_source[:tick_count].to(
            dev, dtype=torch.float64, non_blocking=True
        ).clamp(0.0, 1.0)
    )
    age_source = compiled.get("regime_age")
    regime_age = (
        torch.zeros(tick_count, dtype=torch.int64, device=dev)
        if age_source is None
        else age_source[:tick_count].to(
            dev, dtype=torch.int64, non_blocking=True
        ).clamp_min(0)
    )
    crisis_indicator = regime_stage.eq(REGIME_CRISIS)
    recovery_regime = regime_stage.eq(REGIME_RECOVERY)
    effective_crisis_slice = (
        crisis_slice
        if crisis_slice is not None
        else _window_slice(compiled, "acute_crisis")
    )
    acute_crisis_start = int(effective_crisis_slice.start or 0)
    agent_constraint = compiled["agent_constraint"][:tick_count].to(dev, non_blocking=True)
    agent_liquidity_hoarding_pressure = compiled.get(
        "agent_liquidity_hoarding_pressure"
    )
    if agent_liquidity_hoarding_pressure is None:
        agent_liquidity_hoarding_pressure = torch.zeros(
            (tick_count, state.agent.shape[1]), dtype=torch.float64
        )
    agent_liquidity_hoarding_pressure = agent_liquidity_hoarding_pressure[
        :tick_count
    ].to(dev, non_blocking=True)
    asset_constraint = compiled["asset_constraint"][:tick_count].to(dev, non_blocking=True)
    asset_forced_sale_pressure = compiled.get("asset_forced_sale_pressure")
    if asset_forced_sale_pressure is None:
        asset_forced_sale_pressure = torch.zeros(
            (tick_count, state.asset.shape[1]), dtype=torch.float64
        )
    asset_forced_sale_pressure = asset_forced_sale_pressure[:tick_count].to(
        dev, non_blocking=True
    )
    rollover_multiplier = compiled["rollover_multiplier"][:tick_count].to(dev, non_blocking=True)
    recovery_indicator_source = compiled.get("recovery_indicator")
    recovery_indicator = (
        recovery_regime.to(torch.float64)
        if recovery_indicator_source is None
        else torch.maximum(
            recovery_indicator_source[:tick_count].to(
                dev, dtype=torch.float64, non_blocking=True
            ).clamp(0.0, 1.0),
            recovery_regime.to(torch.float64),
        )
    )
    balance_sheet_recovery_indicator = dated_recovery_support_indicator(
        compiled,
        recovery_indicator,
    )
    asset_shock_indicator = compiled["asset_shock_indicator"][:tick_count].to(dev, non_blocking=True)
    connectedness_matrix = compiled["connectedness_matrix"][:tick_count].to(dev, non_blocking=True)
    time_step_days = torch.as_tensor(
        compiled.get(
            "time_step_days",
            torch.ones(tick_count, dtype=torch.float64),
        ),
        dtype=torch.float64,
    )[:tick_count].to(dev, non_blocking=True).clamp(1.0, 10.0)
    policy_support_multiplier = compiled["policy_support_multiplier"][:tick_count].to(dev, non_blocking=True)
    fundamental_demand_multiplier = compiled["fundamental_demand_multiplier"][:tick_count].to(dev, non_blocking=True)
    channel_capacity_targets = compiled.get("channel_lending_capacity")
    if channel_capacity_targets is None:
        channel_capacity_targets = torch.ones(
            (tick_count, state.exposure.shape[1]), dtype=torch.float64
        )
    channel_capacity_targets = channel_capacity_targets[:tick_count].to(
        dev, non_blocking=True
    )
    initial_collateral_quantity = compiled.get(
        "initial_collateral_quantity",
        compiled["exposure"][:, E.COLLATERAL_QUANTITY],
    ).to(dev, non_blocking=True)
    realised_channel_capacity = channel_capacity_targets[0][None].expand(
        batch, -1
    ).clone()
    safe_asset_mask = compiled["safe_asset_mask"].to(dev, non_blocking=True)
    snapshots: list[torch.Tensor] = []
    price_history: list[torch.Tensor] = []
    aggregate_history: dict[str, list[torch.Tensor]] = {
        key: [] for key in (
            "aggregate_assets", "aggregate_leverage", "short_term_funding",
            "secured_financing", "aggregate_equity", "severe_distress_share",
        )
    }
    diagnostic_history: dict[str, list[torch.Tensor]] = {
        key: [] for key in (
            "short_term_funding", "aggregate_assets", "aggregate_equity",
            "aggregate_cash", "aggregate_cash_required",
            "aggregate_leverage", "funding_weighted_rate",
            "funding_rate_dispersion", "aggregate_collateral_haircut",
            "severe_distress_share",
            "repo_stock", "interbank_stock", "active_repo_edges",
            "gross_repo_rollover_volume", "gross_interbank_rollover_volume",
            "active_interbank_edges", "funding_shortfall",
            "cumulative_funding_withdrawal", "default_share",
            "new_default_count", "leverage_breach_share",
            "cash_breach_share", "margin_breach_share",
            "credit_loss_reserve", "cumulative_funding_costs",
            "cumulative_default_losses", "forced_sale_value",
            "deleveraging_repayment_target", "bailout_reentry_count",
            "emergency_liquidity_facility_draw",
            "policy_expansion_draw", "cumulative_policy_expansion",
            "systemic_resolution_count",
            "systemic_resolution_capital_injection",
            "cumulative_recovery_balance_sheet_rebuilding",
            "detected_regime_code", "regime_confidence",
            "regime_mechanism_weight", "brownian_volatility_multiplier",
            "brownian_effective_sigma",
            "behavioural_crisis_intensity", "systemic_default_gate",
        )
    }
    class_diagnostic_history: list[torch.Tensor] = []
    asset_diagnostic_history: list[torch.Tensor] = []
    forced_sale_ticks = torch.zeros(batch, dtype=torch.float64, device=dev)
    funding_withdrawal_base = state.exposure[..., E.CUMULATIVE_FUNDING_WITHDRAWAL].sum(1).clone()
    leverage_breach_agent_ticks = torch.zeros(batch, dtype=torch.float64, device=dev)
    margin_breach_agent_ticks = torch.zeros(batch, dtype=torch.float64, device=dev)
    cash_breach_agent_ticks = torch.zeros(batch, dtype=torch.float64, device=dev)
    equity_buffer_agent_ticks = torch.zeros(batch, dtype=torch.float64, device=dev)
    default_agent_ticks = torch.zeros(batch, dtype=torch.float64, device=dev)
    new_default_agent_total = torch.zeros(batch, dtype=torch.float64, device=dev)
    bailout_reentry_total = torch.zeros(batch, dtype=torch.float64, device=dev)
    systemic_resolution_reentry_total = torch.zeros(
        batch, dtype=torch.float64, device=dev
    )
    systemic_resolution_capital_injection_total = torch.zeros(
        batch, dtype=torch.float64, device=dev
    )
    insolvency_default_trigger_total = torch.zeros(
        batch, dtype=torch.float64, device=dev
    )
    funding_arrear_default_trigger_total = torch.zeros(
        batch, dtype=torch.float64, device=dev
    )
    funding_cost_default_trigger_total = torch.zeros(
        batch, dtype=torch.float64, device=dev
    )
    margin_default_trigger_total = torch.zeros(
        batch, dtype=torch.float64, device=dev
    )
    emergency_liquidity_support_by_agent = torch.zeros(
        (batch, state.agent.shape[1]), dtype=torch.float64, device=dev
    )
    recovery_balance_sheet_rebuilding_total = torch.zeros(
        batch, dtype=torch.float64, device=dev
    )
    policy_expansion_by_agent = torch.zeros(
        (batch, state.agent.shape[1]), dtype=torch.float64, device=dev
    )
    # credit-line-drawdown eligibility: real precautionary drawdowns during
    # covid landed overwhelmingly on bank balance sheets, not funds,
    # insurers, shadow banks or liquidity providers -- restrict the
    # policy-expansion channel to the same class the bank-only diagnostic
    # audit (2026-07-31) used to confirm the sign-flip was structural.
    POLICY_EXPANSION_CUMULATIVE_CAP_FRACTION = 0.15
    POLICY_EXPANSION_INTENSITY_MAX = float(
        PARAMETER_BOUNDS[PARAMETER_NAMES.index("policy_expansion_intensity"), 1]
    )
    # deleveraging relief is capped well short of "forced deleveraging simply
    # stops": even at full calibrated intensity and full policy support, real
    # regulatory relief (e.g. temporary leverage-ratio exemptions) slowed
    # deleveraging, it did not eliminate it. a fixed, non-calibrated cap
    # (rather than letting cma-es search this directly) keeps the mechanism
    # from producing an implausible "no forced selling at all" regime.
    POLICY_DELEVERAGING_RELIEF_CAP = 0.5
    _agent_class_by_index = compiled.get("category_indexes", {}).get("agent_class", {})
    _commercial_bank_index = _agent_class_by_index.get("Commercial Bank")
    if _commercial_bank_index is not None and "agent_class_index" in compiled:
        policy_expansion_eligible = compiled["agent_class_index"].to(dev).eq(_commercial_bank_index)
    else:
        policy_expansion_eligible = torch.ones(state.agent.shape[1], dtype=torch.bool, device=dev)
    # covid-only date gate (balance_sheet_v12, added 2026-08-01 after the
    # first ablation sweep showed the mechanism -- driven by the same
    # event-agnostic crisis-probability signal used everywhere -- also fired
    # during euro-area's, repo_2019's and gfc's own crisis windows and
    # measurably degraded results there (euro-area correlation -0.05 -> -0.54,
    # repo_2019 correlation 0.56 -> 0.18, gfc leverage deviation 0.376 ->
    # 0.448, all monotonically worse with intensity). this restricts every
    # balance_sheet_v12 channel to dates on/after covid's own crisis_start
    # (2020-02-24, the same boundary used throughout this codebase for this
    # event) so it is a structural no-op for any other event by
    # construction, not just by the calibrated value of the intensity
    # parameters. 2020-02-24 postdates repo_2019's entire compiled window
    # (ends 2019-12-31) and both gfc's and euro-area's windows entirely.
    # string comparison matches _window_slice's existing convention (iso
    # date strings sort chronologically); missing/absent dates default to
    # ineligible (0.0), matching this block's already-inert-by-default
    # design and safe for compiled fixtures that predate this window (e.g.
    # this module's own 2007 test fixture).
    #
    # bug fixed 2026-08-01: compared len(compiled["dates"]) -- the full,
    # untruncated date array -- against tick_count, which is truncated
    # whenever a caller passes ticks= shorter than the compiled tensor's
    # full length (e.g. a calibration search scoring only a development
    # sub-window). that equality was false for any truncated run, silently
    # falling through to the "dates missing" branch and zeroing this whole
    # mechanism out regardless of intensity -- caught via a 2-candidate
    # sensitivity check where cumulative_policy_expansion came back exactly
    # 0.0 at both a near-zero and a near-maximum tested intensity. slicing
    # dates to tick_count first (matching how every other per-tick compiled
    # array in this function is already truncated, e.g. age_source above)
    # fixes this for both the full-length and truncated cases.
    policy_date_eligible = covid_policy_date_eligibility(
        compiled.get("dates", []), tick_count, device=dev,
    )
    # balance_sheet_v11_ai: precomputed per-tick llm-scored news-sentiment
    # signal (see ai_sentiment_daily_signal's docstring). zeros everywhere
    # -- a structural no-op regardless of ai_sentiment_sensitivity -- for
    # every compiled fixture that predates this mechanism or has no
    # matching daily-sentiment file available.
    ai_sentiment_signal = ai_sentiment_daily_signal(
        compiled.get("dates", []), tick_count, device=dev,
    )
    # policy-support envelope (balance_sheet_v12): an attack-fast,
    # release-slow state that tracks the exogenous crisis-probability signal
    # while it is rising or elevated, then decays at a bounded, calibrated
    # rate once crisis probability itself declines, instead of switching off
    # the instant crisis probability does. this is what "smooth policy
    # withdrawal" (per instruction) is built on: every policy channel below
    # is driven by this envelope rather than by raw per-tick crisis
    # probability, so support persists through the early recovery phase and
    # fades out gradually. at policy_support_decay_speed == 0 this envelope
    # simply tracks crisis probability exactly (an immediate-withdrawal
    # limit case), so the mechanism has a well-defined, inert baseline.
    policy_support_level = torch.zeros(batch, dtype=torch.float64, device=dev)
    full: dict[str, list[torch.Tensor]] = {key: [] for key in ("agent", "asset", "holdings", "encumbered", "exposure")}
    rollover_pool = compiled["rollover_uniform_pool"].to(dev, non_blocking=True)
    rollover_cursor = torch.zeros(batch, dtype=torch.int64, device=dev)
    return_calibration = compiled["asset_return_calibration"].to(dev)[None].expand(
        batch, -1, -1
    ).clone()
    for calibration_column in range(5):
        return_calibration[..., calibration_column] *= params[:, calibration_column, None]

    recompute_balance_sheets(state)
    if tick_count:
        # the simulation begins inside an observed historical regime. seeding
        # the previous indicator prevents tick 1 from being misread as a new
        # shock-entry event and applying a spurious jump return.
        initial_regime_weight = regime_mechanism_weight(
            regime_stage[:1],
            regime_confidence[:1],
            regime_age[:1],
        )[0]
        state.asset[..., J.PREVIOUS_SHOCK_INDICATOR] = asset_shock_indicator[
            0
        ].expand(batch, -1) * initial_regime_weight
    if invariant_frequency != 0:
        check_invariants(state)
    baseline_assets = state.agent[..., A.TOTAL_ASSETS].sum(1).clamp_min(1e-12)
    baseline_equity = state.agent[..., A.EQUITY].sum(1).clamp_min(1e-12)
    initial_agent_assets = state.agent[..., A.TOTAL_ASSETS].clamp_min(0.0).clone()
    initial_agent_equity = state.agent[..., A.EQUITY].clamp_min(0.0).clone()
    baseline_leverage = baseline_assets / baseline_equity
    baseline_secured = state.agent[..., A.REPO_BORROWING].sum(1).clamp_min(1e-12)
    minimum_assets = baseline_assets.clone()
    minimum_equity = baseline_equity.clone()
    minimum_leverage = baseline_leverage.clone()
    minimum_secured = baseline_secured.clone()
    systemic_crisis_streak = torch.zeros(
        batch, dtype=torch.int64, device=dev
    )
    funding_shortfall_streak = torch.zeros(
        (batch, state.agent.shape[1]), dtype=torch.int64, device=dev
    )
    simulation_started_at = time.monotonic()
    for tick in range(tick_count):
        state.agent[..., A.FUNDING_SHORTFALL] = 0.0
        replenish_stabilising_capacity(state, params[:, 6])
        condition = conditions[tick].expand(batch, -1).clone()
        raw_public_crisis = condition[:, 6].clone()
        stage_today = regime_stage[tick].expand(batch)
        confidence_today = regime_confidence[tick].expand(batch)
        regime_age_today = regime_age[tick].expand(batch)
        systemic_crisis_today = stage_today.eq(REGIME_CRISIS)
        systemic_crisis_streak = torch.where(
            systemic_crisis_today,
            systemic_crisis_streak + 1,
            torch.zeros_like(systemic_crisis_streak),
        )
        # each historical observation is assigned to a causally detected
        # stage. calm observations retain only ordinary trading and diffusion;
        # build-up progressively activates precautionary behaviour; acute
        # crisis opens the default/loss mechanisms; recovery decays stress
        # while re-entry and lending repair become available.
        systemic_mechanism_weight = regime_mechanism_weight(
            stage_today,
            confidence_today,
            regime_age_today,
        )
        behavioural_crisis = systemic_mechanism_weight
        # balance_sheet_v11_ai: the empirical-pressure intensity dial that
        # scales constraint targets (funding, haircut, leverage, margin,
        # depth, cash) is nudged by real-world news sentiment on top of the
        # regime detector's own weight. the crisis-probability channel
        # (condition[:, 6] / behavioural_crisis below, which drives
        # policy_support_level, agent beliefs and rollover sensitivity) is
        # deliberately left untouched by sentiment: news tone modulates how
        # hard a detected crisis state bites on constraints, not whether a
        # crisis is detected in the first place. at ai_sentiment_sensitivity
        # == 0 (baseline) ai_sentiment_mechanism_weight is exactly
        # systemic_mechanism_weight, so this is an exact no-op.
        ai_sentiment_mechanism_weight = ai_sentiment_effective_mechanism_weight(
            systemic_mechanism_weight, ai_sentiment_signal[tick], params[:, 24],
        )
        condition[:, :6] = 1.0 + ai_sentiment_mechanism_weight[:, None] * (
            condition[:, :6] - 1.0
        )
        condition[:, 6] = behavioural_crisis
        policy_support_level = update_policy_support_level(
            policy_support_level, condition[:, 6], params[:, 23]
        )
        # covid-only date gate (see setup above): every balance_sheet_v12
        # channel is a structural no-op outside the eligible window,
        # regardless of the calibrated parameter values.
        gated_policy_expansion_intensity = (
            params[:, 21] * policy_date_eligible[tick]
        )
        gated_policy_loss_guarantee_coverage = (
            params[:, 22] * policy_date_eligible[tick]
        )
        # policy_expansion_intensity's own bound ([0, 0.02]) is sized for a
        # per-tick balance-sheet draw rate and is correspondingly tiny; using
        # it directly as a [0, 1] policy-strength dial for the funding-rate
        # and deleveraging-relief channels would cap them at a negligible few
        # percent regardless of calibration. express it as a fraction of its
        # own registered maximum instead, so those channels can reach their
        # documented floors/caps at full calibrated intensity.
        policy_intensity_fraction = (
            gated_policy_expansion_intensity / POLICY_EXPANSION_INTENSITY_MAX
        ).clamp(0.0, 1.0)
        raw_capacity_target = channel_capacity_targets[tick][None].expand(
            batch, -1
        )
        capacity_target = 1.0 + ai_sentiment_mechanism_weight[:, None] * (
            raw_capacity_target - 1.0
        )
        capacity_adjustment_rate = torch.where(
            capacity_target < realised_channel_capacity,
            torch.full_like(realised_channel_capacity, 0.35),
            (0.02 + params[:, 6, None] * 5.0).expand_as(realised_channel_capacity),
        ).clamp(0.0, 0.35)
        realised_channel_capacity += capacity_adjustment_rate * (
            capacity_target - realised_channel_capacity
        )
        update_beliefs(state, condition[:, 6])
        agent_targets = agent_constraint[tick].expand(batch, -1, -1).clone()
        asset_targets = asset_constraint[tick].expand(batch, -1, -1).clone()
        # balance_sheet_v11_ai: agent_targets/asset_targets are the actual
        # per-agent/per-asset constraint arrays consumed by update_constraints
        # below (they override condition[:, :6] entirely whenever supplied,
        # per that function's own agent_targets-is-not-none branch), so the
        # sentiment-adjusted weight must be applied here too, not only to
        # condition[:, :6] above -- an earlier version of this mechanism used
        # systemic_mechanism_weight directly in exactly these lines, which
        # meant the ai-sentiment channel had zero effect on agent behaviour
        # regardless of ai_sentiment_sensitivity, caught via a live isolation
        # check where sensitivity=0.0 and sensitivity=0.3 produced bit-
        # identical gfc output.
        mechanism_weight = ai_sentiment_mechanism_weight[:, None, None]
        agent_targets = 1.0 + mechanism_weight * (agent_targets - 1.0)
        asset_targets = 1.0 + mechanism_weight * (asset_targets - 1.0)
        effective_hoarding_pressure = (
            agent_liquidity_hoarding_pressure[tick][None].expand(batch, -1)
            * ai_sentiment_mechanism_weight[:, None]
        )
        effective_forced_sale_pressure = (
            asset_forced_sale_pressure[tick][None].expand(batch, -1)
            * ai_sentiment_mechanism_weight[:, None]
        )
        update_constraints(
            state, condition, agent_targets=agent_targets, asset_targets=asset_targets,
            safe_asset_mask=safe_asset_mask,
            recovery=recovery_regime[tick].expand(batch),
            target_leverage_adjustment_speed=params[:, 9],
            liquidity_hoarding_pressure=effective_hoarding_pressure,
            policy_expansion_intensity=policy_intensity_fraction,
            policy_support_level=policy_support_level,
        )
        collateral_coverage = apply_repo_collateral_haircuts(
            state, haircut_sensitivity=params[:, 19]
        )
        rollover_cursor, rolled_repo_value, rolled_interbank_value = rollover_funding(
            state, rollover_pool, rollover_cursor, condition[:, 6],
            1.0 + ai_sentiment_mechanism_weight * (
                rollover_multiplier[tick].expand(batch) - 1.0
            ),
            params[:, 8],
            channel_capacity=realised_channel_capacity,
            liquidity_hoarding_pressure=effective_hoarding_pressure,
            collateral_coverage=collateral_coverage,
            acute_secured_rollover_floor=params[:, 15],
        )
        apply_funding_costs(state)
        recompute_balance_sheets(state)
        material_funding_shortfall = (
            state.agent[..., A.FUNDING_SHORTFALL]
            > 0.01 * state.agent[..., A.TOTAL_ASSETS].clamp_min(1e-12)
        )
        funding_shortfall_streak = torch.where(
            material_funding_shortfall,
            funding_shortfall_streak + 1,
            torch.zeros_like(funding_shortfall_streak),
        )
        # treat a material maturity miss as a temporary arrear unless it
        # persists for two trading weeks. this avoids resolving an otherwise
        # solvent institution because several facilities happen to mature on
        # adjacent days, while retaining a genuine liquidity-default channel.
        persistent_funding_shortfall = funding_shortfall_streak >= 10
        compute_margin_calls(state)
        detect_constraint_breaches(state)
        defaults_before = state.agent[..., A.DEFAULT_STATUS].eq(1)
        # requiring three consecutive classified crisis observations prevents
        # a one-day regime transition from producing a discontinuous default
        # cascade across otherwise viable institutions.
        default_enabled = (
            (systemic_crisis_streak >= 3)
            & (confidence_today >= 0.75)
        )
        # the persistence-based gate above is tuned for slow-burn, sustained
        # crises. a short, severe funding-market dislocation (e.g. a technical
        # repo-market squeeze) can be resolved by official intervention within
        # days, long before ten ticks of shortfall or a full systemic-crisis
        # classification accrue. this parallel pathway instead responds to
        # shortfall *severity*: the calibrated sensitivity lowers the fraction
        # of assets that counts as "severe" from an inert 10% baseline (never
        # firing at the default parameter value) down to 2%, and only
        # requires two ticks of persistence and a buildup-or-higher regime.
        acute_severity_threshold = (
            0.10 - 0.08 * params[:, 18]
        ).clamp_min(0.02)
        severe_funding_shortfall = (
            state.agent[..., A.FUNDING_SHORTFALL]
            > acute_severity_threshold[:, None]
            * state.agent[..., A.TOTAL_ASSETS].clamp_min(1e-12)
        )
        acute_liquidity_eligible = (
            severe_funding_shortfall
            & funding_shortfall_streak.ge(2)
            & raw_public_crisis.ge(0.10)[:, None]
        )
        # a solvent institution with a persistent maturity mismatch, or an
        # acutely severe shortfall, receives a capped official-sector
        # liquidity bridge before resolution. the bridge converts private
        # short-term funding into other_liabilities, so it neither injects
        # equity nor conceals genuine insolvency.
        facility_remaining = (
            1.00 * initial_agent_assets - emergency_liquidity_support_by_agent
        ).clamp_min(0.0)
        facility_draw = apply_emergency_liquidity_facility(
            state,
            (persistent_funding_shortfall & default_enabled[:, None])
            | acute_liquidity_eligible,
            facility_remaining,
        )
        emergency_liquidity_support_by_agent += facility_draw
        policy_expansion_remaining = (
            POLICY_EXPANSION_CUMULATIVE_CAP_FRACTION * initial_agent_assets
            - policy_expansion_by_agent
        ).clamp_min(0.0)
        policy_expansion_draw = apply_policy_driven_balance_sheet_expansion(
            state,
            policy_support_level,
            gated_policy_expansion_intensity,
            policy_expansion_eligible,
            policy_expansion_remaining,
        )
        policy_expansion_by_agent += policy_expansion_draw
        fully_bridged = (
            facility_draw.gt(0.0)
            & state.agent[..., A.FUNDING_SHORTFALL].le(1e-12)
        )
        funding_shortfall_streak = torch.where(
            fully_bridged,
            torch.zeros_like(funding_shortfall_streak),
            funding_shortfall_streak,
        )
        persistent_funding_shortfall = (
            funding_shortfall_streak >= 10
        ) & (
            state.agent[..., A.FUNDING_SHORTFALL]
            > 0.01 * state.agent[..., A.TOTAL_ASSETS].clamp_min(1e-12)
        )
        pretrade_eligible = state.agent[
            ..., A.ORDINARY_TRADING_ELIGIBLE
        ].eq(1) & ~defaults_before
        insolvency_default_trigger_total += (
            pretrade_eligible & state.agent[..., A.EQUITY].le(0.0)
        ).sum(1).to(torch.float64)
        funding_arrear_default_trigger_total += (
            pretrade_eligible
            & persistent_funding_shortfall
            & default_enabled[:, None]
        ).sum(1).to(torch.float64)
        funding_cost_default_trigger_total += (
            pretrade_eligible
            & default_enabled[:, None]
            & (
                state.agent[..., A.UNPAID_FUNDING_COST]
                > 0.005 * state.agent[..., A.TOTAL_ASSETS].clamp_min(1e-12)
            )
        ).sum(1).to(torch.float64)
        pretrade_defaults = detect_defaults(
            state, include_margin=False, equity_buffer_sensitivity=params[:, 11],
            default_enabled=default_enabled,
            funding_default_eligible=persistent_funding_shortfall,
        )
        resolution_agents_today = torch.zeros_like(pretrade_defaults)
        resolution_capital_today = torch.zeros(
            batch, dtype=torch.float64, device=dev
        )
        if enable_systemic_resolution:
            cash_before_resolution = state.agent[..., A.CASH].clone()
            pretrade_resolution_agents = apply_government_bailout_reentry(
                state,
                default_enabled,
                recapitalisation_ratio=(
                    systemic_resolution_capital_ratio * params[:, 20]
                ),
                return_agent_mask=True,
            )
            pretrade_resolution_injection = (
                state.agent[..., A.CASH] - cash_before_resolution
            ).clamp_min(0.0).sum(1)
            resolution_agents_today |= pretrade_resolution_agents
            resolution_capital_today += pretrade_resolution_injection
            systemic_resolution_reentry_total += (
                pretrade_resolution_agents.to(torch.float64).sum(1)
            )
            systemic_resolution_capital_injection_total += (
                pretrade_resolution_injection
            )
            bailout_reentry_total += (
                pretrade_resolution_agents.to(torch.float64).sum(1)
            )
            pretrade_defaults &= ~pretrade_resolution_agents
        propagate_default_cascade(
            state, pretrade_defaults, equity_buffer_sensitivity=params[:, 11],
            default_enabled=default_enabled,
            funding_default_eligible=persistent_funding_shortfall,
        )
        # temporary regulatory relief (balance_sheet_v12): slows, but does not
        # eliminate, forced-deleveraging execution speed while policy support
        # is active. capped at policy_deleveraging_relief_cap so full
        # calibrated intensity cannot switch off forced selling entirely.
        # params[:, 14] itself (one of the 13 frozen gfc parameters) is
        # unchanged; only this effective, policy-adjusted value is passed
        # downstream.
        effective_deleveraging_execution_speed = policy_adjusted_deleveraging_speed(
            params[:, 14], policy_intensity_fraction, policy_support_level,
            POLICY_DELEVERAGING_RELIEF_CAP,
        )
        sell_orders, buy_orders, forced_orders, repayment_target = generate_orders(
            state,
            safe_asset_mask,
            recovery_indicator[tick].expand(batch),
            params[:, 7],
            forced_liquidation_intensity=params[:, 10],
            asset_forced_sale_pressure=effective_forced_sale_pressure,
            deleveraging_execution_speed=effective_deleveraging_execution_speed,
        )
        forced_sale_ticks += forced_orders.sum(dim=(1, 2)).gt(1e-12).to(torch.float64)
        volatility_multiplier = regime_volatility_multiplier(stage_today)
        daily_sigma = (
            volatility_multiplier
            * float(stochastic_scale)
            * time_step_days[tick].sqrt()
            if stochastic
            else torch.zeros_like(volatility_multiplier)
        )
        innovation = geometric_brownian_return(
            shocks[:, tick],
            daily_sigma,
        )
        # the raw exogenous signal is 1.0 unless empirical crisis intensity
        # is decelerating while still elevated (see build_policy_support_
        # multiplier). the calibrated strength parameter scales how much of
        # that deviation the simulation actually receives, so this channel
        # has no effect at all unless gfc calibration finds support for it.
        effective_policy_support = (
            1.0
            + params[:, 17]
            * (policy_support_multiplier[tick].expand(batch) - 1.0)
        ).clamp(1.0, 3.0)
        apply_price_impact(
            state, sell_orders, buy_orders,
            shock_indicator=(
                asset_shock_indicator[tick].expand(batch, -1)
                * ai_sentiment_mechanism_weight[:, None]
            ),
            recovery_indicator=recovery_indicator[tick].expand(batch),
            connectedness=connectedness_matrix[tick].expand(batch, -1, -1),
            calibration=return_calibration,
            policy_support=effective_policy_support,
            demand_multiplier=fundamental_demand_multiplier[tick].expand(batch),
            public_crisis=condition[:, 6],
            market_stress_weight=ai_sentiment_mechanism_weight,
            stabilising_participation_rate=params[:, 5],
            market_depth_price_impact_scale=params[:, 12],
            innovation=innovation,
        )
        forced_filled = settle_batch(state, sell_orders, buy_orders, forced_orders)
        apply_deleveraging_repayments(state, repayment_target, forced_filled)
        settle_margin_calls(state)
        recompute_balance_sheets(state)
        compute_margin_calls(state)
        settle_margin_calls(state)
        recompute_balance_sheets(state)
        # credit guarantee (balance_sheet_v12): official loss guarantees
        # (ppp/main street/ccyb-style relief) reduce recognised impairment
        # during the guarantee period without eliminating underlying borrower
        # distress -- credit_loss_write_down_intensity itself (one of the 13
        # frozen gfc parameters) is unchanged; only this effective,
        # policy-adjusted rate is passed downstream.
        effective_credit_loss_write_down_intensity = policy_adjusted_credit_loss_intensity(
            params[:, 13], gated_policy_loss_guarantee_coverage, policy_support_level,
        )
        apply_credit_loss_write_downs(
            state,
            # credit impairment is recognised only inside the actual acute
            # event window and after the day's mark-to-market.  this ordering
            # keeps independent credit losses separate from the warning/buildup
            # regime and lets the reserve use the balance sheet that actually
            # exists at the end of the trading day.
            condition[:, 6]
            * systemic_crisis_today.to(condition.dtype)
            * float(tick >= acute_crisis_start),
            effective_credit_loss_write_down_intensity,
            # the aggregate reserve may absorb up to 65% of initial equity, but
            # no new provision may push an individual agent below a positive
            # 2% capital ratio. genuine insolvency caused by market, funding or
            # counterparty losses is still detected immediately below.
            maximum_reserve=0.65 * initial_agent_equity,
            minimum_remaining_equity=(
                0.02 * state.agent[..., A.TOTAL_ASSETS].clamp_min(0.0)
            ),
        )
        recompute_balance_sheets(state)
        detect_constraint_breaches(state)
        leverage_breach_agent_ticks += state.agent[..., A.BREACH_LEVERAGE].gt(1e-12).to(torch.float64).sum(1)
        margin_breach_agent_ticks += state.agent[..., A.BREACH_MARGIN].gt(1e-12).to(torch.float64).sum(1)
        cash_breach_agent_ticks += state.agent[..., A.BREACH_CASH].gt(1e-12).to(torch.float64).sum(1)
        equity_buffer = params[:, 11, None] * state.agent[..., A.TOTAL_ASSETS].clamp_min(0.0)
        equity_buffer_agent_ticks += state.agent[..., A.EQUITY].le(equity_buffer).to(torch.float64).sum(1)
        default_agent_ticks += state.agent[..., A.DEFAULT_STATUS].eq(1).to(torch.float64).sum(1)
        posttrade_existing_defaults = state.agent[
            ..., A.DEFAULT_STATUS
        ].eq(1)
        posttrade_eligible = state.agent[
            ..., A.ORDINARY_TRADING_ELIGIBLE
        ].eq(1) & ~posttrade_existing_defaults
        insolvency_default_trigger_total += (
            posttrade_eligible & state.agent[..., A.EQUITY].le(0.0)
        ).sum(1).to(torch.float64)
        funding_arrear_default_trigger_total += (
            posttrade_eligible
            & persistent_funding_shortfall
            & default_enabled[:, None]
        ).sum(1).to(torch.float64)
        funding_cost_default_trigger_total += (
            posttrade_eligible
            & default_enabled[:, None]
            & (
                state.agent[..., A.UNPAID_FUNDING_COST]
                > 0.005 * state.agent[..., A.TOTAL_ASSETS].clamp_min(1e-12)
            )
        ).sum(1).to(torch.float64)
        margin_default_trigger_total += (
            posttrade_eligible
            & default_enabled[:, None]
            & (
                state.agent[..., A.UNPAID_MARGIN_CALL]
                > 0.01 * state.agent[..., A.TOTAL_ASSETS].clamp_min(1e-12)
            )
        ).sum(1).to(torch.float64)
        posttrade_defaults = detect_defaults(
            state, equity_buffer_sensitivity=params[:, 11],
            default_enabled=default_enabled,
            funding_default_eligible=persistent_funding_shortfall,
        )
        if enable_systemic_resolution:
            cash_before_resolution = state.agent[..., A.CASH].clone()
            posttrade_resolution_agents = apply_government_bailout_reentry(
                state,
                default_enabled,
                recapitalisation_ratio=(
                    systemic_resolution_capital_ratio * params[:, 20]
                ),
                return_agent_mask=True,
            )
            posttrade_resolution_injection = (
                state.agent[..., A.CASH] - cash_before_resolution
            ).clamp_min(0.0).sum(1)
            resolution_agents_today |= posttrade_resolution_agents
            resolution_capital_today += posttrade_resolution_injection
            systemic_resolution_reentry_total += (
                posttrade_resolution_agents.to(torch.float64).sum(1)
            )
            systemic_resolution_capital_injection_total += (
                posttrade_resolution_injection
            )
            bailout_reentry_total += (
                posttrade_resolution_agents.to(torch.float64).sum(1)
            )
            posttrade_defaults &= ~posttrade_resolution_agents
        propagate_default_cascade(
            state, posttrade_defaults, equity_buffer_sensitivity=params[:, 11],
            default_enabled=default_enabled,
            funding_default_eligible=persistent_funding_shortfall,
        )
        if enable_bailout_reentry:
            bailout_agents = apply_government_bailout_reentry(
                state,
                recovery_indicator[tick].expand(batch),
                recapitalisation_ratio=(
                    bailout_recapitalisation_ratio * params[:, 20]
                ),
                return_agent_mask=True,
            )
            bailout_reentry_total += bailout_agents.to(torch.float64).sum(1)
            supported_agents = bailout_agents | resolution_agents_today
            bailout_edges = (
                supported_agents[:, state.lender_index]
                | supported_agents[:, state.borrower_index]
            )
            guaranteed_capacity = realised_channel_capacity + 0.25 * (
                1.0 - realised_channel_capacity
            ).clamp_min(0.0)
            realised_channel_capacity = torch.where(
                bailout_edges, guaranteed_capacity, realised_channel_capacity
            )
        else:
            bailout_agents = None
            supported_agents = resolution_agents_today
        restore_channel_lending(
            state,
            realised_channel_capacity,
            initial_collateral_quantity,
            crisis=condition[:, 6],
            recovery=recovery_indicator[tick].expand(batch),
            bailout_agents=supported_agents,
            recovery_rate=params[:, 6],
            liquidity_hoarding_pressure=effective_hoarding_pressure,
        )
        recovery_rebuilding_today = apply_recovery_balance_sheet_rebuilding(
            state,
            initial_agent_assets,
            initial_agent_equity,
            balance_sheet_recovery_indicator[tick].expand(batch),
            params[:, 16],
        )
        recovery_balance_sheet_rebuilding_total += recovery_rebuilding_today
        recompute_balance_sheets(state)
        defaults_after = state.agent[..., A.DEFAULT_STATUS].eq(1)
        new_default_agent_total += (defaults_after & ~defaults_before).to(torch.float64).sum(1)
        if invariant_frequency != 0 and (tick + 1) % max(1, int(invariant_frequency)) == 0:
            check_invariants(state)
        price_history.append(state.asset[..., J.PRICE].clone())
        aggregate_assets = state.agent[..., A.TOTAL_ASSETS].sum(1)
        aggregate_equity = state.agent[..., A.EQUITY].sum(1)
        aggregate_liabilities = state.agent[..., A.LIABILITIES].sum(1)
        aggregate_history["aggregate_assets"].append(aggregate_assets)
        aggregate_history["aggregate_equity"].append(aggregate_equity)
        aggregate_history["aggregate_leverage"].append(
            torch.where(
                aggregate_equity > 1e-9,
                (aggregate_assets / aggregate_equity).clamp(max=100.0),
                torch.full_like(aggregate_assets, 100.0),
            )
        )
        aggregate_history["short_term_funding"].append(
            state.agent[..., A.REPO_BORROWING].sum(1)
            + state.agent[..., A.INTERBANK_BORROWING].sum(1)
            + state.agent[..., A.WHOLESALE_FUNDING].sum(1)
        )
        aggregate_history["secured_financing"].append(
            state.agent[..., A.REPO_BORROWING].sum(1)
        )
        minimum_assets = torch.minimum(minimum_assets, aggregate_assets)
        minimum_equity = torch.minimum(minimum_equity, aggregate_equity)
        minimum_leverage = torch.minimum(
            minimum_leverage,
            torch.where(
                aggregate_equity > 1e-9,
                (aggregate_assets / aggregate_equity).clamp(max=100.0),
                torch.full_like(aggregate_assets, 100.0),
            ),
        )
        minimum_secured = torch.minimum(
            minimum_secured,
            state.agent[..., A.REPO_BORROWING].sum(1),
        )
        agent_asset_base = state.agent[..., A.TOTAL_ASSETS].clamp_min(1e-12)
        severe = (
            (state.agent[..., A.DEFAULT_STATUS] == 1)
            | (state.agent[..., A.EQUITY] / agent_asset_base < 0.02)
        )
        aggregate_history["severe_distress_share"].append(
            severe.to(torch.float64).mean(1)
        )
        active_edges = (
            state.exposure[..., E.IS_ACTIVE].eq(1)
            & state.exposure[..., E.VALUE].gt(1e-12)
        )
        repo_edge_mask = state.exposure_type_index.eq(0)[None]
        interbank_edge_mask = ~repo_edge_mask
        _funding_weights = (
            state.agent[..., A.REPO_BORROWING]
            + state.agent[..., A.INTERBANK_BORROWING]
            + state.agent[..., A.WHOLESALE_FUNDING]
        )
        _funding_total = aggregate_history["short_term_funding"][-1].clamp_min(1e-12)
        _funding_weighted_rate = (
            state.agent[..., A.CURRENT_FUNDING_COST_RATE] * _funding_weights
        ).sum(1) / _funding_total
        diagnostic_values = {
            "short_term_funding": aggregate_history["short_term_funding"][-1],
            "aggregate_assets": aggregate_assets,
            "aggregate_equity": aggregate_equity,
            "aggregate_cash": state.agent[..., A.CASH].sum(1),
            "aggregate_cash_required": state.agent[..., A.CASH_REQUIRED].sum(1),
            "aggregate_leverage": aggregate_history["aggregate_leverage"][-1],
            "funding_weighted_rate": _funding_weighted_rate,
            # funding-weighted cross-sectional dispersion of agents' own
            # funding cost rates: widens when the crisis stresses some
            # borrowers much more than others, a signal a pure mean rate
            # cannot carry.
            "funding_rate_dispersion": torch.sqrt(
                (
                    _funding_weights
                    * (
                        state.agent[..., A.CURRENT_FUNDING_COST_RATE]
                        - _funding_weighted_rate[:, None]
                    ) ** 2
                ).sum(1) / _funding_total
            ),
            # mean collateral haircut across assets: rises when the market
            # depth/haircut mechanism tightens collateral terms system-wide.
            "aggregate_collateral_haircut": state.asset[..., J.COLLATERAL_HAIRCUT].mean(1),
            "severe_distress_share": aggregate_history[
                "severe_distress_share"
            ][-1],
            "repo_stock": state.agent[..., A.REPO_BORROWING].sum(1),
            "interbank_stock": state.agent[..., A.INTERBANK_BORROWING].sum(1),
            # gross rollover flow this tick (value of maturing edges
            # successfully refinanced), as distinct from the stock levels
            # above. observed eonia/sofr "transaction volume" series are
            # flows; the stock diagnostics were the only thing available to
            # compare them against until now (2026-08-02).
            "gross_repo_rollover_volume": rolled_repo_value,
            "gross_interbank_rollover_volume": rolled_interbank_value,
            "active_repo_edges": (active_edges & repo_edge_mask).sum(1).to(torch.float64),
            "active_interbank_edges": (
                active_edges & interbank_edge_mask
            ).sum(1).to(torch.float64),
            "funding_shortfall": state.agent[..., A.FUNDING_SHORTFALL].sum(1),
            "cumulative_funding_withdrawal": state.exposure[
                ..., E.CUMULATIVE_FUNDING_WITHDRAWAL
            ].sum(1),
            "default_share": state.agent[..., A.DEFAULT_STATUS].eq(1).to(torch.float64).mean(1),
            "new_default_count": (defaults_after & ~defaults_before).sum(1).to(torch.float64),
            "detected_regime_code": stage_today.to(torch.float64),
            "regime_confidence": confidence_today,
            "regime_mechanism_weight": systemic_mechanism_weight,
            "brownian_volatility_multiplier": volatility_multiplier,
            "brownian_effective_sigma": daily_sigma,
            "behavioural_crisis_intensity": behavioural_crisis,
            "systemic_default_gate": default_enabled.to(torch.float64),
            "leverage_breach_share": state.agent[..., A.BREACH_LEVERAGE].gt(1e-12).to(torch.float64).mean(1),
            "cash_breach_share": state.agent[..., A.BREACH_CASH].gt(1e-12).to(torch.float64).mean(1),
            "margin_breach_share": state.agent[..., A.BREACH_MARGIN].gt(1e-12).to(torch.float64).mean(1),
            "credit_loss_reserve": state.agent[..., A.CREDIT_LOSS_RESERVE].sum(1),
            "cumulative_funding_costs": state.agent[..., A.CUMULATIVE_FUNDING_COSTS].sum(1),
            "cumulative_default_losses": state.exposure[..., E.CUMULATIVE_DEFAULT_LOSS].sum(1),
            "forced_sale_value": (
                forced_orders * state.asset[:, None, :, J.PRICE]
            ).sum(dim=(1, 2)),
            "deleveraging_repayment_target": repayment_target.sum(1),
            "bailout_reentry_count": (
                supported_agents.to(torch.float64).sum(1)
            ),
            "emergency_liquidity_facility_draw": facility_draw.sum(1),
            "policy_expansion_draw": policy_expansion_draw.sum(1),
            "cumulative_policy_expansion": policy_expansion_by_agent.sum(1),
            "systemic_resolution_count": (
                resolution_agents_today.to(torch.float64).sum(1)
            ),
            "systemic_resolution_capital_injection": resolution_capital_today,
            "cumulative_recovery_balance_sheet_rebuilding": (
                recovery_balance_sheet_rebuilding_total
            ),
        }
        for key, value in diagnostic_values.items():
            diagnostic_history[key].append(value)
        class_rows = []
        for class_index in range(len(compiled["category_indexes"]["agent_class"])):
            class_mask = compiled["agent_class_index"].to(dev).eq(class_index)
            class_agent = state.agent[:, class_mask]
            class_assets = class_agent[..., A.TOTAL_ASSETS].sum(1)
            class_equity = class_agent[..., A.EQUITY].sum(1)
            class_rows.append(torch.stack((
                class_assets,
                class_equity,
                class_assets / class_equity.clamp_min(1e-12),
                class_agent[..., A.CASH].sum(1),
                class_agent[..., A.REPO_BORROWING].sum(1),
                class_agent[..., A.DEFAULT_STATUS].eq(1).to(torch.float64).mean(1),
            ), dim=1))
        class_diagnostic_history.append(torch.stack(class_rows, dim=1))
        asset_diagnostic_history.append(torch.stack((
            state.asset[..., J.MARKET_DEPTH]
            / state.asset[..., J.BASE_MARKET_DEPTH].clamp_min(1e-12),
            state.asset[..., J.COLLATERAL_HAIRCUT],
            state.asset[..., J.MARGIN_REQUIREMENT],
            state.asset[..., J.PRICE_RETURN],
            state.asset[..., J.SELL_ORDER_QUANTITY]
            * state.asset[..., J.PRICE],
        ), dim=2))
        if capture_snapshots:
            snapshots.append(torch.stack((
                (state.agent[..., A.DEFAULT_STATUS] == 1).sum(1).to(torch.float64),
                state.agent[..., A.TOTAL_ASSETS].sum(1),
                state.agent[..., A.LIABILITIES].sum(1),
                state.agent[..., A.EQUITY].sum(1),
                state.exposure[..., E.VALUE].sum(1),
                state.agent[..., A.CASH].sum(1),
                state.asset[..., J.PRICE_RETURN].amin(1),
            ), dim=1))
        if capture_full_state:
            for key in full:
                full[key].append(getattr(state, key).clone())
        completed_ticks = tick + 1
        if progress_interval_ticks and (
            completed_ticks == 1
            or completed_ticks % max(1, int(progress_interval_ticks)) == 0
            or completed_ticks == tick_count
        ):
            elapsed = time.monotonic() - simulation_started_at
            ticks_per_second = completed_ticks / max(elapsed, 1e-9)
            remaining_seconds = (tick_count - completed_ticks) / max(ticks_per_second, 1e-9)
            allocated = torch.cuda.memory_allocated(dev) / 1024**3 if dev.type == "cuda" else 0.0
            reserved = torch.cuda.memory_reserved(dev) / 1024**3 if dev.type == "cuda" else 0.0
            if dev.type == "cuda":
                free_bytes, total_bytes = torch.cuda.mem_get_info(dev)
                device_used = (total_bytes - free_bytes) / 1024**3
                total_memory = total_bytes / 1024**3
            else:
                device_used = total_memory = 0.0
            print(
                f"  [{progress_label}] tick {completed_ticks:,}/{tick_count:,} "
                f"({completed_ticks / max(tick_count, 1):.0%}), "
                f"elapsed={time.strftime('%H:%M:%S', time.gmtime(elapsed))}, "
                f"ETA={time.strftime('%H:%M:%S', time.gmtime(remaining_seconds))}, "
                f"{ticks_per_second:.1f} ticks/s, "
                f"GPU tensors={allocated:.2f} GiB allocated/{reserved:.2f} GiB reserved, "
                f"device={device_used:.2f}/{total_memory:.2f} GiB used",
                flush=True,
            )
            # candidate 1 is a deliberately fixed economic baseline and can be
            # structurally poor. before endpoint scoring begins, show the first
            # interpretable structural anchor instead of making the live
            # dashboard look like the calibration itself selected the baseline.
            dashboard_leader = 1 if count > 1 else 0
            dashboard_targets = None
            if target_table is not None:
                requested_names = target_table["target_name"].tolist()
                baseline_window = _window_slice(compiled, "pre_crisis_baseline")
                crisis_window = _window_slice(compiled, "acute_crisis")
                crisis_end_so_far = min(completed_ticks, crisis_window.stop or 0)
                if (
                    baseline_window.stop
                    and crisis_window.start is not None
                    and completed_ticks >= baseline_window.stop
                    and crisis_end_so_far > crisis_window.start
                ):
                    def partial_event(series_values, *, depletion=False):
                        path = torch.stack(series_values, dim=1)
                        baseline_value = path[:, baseline_window].mean(1).clamp_min(1e-12)
                        crisis_minimum = path[:, crisis_window.start:crisis_end_so_far].amin(1)
                        return (
                            1.0 - crisis_minimum / baseline_value
                            if depletion
                            else crisis_minimum / baseline_value - 1.0
                        )

                    provisional_by_name = {
                        "secured_financing_contraction": partial_event(
                            aggregate_history["secured_financing"]
                        ),
                        "aggregate_asset_contraction": partial_event(
                            aggregate_history["aggregate_assets"]
                        ),
                        "equity_depletion": partial_event(
                            aggregate_history["aggregate_equity"], depletion=True
                        ),
                        "leverage_contraction": partial_event(
                            aggregate_history["aggregate_leverage"]
                        ),
                    }
                else:
                    provisional_by_name = {}
                if all(name in provisional_by_name for name in requested_names):
                    dashboard_targets = torch.stack(
                        [provisional_by_name[name] for name in requested_names], dim=1
                    ).reshape(count, seed_count, -1)
                    provisional = dashboard_targets.mean(1)
                    observed = torch.as_tensor(
                        target_table["observed_value"].to_numpy(dtype=float),
                        dtype=provisional.dtype,
                        device=dev,
                    )
                    scales = torch.as_tensor(
                        target_table["normalisation_scale"].to_numpy(dtype=float),
                        dtype=provisional.dtype,
                        device=dev,
                    ).clamp_min(1e-12)
                    standardised_error = (provisional - observed) / scales
                    running_rmse = standardised_error.square().mean(1).sqrt()
                    target_accuracy = (
                        torch.exp(-standardised_error.abs()) * 100.0
                    )
                    minimum_target_accuracy = target_accuracy.min(dim=1).values
                    floor_excess = (
                        standardised_error.abs()
                        - MINIMUM_TARGET_ACCURACY_ERROR
                    ).clamp_min(0.0)
                    floor_infeasible = floor_excess.gt(0.0).any(dim=1)
                    provisional_floor_penalty = torch.where(
                        floor_infeasible,
                        TARGET_FLOOR_BASE_PENALTY
                        + TARGET_FLOOR_EXCESS_WEIGHT
                        * floor_excess.sum(dim=1),
                        torch.zeros_like(running_rmse),
                    )
                    provisional_aggregates = torch.stack(
                        (
                            torch.stack(
                                aggregate_history["secured_financing"],
                                dim=1,
                            ),
                            torch.stack(
                                aggregate_history["aggregate_assets"],
                                dim=1,
                            ),
                            torch.stack(
                                aggregate_history["aggregate_equity"],
                                dim=1,
                            ),
                            torch.stack(
                                aggregate_history["aggregate_leverage"],
                                dim=1,
                            ),
                        ),
                        dim=2,
                    )
                    provisional_recovery_penalty = (
                        dynamic_recovery_plausibility_penalty(
                            provisional_aggregates,
                            baseline_window,
                            slice(
                                crisis_window.start,
                                crisis_end_so_far,
                            ),
                            _window_slice(
                                compiled,
                                "early_recovery_evaluation",
                            ),
                        )
                        .reshape(count, seed_count)
                        .mean(1)
                    )
                    running_objective = (
                        running_rmse
                        + provisional_floor_penalty
                        + provisional_recovery_penalty
                    )
                    provisional_leader = int(
                        running_objective.argmin().item()
                    )
                    dashboard_leader = provisional_leader
                    average_accuracy = (
                        torch.exp(-standardised_error[provisional_leader].abs()).mean()
                        * 100.0
                    )
                    target_text = ", ".join(
                        f"{name}={value:.4f}"
                        for name, value in zip(
                            requested_names,
                            provisional[provisional_leader].detach().cpu().tolist(),
                            strict=True,
                        )
                    )
                    print(
                        f"    Provisional leader: candidate {provisional_leader + 1}, "
                        f"normalised RMSE={float(running_rmse[provisional_leader]):.4f}, "
                        "minimum target accuracy="
                        f"{float(minimum_target_accuracy[provisional_leader]):.1f}% "
                        f"({'PASS' if not bool(floor_infeasible[provisional_leader]) else 'FAIL'}), "
                        "target-floor penalty="
                        f"{float(provisional_floor_penalty[provisional_leader]):.4f}, "
                        "dynamic-recovery penalty="
                        f"{float(provisional_recovery_penalty[provisional_leader]):.4f}, "
                        f"average accuracy={float(average_accuracy):.1f}% | {target_text}",
                        flush=True,
                    )
                    if early_stop_catastrophic_rmse is not None:
                        threshold = float(early_stop_catastrophic_rmse)
                        contraction_columns = torch.tensor(
                            [
                                name != "equity_depletion"
                                for name in requested_names
                            ],
                            dtype=torch.bool,
                            device=dev,
                        )
                        irreversible = torch.where(
                            contraction_columns[None],
                            standardised_error < -threshold,
                            standardised_error > threshold,
                        )
                        if bool(irreversible.any(dim=1).all()):
                            print(
                                f"    EARLY STOP: every candidate has irreversibly "
                                f"overshot at least one target by >{threshold:g} "
                                "normalisation units.",
                                flush=True,
                            )
                            break
                else:
                    print(
                        "    Provisional leader: waiting for the acute-crisis "
                        "event window; pre-crisis ticks are not scored.",
                        flush=True,
                    )
            if (
                live_figure_dir is not None
                and live_data_dir is not None
                and (
                    completed_ticks % max(1, int(live_update_interval_ticks)) == 0
                    or completed_ticks == tick_count
                )
            ):
                try:
                    dashboard_figure, dashboard_data = _save_live_tick_dashboard(
                        compiled=compiled,
                        price_history=price_history,
                        aggregate_history=aggregate_history,
                        diagnostic_history=diagnostic_history,
                        class_diagnostic_history=class_diagnostic_history,
                        asset_diagnostic_history=asset_diagnostic_history,
                        conditions=conditions,
                        completed_ticks=completed_ticks,
                        candidate_index=dashboard_leader,
                        seed_count=seed_count,
                        target_table=target_table,
                        provisional_seed_targets=dashboard_targets,
                        progress_label=progress_label,
                        figure_dir=live_figure_dir,
                        data_dir=live_data_dir,
                    )
                except Exception as dashboard_error:
                    print(
                        f"    Live dashboard update skipped (non-fatal): "
                        f"{dashboard_error!r}",
                        flush=True,
                    )
                else:
                    print(
                        f"    Live dashboard updated: {dashboard_figure}\n"
                        f"    Live dashboard data: {dashboard_data}",
                        flush=True,
                    )

    price_path = torch.stack(price_history, dim=1)
    executed_tick_count = price_path.shape[1]
    agent_tick_denominator = max(executed_tick_count * state.agent.shape[1], 1)
    funding_withdrawal_total = (
        state.exposure[..., E.CUMULATIVE_FUNDING_WITHDRAWAL].sum(1) - funding_withdrawal_base
    ).clamp_min(0.0)
    initial_exposure_total = state.exposure[..., E.INITIAL_VALUE].sum(1).clamp_min(1e-12)
    activation_names = (
        "funding_withdrawal_total",
        "funding_withdrawal_share_initial_exposure",
        "forced_liquidation_tick_share",
        "leverage_constrained_agent_tick_share",
        "cash_constrained_agent_tick_share",
        "margin_constrained_agent_tick_share",
        "equity_buffer_agent_tick_share",
        "default_agent_tick_share",
        "new_default_agent_count_total",
        "new_default_agent_tick_share",
        "final_cumulative_default_share",
        "government_bailout_reentry_count_total",
        "insolvency_default_trigger_count_total",
        "persistent_funding_arrear_trigger_count_total",
        "funding_cost_default_trigger_count_total",
        "margin_default_trigger_count_total",
        "emergency_liquidity_facility_support_total",
        "systemic_resolution_reentry_count_total",
        "systemic_resolution_capital_injection_total",
        "recovery_balance_sheet_rebuilding_total",
    )
    activation_diagnostics = torch.stack((
        funding_withdrawal_total,
        funding_withdrawal_total / initial_exposure_total,
        forced_sale_ticks / max(executed_tick_count, 1),
        leverage_breach_agent_ticks / agent_tick_denominator,
        cash_breach_agent_ticks / agent_tick_denominator,
        margin_breach_agent_ticks / agent_tick_denominator,
        equity_buffer_agent_ticks / agent_tick_denominator,
        default_agent_ticks / agent_tick_denominator,
        new_default_agent_total,
        new_default_agent_total / agent_tick_denominator,
        state.agent[..., A.DEFAULT_STATUS].eq(1).to(torch.float64).mean(1),
        bailout_reentry_total,
        insolvency_default_trigger_total,
        funding_arrear_default_trigger_total,
        funding_cost_default_trigger_total,
        margin_default_trigger_total,
        emergency_liquidity_support_by_agent.sum(1),
        systemic_resolution_reentry_total,
        systemic_resolution_capital_injection_total,
        recovery_balance_sheet_rebuilding_total,
    ), dim=1)
    moment_names: tuple[str, ...] = CALIBRATION_MOMENT_NAMES
    loss_diagnostics = None
    moments = calibration_moments(
        state,
        initial_prices,
        initial_holdings,
        initial_depth,
        price_path,
        forced_sale_ticks,
    )
    loss = None
    replica_loss = None
    if target_table is not None:
        target_names = target_table["target_name"].tolist()
        empirical_inputs = EmpiricalMomentInputs(
            price_path=price_path,
            asset_ids=list(compiled["asset_ids"]),
            aggregate_assets=torch.stack(aggregate_history["aggregate_assets"], dim=1),
            aggregate_leverage=torch.stack(aggregate_history["aggregate_leverage"], dim=1),
            short_term_funding=torch.stack(aggregate_history["short_term_funding"], dim=1),
            secured_financing=torch.stack(aggregate_history["secured_financing"], dim=1),
            aggregate_equity=torch.stack(aggregate_history["aggregate_equity"], dim=1),
            severe_distress_share=torch.stack(aggregate_history["severe_distress_share"], dim=1),
            baseline_slice=(
                baseline_slice
                if baseline_slice is not None
                else _window_slice(compiled, "pre_crisis_baseline")
            ),
            crisis_slice=(
                crisis_slice
                if crisis_slice is not None
                else _window_slice(compiled, "acute_crisis")
            ),
        )
        moment_name_list, moments = compute_empirical_moments(empirical_inputs, target_names)
        moment_names = tuple(moment_name_list)
        replica_loss, loss_diagnostics = named_empirical_loss(
            moment_name_list,
            moments,
            target_table,
            failed=state.failed,
            violations=state.violation_count,
        )
        aggregate_paths = torch.stack(
            (
                empirical_inputs.secured_financing,
                empirical_inputs.aggregate_assets,
                empirical_inputs.aggregate_equity,
                empirical_inputs.aggregate_leverage,
            ),
            dim=2,
        )
        recovery_path_penalty = dynamic_recovery_plausibility_penalty(
            aggregate_paths,
            empirical_inputs.baseline_slice,
            empirical_inputs.crisis_slice,
            _window_slice(compiled, "early_recovery_evaluation"),
        )
        recovery_metric_names = (
            "recovery_gap_closure_secured_financing",
            "recovery_gap_closure_aggregate_assets",
            "recovery_gap_closure_aggregate_equity",
            "recovery_gap_closure_aggregate_leverage",
            "early_recovery_post_score_leverage_peak",
            "early_recovery_terminal_absolute_leverage_deviation",
        )
        early_recovery_slice = _window_slice(
            compiled, "early_recovery_evaluation"
        )
        recovery_metrics_available = bool(
            early_recovery_slice.stop is not None
            and int(early_recovery_slice.stop) <= executed_tick_count
            and int(early_recovery_slice.stop) > int(
                early_recovery_slice.start or 0
            )
            and int(early_recovery_slice.start or 0) >= int(
                empirical_inputs.crisis_slice.stop or 0
            )
        )
        if recovery_metrics_available:
            recovery_metrics = recovery_plausibility_metrics(
                aggregate_paths,
                empirical_inputs.baseline_slice,
                empirical_inputs.crisis_slice,
                early_recovery_slice,
            )
            recovery_metric_values = torch.cat(
                (
                    recovery_metrics["gap_closure"],
                    recovery_metrics[
                        "post_score_leverage_peaks"
                    ][:, None],
                    recovery_metrics[
                        "terminal_changes"
                    ][:, 3].abs()[:, None],
                ),
                dim=1,
            )
        else:
            recovery_metric_values = torch.full(
                (aggregate_paths.shape[0], len(recovery_metric_names)),
                torch.nan,
                dtype=aggregate_paths.dtype,
                device=aggregate_paths.device,
            )
        replica_loss = replica_loss + recovery_path_penalty
        activation_diagnostics = torch.cat(
            (
                activation_diagnostics,
                recovery_path_penalty[:, None],
                recovery_metric_values,
            ),
            dim=1,
        )
        activation_names = (
            *activation_names,
            "dynamic_recovery_plausibility_penalty",
            *recovery_metric_names,
        )
        loss = replica_loss.reshape(count, seed_count).mean(1)
    elif targets is not None:
        target = targets.to(dev, dtype=torch.float64)
        weights = torch.ones_like(target) if target_weights is None else target_weights.to(dev, dtype=torch.float64)
        per_replica = ((moments - target) ** 2 * weights).sum(1)
        per_replica += state.failed.to(torch.float64) * 1e6 + state.violation_count.to(torch.float64) * 1e4
        replica_loss = per_replica
        loss = per_replica.reshape(count, seed_count).mean(1)
    history = torch.stack(snapshots, dim=1) if snapshots else None
    aggregate_snapshots = torch.stack(
        [
            torch.stack(aggregate_history["secured_financing"], dim=1),
            torch.stack(aggregate_history["aggregate_assets"], dim=1),
            torch.stack(aggregate_history["aggregate_equity"], dim=1),
            torch.stack(aggregate_history["aggregate_leverage"], dim=1),
        ],
        dim=2,
    )
    diagnostic_names = tuple(diagnostic_history) if capture_diagnostics else ()
    diagnostic_snapshots = (
        torch.stack(
            [
                torch.stack(diagnostic_history[name], dim=1)
                for name in diagnostic_names
            ],
            dim=2,
        )
        if capture_diagnostics
        else None
    )
    full_history = {key: torch.stack(value, dim=1) for key, value in full.items()} if capture_full_state else None
    class_index_by_name = compiled["category_indexes"]["agent_class"]
    class_names = tuple(
        sorted(class_index_by_name, key=lambda name: class_index_by_name[name])
    )
    class_diagnostic_snapshots = (
        torch.stack(class_diagnostic_history, dim=1)
        if capture_diagnostics and class_diagnostic_history
        else None
    )
    return BatchResult(
        moments=moments,
        loss=loss,
        failed=state.failed,
        violations=state.violation_count,
        state=state,
        snapshots=history,
        full_snapshots=full_history,
        activation_diagnostics=activation_diagnostics,
        activation_names=activation_names,
        replica_loss=replica_loss,
        moment_names=moment_names,
        loss_diagnostics=loss_diagnostics,
        aggregate_snapshots=aggregate_snapshots,
        diagnostic_snapshots=diagnostic_snapshots,
        diagnostic_names=diagnostic_names,
        class_diagnostic_snapshots=class_diagnostic_snapshots,
        class_names=class_names if class_diagnostic_snapshots is not None else (),
    )


def run_chunked(
    compiled: dict, candidates: torch.Tensor, seeds: list[int], *,
    requested_replica_batch: int | None = None, **kwargs,
) -> ChunkedBatchResult:
    """Run candidate chunks selected from currently available device memory."""
    replica_limit = safe_chunk_size(compiled, requested_replica_batch)
    candidates_per_chunk = max(1, replica_limit // max(len(seeds), 1))
    moments, losses, replica_losses, failed, violations, activations = [], [], [], [], [], []
    aggregate_snapshots, diagnostic_snapshots = [], []
    class_diagnostic_snapshots = []
    moment_names: tuple[str, ...] | None = None
    activation_names: tuple[str, ...] | None = None
    diagnostic_names: tuple[str, ...] | None = None
    class_names: tuple[str, ...] | None = None
    for start in range(0, len(candidates), candidates_per_chunk):
        chunk_kwargs = dict(kwargs)
        if start > 0:
            # one overwrite-only monitor is enough. the first chunk always
            # contains the carried incumbent; plotting every sequential chunk
            # would add substantial cpu rendering overhead.
            chunk_kwargs["live_figure_dir"] = None
            chunk_kwargs["live_data_dir"] = None
        result = run_batch(
            compiled,
            candidates[start:start + candidates_per_chunk],
            seeds,
            **chunk_kwargs,
        )
        if moment_names is None:
            moment_names = result.moment_names
        if activation_names is None:
            activation_names = result.activation_names
        if diagnostic_names is None:
            diagnostic_names = result.diagnostic_names
        if class_names is None:
            class_names = result.class_names
        moments.append(result.moments)
        failed.append(result.failed)
        violations.append(result.violations)
        if result.activation_diagnostics is not None:
            activations.append(result.activation_diagnostics)
        if result.aggregate_snapshots is not None:
            aggregate_snapshots.append(result.aggregate_snapshots)
        if result.diagnostic_snapshots is not None:
            diagnostic_snapshots.append(result.diagnostic_snapshots)
        if result.class_diagnostic_snapshots is not None:
            class_diagnostic_snapshots.append(result.class_diagnostic_snapshots)
        if result.loss is not None:
            losses.append(result.loss)
            replica_losses.append(result.replica_loss)
    return ChunkedBatchResult(
        moments=torch.cat(moments), loss=torch.cat(losses) if losses else None,
        replica_loss=torch.cat(replica_losses) if replica_losses else None,
        failed=torch.cat(failed), violations=torch.cat(violations),
        activation_diagnostics=torch.cat(activations) if activations else None,
        activation_names=activation_names or (),
        moment_names=moment_names or CALIBRATION_MOMENT_NAMES,
        aggregate_snapshots=(
            torch.cat(aggregate_snapshots) if aggregate_snapshots else None
        ),
        diagnostic_snapshots=(
            torch.cat(diagnostic_snapshots) if diagnostic_snapshots else None
        ),
        diagnostic_names=diagnostic_names or (),
        class_diagnostic_snapshots=(
            torch.cat(class_diagnostic_snapshots) if class_diagnostic_snapshots else None
        ),
        class_names=class_names or (),
    )


def safe_chunk_size(compiled: dict, requested: int | None = None, memory_fraction: float = 0.70) -> int:
    if not torch.cuda.is_available():
        return requested or 1
    free, _ = torch.cuda.mem_get_info()
    elements = sum(compiled[k].numel() for k in ("agent", "asset", "holdings", "encumbered", "exposure"))
    estimated = max(elements * 8 * 8, 1)  # state, temporaries and reduction workspace
    safe = max(1, int(free * memory_fraction / estimated))
    return min(requested, safe) if requested else safe


def benchmark_batches(compiled: dict, sizes=(8, 16, 32, 64, 128, 256), ticks: int = 10) -> list[dict]:
    rows = []
    for size in sizes:
        try:
            torch.cuda.empty_cache()
            candidates = torch.full((size, len(PARAMETER_NAMES)), 0.5, dtype=torch.float64, device="cuda")
            torch.cuda.synchronize(); start = time.perf_counter()
            run_batch(compiled, candidates, [1], ticks=ticks, stochastic=False)
            torch.cuda.synchronize(); elapsed = time.perf_counter() - start
            rows.append({"batch_size": size, "seconds": elapsed, "simulations_per_hour": size / elapsed * 3600, "status": "pass"})
        except torch.cuda.OutOfMemoryError:
            rows.append({"batch_size": size, "seconds": float("nan"), "simulations_per_hour": 0.0, "status": "oom"})
    return rows
