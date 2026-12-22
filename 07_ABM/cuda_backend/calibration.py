"""CMA-ES bridge with generation-level resume files and candidate audit logs."""

from __future__ import annotations
import csv
import pickle
import time
from pathlib import Path
import numpy as np
import torch

from .runner import (
    CALIBRATION_MOMENT_NAMES, PARAMETER_BOUNDS,
    PARAMETER_NAMES,
    MINIMUM_TARGET_ACCURACY_PCT,
    MINIMUM_TARGET_ACCURACY_ERROR,
    TARGET_FLOOR_BASE_PENALTY,
    TARGET_FLOOR_EXCESS_WEIGHT,
    baseline_candidate,
    denormalise_parameters,
    run_chunked,
    _window_slice,
)

import numpy as np

def constrained_candidate_objective(population_errors: np.ndarray, *, dynamic_path_penalty: np.ndarray | None = None, failure_rate: np.ndarray | None = None, violation_rate: np.ndarray | None = None,) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rank feasible candidates first, then minimise balanced NRMSE."""
    errors = np.asarray(population_errors, dtype=float)
    
    # vectorised root mean square error along axis 1
    base_nrmse = np.sqrt(np.mean(errors ** 2, axis=1))
    
    abs_errors = np.abs(errors)
    target_accuracy = 100.0 * np.exp(-abs_errors)
    minimum_accuracy = target_accuracy.min(axis=1)
    
    excess = np.maximum(abs_errors - MINIMUM_TARGET_ACCURACY_ERROR, 0.0)
    infeasible = np.any(excess > 0.0, axis=1)
    
    # pre-allocate floor penalty array
    floor_penalty = np.zeros(errors.shape[0], dtype=float)
    if infeasible.any():
        floor_penalty[infeasible] = (TARGET_FLOOR_BASE_PENALTY + TARGET_FLOOR_EXCESS_WEIGHT * np.sum(excess[infeasible], axis=1))
        
    objective = base_nrmse + floor_penalty
    
    if dynamic_path_penalty is not None:
        objective += np.asarray(dynamic_path_penalty, dtype=float)
    if failure_rate is not None:
        objective += 1_000_000.0 * np.asarray(failure_rate, dtype=float)
    if violation_rate is not None:
        objective += 10_000.0 * np.asarray(violation_rate, dtype=float)
        
    return objective, floor_penalty, ~infeasible, minimum_accuracy

_ALL_TARGET_FLOOR_ANCHOR = {
    "label": "restart-43 all-target-floor and recovery prior",
    "market_depth_price_impact_scale": 0.42392856759978786,
    "secured_funding_withdrawal_sensitivity": 0.9901605556990654,
    "target_leverage_adjustment_speed": 0.6827994901559324,
    "forced_liquidation_intensity": 0.3479568740321384,
    "equity_buffer_sensitivity": 0.002367822912616021,
    "credit_loss_write_down_intensity": 0.0019305558535052776,
    "deleveraging_execution_speed": 0.006373812160708468,
    "acute_secured_rollover_floor": 0.9619361375190489,
    "balance_sheet_recovery_rate": 0.002,
}

_LEVERAGE_PATH_ANCHORS = tuple(
    {
        **_ALL_TARGET_FLOOR_ANCHOR,
        "label": (
            "targeted leverage-path sweep "
            f"(adjustment={adjustment:.3f}, execution={execution:.4f})"
        ),
        "target_leverage_adjustment_speed": adjustment,
        "deleveraging_execution_speed": execution,
    }
    for adjustment, execution in (
        (0.80, 0.0075),
        (0.90, 0.0085),
        (1.00, 0.0095),
        (1.10, 0.0105),
        (1.20, 0.0115),
        (0.90, 0.006373812160708468),
        (1.10, 0.006373812160708468),
        (0.6827994901559324, 0.0085),
        (0.6827994901559324, 0.0105),
    )
)

_RECOVERY_RATE_ANCHORS = tuple(
    {
        **_ALL_TARGET_FLOOR_ANCHOR,
        "label": (
            "targeted balance-sheet recovery sweep "
            f"(daily rate={recovery_rate:.4f})"
        ),
        "target_leverage_adjustment_speed": 1.10,
        "deleveraging_execution_speed": 0.006373812160708468,
        "balance_sheet_recovery_rate": recovery_rate,
    }
    for recovery_rate in (0.001, 0.002, 0.003, 0.004, 0.005)
)

STRUCTURAL_PHYSICAL_ANCHORS = (
    _ALL_TARGET_FLOOR_ANCHOR,
    *_LEVERAGE_PATH_ANCHORS,
    *_RECOVERY_RATE_ANCHORS,
    {
        "label": "central acute-loss prior",
        "market_depth_price_impact_scale": 0.05,
        "secured_funding_withdrawal_sensitivity": 0.85,
        "target_leverage_adjustment_speed": 0.20,
        "forced_liquidation_intensity": 0.01,
        "equity_buffer_sensitivity": 0.0,
        "credit_loss_write_down_intensity": 0.00300,
        "deleveraging_execution_speed": 0.0040,
        "acute_secured_rollover_floor": 0.93,
    },
    {
        "label": "central high-credit-loss prior",
        "market_depth_price_impact_scale": 0.05,
        "secured_funding_withdrawal_sensitivity": 0.90,
        "target_leverage_adjustment_speed": 0.25,
        "forced_liquidation_intensity": 0.01,
        "equity_buffer_sensitivity": 0.0,
        "credit_loss_write_down_intensity": 0.00350,
        "deleveraging_execution_speed": 0.0050,
        "acute_secured_rollover_floor": 0.93,
    },
    {
        "label": "central maximum-credit-loss prior",
        "market_depth_price_impact_scale": 0.05,
        "secured_funding_withdrawal_sensitivity": 0.95,
        "target_leverage_adjustment_speed": 0.30,
        "forced_liquidation_intensity": 0.01,
        "equity_buffer_sensitivity": 0.0,
        "credit_loss_write_down_intensity": 0.00400,
        "deleveraging_execution_speed": 0.0060,
        "acute_secured_rollover_floor": 0.93,
    },
    {
        "label": "central moderate-credit-loss prior",
        "market_depth_price_impact_scale": 0.05,
        "secured_funding_withdrawal_sensitivity": 0.95,
        "target_leverage_adjustment_speed": 0.20,
        "forced_liquidation_intensity": 0.01,
        "equity_buffer_sensitivity": 0.0,
        "credit_loss_write_down_intensity": 0.00300,
        "deleveraging_execution_speed": 0.0060,
        "acute_secured_rollover_floor": 0.93,
    },
    {
        "label": "weak-funding-withdrawal prior",
        "market_depth_price_impact_scale": 0.05,
        "secured_funding_withdrawal_sensitivity": 0.75,
        "target_leverage_adjustment_speed": 0.20,
        "forced_liquidation_intensity": 0.01,
        "equity_buffer_sensitivity": 0.0,
        "credit_loss_write_down_intensity": 0.00350,
        "deleveraging_execution_speed": 0.0040,
        "acute_secured_rollover_floor": 0.95,
    },
    {
        "label": "strong-funding-withdrawal prior",
        "market_depth_price_impact_scale": 0.05,
        "secured_funding_withdrawal_sensitivity": 0.85,
        "target_leverage_adjustment_speed": 0.20,
        "forced_liquidation_intensity": 0.01,
        "equity_buffer_sensitivity": 0.0,
        "credit_loss_write_down_intensity": 0.00350,
        "deleveraging_execution_speed": 0.0040,
        "acute_secured_rollover_floor": 0.90,
    },
    {
        "label": "very-high-rollover prior",
        "market_depth_price_impact_scale": 0.05,
        "secured_funding_withdrawal_sensitivity": 0.95,
        "target_leverage_adjustment_speed": 0.20,
        "forced_liquidation_intensity": 0.01,
        "equity_buffer_sensitivity": 0.0,
        "credit_loss_write_down_intensity": 0.00350,
        "deleveraging_execution_speed": 0.0040,
        "acute_secured_rollover_floor": 0.97,
    },
    {
        "label": "low-leverage-response prior",
        "market_depth_price_impact_scale": 0.05,
        "secured_funding_withdrawal_sensitivity": 0.90,
        "target_leverage_adjustment_speed": 0.15,
        "forced_liquidation_intensity": 0.01,
        "equity_buffer_sensitivity": 0.0,
        "credit_loss_write_down_intensity": 0.00350,
        "deleveraging_execution_speed": 0.0030,
        "acute_secured_rollover_floor": 0.93,
    },
    {
        "label": "low-moderate orderly-deleveraging prior",
        "market_depth_price_impact_scale": 0.05,
        "secured_funding_withdrawal_sensitivity": 0.90,
        "target_leverage_adjustment_speed": 0.20,
        "forced_liquidation_intensity": 0.01,
        "equity_buffer_sensitivity": 0.0,
        "credit_loss_write_down_intensity": 0.00350,
        "deleveraging_execution_speed": 0.0040,
        "acute_secured_rollover_floor": 0.93,
    },
    {
        "label": "target orderly-deleveraging prior",
        "market_depth_price_impact_scale": 0.05,
        "secured_funding_withdrawal_sensitivity": 0.90,
        "target_leverage_adjustment_speed": 0.25,
        "forced_liquidation_intensity": 0.01,
        "equity_buffer_sensitivity": 0.0,
        "credit_loss_write_down_intensity": 0.00350,
        "deleveraging_execution_speed": 0.0050,
        "acute_secured_rollover_floor": 0.93,
    },
    {
        "label": "upper-moderate orderly-deleveraging prior",
        "market_depth_price_impact_scale": 0.05,
        "secured_funding_withdrawal_sensitivity": 0.90,
        "target_leverage_adjustment_speed": 0.30,
        "forced_liquidation_intensity": 0.01,
        "equity_buffer_sensitivity": 0.0,
        "credit_loss_write_down_intensity": 0.00350,
        "deleveraging_execution_speed": 0.0060,
        "acute_secured_rollover_floor": 0.93,
    },
    {
        "label": "controlled-liquidation prior",
        "market_depth_price_impact_scale": 0.05,
        "secured_funding_withdrawal_sensitivity": 0.90,
        "target_leverage_adjustment_speed": 0.20,
        "forced_liquidation_intensity": 0.03,
        "equity_buffer_sensitivity": 0.0,
        "credit_loss_write_down_intensity": 0.00350,
        "deleveraging_execution_speed": 0.0040,
        "acute_secured_rollover_floor": 0.93,
    },
    {
        "label": "moderate-impact prior",
        "market_depth_price_impact_scale": 0.10,
        "secured_funding_withdrawal_sensitivity": 0.90,
        "target_leverage_adjustment_speed": 0.20,
        "forced_liquidation_intensity": 0.01,
        "equity_buffer_sensitivity": 0.0,
        "credit_loss_write_down_intensity": 0.00350,
        "deleveraging_execution_speed": 0.0040,
        "acute_secured_rollover_floor": 0.93,
    },
    {
        "label": "material-impact prior",
        "market_depth_price_impact_scale": 0.20,
        "secured_funding_withdrawal_sensitivity": 0.90,
        "target_leverage_adjustment_speed": 0.20,
        "forced_liquidation_intensity": 0.01,
        "equity_buffer_sensitivity": 0.0,
        "credit_loss_write_down_intensity": 0.00350,
        "deleveraging_execution_speed": 0.0040,
        "acute_secured_rollover_floor": 0.93,
    },
    {
        "label": "joint-strong-response prior",
        "market_depth_price_impact_scale": 0.10,
        "secured_funding_withdrawal_sensitivity": 0.90,
        "target_leverage_adjustment_speed": 0.25,
        "forced_liquidation_intensity": 0.02,
        "equity_buffer_sensitivity": 0.0,
        "credit_loss_write_down_intensity": 0.00350,
        "deleveraging_execution_speed": 0.0050,
        "acute_secured_rollover_floor": 0.93,
    },
)


def _physical_anchor(selected_indices: list[int], physical_values: dict[str, float],) -> list[float]:
    """Map an interpretable physical candidate into selected CMA coordinates."""
    candidate = baseline_candidate().detach().cpu().clone()
    for name, physical in physical_values.items():
        parameter_index = PARAMETER_NAMES.index(name)
        lower, upper = PARAMETER_BOUNDS[parameter_index]
        candidate[parameter_index] = ((float(physical) - float(lower)) / (float(upper) - float(lower)))
    return candidate[selected_indices].clamp(0.0, 1.0).tolist()

DEFAULT_TARGETS = {
    # replace these provisional values with observed targets for the selected
    # historical condition before treating a calibration as substantive.
    "calm": [0.05, 0.25, 0.20, 0.08, 1.00, 0.05, 0.95],
    "stressed": [0.20, 0.40, 0.35, 0.20, 0.85, 0.20, 0.80],
    "crisis": [0.45, 0.50, 0.50, 0.40, 0.65, 0.40, 0.65],
    "historical_recovery_2007_2011": [0.45, 0.40, 0.35, 0.45, 0.80, 0.25, 0.70],
}


def _format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    days, remainder = divmod(total, 86_400)
    hours, remainder = divmod(remainder, 3_600)
    minutes, secs = divmod(remainder, 60)
    clock = f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{days}d {clock}" if days else clock


def _save_live_generation_target_figure(
    *,
    output: Path,
    generation: int,
    leader_seed_moments: np.ndarray,
    target_table,
) -> tuple[Path, Path]:
    """Save a compact live target chart without running extra simulations."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = target_table["target_name"].astype(str).tolist()
    observed = target_table["observed_value"].to_numpy(dtype=float)
    mean = np.mean(leader_seed_moments, axis=0)
    q25, q75 = np.quantile(leader_seed_moments, [0.25, 0.75], axis=0)
    scoring_alignment: dict[str, tuple[str, str]] = {}
    live_tick_data = output / "live_tick_dashboard.csv"
    if live_tick_data.exists():
        with live_tick_data.open(
            newline="", encoding="utf-8"
        ) as stream:
            for row in csv.DictReader(stream):
                if (
                    row.get("panel") == "provisional_target_fit"
                    and row.get("scored_tick_median")
                ):
                    raw_tick = str(row["scored_tick_median"])
                    try:
                        tick_label = f"{float(raw_tick):g}"
                    except ValueError:
                        tick_label = raw_tick
                    scoring_alignment[str(row.get("series", ""))] = (
                        tick_label,
                        str(row.get("scored_date_median", ""))[:10],
                    )
    labels = []
    for name in names:
        base = name.replace("_", " ")
        alignment = scoring_alignment.get(name)
        labels.append(
            base
            if alignment is None
            else f"{base}\nscored t={alignment[0]}\n{alignment[1]}"
        )
    rows = [
        {
            "generation": generation,
            "target_name": name,
            "observed": observed[index],
            "simulated_mean": mean[index],
            "simulated_q25": q25[index],
            "simulated_q75": q75[index],
            "scored_tick_median": (
                scoring_alignment.get(name, ("", ""))[0]
            ),
            "scored_date_median": (
                scoring_alignment.get(name, ("", ""))[1]
            ),
        }
        for index, name in enumerate(names)
    ]
    data_path = output / "live_generation_target_fit.csv"
    with data_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    project_root = Path(__file__).resolve().parents[2]
    figure_dir = (
        project_root / "02_figures" / "cuda_calibration"
        / output.parent.name / output.name
    )
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure_path = figure_dir / "live_generation_target_fit.png"
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(14, 8))
    yerr = np.clip(np.vstack((mean - q25, q75 - mean)), a_min=0.0, a_max=None)
    ax.errorbar(
        x,
        mean,
        yerr=yerr,
        fmt="o",
        capsize=7,
        markersize=8,
        color="#24557a",
        label="Simulated mean and interquartile range",
    )
    ax.scatter(
        x,
        observed,
        marker="D",
        s=65,
        color="#c23b33",
        label="Observed event-window target",
        zorder=4,
    )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(x, labels, rotation=22, ha="right")
    ax.set(
        ylabel="Crisis outcome",
        title=(
            f"Provisional target fit after CMA-ES generation {generation}\n"
            "(each label reports the simulated seed-median scoring tick/date)"
        ),
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return figure_path, data_path


def run_cmaes(
    compiled: dict, output_dir: str | Path, *, dimensions: int = 4,
    population: int = 8, seeds: list[int] | None = None, generations: int = 3,
    condition_name: str = "historical_recovery_2007_2011", resume: bool = True,
    requested_replica_batch: int | None = None,
    target_values: list[float] | None = None,
    version_metadata: dict | None = None,
    empirical_target_manifest: str | None = None,
    ticks: int | None = 10,
    parameter_indices: list[int] | None = None,
    max_seconds: float | None = None,
    event_specs: list[dict] | None = None,
    initial_normalised_candidate: list[float] | None = None,
) -> dict:
    import cma
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    live_figure_dir = (
        Path(__file__).resolve().parents[2]
        / "02_figures" / "cuda_calibration" / output.parent.name / output.name
    )
    state_path, log_path = output / "cma_state.pkl", output / "candidates.csv"
    generation_summary_path = output / "generation_summary.csv"
    selected_indices = list(range(dimensions)) if parameter_indices is None else [int(i) for i in parameter_indices]
    if len(selected_indices) != dimensions:
        raise ValueError("parameter_indices length must equal dimensions.")
    # this is both the fresh-search starting point and the fixed economic
    # baseline anchor that is re-evaluated in every later generation.  build
    # it before loading a checkpoint so resumed runs have the same anchor as
    # uninterrupted runs.
    initial_mean = (
        list(initial_normalised_candidate)
        if initial_normalised_candidate is not None
        else baseline_candidate()[selected_indices].detach().cpu().numpy().tolist()
    )
    if resume and state_path.exists():
        with state_path.open("rb") as handle:
            es, start_generation = pickle.load(handle)
        if len(es.mean) != dimensions:
            raise ValueError(
                f"Checkpoint dimension {len(es.mean)} does not match the "
                f"current {dimensions}-parameter structural calibration. "
                "Use a fresh --restart number after changing the search space."
            )
    else:
        es = cma.CMAEvolutionStrategy(
            initial_mean,
            0.20,
            {
                "bounds": [0.0, 1.0],
                "popsize": population,
                "seed": 2026,
                "verbose": -9,
            },
        )
        start_generation = 0
    seeds = seeds or [101, 202, 303, 404]
    version_metadata = version_metadata or {
        "objective_version": "unversioned_legacy",
        "target_manifest_hash": "not_recorded",
        "window_config_hash": "not_recorded",
        "parameter_registry_hash": "not_recorded",
        "seed_set_id": "not_recorded",
        "market_tensor_hash": "not_recorded",
        "code_commit": "not_recorded",
    }
    selected_names = [PARAMETER_NAMES[i] for i in selected_indices]
    multi_event = bool(event_specs)
    if multi_event and empirical_target_manifest is not None:
        raise ValueError(
            "Use event_specs manifests for multi-event calibration, not a "
            "single empirical_target_manifest."
        )
    if not multi_event and empirical_target_manifest is None and target_values is None:
        if condition_name not in DEFAULT_TARGETS:
            raise KeyError(
                f"No targets for {condition_name!r}; provide target_values in "
                f"the order {CALIBRATION_MOMENT_NAMES}."
            )
        target_values = DEFAULT_TARGETS[condition_name]
    if (
        not multi_event
        and empirical_target_manifest is None
        and len(target_values) != len(CALIBRATION_MOMENT_NAMES)
    ):
        raise ValueError(
            f"Expected {len(CALIBRATION_MOMENT_NAMES)} recovery targets in the "
            f"order {CALIBRATION_MOMENT_NAMES}."
        )
    target = (
        None
        if empirical_target_manifest or multi_event
        else torch.tensor(target_values, dtype=torch.float64, device="cuda")
    )
    target_names = []
    target_table = None
    if empirical_target_manifest is not None:
        from .empirical_moments import load_included_targets
        target_table = load_included_targets(empirical_target_manifest)
        target_names = target_table["target_name"].tolist()
        endpoint_targets = {
            "secured_financing_contraction", "aggregate_asset_contraction",
            "equity_depletion", "leverage_contraction",
        }
        if ticks is None and set(target_names).issubset(endpoint_targets):
            crisis_stop = _window_slice(compiled, "acute_crisis").stop
            recovery_stop = _window_slice(
                compiled, "early_recovery_evaluation"
            ).stop
            if crisis_stop:
                ticks = int(recovery_stop or crisis_stop)
                print(
                    "Calibration scores each empirical endpoint at its own "
                    "acute-window minimum and evaluates dynamic plausibility "
                    f"through the first recovery year (tick {ticks:,}). "
                    "The remaining full-window dynamics are retained for "
                    "final robustness validation.",
                    flush=True,
                )
    event_target_tables = []
    if multi_event:
        from .empirical_moments import load_included_targets
        for event in event_specs or []:
            table = load_included_targets(event["target_manifest"]).copy()
            table["event"] = event["name"]
            event_target_tables.append(table)
        target_table = __import__("pandas").concat(
            event_target_tables, ignore_index=True
        )
        target_names = [
            (
                row.target_name
                if row.event == "gfc"
                else f"{row.event}__{row.target_name}"
            )
            for row in target_table.itertuples(index=False)
        ]
    header = [
        "generation", "candidate", "seed",
        *[f"normalised_{name}" for name in selected_names],
        *[f"physical_{name}" for name in selected_names],
        *[f"simulated_{name}" for name in target_names],
        "loss", "condition", "status", "seed_count", "failed_seed_count",
        "objective_version", "target_manifest_hash", "window_config_hash",
        "parameter_registry_hash", "seed_set_id", "market_tensor_hash",
        "code_commit",
    ]
    write_header = not log_path.exists()
    summary_header = [
        "generation", "population", "seed_count", "replicas",
        "best_loss", "q25_loss", "median_loss", "q75_loss", "best_so_far",
        "failed_replicas", "elapsed_seconds", "replicas_per_hour",
        "previous_elite_carried", "leader_normalised_rmse", "leader_average_accuracy",
    ]
    write_summary_header = not generation_summary_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as stream:
        summary_stream = generation_summary_path.open("a", newline="", encoding="utf-8")
        started_at = time.monotonic()
        completed_replicas = 0
        last_accuracy = None
        generation_durations: list[float] = []
        stagnation_reference = float(es.result.fbest)
        stagnation_generations = 0
        stopped_for_stagnation = False
        writer = csv.writer(stream)
        summary_writer = csv.writer(summary_stream)
        if write_header: writer.writerow(header)
        if write_summary_header: summary_writer.writerow(summary_header)
        print(
            f"CMA-ES calibration: generations {start_generation + 1}-{generations}, "
            f"population={population}, seeds={len(seeds)}, "
            f"replicas/generation={population * len(seeds)}, "
            f"time_limit={'unlimited' if max_seconds is None else f'{max_seconds / 3600:.2f} hours'}",
            flush=True,
        )
        for generation in range(start_generation, generations):
            generation_started_at = time.monotonic()
            print(
                "\n"
                + "=" * 78
                + f"\nSTARTING CMA-ES GENERATION {generation + 1} OF {generations}"
                + f"\nCompleted generations: {generation}/{generations}"
                + "\n"
                + "=" * 78,
                flush=True,
            )
            incumbent_loss = float(es.result.fbest)
            incumbent_text = (
                f"{incumbent_loss:.6g}" if np.isfinite(incumbent_loss) else "pending"
            )
            asked = es.ask()
            elite_carried = False
            economic_baseline_index = 0
            if generation == 0:
                asked[0] = initial_mean.copy()
                inserted_anchors = []
                if set(selected_names).issuperset(
                    STRUCTURAL_PHYSICAL_ANCHORS[0].keys() - {"label"}
                ):
                    for candidate_index, specification in enumerate(
                        STRUCTURAL_PHYSICAL_ANCHORS, start=1
                    ):
                        if candidate_index >= len(asked):
                            break
                        asked[candidate_index] = _physical_anchor(
                            selected_indices,
                            {
                                key: value
                                for key, value in specification.items()
                                if key != "label"
                            },
                        )
                        inserted_anchors.append(
                            f"candidate {candidate_index + 1}="
                            f"{specification['label']}"
                        )
                elif len(asked) > 1:
                    asked[1] = [0.0] * dimensions
                    inserted_anchors.append(
                        "candidate 2=admissible lower-bound response"
                    )
                print(
                    f"[Generation 1/{generations}] Anchor candidates: "
                    "candidate 1=economic baseline; "
                    + "; ".join(inserted_anchors)
                    + ". "
                    "Historical return scales remain fixed at 1.0.",
                    flush=True,
                )
            if generation > 0 and np.isfinite(incumbent_loss):
                # elitist cma-es: retain and re-evaluate the best completed
                # candidate while the remaining population explores from the
                # updated cma mean/covariance.
                asked[0] = np.clip(
                    np.asarray(es.result.xbest, dtype=np.float64), 0.0, 1.0
                ).tolist()
                elite_carried = True
                print(
                    f"[Generation {generation + 1}/{generations}] Carrying forward "
                    f"previous elite as candidate 1 (loss={incumbent_loss:.6g}).",
                    flush=True,
                )
                if len(asked) > 1:
                    asked[-1] = initial_mean.copy()
                    economic_baseline_index = len(asked) - 1
                    print(
                        f"[Generation {generation + 1}/{generations}] "
                        f"Re-evaluating the fixed economic baseline as "
                        f"candidate {economic_baseline_index + 1}.",
                        flush=True,
                    )
            if generation >= 15 and np.isfinite(incumbent_loss) and (
                last_accuracy is None or last_accuracy >= 30.0
            ):
                elite = np.asarray(es.result.xbest, dtype=np.float64)
                radius = max(0.08, 0.25 * (0.97 ** (generation - 15)))
                asked = [
                    np.clip(np.asarray(point), elite - radius, elite + radius)
                    .clip(0.0, 1.0).tolist()
                    for point in asked
                ]
                if elite_carried:
                    asked[0] = elite.tolist()
                # the diagnostic anchor must remain the unchanged economic
                # baseline even when the high-fit search region narrows.
                asked[economic_baseline_index] = initial_mean.copy()
                print(
                    f"[Generation {generation + 1}/{generations}] Adaptive search "
                    f"region centred on incumbent elite (normalised radius={radius:.3f}).",
                    flush=True,
                )
            event_count = len(event_specs or [None])
            generation_replicas = len(asked) * len(seeds) * event_count
            print(
                f"[Generation {generation + 1}/{generations}] Evaluating "
                f"{len(asked)} candidates x {len(seeds)} seeds "
                f"x {event_count} crisis event(s) "
                f"({generation_replicas} event-replicas) on CUDA...",
                flush=True,
            )
            candidates = baseline_candidate().expand(len(asked), -1).clone()
            candidates[:, selected_indices] = torch.from_numpy(np.asarray(asked, dtype=np.float64))
            physical = denormalise_parameters(candidates)[:, selected_indices].cpu().numpy()
            if multi_event:
                event_results = []
                event_loss_rows = []
                for event_index, event in enumerate(event_specs or [], start=1):
                    print(
                        f"  EVENT {event_index}/{event_count}: {event['label']} "
                        f"({event['baseline_start']} to {event['crisis_end']})",
                        flush=True,
                    )
                    event_result = run_chunked(
                        event["compiled"], candidates, seeds,
                        requested_replica_batch=requested_replica_batch,
                        empirical_target_manifest=event["target_manifest"],
                        ticks=event["crisis_slice"].stop,
                        baseline_slice=event["baseline_slice"],
                        crisis_slice=event["crisis_slice"],
                        progress_interval_ticks=20,
                        progress_label=(
                            f"Generation {generation + 1}/{generations}; "
                            f"event={event['name']}; incumbent={incumbent_text}"
                        ),
                        live_figure_dir=live_figure_dir,
                        live_data_dir=output,
                        live_update_interval_ticks=100,
                        early_stop_catastrophic_rmse=None,
                    )
                    event_results.append(event_result)
                    event_loss_rows.append(event_result.loss)
                losses_tensor = torch.stack(event_loss_rows).mean(0)
                losses = losses_tensor.detach().cpu().tolist()
                replica_losses_tensor = torch.stack(
                    [value.replica_loss for value in event_results]
                ).mean(0)
                failures_tensor = torch.stack(
                    [value.failed for value in event_results]
                ).any(0)
                violations_tensor = torch.stack(
                    [value.violations for value in event_results]
                ).sum(0)
                failed_event_replicas = int(sum(
                    value.failed.sum().item() for value in event_results
                ))
                moments_tensor = torch.cat(
                    [value.moments for value in event_results], dim=1
                )
                result = event_results[0]
            else:
                result = run_chunked(
                    compiled, candidates, seeds, targets=target,
                    requested_replica_batch=requested_replica_batch,
                    empirical_target_manifest=empirical_target_manifest,
                    ticks=ticks,
                    progress_interval_ticks=20,
                    progress_label=(
                        f"Generation {generation + 1}/{generations}; "
                        f"incumbent best={incumbent_text}"
                    ),
                    live_figure_dir=live_figure_dir,
                    live_data_dir=output,
                    live_update_interval_ticks=100,
                    early_stop_catastrophic_rmse=None,
                )
                losses = result.loss.detach().cpu().tolist()
                replica_losses_tensor = result.replica_loss
                failures_tensor = result.failed
                violations_tensor = result.violations
                moments_tensor = result.moments
                failed_event_replicas = int(result.failed.sum().item())
            moment_values = moments_tensor.detach().cpu().reshape(
                len(asked), len(seeds), -1
            )
            target_floor_penalty = np.zeros(len(asked), dtype=float)
            target_floor_feasible = np.ones(len(asked), dtype=bool)
            population_minimum_accuracy = np.full(
                len(asked), np.nan, dtype=float
            )
            if target_table is not None:
                if multi_event:
                    event_dynamic_path_penalties = []
                    for event_result in event_results:
                        dynamic_index = event_result.activation_names.index(
                            "dynamic_recovery_plausibility_penalty"
                        )
                        event_dynamic_path_penalties.append(
                            event_result.activation_diagnostics[
                                :, dynamic_index
                            ].detach().cpu().reshape(
                                len(asked), len(seeds)
                            ).mean(dim=1).numpy()
                        )
                    dynamic_path_penalty = np.stack(
                        event_dynamic_path_penalties,
                        axis=0,
                    ).mean(axis=0)
                else:
                    dynamic_index = result.activation_names.index(
                        "dynamic_recovery_plausibility_penalty"
                    )
                    dynamic_path_penalty = result.activation_diagnostics[
                        :, dynamic_index
                    ].detach().cpu().reshape(
                        len(asked), len(seeds)
                    ).mean(dim=1).numpy()
                # cma selection and the displayed dashboard must rank the same
                # quantity. previously cma averaged per-seed rmse values while
                # the dashboard reported rmse of the seed-mean target vector;
                # jensen's inequality could therefore make a visibly worse
                # candidate win. the official objective is now exactly the
                # balanced nrmse of each candidate's monte carlo mean, with
                # reliability penalties retained separately.
                observed_values = target_table[
                    "observed_value"
                ].to_numpy(dtype=float)
                scale_values = target_table[
                    "normalisation_scale"
                ].to_numpy(dtype=float)
                population_simulated_for_objective = (
                    moment_values.mean(dim=1).numpy()
                )
                population_errors_for_objective = (
                    population_simulated_for_objective
                    - observed_values[None, :]
                ) / scale_values[None, :]
                failure_rate = failures_tensor.detach().cpu().reshape(
                    len(asked), len(seeds)
                ).to(torch.float64).mean(dim=1).numpy()
                violation_rate = violations_tensor.detach().cpu().reshape(
                    len(asked), len(seeds)
                ).to(torch.float64).mean(dim=1).numpy()
                (
                    candidate_losses,
                    target_floor_penalty,
                    target_floor_feasible,
                    population_minimum_accuracy,
                ) = constrained_candidate_objective(
                    population_errors_for_objective,
                    dynamic_path_penalty=dynamic_path_penalty,
                    failure_rate=failure_rate,
                    violation_rate=violation_rate,
                )
                losses = candidate_losses.tolist()
            es.tell(asked, losses)
            replica_losses = replica_losses_tensor.detach().cpu().reshape(len(asked), len(seeds))
            failures = failures_tensor.detach().cpu().reshape(len(asked), len(seeds))
            completed_replicas += generation_replicas
            # persist compact candidate summaries only. per-seed evolutionary
            # rows are intentionally discarded to prevent multi-million-row logs.
            for i, candidate in enumerate(asked):
                value = float(losses[i])
                failed_seed_count = int(failures[i].sum())
                writer.writerow([
                    generation, i, f"mean_of_{len(seeds)}_seeds",
                    *candidate, *physical[i],
                    *moment_values[i].mean(dim=0).tolist(), value,
                    condition_name,
                    "failed" if failed_seed_count == len(seeds) or not np.isfinite(value) else "ok",
                    len(seeds), failed_seed_count,
                    version_metadata["objective_version"],
                    version_metadata["target_manifest_hash"],
                    version_metadata["window_config_hash"],
                    version_metadata["parameter_registry_hash"],
                    version_metadata["seed_set_id"],
                    version_metadata["market_tensor_hash"],
                    version_metadata["code_commit"],
                ])
            stream.flush()
            with state_path.open("wb") as handle:
                pickle.dump((es, generation + 1), handle)
            (output / "loss_version_metadata.json").write_text(
                __import__("json").dumps(version_metadata, indent=2),
                encoding="utf-8",
            )
            finite_losses = np.asarray(losses, dtype=float)
            finite_losses = finite_losses[np.isfinite(finite_losses)]
            elapsed = time.monotonic() - started_at
            elapsed_text = time.strftime("%H:%M:%S", time.gmtime(elapsed))
            throughput = completed_replicas * 3600.0 / max(elapsed, 1e-9)
            if finite_losses.size:
                q25, median, q75 = np.percentile(finite_losses, [25, 50, 75])
                generation_winner = int(np.nanargmin(np.asarray(losses, dtype=float)))
                leader_rmse = float("nan")
                leader_accuracy = float("nan")
                population_rmse = None
                population_accuracy = None
                population_errors = None
                population_simulated = moment_values.mean(dim=1).numpy()
                if target_table is not None:
                    observed_values = target_table["observed_value"].to_numpy(dtype=float)
                    scale_values = target_table["normalisation_scale"].to_numpy(dtype=float)
                    population_errors = (
                        population_simulated - observed_values[None, :]
                    ) / scale_values[None, :]
                    population_rmse = np.sqrt(np.mean(population_errors ** 2, axis=1))
                    population_accuracy = (
                        np.exp(-np.abs(population_errors)).mean(axis=1) * 100.0
                    )
                    leader_values = population_simulated[generation_winner]
                    leader_errors = population_errors[generation_winner]
                    leader_rmse = float(np.sqrt(np.mean(leader_errors ** 2)))
                    leader_accuracy = float(np.exp(-np.abs(leader_errors)).mean() * 100.0)
                    last_accuracy = leader_accuracy
                loss_text = (
                    f"best={finite_losses.min():.6g}, median={median:.6g}, "
                    f"IQR=[{q25:.6g}, {q75:.6g}], best-so-far={float(es.result.fbest):.6g}"
                )
            else:
                loss_text = "all candidate losses were non-finite"
            memory_text = ""
            if torch.cuda.is_available():
                memory_text = (
                    f", GPU allocated={torch.cuda.memory_allocated() / 1024**3:.2f} GiB"
                    f", reserved={torch.cuda.memory_reserved() / 1024**3:.2f} GiB"
                    f", peak={torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB"
                )
            print(
                f"[Generation {generation + 1}/{generations}] Complete: {loss_text}, "
                f"failures={failed_event_replicas}/{generation_replicas}, "
                f"elapsed={elapsed_text}, throughput={throughput:,.0f} replicas/hour"
                f"{memory_text}\n  Checkpoint: {state_path}",
                flush=True,
            )
            if finite_losses.size:
                summary_writer.writerow([
                    generation, len(asked), len(seeds), generation_replicas,
                    float(finite_losses.min()), float(q25), float(median), float(q75),
                    float(es.result.fbest), failed_event_replicas, elapsed, throughput,
                    elite_carried, leader_rmse, leader_accuracy,
                ])
            else:
                summary_writer.writerow([
                    generation, len(asked), len(seeds), generation_replicas,
                    *([float("nan")] * 5), failed_event_replicas, elapsed, throughput,
                    elite_carried, float("nan"), float("nan"),
                ])
            summary_stream.flush()
            if finite_losses.size:
                winner_moments = (
                    moment_values[generation_winner].mean(dim=0).tolist()
                )
                winner_parameters = {
                    name: float(value)
                    for name, value in zip(
                        selected_names, physical[generation_winner], strict=True
                    )
                }
                winner_targets = {
                    name: float(value)
                    for name, value in zip(
                        target_names or CALIBRATION_MOMENT_NAMES,
                        winner_moments,
                        strict=True,
                    )
                }
                print(
                    f"  Generation leader: candidate {generation_winner + 1}, "
                    f"loss={float(losses[generation_winner]):.6g}\n"
                    f"  Leader parameters: {winner_parameters}\n"
                    f"  Leader simulated targets: {winner_targets}",
                    flush=True,
                )
                if np.isfinite(leader_accuracy):
                    print(
                        f"  Leader fit: normalised RMSE={leader_rmse:.4f}, "
                        f"average accuracy={leader_accuracy:.1f}%, "
                        f"minimum target accuracy="
                        f"{population_minimum_accuracy[generation_winner]:.1f}%, "
                        f"all-target floor="
                        f"{'PASS' if target_floor_feasible[generation_winner] else 'FAIL'}",
                        flush=True,
                    )
                if target_table is not None:
                    try:
                        live_figure, live_data = _save_live_generation_target_figure(
                            output=output,
                            generation=generation + 1,
                            leader_seed_moments=moment_values[
                                generation_winner
                            ].numpy(),
                            target_table=target_table,
                        )
                    except Exception as live_figure_error:
                        print(
                            f"  Live target chart skipped (non-fatal): "
                            f"{live_figure_error!r}",
                            flush=True,
                        )
                    else:
                        print(
                            f"  Live target chart: {live_figure}\n"
                            f"  Live target summary: {live_data}",
                            flush=True,
                        )
                generation_elapsed = time.monotonic() - generation_started_at
                generation_durations.append(generation_elapsed)
                average_generation_seconds = float(
                    np.mean(generation_durations[-5:])
                )
                remaining_generations = max(generations - generation - 1, 0)
                remaining_run_seconds = average_generation_seconds * remaining_generations
                previous_improvement = (
                    incumbent_loss - float(finite_losses.min())
                    if np.isfinite(incumbent_loss)
                    else float("nan")
                )
                previous_improvement_pct = (
                    previous_improvement / max(abs(incumbent_loss), 1e-12) * 100.0
                    if np.isfinite(previous_improvement)
                    else float("nan")
                )
                print("\n  GENERATION CALIBRATION DASHBOARD", flush=True)
                print(
                    f"  Progress: {generation + 1}/{generations} generations "
                    f"({(generation + 1) / max(generations, 1):.1%}); "
                    f"generation runtime={time.strftime('%H:%M:%S', time.gmtime(generation_elapsed))}; "
                    f"estimated remaining={_format_duration(remaining_run_seconds)}",
                    flush=True,
                )
                print(
                    f"  Objective population: min={finite_losses.min():.6g}, "
                    f"q25={q25:.6g}, median={median:.6g}, q75={q75:.6g}, "
                    f"max={finite_losses.max():.6g}, mean={finite_losses.mean():.6g}, "
                    f"std={finite_losses.std():.6g}",
                    flush=True,
                )
                if np.isfinite(previous_improvement):
                    direction = "improved" if previous_improvement > 0 else "did not improve"
                    print(
                        f"  Incumbent comparison: previous={incumbent_loss:.6g}, "
                        f"current generation best={finite_losses.min():.6g}, "
                        f"{direction} by {previous_improvement:.6g} "
                        f"({previous_improvement_pct:.2f}%).",
                        flush=True,
                    )
                else:
                    print(
                        "  Incumbent comparison: first completed generation; "
                        "no previous objective is available.",
                        flush=True,
                    )
                if population_rmse is not None and population_accuracy is not None:
                    ranking = np.argsort(np.asarray(losses, dtype=float))[
                        : min(5, len(losses))
                    ]
                    print("  Top candidates:", flush=True)
                    for rank, candidate_index in enumerate(ranking, start=1):
                        print(
                            f"    #{rank}: candidate {candidate_index + 1}, "
                            f"objective={float(losses[candidate_index]):.6g}, "
                            f"NRMSE={population_rmse[candidate_index]:.4f}, "
                            f"accuracy={population_accuracy[candidate_index]:.1f}%, "
                            f"minimum={population_minimum_accuracy[candidate_index]:.1f}%, "
                            f"floor={'PASS' if target_floor_feasible[candidate_index] else 'FAIL'}",
                            flush=True,
                        )
                    print(
                        "  All-target accuracy floor: "
                        f"{int(np.sum(target_floor_feasible))}/{len(asked)} "
                        f"candidates have every target >= "
                        f"{MINIMUM_TARGET_ACCURACY_PCT:.0f}%; "
                        f"leader floor penalty="
                        f"{target_floor_penalty[generation_winner]:.4f}; "
                        f"leader dynamic-recovery penalty="
                        f"{dynamic_path_penalty[generation_winner]:.4f}.",
                        flush=True,
                    )
                    print("  Leader target fit:", flush=True)
                    wrong_direction_targets = []
                    for target_index, target_name in enumerate(target_names):
                        raw_error = (
                            population_simulated[generation_winner, target_index]
                            - observed_values[target_index]
                        )
                        normalised_error = population_errors[
                            generation_winner, target_index
                        ]
                        target_accuracy = np.exp(-abs(normalised_error)) * 100.0
                        print(
                            f"    {target_name}: observed={observed_values[target_index]:.6f}, "
                            f"simulated={population_simulated[generation_winner, target_index]:.6f}, "
                            f"raw_error={raw_error:+.6f}, "
                            f"normalised_error={normalised_error:+.3f}, "
                            f"accuracy={target_accuracy:.1f}%",
                            flush=True,
                        )
                        observed_value = observed_values[target_index]
                        simulated_value = population_simulated[
                            generation_winner, target_index
                        ]
                        if (
                            observed_value < 0.0 and simulated_value >= 0.0
                        ) or (
                            observed_value > 0.0 and simulated_value <= 0.0
                        ):
                            wrong_direction_targets.append(target_name)
                    winner_normalised = np.asarray(
                        asked[generation_winner], dtype=float
                    )
                    boundary_names = [
                        name
                        for name, value in zip(
                            selected_names, winner_normalised, strict=True
                        )
                        if value <= 0.02 or value >= 0.98
                    ]
                    baseline_errors = np.abs(
                        population_errors[economic_baseline_index]
                    )
                    winner_errors = np.abs(
                        population_errors[generation_winner]
                    )
                    improved_target_count = int(
                        np.sum(winner_errors < baseline_errors - 1e-12)
                    )
                    print(
                        "  Structural diagnostics: "
                        f"targets improved over fixed economic baseline="
                        f"{improved_target_count}/{len(target_names)}; "
                        f"wrong-direction targets="
                        f"{wrong_direction_targets or 'none'}; "
                        f"boundary parameters={boundary_names or 'none'}.",
                        flush=True,
                    )
                    if wrong_direction_targets:
                        print(
                            "  DIRECTION WARNING: the leader has crisis "
                            "outcomes with signs opposite to the observations.",
                            flush=True,
                        )
                    if boundary_names:
                        print(
                            "  BOUNDARY WARNING: the winning candidate lies "
                            "at or within 2% of an admissible parameter bound.",
                            flush=True,
                        )
                    if improved_target_count < min(3, len(target_names)):
                        print(
                            "  BALANCE WARNING: the leader improves fewer "
                            "than three targets relative to the baseline.",
                            flush=True,
                        )
                print("  Calibrated parameter population:", flush=True)
                for parameter_offset, parameter_name in enumerate(selected_names):
                    values = physical[:, parameter_offset]
                    print(
                        f"    {parameter_name}: leader={values[generation_winner]:.6g}, "
                        f"min={values.min():.6g}, mean={values.mean():.6g}, "
                        f"median={np.median(values):.6g}, max={values.max():.6g}",
                        flush=True,
                    )
                cma_mean = np.asarray(es.mean, dtype=float)
                print(
                    f"  CMA-ES state: sigma={float(es.sigma):.6g}, "
                    f"normalised_mean={np.array2string(cma_mean, precision=4)}, "
                    f"best_so_far={float(es.result.fbest):.6g}",
                    flush=True,
                )
                current_best = float(es.result.fbest)
                if not np.isfinite(stagnation_reference):
                    stagnation_reference = current_best
                    stagnation_generations = 0
                elif current_best <= stagnation_reference * 0.99:
                    stagnation_reference = current_best
                    stagnation_generations = 0
                else:
                    stagnation_generations += 1
                print(
                    "  Stagnation monitor: "
                    f"{stagnation_generations}/8 generations without at "
                    "least 1% best-objective improvement.",
                    flush=True,
                )
                if stagnation_generations >= 8:
                    stopped_for_stagnation = True
                    print(
                        "  STAGNATION STOP: checkpoint saved after eight "
                        "generations without a meaningful improvement.",
                        flush=True,
                    )
                print(
                    f"  Reliability: failed replicas={failed_event_replicas}/"
                    f"{generation_replicas}; throughput={throughput:,.0f} replicas/hour; "
                    f"GPU peak={torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB",
                    flush=True,
                )
                if (
                    result.activation_diagnostics is not None
                    and result.activation_names
                ):
                    activation_population = (
                        result.activation_diagnostics.detach().cpu().reshape(
                            len(asked), len(seeds), -1
                        ).mean(dim=1)
                    )
                    activation_lookup = {
                        name: float(
                            activation_population[
                                generation_winner, index
                            ]
                        )
                        for index, name in enumerate(result.activation_names)
                    }
                    trigger_names = (
                        "insolvency_default_trigger_count_total",
                        "persistent_funding_arrear_trigger_count_total",
                        "funding_cost_default_trigger_count_total",
                        "margin_default_trigger_count_total",
                    )
                    print(
                        "  Default-trigger audit: "
                        + ", ".join(
                            f"{name.replace('_default_trigger_count_total', '')}="
                            f"{activation_lookup.get(name, float('nan')):.1f}"
                            for name in trigger_names
                        ),
                        flush=True,
                    )
                    print(
                        "  Official-sector liquidity bridge: "
                        f"{activation_lookup.get('emergency_liquidity_facility_support_total', float('nan')):,.2f} "
                        "balance-sheet units (cash matched by other liabilities).",
                        flush=True,
                    )
                    print(
                        "  Acute systemic resolution: "
                        f"{activation_lookup.get('systemic_resolution_reentry_count_total', float('nan')):.1f} "
                        "agent resolutions; "
                        f"{activation_lookup.get('systemic_resolution_capital_injection_total', float('nan')):,.2f} "
                        "capital units injected before bilateral-contract cancellation.",
                        flush=True,
                    )
                    print(
                        "  Dynamic plausibility objective: "
                        "mean recovery-path penalty="
                        f"{activation_lookup.get('dynamic_recovery_plausibility_penalty', 0.0):.4f}. "
                        "Zero means the crisis leverage peak remained within "
                        "the accounting-consistent cap and all four gaps "
                        "closed by at least 25% in the first recovery year.",
                        flush=True,
                    )
                print(
                    f"  Saved: checkpoint={state_path}; "
                    f"candidate summaries={log_path}; "
                    f"generation summaries={generation_summary_path}\n",
                    flush=True,
                )
            print(
                f"FINISHED CMA-ES GENERATION {generation + 1} OF {generations}; "
                f"next generation="
                f"{generation + 2 if generation + 1 < generations else 'none (calibration complete)'}",
                flush=True,
            )
            # the next generation needs only cma-es state and the compact csv
            # summaries; release all simulation-sized tensors immediately.
            del result, replica_losses, failures, moment_values, candidates
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if max_seconds is not None and time.monotonic() - started_at >= max_seconds:
                print(
                    f"Time limit reached after generation {generation + 1}; "
                    "the saved checkpoint can be resumed.",
                    flush=True,
                )
                break
            if stopped_for_stagnation:
                break
        summary_stream.close()
    best = list(es.result.xbest)
    return {
        "best_normalised": best,
        "best_loss": float(es.result.fbest),
        "state_path": str(state_path),
        "log_path": str(log_path),
        "generation_summary_path": str(generation_summary_path),
        "selection_strategy": "elitist_cmaes_previous_best_carryover",
        "parameter_indices": selected_indices,
        "parameter_names": selected_names,
        "completed_generations": int(es.countiter),
        "stopped_for_time_budget": bool(
            max_seconds is not None and time.monotonic() - started_at >= max_seconds
        ),
        "stopped_for_stagnation": stopped_for_stagnation,
    }
