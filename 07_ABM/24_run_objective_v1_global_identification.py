from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "01_data" / "funding_stress_index_inputs"
DEFAULT_COMPILED = DATA_ROOT / "cuda_compiled" / "empirical_gfc_2006-01-03_2011-12-30.pt"
DEFAULT_TARGET_MANIFEST = (
    DATA_ROOT
    / "empirical_calibration"
    / "objective_v1"
    / "empirical_target_audit_objective_v1.csv"
)
OUTPUT_ROOT = DATA_ROOT / "empirical_calibration" / "objective_v1" / "global_identification"
OBJECTIVE_OUTPUT_ROOT = DATA_ROOT / "empirical_calibration" / "objective_v1"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


PARAMETER_METADATA = {
    "secured_funding_withdrawal_sensitivity": {
        "equation": "rollover_probability = base_probability * rollover_multiplier - edge_rollover_sensitivity * parameter * stress",
        "lower": 0.25,
        "central": 1.0,
        "upper": 3.0,
        "transform": "linear multiplier",
        "primary_identifying_target": "secured_financing_contraction",
        "justification": "Primary-dealer secured financing contraction identifies stress sensitivity of bilateral rollover withdrawal.",
    },
    "target_leverage_adjustment_speed": {
        "equation": "max_leverage_t = max_leverage_{t-1} + clamp(base_adjustment_speed * parameter, 0, 1) * (target_max_leverage - max_leverage_{t-1})",
        "lower": 0.25,
        "central": 1.0,
        "upper": 3.0,
        "transform": "linear speed multiplier",
        "primary_identifying_target": "leverage_contraction",
        "justification": "Observed leverage contraction identifies the speed at which internal/regulatory leverage limits tighten.",
    },
    "forced_liquidation_intensity": {
        "equation": "forced_sale_value = (leverage_repayment + liquidity_shortfall) * clamp(agent_liquidation_sensitivity * parameter * (1 + 0.25 * perceived_crisis), 0.02, 0.75)",
        "lower": 0.25,
        "central": 1.0,
        "upper": 3.0,
        "transform": "linear intensity multiplier",
        "primary_identifying_target": "aggregate_asset_contraction",
        "justification": "Aggregate asset contraction identifies forced liquidation intensity only when leverage/liquidity triggers bind.",
    },
    "equity_buffer_sensitivity": {
        "equation": "solvency_default = equity <= parameter * total_assets; default cascade and distress begin before zero book equity when parameter > 0",
        "lower": 0.0,
        "central": 0.0,
        "upper": 0.05,
        "transform": "linear equity/assets threshold",
        "primary_identifying_target": "equity_depletion",
        "justification": "Equity depletion identifies the loss-absorption/default buffer threshold if the range crosses economically active states.",
    },
}

PARAMETERS = tuple(PARAMETER_METADATA)
TARGETS = (
    "secured_financing_contraction",
    "aggregate_asset_contraction",
    "equity_depletion",
    "leverage_contraction",
)
NEGLIGIBLE_EFFECT = 0.05
MATERIAL_EFFECT = 0.10
MIN_SIGN_STABILITY = 0.75
MIN_MONOTONICITY = 0.65
MAX_FAILURE_RATE = 0.05
MAX_VIOLATION_RATE = 0.01
MAX_SELECTED_COSINE = 0.95


def sha256_file(path: Path) -> str:
    if not path.exists():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def atomic_write_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def normalise_for_json(value):
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, list):
        return [normalise_for_json(item) for item in value]
    if isinstance(value, dict):
        return {key: normalise_for_json(item) for key, item in value.items()}
    return value


def stable_hash(payload: dict) -> str:
    blob = json.dumps(normalise_for_json(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def latin_hypercube(samples: int, dimensions: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    design = np.empty((samples, dimensions), dtype=float)
    for dim in range(dimensions):
        cut = (np.arange(samples) + rng.random(samples)) / samples
        design[:, dim] = rng.permutation(cut)
    return design


def parse_seeds(text: str) -> list[int]:
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def standardise(frame: pd.DataFrame) -> pd.DataFrame:
    numeric = frame.astype(float)
    std = numeric.std(ddof=0).replace(0.0, np.nan)
    return ((numeric - numeric.mean()) / std).fillna(0.0)


def safe_corr(left: pd.Series, right: pd.Series) -> float:
    left = pd.to_numeric(left, errors="coerce")
    right = pd.to_numeric(right, errors="coerce")
    if left.std(ddof=0) == 0 or right.std(ddof=0) == 0:
        return 0.0
    value = left.corr(right)
    return float(value) if np.isfinite(value) else 0.0


def spearman(left: pd.Series, right: pd.Series) -> float:
    return safe_corr(left.rank(), right.rank())


def regression_betas(x: pd.DataFrame, y: pd.Series) -> pd.Series:
    xz = standardise(x)
    yz = standardise(pd.DataFrame({"target": y}))["target"]
    matrix = np.column_stack([np.ones(len(xz)), xz.to_numpy()])
    try:
        beta = np.linalg.lstsq(matrix, yz.to_numpy(), rcond=None)[0][1:]
    except np.linalg.LinAlgError:
        beta = np.zeros(xz.shape[1])
    return pd.Series(beta, index=x.columns, dtype=float)


def partial_rank_corr(x: pd.DataFrame, parameter: str, target: pd.Series) -> float:
    ranked_x = x.rank()
    ranked_y = target.rank()
    others = [column for column in ranked_x.columns if column != parameter]
    if not others:
        return spearman(ranked_x[parameter], ranked_y)
    control = np.column_stack([np.ones(len(ranked_x)), ranked_x[others].to_numpy(dtype=float)])
    try:
        parameter_resid = ranked_x[parameter].to_numpy(dtype=float) - control @ np.linalg.lstsq(
            control, ranked_x[parameter].to_numpy(dtype=float), rcond=None
        )[0]
        target_resid = ranked_y.to_numpy(dtype=float) - control @ np.linalg.lstsq(
            control, ranked_y.to_numpy(dtype=float), rcond=None
        )[0]
    except np.linalg.LinAlgError:
        return 0.0
    return safe_corr(pd.Series(parameter_resid), pd.Series(target_resid))


def elementary_effect(parameter: pd.Series, target: pd.Series) -> float:
    ordered = pd.DataFrame({"x": parameter, "y": target}).sort_values("x")
    dx = ordered["x"].diff().to_numpy()[1:]
    dy = ordered["y"].diff().to_numpy()[1:]
    mask = np.isfinite(dx) & np.isfinite(dy) & (np.abs(dx) > 1e-12)
    if not mask.any():
        return 0.0
    effect = dy[mask] / dx[mask]
    scale = float(pd.to_numeric(target, errors="coerce").std(ddof=0) or 1.0)
    return float(np.nanmedian(effect) / max(scale, 1e-12))


def monotonicity_score(parameter: pd.Series, target: pd.Series) -> float:
    ordered = pd.DataFrame({"x": parameter, "y": target}).sort_values("x")
    diffs = ordered["y"].diff().to_numpy()[1:]
    diffs = diffs[np.isfinite(diffs)]
    if diffs.size == 0:
        return 0.0
    return float(max(np.mean(diffs >= 0), np.mean(diffs <= 0)))


def bootstrap_ci(
    frame: pd.DataFrame,
    parameter: str,
    target: str,
    *,
    draws: int,
    seed: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = []
    n = len(frame)
    for _ in range(draws):
        sample = frame.iloc[rng.integers(0, n, n)]
        values.append(spearman(sample[parameter], sample[target]))
    return float(np.nanpercentile(values, 2.5)), float(np.nanpercentile(values, 97.5))


def sign_stability(seed_frame: pd.DataFrame, parameter: str, target: str) -> float:
    signs = []
    for _, group in seed_frame.groupby("seed"):
        value = spearman(group[parameter], group[target])
        if abs(value) >= NEGLIGIBLE_EFFECT:
            signs.append(math.copysign(1.0, value))
    if not signs:
        return 0.0
    positive = sum(sign > 0 for sign in signs) / len(signs)
    negative = sum(sign < 0 for sign in signs) / len(signs)
    return float(max(positive, negative))


def nonlinearity_indicator(parameter: pd.Series, target: pd.Series) -> float:
    frame = pd.DataFrame({"x": parameter, "y": target}).sort_values("x")
    x = frame["x"].to_numpy(dtype=float)
    y = frame["y"].to_numpy(dtype=float)
    if len(np.unique(x)) < 4 or np.nanstd(y) == 0:
        return 0.0
    linear = np.polyfit(x, y, deg=1)
    quadratic = np.polyfit(x, y, deg=2)
    linear_resid = y - np.polyval(linear, x)
    quadratic_resid = y - np.polyval(quadratic, x)
    linear_sse = float(np.nansum(linear_resid ** 2))
    quadratic_sse = float(np.nansum(quadratic_resid ** 2))
    if linear_sse <= 1e-18:
        return 0.0
    return float(max(0.0, (linear_sse - quadratic_sse) / linear_sse))


def vif_table(parameters: pd.DataFrame) -> pd.DataFrame:
    rows = []
    x = standardise(parameters)
    for parameter in x.columns:
        others = [column for column in x.columns if column != parameter]
        matrix = np.column_stack([np.ones(len(x)), x[others].to_numpy()])
        y = x[parameter].to_numpy()
        try:
            fitted = matrix @ np.linalg.lstsq(matrix, y, rcond=None)[0]
            sst = float(((y - y.mean()) ** 2).sum())
            sse = float(((y - fitted) ** 2).sum())
            r2 = 0.0 if sst <= 1e-18 else 1.0 - sse / sst
        except np.linalg.LinAlgError:
            r2 = 1.0
        rows.append({
            "parameter": parameter,
            "vif": float(1.0 / max(1.0 - r2, 1e-12)),
            "r_squared_on_other_parameters": float(r2),
        })
    return pd.DataFrame(rows)


def cosine_similarity_rows(sensitivity: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for i, left in enumerate(sensitivity.index):
        left_vector = sensitivity.loc[left].to_numpy(dtype=float)
        for right in sensitivity.index[i + 1:]:
            right_vector = sensitivity.loc[right].to_numpy(dtype=float)
            denom = np.linalg.norm(left_vector) * np.linalg.norm(right_vector)
            cosine = 0.0 if denom <= 1e-18 else float(left_vector @ right_vector / denom)
            rows.append({
                "parameter_a": left,
                "parameter_b": right,
                "sensitivity_vector_cosine_similarity": cosine,
                "near_collinear_abs_ge_0p95": abs(cosine) >= MAX_SELECTED_COSINE,
            })
    return pd.DataFrame(rows)


def profile_curvature(point_frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for parameter in PARAMETERS:
        grouped = point_frame.assign(bin=pd.qcut(point_frame[parameter], q=min(10, len(point_frame)), duplicates="drop"))
        profile = grouped.groupby("bin", observed=True).agg(
            x=(parameter, "mean"),
            loss=("loss_mean", "mean"),
        ).dropna()
        curvature = 0.0
        if len(profile) >= 3:
            x = profile["x"].to_numpy(dtype=float)
            y = profile["loss"].to_numpy(dtype=float)
            try:
                curvature = float(2.0 * np.polyfit(x, y, deg=2)[0])
            except np.linalg.LinAlgError:
                curvature = 0.0
        rows.append({"parameter": parameter, "profile_loss_curvature": curvature})
    return pd.DataFrame(rows)


def choose_informative_points(point_frame: pd.DataFrame, count: int) -> list[int]:
    if count >= len(point_frame):
        return point_frame["sample_id"].astype(int).tolist()
    selected: set[int] = set()
    low_loss = point_frame.nsmallest(max(count // 2, 1), "loss_mean")["sample_id"].astype(int)
    selected.update(low_loss.tolist())
    remaining_quota = count - len(selected)
    if remaining_quota > 0:
        distance_columns = list(PARAMETERS)
        centre = point_frame[distance_columns].median()
        distance = ((point_frame[distance_columns] - centre) ** 2).sum(axis=1) ** 0.5
        diverse = point_frame.assign(distance=distance).sort_values("distance", ascending=False)
        for sample_id in diverse["sample_id"].astype(int):
            selected.add(sample_id)
            if len(selected) >= count:
                break
    return sorted(selected)


def candidate_chunks(
    sample_ids: list[int],
    replica_batch: int,
    seed_count: int,
    checkpoint_candidates: int | None,
) -> list[list[int]]:
    candidates_per_chunk = max(1, int(replica_batch) // max(int(seed_count), 1))
    if checkpoint_candidates is not None:
        candidates_per_chunk = min(candidates_per_chunk, max(1, int(checkpoint_candidates)))
    return [
        sample_ids[start:start + candidates_per_chunk]
        for start in range(0, len(sample_ids), candidates_per_chunk)
    ]


def build_candidates(runner, design: np.ndarray) -> torch.Tensor:
    candidates = runner.baseline_candidate(device="cpu").repeat(len(design), 1)
    name_to_index = {name: index for index, name in enumerate(runner.PARAMETER_NAMES)}
    for local_index, parameter in enumerate(PARAMETERS):
        candidates[:, name_to_index[parameter]] = torch.tensor(design[:, local_index], dtype=torch.float64)
    return candidates


def run_or_load_stage(
    runner,
    compiled: dict,
    candidates: torch.Tensor,
    seeds: list[int],
    sample_ids: list[int],
    *,
    stage: str,
    output_root: Path,
    batch_size: int,
    ticks: int | None,
    stochastic_scale: float,
    target_manifest: Path,
    resume: bool,
    checkpoint_candidates: int | None,
    invariant_frequency: int,
) -> pd.DataFrame:
    checkpoint_root = output_root / "checkpoints" / stage
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    batch_log_path = output_root / "checkpoint_batch_log.csv"
    rows: list[pd.DataFrame] = []
    chunks = candidate_chunks(sample_ids, batch_size, len(seeds), checkpoint_candidates)
    index_by_sample_id = {sample_id: index for index, sample_id in enumerate(sample_ids)}
    for chunk_number, chunk_sample_ids in enumerate(chunks, start=1):
        checkpoint = checkpoint_root / (
            f"{stage}_chunk_{chunk_number:04d}_samples_{chunk_sample_ids[0]}_{chunk_sample_ids[-1]}.csv"
        )
        if resume and checkpoint.exists():
            rows.append(pd.read_csv(checkpoint))
            continue
        local_indexes = [index_by_sample_id[sample_id] for sample_id in chunk_sample_ids]
        chunk_candidates = candidates[local_indexes]
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            free_before, total_memory = torch.cuda.mem_get_info()
        else:
            free_before, total_memory = 0, 0
        started = time.perf_counter()
        result = runner.run_chunked(
            compiled,
            chunk_candidates,
            seeds,
            requested_replica_batch=batch_size,
            stochastic=True,
            stochastic_scale=stochastic_scale,
            empirical_target_manifest=str(target_manifest),
            ticks=ticks,
            invariant_frequency=invariant_frequency,
        )
        elapsed = time.perf_counter() - started
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            free_after, _ = torch.cuda.mem_get_info()
            peak_allocated = torch.cuda.max_memory_allocated()
        else:
            free_after, peak_allocated = 0, 0
        seed_frame, _ = result_frames(runner, result, chunk_candidates, seeds, chunk_sample_ids)
        seed_frame = seed_frame.assign(stage=stage, chunk_number=chunk_number)
        atomic_write_frame(checkpoint, seed_frame)
        rows.append(seed_frame)
        log_row = pd.DataFrame([{
            "stage": stage,
            "chunk_number": chunk_number,
            "first_sample_id": chunk_sample_ids[0],
            "last_sample_id": chunk_sample_ids[-1],
            "candidate_count": len(chunk_sample_ids),
            "seed_count": len(seeds),
            "replica_count": len(chunk_sample_ids) * len(seeds),
            "elapsed_seconds": elapsed,
            "replicas_per_hour": len(chunk_sample_ids) * len(seeds) / max(elapsed, 1e-12) * 3600.0,
            "cuda_total_memory_bytes": int(total_memory),
            "cuda_free_before_bytes": int(free_before),
            "cuda_free_after_bytes": int(free_after),
            "cuda_peak_allocated_bytes": int(peak_allocated),
            "checkpoint": str(checkpoint),
        }])
        if batch_log_path.exists():
            existing = pd.read_csv(batch_log_path)
            log = pd.concat([existing, log_row], ignore_index=True)
        else:
            log = log_row
        atomic_write_frame(batch_log_path, log)
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def point_frame_from_seed_frame(seed_frame: pd.DataFrame) -> pd.DataFrame:
    activation_candidates = [
        column for column in seed_frame.columns
        if column not in PARAMETERS
        and column not in TARGETS
        and (
            column.startswith("funding_withdrawal")
            or column.startswith("forced_liquidation")
            or column.endswith("constrained_agent_tick_share")
            or column.startswith("equity_buffer")
            or column.startswith("default_agent")
        )
    ]
    return (
        seed_frame.groupby("sample_id", as_index=False)
        .agg({
            "loss": "mean",
            "failed": "mean",
            "invariant_violations": "mean",
            **{parameter: "first" for parameter in PARAMETERS},
            **{target: "mean" for target in TARGETS},
            **{column: "mean" for column in activation_candidates},
        })
        .rename(columns={
            "loss": "loss_mean",
            "failed": "failure_rate",
            "invariant_violations": "violation_rate",
        })
    )


def result_frames(
    runner,
    result,
    candidates: torch.Tensor,
    seeds: list[int],
    sample_ids: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    seed_count = len(seeds)
    physical = runner.denormalise_parameters(candidates).cpu().numpy()
    params = pd.DataFrame(physical, columns=runner.PARAMETER_NAMES)
    params = params[list(PARAMETERS)].copy()
    rows = []
    moments = result.moments.detach().cpu().numpy()
    loss = result.replica_loss.detach().cpu().numpy() if result.replica_loss is not None else np.full(len(moments), np.nan)
    failed = result.failed.detach().cpu().numpy().astype(int)
    violations = result.violations.detach().cpu().numpy().astype(int)
    activation = (
        result.activation_diagnostics.detach().cpu().numpy()
        if result.activation_diagnostics is not None
        else np.zeros((len(moments), 0))
    )
    for candidate_index, sample_id in enumerate(sample_ids):
        for seed_index, seed in enumerate(seeds):
            row_index = candidate_index * seed_count + seed_index
            row = {
                "sample_id": int(sample_id),
                "seed": int(seed),
                "loss": float(loss[row_index]),
                "failed": int(failed[row_index]),
                "invariant_violations": int(violations[row_index]),
            }
            row.update(params.iloc[candidate_index].to_dict())
            row.update({
                name: float(moments[row_index, moment_index])
                for moment_index, name in enumerate(result.moment_names)
            })
            row.update({
                name: float(activation[row_index, activation_index])
                for activation_index, name in enumerate(result.activation_names)
            })
            rows.append(row)
    seed_frame = pd.DataFrame(rows)
    aggregation = {
        "loss": ["mean", "std"],
        "failed": "mean",
        "invariant_violations": "mean",
    }
    for parameter in PARAMETERS:
        aggregation[parameter] = "first"
    for target in result.moment_names:
        aggregation[target] = ["mean", "std"]
    for activation_name in result.activation_names:
        aggregation[activation_name] = "mean"
    point_frame = seed_frame.groupby("sample_id", as_index=False).agg(aggregation)
    point_frame.columns = [
        "_".join(column).strip("_") if isinstance(column, tuple) else column
        for column in point_frame.columns
    ]
    point_frame = point_frame.rename(columns={
        "loss_mean": "loss_mean",
        "loss_std": "loss_std",
        "failed_mean": "failure_rate",
        "invariant_violations_mean": "violation_rate",
    })
    for parameter in PARAMETERS:
        point_frame = point_frame.rename(columns={f"{parameter}_first": parameter})
    for target in result.moment_names:
        point_frame = point_frame.rename(columns={
            f"{target}_mean": target,
            f"{target}_std": f"{target}_seed_std",
        })
    for activation_name in result.activation_names:
        point_frame = point_frame.rename(columns={f"{activation_name}_mean": activation_name})
    return seed_frame, point_frame


def diagnostics(
    seed_frame: pd.DataFrame,
    point_frame: pd.DataFrame,
    *,
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    parameter_frame = point_frame[list(PARAMETERS)]
    moment_frame = point_frame[list(TARGETS)]
    betas = {
        target: regression_betas(parameter_frame, point_frame[target])
        for target in TARGETS
    }
    rows = []
    sensitivity = pd.DataFrame(index=PARAMETERS, columns=TARGETS, dtype=float)
    for parameter in PARAMETERS:
        for target in TARGETS:
            rho = spearman(point_frame[parameter], point_frame[target])
            beta = float(betas[target].loc[parameter])
            partial = partial_rank_corr(parameter_frame, parameter, point_frame[target])
            elementary = elementary_effect(point_frame[parameter], point_frame[target])
            ci_low, ci_high = bootstrap_ci(
                point_frame, parameter, target,
                draws=bootstrap_draws,
                seed=bootstrap_seed + 17 * (PARAMETERS.index(parameter) + 1) + TARGETS.index(target),
            )
            sign = sign_stability(seed_frame, parameter, target)
            nonlinear = nonlinearity_indicator(point_frame[parameter], point_frame[target])
            sensitivity.loc[parameter, target] = partial
            rows.append({
                "parameter": parameter,
                "target": target,
                "spearman_rank_correlation": rho,
                "standardised_regression_coefficient": beta,
                "partial_rank_correlation": partial,
                "elementary_effect": elementary,
                "effect_sign_stability_across_seeds": sign,
                "bootstrap_ci_low": ci_low,
                "bootstrap_ci_high": ci_high,
                "bootstrap_excludes_negligible_region": ci_low > NEGLIGIBLE_EFFECT or ci_high < -NEGLIGIBLE_EFFECT,
                "nonlinearity_indicator": nonlinear,
            })
    pairwise = cosine_similarity_rows(sensitivity)
    vif = vif_table(parameter_frame)
    jacobian = sensitivity.to_numpy(dtype=float).T
    singular_values = np.linalg.svd(jacobian, compute_uv=False)
    rank = int((singular_values > 1e-8).sum())
    condition = float(singular_values.max() / max(singular_values.min(), 1e-12)) if len(singular_values) else float("inf")
    rank_rows = [{
        "diagnostic": "local_moment_jacobian_condition_number",
        "value": condition,
    }, {
        "diagnostic": "local_moment_jacobian_numerical_rank",
        "value": rank,
    }]
    for index, value in enumerate(singular_values, start=1):
        rank_rows.append({"diagnostic": f"singular_value_{index}", "value": float(value)})
    return pd.DataFrame(rows), sensitivity, pairwise, vif, pd.DataFrame(rank_rows)


def selection_table(
    point_frame: pd.DataFrame,
    parameter_target: pd.DataFrame,
    pairwise: pd.DataFrame,
    profile: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    selected: list[str] = []
    for parameter, meta in PARAMETER_METADATA.items():
        subset = parameter_target.loc[parameter_target["parameter"].eq(parameter)]
        max_abs_effect = float(subset["partial_rank_correlation"].abs().max())
        primary = meta["primary_identifying_target"]
        primary_row = subset.loc[subset["target"].eq(primary)].iloc[0]
        monotonicity = monotonicity_score(point_frame[parameter], point_frame[primary])
        failure_rate = float(point_frame["failure_rate"].mean())
        violation_rate = float(point_frame["violation_rate"].gt(0).mean())
        stable = bool(subset["effect_sign_stability_across_seeds"].max() >= MIN_SIGN_STABILITY)
        ci_excludes = bool(subset["bootstrap_excludes_negligible_region"].any())
        coherent = monotonicity >= MIN_MONOTONICITY
        material = max_abs_effect >= MATERIAL_EFFECT
        low_failure = failure_rate <= MAX_FAILURE_RATE and violation_rate <= MAX_VIOLATION_RATE
        collinear_with = ""
        candidate_vector = subset.set_index("target")["partial_rank_correlation"].reindex(TARGETS).to_numpy(dtype=float)
        for existing in selected:
            existing_vector = parameter_target.loc[
                parameter_target["parameter"].eq(existing)
            ].set_index("target")["partial_rank_correlation"].reindex(TARGETS).to_numpy(dtype=float)
            denom = np.linalg.norm(candidate_vector) * np.linalg.norm(existing_vector)
            cosine = 0.0 if denom <= 1e-18 else float(candidate_vector @ existing_vector / denom)
            if abs(cosine) >= MAX_SELECTED_COSINE:
                collinear_with = existing
                break
        if not material:
            status = "fixed_low_sensitivity"
        elif not stable:
            status = "fixed_seed_unstable"
        elif not ci_excludes:
            status = "fixed_bootstrap_ci_includes_negligible_effect"
        elif not low_failure:
            status = "fixed_failure_or_invariant_risk"
        elif not coherent:
            status = "fixed_economically_incoherent_or_nonmonotone"
        elif collinear_with:
            status = f"fixed_collinear_with_{collinear_with}"
        else:
            status = "calibrated_candidate"
            selected.append(parameter)
        rows.append({
            "parameter": parameter,
            **meta,
            "primary_target_spearman": float(primary_row["spearman_rank_correlation"]),
            "primary_target_partial_rank_correlation": float(primary_row["partial_rank_correlation"]),
            "primary_target_standardised_regression_coefficient": float(primary_row["standardised_regression_coefficient"]),
            "primary_target_elementary_effect": float(primary_row["elementary_effect"]),
            "primary_target_bootstrap_ci_low": float(primary_row["bootstrap_ci_low"]),
            "primary_target_bootstrap_ci_high": float(primary_row["bootstrap_ci_high"]),
            "max_abs_standardised_effect": max_abs_effect,
            "primary_target_monotonicity": monotonicity,
            "seed_stability": float(subset["effect_sign_stability_across_seeds"].max()),
            "bootstrap_excludes_negligible_region": ci_excludes,
            "mean_failure_rate": failure_rate,
            "invariant_violation_point_rate": violation_rate,
            "max_nonlinearity_indicator": float(subset["nonlinearity_indicator"].max()),
            "profile_loss_curvature": float(profile.loc[profile["parameter"].eq(parameter), "profile_loss_curvature"].iloc[0]),
            "collinearity_diagnostic": f"collinear_with_{collinear_with}" if collinear_with else "not_nearly_collinear_with_selected",
            "final_status": status,
        })
    return pd.DataFrame(rows)


def run_identification(
    *,
    compiled_path: Path,
    target_manifest: Path,
    output_root: Path,
    samples: int,
    seeds: list[int],
    refinement_seeds: list[int],
    refinement_points: int,
    lhs_seed: int,
    batch_size: int,
    ticks: int | None,
    stochastic_scale: float,
    bootstrap_draws: int,
    skip_refinement: bool,
    update_gate: bool,
    resume: bool,
    checkpoint_candidates: int | None,
    invariant_frequency: int,
) -> dict[str, str]:
    from importlib import import_module

    runner = import_module("07_ABM.cuda_backend.runner")
    compiled = torch.load(compiled_path, map_location="cpu", weights_only=False)
    output_root.mkdir(parents=True, exist_ok=True)
    run_config = {
        "objective_version": "empirical_fixed_network_objective_v1_four_external_targets",
        "target_manifest": target_manifest,
        "target_manifest_hash": sha256_file(target_manifest),
        "market_tensor": compiled_path,
        "market_tensor_hash": sha256_file(compiled_path),
        "parameters": list(PARAMETERS),
        "parameter_metadata": PARAMETER_METADATA,
        "runner_parameter_names": list(runner.PARAMETER_NAMES),
        "runner_parameter_bounds": runner.PARAMETER_BOUNDS.detach().cpu().tolist(),
        "samples": samples,
        "initial_seeds": seeds,
        "refinement_seeds": refinement_seeds if not skip_refinement else [],
        "refinement_points_requested": refinement_points if not skip_refinement else 0,
        "lhs_seed": lhs_seed,
        "batch_size_requested": batch_size,
        "checkpoint_candidates": checkpoint_candidates,
        "invariant_frequency": invariant_frequency,
        "ticks": ticks or "full_compiled_window",
        "stochastic_scale": stochastic_scale,
        "bootstrap_draws": bootstrap_draws,
    }
    run_config["run_config_hash"] = stable_hash(run_config)
    run_config_path = output_root / "run_config.json"
    if run_config_path.exists():
        existing_config = json.loads(run_config_path.read_text(encoding="utf-8"))
        if existing_config.get("run_config_hash") != run_config["run_config_hash"]:
            if not resume:
                raise RuntimeError(
                    f"{run_config_path} already exists for a different run. "
                    "Use a different --output-root, or use --resume only with the identical objective/tensor/bounds/seeds."
                )
            raise RuntimeError(
                "Refusing to resume: objective, tensor, bounds, seeds, ticks, or design configuration changed."
            )
    else:
        atomic_write_text(run_config_path, json.dumps(normalise_for_json(run_config), indent=2))
    design = latin_hypercube(samples, len(PARAMETERS), lhs_seed)
    candidates = build_candidates(runner, design)
    sample_ids = list(range(samples))
    seed_frame = run_or_load_stage(
        runner,
        compiled,
        candidates,
        seeds,
        sample_ids,
        stage="global_initial",
        output_root=output_root,
        batch_size=batch_size,
        ticks=ticks,
        stochastic_scale=stochastic_scale,
        target_manifest=target_manifest,
        resume=resume,
        checkpoint_candidates=checkpoint_candidates,
        invariant_frequency=invariant_frequency,
    )
    stage_frames = [seed_frame.assign(stage="global_initial")]
    point_frame = point_frame_from_seed_frame(seed_frame)
    point_frames = [point_frame.assign(stage="global_initial")]
    refinement_ids: list[int] = []
    if not skip_refinement and refinement_seeds and refinement_points > 0:
        refinement_id_path = output_root / "refinement_sample_ids.json"
        selected_refinement_ids = choose_informative_points(point_frame, min(refinement_points, samples))
        if refinement_id_path.exists():
            existing_ids = json.loads(refinement_id_path.read_text(encoding="utf-8"))["refinement_sample_ids"]
            if existing_ids != selected_refinement_ids:
                if resume:
                    raise RuntimeError("Refusing to resume: deterministic refinement point selection changed.")
                raise RuntimeError("Existing refinement_sample_ids.json conflicts with current design.")
            refinement_ids = existing_ids
        else:
            refinement_ids = selected_refinement_ids
            atomic_write_text(
                refinement_id_path,
                json.dumps({"refinement_sample_ids": refinement_ids}, indent=2),
            )
        refinement_candidates = candidates[refinement_ids]
        refine_seed = run_or_load_stage(
            runner,
            compiled,
            refinement_candidates,
            refinement_seeds,
            refinement_ids,
            stage="fresh_seed_refinement",
            output_root=output_root,
            batch_size=batch_size,
            ticks=ticks,
            stochastic_scale=stochastic_scale,
            target_manifest=target_manifest,
            resume=resume,
            checkpoint_candidates=checkpoint_candidates,
            invariant_frequency=invariant_frequency,
        )
        refine_point = point_frame_from_seed_frame(refine_seed)
        stage_frames.append(refine_seed.assign(stage="fresh_seed_refinement"))
        point_frames.append(refine_point.assign(stage="fresh_seed_refinement"))
    all_seed_frame = pd.concat(stage_frames, ignore_index=True)
    all_point_frame = pd.concat(point_frames, ignore_index=True)
    diagnostic_seed_frame = all_seed_frame.copy()
    diagnostic_point_frame = point_frame_from_seed_frame(diagnostic_seed_frame)
    parameter_target, sensitivity, pairwise, vif, rank = diagnostics(
        diagnostic_seed_frame,
        diagnostic_point_frame,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=lhs_seed + 991,
    )
    profile = profile_curvature(diagnostic_point_frame)
    selection = selection_table(diagnostic_point_frame, parameter_target, pairwise, profile)
    selected = selection.loc[selection["final_status"].eq("calibrated_candidate"), "parameter"].tolist()
    gate_status = "supports_cma" if len(selected) >= 2 else "calibration_remains_blocked"
    status = gate_status if update_gate else "diagnostic_only_gate_not_updated"
    OBJECTIVE_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    paths = {
        "seed_level": output_root / "objective_v1_global_identification_seed_level.csv",
        "point_level": output_root / "objective_v1_global_identification_point_level.csv",
        "activation": output_root / "objective_v1_activation_diagnostics.csv",
        "parameter_target": output_root / "objective_v1_parameter_target_diagnostics.csv",
        "sensitivity": output_root / "objective_v1_sensitivity_matrix.csv",
        "collinearity": output_root / "objective_v1_collinearity_diagnostics.csv",
        "vif": output_root / "objective_v1_variance_inflation_factors.csv",
        "rank": output_root / "objective_v1_jacobian_rank_diagnostics.csv",
        "profile": output_root / "objective_v1_profile_loss_curvature.csv",
        "selection": output_root / "objective_v1_parameter_selection_table.csv",
        "manifest": output_root / "objective_v1_global_identification_manifest.json",
    }
    if update_gate:
        paths["gate_table"] = OBJECTIVE_OUTPUT_ROOT / "objective_v1_parameter_identification_table.csv"
        paths["gate_manifest"] = OBJECTIVE_OUTPUT_ROOT / "objective_v1_identification_manifest.json"
    atomic_write_frame(paths["seed_level"], all_seed_frame)
    atomic_write_frame(paths["point_level"], all_point_frame)
    activation_metric_columns = [
        column for column in all_seed_frame.columns
        if column not in PARAMETERS and (
            column.startswith("funding_withdrawal")
            or column.startswith("forced_liquidation")
            or column.endswith("constrained_agent_tick_share")
            or column.startswith("equity_buffer")
            or column.startswith("default_agent")
        )
    ]
    activation_columns = ["sample_id", "seed", "stage", *PARAMETERS, *activation_metric_columns]
    atomic_write_frame(
        paths["activation"],
        all_seed_frame[[column for column in activation_columns if column in all_seed_frame.columns]],
    )
    atomic_write_frame(paths["parameter_target"], parameter_target)
    atomic_write_frame(paths["sensitivity"], sensitivity.reset_index().rename(columns={"index": "parameter"}))
    atomic_write_frame(paths["collinearity"], pairwise)
    atomic_write_frame(paths["vif"], vif)
    atomic_write_frame(paths["rank"], rank)
    atomic_write_frame(paths["profile"], profile)
    atomic_write_frame(paths["selection"], selection)
    batch_log = pd.read_csv(output_root / "checkpoint_batch_log.csv") if (output_root / "checkpoint_batch_log.csv").exists() else pd.DataFrame()
    elapsed = float(batch_log["elapsed_seconds"].sum()) if not batch_log.empty else 0.0
    completed_replicas = int(batch_log["replica_count"].sum()) if not batch_log.empty else len(all_seed_frame)
    throughput = completed_replicas / max(elapsed, 1e-12) * 3600.0
    projected_512x8_seconds = 512 * 8 / max(throughput / 3600.0, 1e-12)
    gpu_peak_allocated = int(batch_log["cuda_peak_allocated_bytes"].max()) if not batch_log.empty else 0
    gpu_total_memory = int(batch_log["cuda_total_memory_bytes"].max()) if not batch_log.empty else 0
    manifest = {
        "status": status,
        "gate_status_if_committed": gate_status,
        "objective_version": "empirical_fixed_network_objective_v1_four_external_targets",
        "target_manifest": str(target_manifest),
        "target_manifest_hash": sha256_file(target_manifest),
        "market_tensor": str(compiled_path),
        "market_tensor_hash": sha256_file(compiled_path),
        "code_commit": "not_git_repository",
        "parameters": list(PARAMETERS),
        "targets": list(TARGETS),
        "samples": samples,
        "initial_seeds": seeds,
        "refinement_seeds": refinement_seeds if not skip_refinement else [],
        "refinement_points": len(refinement_ids),
        "refinement_sample_ids": refinement_ids,
        "ticks": ticks or "full_compiled_window",
        "batch_size_requested": batch_size,
        "stochastic_scale": stochastic_scale,
        "bootstrap_draws": bootstrap_draws,
        "run_config_hash": run_config["run_config_hash"],
        "resume_supported": True,
        "checkpoint_root": str(output_root / "checkpoints"),
        "elapsed_seconds_recorded_batches": elapsed,
        "completed_replicas_recorded_batches": completed_replicas,
        "throughput_replicas_per_hour": throughput,
        "projected_512x8_full_window_seconds_at_observed_throughput": projected_512x8_seconds,
        "gpu_peak_allocated_bytes": gpu_peak_allocated,
        "gpu_total_memory_bytes": gpu_total_memory,
        "selection_rules": {
            "material_effect_abs_ge": MATERIAL_EFFECT,
            "negligible_effect_abs_lt": NEGLIGIBLE_EFFECT,
            "minimum_sign_stability": MIN_SIGN_STABILITY,
            "minimum_primary_monotonicity": MIN_MONOTONICITY,
            "maximum_failure_rate": MAX_FAILURE_RATE,
            "maximum_violation_rate": MAX_VIOLATION_RATE,
            "maximum_selected_cosine_similarity_abs": MAX_SELECTED_COSINE,
        },
        "calibrated_candidate_count": len(selected),
        "calibrated_candidates": selected,
        "rule": "Objective-v1 CMA may begin only when at least two eligible controls have stable independent influence.",
    }
    atomic_write_text(paths["manifest"], json.dumps(manifest, indent=2))
    if update_gate:
        atomic_write_frame(paths["gate_table"], selection)
        atomic_write_text(paths["gate_manifest"], json.dumps(manifest, indent=2))
    return {key: str(path) for key, path in paths.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run objective-v1 full global parameter-identification screen.")
    parser.add_argument("--compiled", type=Path, default=DEFAULT_COMPILED)
    parser.add_argument("--target-manifest", type=Path, default=DEFAULT_TARGET_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--seeds", default="101,202,303,404,505,606,707,808")
    parser.add_argument("--refinement-seeds", default="9101,9202,9303,9404,9505,9606,9707,9808,9909,10010,10111,10212,10313,10414,10515,10616")
    parser.add_argument("--refinement-points", type=int, default=256)
    parser.add_argument("--lhs-seed", type=int, default=20260720)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument(
        "--checkpoint-candidates",
        type=int,
        default=0,
        help="Maximum candidate points per checkpoint. Use 0 to checkpoint once per GPU batch.",
    )
    parser.add_argument(
        "--invariant-frequency",
        type=int,
        default=1,
        help="Run invariant checks every N ticks. Use 0 for profiling/model-throughput runs only.",
    )
    parser.add_argument("--ticks", type=int, default=0, help="Use 0 for the full compiled GFC window.")
    parser.add_argument("--stochastic-scale", type=float, default=0.001)
    parser.add_argument("--bootstrap-draws", type=int, default=500)
    parser.add_argument("--skip-refinement", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume from compatible per-batch checkpoints.")
    parser.add_argument(
        "--update-gate",
        action="store_true",
        help="Overwrite the objective-v1 CMA gate table/manifest with this run's selection results.",
    )
    args = parser.parse_args()
    paths = run_identification(
        compiled_path=args.compiled,
        target_manifest=args.target_manifest,
        output_root=args.output_root,
        samples=args.samples,
        seeds=parse_seeds(args.seeds),
        refinement_seeds=parse_seeds(args.refinement_seeds),
        refinement_points=args.refinement_points,
        lhs_seed=args.lhs_seed,
        batch_size=args.batch_size,
        ticks=args.ticks or None,
        stochastic_scale=args.stochastic_scale,
        bootstrap_draws=args.bootstrap_draws,
        skip_refinement=args.skip_refinement,
        update_gate=args.update_gate,
        resume=args.resume,
        checkpoint_candidates=args.checkpoint_candidates or None,
        invariant_frequency=args.invariant_frequency,
    )
    print(json.dumps(paths, indent=2))


if __name__ == "__main__":
    main()
