"""Named empirical moment mapping and loss checks for CUDA calibration.

The bridge recovery loss used compact internal moments.  This module is stricter:
target names are loaded from the audited empirical manifest and every included
target must have exactly one CUDA-computable moment with the same name.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch


DEFAULT_BLOCK_WEIGHTS = {
    "asset_market": 0.30,
    "timing_recovery": 0.25,
    "balance_sheet_funding": 0.30,
    "systemic_damage": 0.15,
}

DRAWNDOWN_TARGET_ASSETS = {
    "drawdown_broad_risky_asset": "broad_risky_asset",
    "drawdown_credit_sensitive_asset": "credit_sensitive_asset",
    "drawdown_financial_sector_equity_asset": "financial_sector_equity_asset",
    "drawdown_liquidity_sensitive_etf_market_dislocation_asset": "liquidity_sensitive_etf_market_dislocation_asset",
    "drawdown_real_estate_collateral_sensitive_asset": "real_estate_collateral_sensitive_asset",
    "drawdown_safe_asset": "safe_asset",
}

SUPPORTED_TARGETS = set(DRAWNDOWN_TARGET_ASSETS) | {
    "peak_20d_realised_volatility_risky_basket",
    "safe_minus_risky_return_acute",
    "cross_asset_loss_correlation_increase",
    "trading_days_crisis_onset_to_trough",
    "drawdown_recovered_after_60d",
    "drawdown_recovered_after_120d",
    "drawdown_recovered_after_252d",
    "aggregate_asset_contraction",
    "leverage_contraction",
    "short_term_funding_contraction",
    "secured_financing_contraction",
    "equity_depletion",
    "max_aggregate_financial_sector_asset_contraction",
    "max_leverage_reduction",
    "max_short_term_funding_contraction",
    "max_repo_secured_financing_contraction",
    "peak_equity_depletion",
    "cumulative_default_or_severe_distress_rate",
}


@dataclass
class EmpiricalMomentInputs:
    price_path: torch.Tensor
    asset_ids: list[str]
    aggregate_assets: torch.Tensor | None = None
    aggregate_leverage: torch.Tensor | None = None
    short_term_funding: torch.Tensor | None = None
    secured_financing: torch.Tensor | None = None
    aggregate_equity: torch.Tensor | None = None
    severe_distress_share: torch.Tensor | None = None
    baseline_slice: slice | None = None
    crisis_slice: slice | None = None

    def __post_init__(self) -> None:
        if self.price_path.ndim != 3:
            raise ValueError("price_path must have shape [batch, ticks, assets].")
        if self.price_path.shape[2] != len(self.asset_ids):
            raise ValueError("asset_ids length must match price_path asset dimension.")


def load_included_targets(path: str | Path) -> pd.DataFrame:
    targets = pd.read_csv(path)
    if targets["target_name"].duplicated().any():
        duplicates = targets.loc[targets["target_name"].duplicated(), "target_name"].tolist()
        raise ValueError(f"Duplicate target names in target manifest: {duplicates}")
    included = targets.loc[targets["included_in_loss"].astype(bool)].copy()
    if included.empty:
        raise ValueError("Target manifest has no included empirical targets.")
    if included["target_name"].duplicated().any():
        raise ValueError("Included empirical target names must be unique.")
    if included["observed_value"].isna().any():
        missing = included.loc[included["observed_value"].isna(), "target_name"].tolist()
        raise ValueError(f"Included targets are missing observed values: {missing}")
    scales = pd.to_numeric(included["normalisation_scale"], errors="coerce")
    if scales.isna().any() or scales.le(0).any():
        bad = included.loc[scales.isna() | scales.le(0), "target_name"].tolist()
        raise ValueError(f"Included targets need positive normalisation scales: {bad}")
    return included.reset_index(drop=True)


def _asset_index(asset_ids: list[str], asset_id: str) -> int:
    if asset_id not in asset_ids:
        raise KeyError(f"CUDA asset {asset_id!r} is required by an included empirical target but is absent.")
    return asset_ids.index(asset_id)


def _max_drawdown(price: torch.Tensor) -> torch.Tensor:
    running_peak = torch.cummax(price, dim=1).values.clamp_min(1e-12)
    return (price / running_peak - 1.0).amin(dim=1)


def _total_return(price: torch.Tensor) -> torch.Tensor:
    return price[:, -1] / price[:, 0].clamp_min(1e-12) - 1.0


def _rolling_volatility(price: torch.Tensor, window: int = 20) -> torch.Tensor:
    if price.shape[1] <= window:
        raise ValueError(f"Need more than {window} ticks to calculate peak {window}-day realised volatility.")
    returns = torch.log(price.clamp_min(1e-12)).diff(dim=1)
    windows = returns.unfold(dimension=1, size=window, step=1)
    return windows.std(dim=-1, unbiased=False).mul(252.0 ** 0.5).amax(dim=1)


def _correlation_change(inputs: EmpiricalMomentInputs) -> torch.Tensor:
    if inputs.baseline_slice is None or inputs.crisis_slice is None:
        raise ValueError("cross_asset_loss_correlation_increase requires baseline_slice and crisis_slice.")
    returns = torch.log(inputs.price_path.clamp_min(1e-12)).diff(dim=1)
    baseline = returns[:, inputs.baseline_slice, :]
    crisis = returns[:, inputs.crisis_slice, :]
    if baseline.shape[1] < 2 or crisis.shape[1] < 2:
        raise ValueError("cross_asset_loss_correlation_increase requires at least two baseline and crisis return observations.")

    def mean_offdiag_corr(sample: torch.Tensor) -> torch.Tensor:
        demeaned = sample - sample.mean(dim=1, keepdim=True)
        cov = torch.matmul(demeaned.transpose(1, 2), demeaned) / max(sample.shape[1] - 1, 1)
        std = cov.diagonal(dim1=1, dim2=2).clamp_min(1e-12).sqrt()
        corr = cov / (std[:, :, None] * std[:, None, :]).clamp_min(1e-12)
        mask = ~torch.eye(corr.shape[-1], dtype=torch.bool, device=corr.device)
        return corr[:, mask].mean(dim=1)

    return mean_offdiag_corr(crisis) - mean_offdiag_corr(baseline)


def _time_to_trough(price_path: torch.Tensor, asset_ids: list[str]) -> torch.Tensor:
    risky_assets = [
        asset for asset in DRAWNDOWN_TARGET_ASSETS.values()
        if asset != "safe_asset" and asset in asset_ids
    ]
    if not risky_assets:
        raise ValueError("time-to-trough requires at least one risky asset in the CUDA window.")
    indexes = torch.tensor([asset_ids.index(asset) for asset in risky_assets], device=price_path.device)
    basket = price_path.index_select(2, indexes).mean(dim=2)
    return basket.argmin(dim=1).to(torch.float64) + 1.0


def _recovery_ratio(price_path: torch.Tensor, asset_ids: list[str], horizon: int) -> torch.Tensor:
    risky_assets = [
        asset for asset in DRAWNDOWN_TARGET_ASSETS.values()
        if asset != "safe_asset" and asset in asset_ids
    ]
    if price_path.shape[1] <= horizon:
        raise ValueError(f"Need at least {horizon + 1} ticks for {horizon}-day recovery target.")
    indexes = torch.tensor([asset_ids.index(asset) for asset in risky_assets], device=price_path.device)
    basket = price_path.index_select(2, indexes).mean(dim=2)
    trough_index = basket.argmin(dim=1)
    horizon_index = trough_index + horizon
    if bool((horizon_index >= basket.shape[1]).any()):
        raise ValueError(f"Selected simulation window is too short after trough for {horizon}-day recovery.")
    batch_index = torch.arange(basket.shape[0], device=basket.device)
    pre = basket[:, 0]
    trough = basket[batch_index, trough_index]
    horizon_price = basket[batch_index, horizon_index]
    return (horizon_price - trough) / (pre - trough).clamp_min(1e-12)


def _event_window(
    series: torch.Tensor,
    baseline_slice: slice | None,
    crisis_slice: slice | None,
    target_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if baseline_slice is None or crisis_slice is None:
        # backward-compatible fallback for standalone/synthetic callers.
        # production calibration always supplies dated empirical windows.
        return series[:, 0], series
    baseline = series[:, baseline_slice]
    crisis = series[:, crisis_slice]
    if baseline.shape[1] == 0 or crisis.shape[1] == 0:
        # explicit short smoke runs may end before the dated event slices.
        return series[:, 0], series
    return baseline.mean(dim=1), crisis


def _series_contraction(
    series: torch.Tensor | None,
    target_name: str,
    baseline_slice: slice | None,
    crisis_slice: slice | None,
) -> torch.Tensor:
    if series is None:
        raise KeyError(f"{target_name} requires a CUDA aggregate time series that was not supplied.")
    baseline, crisis = _event_window(
        series, baseline_slice, crisis_slice, target_name
    )
    return crisis.amin(dim=1) / baseline.clamp_min(1e-12) - 1.0


def _equity_depletion(
    series: torch.Tensor | None,
    baseline_slice: slice | None,
    crisis_slice: slice | None,
) -> torch.Tensor:
    if series is None:
        raise KeyError("peak_equity_depletion requires aggregate_equity.")
    baseline, crisis = _event_window(
        series, baseline_slice, crisis_slice, "equity_depletion"
    )
    return 1.0 - crisis.amin(dim=1) / baseline.clamp_min(1e-12)


def empirical_moments(inputs: EmpiricalMomentInputs, target_names: list[str]) -> tuple[list[str], torch.Tensor]:
    if len(target_names) != len(set(target_names)):
        raise ValueError("Requested CUDA empirical moment names contain duplicates.")
    unknown = sorted(set(target_names) - SUPPORTED_TARGETS)
    if unknown:
        raise KeyError(f"Included targets have no CUDA moment implementation: {unknown}")
    values: dict[str, torch.Tensor] = {}
    for name, asset_id in DRAWNDOWN_TARGET_ASSETS.items():
        if name in target_names:
            values[name] = _max_drawdown(inputs.price_path[:, :, _asset_index(inputs.asset_ids, asset_id)])
    if "peak_20d_realised_volatility_risky_basket" in target_names:
        values["peak_20d_realised_volatility_risky_basket"] = _rolling_volatility(
            inputs.price_path[:, :, _asset_index(inputs.asset_ids, "broad_risky_asset")]
        )
    if "safe_minus_risky_return_acute" in target_names:
        safe = inputs.price_path[:, :, _asset_index(inputs.asset_ids, "safe_asset")]
        risky = inputs.price_path[:, :, _asset_index(inputs.asset_ids, "broad_risky_asset")]
        values["safe_minus_risky_return_acute"] = _total_return(safe) - _total_return(risky)
    if "cross_asset_loss_correlation_increase" in target_names:
        values["cross_asset_loss_correlation_increase"] = _correlation_change(inputs)
    if "trading_days_crisis_onset_to_trough" in target_names:
        values["trading_days_crisis_onset_to_trough"] = _time_to_trough(inputs.price_path, inputs.asset_ids)
    for horizon in (60, 120, 252):
        name = f"drawdown_recovered_after_{horizon}d"
        if name in target_names:
            values[name] = _recovery_ratio(inputs.price_path, inputs.asset_ids, horizon)
    if "max_aggregate_financial_sector_asset_contraction" in target_names:
        values["max_aggregate_financial_sector_asset_contraction"] = _series_contraction(
            inputs.aggregate_assets, "max_aggregate_financial_sector_asset_contraction",
            inputs.baseline_slice, inputs.crisis_slice,
        )
    if "aggregate_asset_contraction" in target_names:
        values["aggregate_asset_contraction"] = _series_contraction(
            inputs.aggregate_assets, "aggregate_asset_contraction",
            inputs.baseline_slice, inputs.crisis_slice,
        )
    if "max_leverage_reduction" in target_names:
        values["max_leverage_reduction"] = _series_contraction(
            inputs.aggregate_leverage, "max_leverage_reduction",
            inputs.baseline_slice, inputs.crisis_slice,
        )
    if "leverage_contraction" in target_names:
        values["leverage_contraction"] = _series_contraction(
            inputs.aggregate_leverage, "leverage_contraction",
            inputs.baseline_slice, inputs.crisis_slice,
        )
    if "max_short_term_funding_contraction" in target_names:
        values["max_short_term_funding_contraction"] = _series_contraction(
            inputs.short_term_funding, "max_short_term_funding_contraction",
            inputs.baseline_slice, inputs.crisis_slice,
        )
    if "short_term_funding_contraction" in target_names:
        values["short_term_funding_contraction"] = _series_contraction(
            inputs.short_term_funding, "short_term_funding_contraction",
            inputs.baseline_slice, inputs.crisis_slice,
        )
    if "max_repo_secured_financing_contraction" in target_names:
        values["max_repo_secured_financing_contraction"] = _series_contraction(
            inputs.secured_financing, "max_repo_secured_financing_contraction",
            inputs.baseline_slice, inputs.crisis_slice,
        )
    if "secured_financing_contraction" in target_names:
        values["secured_financing_contraction"] = _series_contraction(
            inputs.secured_financing, "secured_financing_contraction",
            inputs.baseline_slice, inputs.crisis_slice,
        )
    if "peak_equity_depletion" in target_names:
        values["peak_equity_depletion"] = _equity_depletion(
            inputs.aggregate_equity, inputs.baseline_slice, inputs.crisis_slice
        )
    if "equity_depletion" in target_names:
        values["equity_depletion"] = _equity_depletion(
            inputs.aggregate_equity, inputs.baseline_slice, inputs.crisis_slice
        )
    if "cumulative_default_or_severe_distress_rate" in target_names:
        if inputs.severe_distress_share is None:
            raise KeyError("cumulative_default_or_severe_distress_rate requires severe_distress_share.")
        values["cumulative_default_or_severe_distress_rate"] = inputs.severe_distress_share.amax(dim=1)
    produced = set(values)
    requested = set(target_names)
    if produced != requested:
        raise AssertionError(
            f"CUDA empirical moment coverage mismatch. Missing={sorted(requested - produced)}, "
            f"extra={sorted(produced - requested)}"
        )
    return target_names, torch.stack([values[name] for name in target_names], dim=1)


def moments_for_manifest(inputs: EmpiricalMomentInputs, manifest_path: str | Path) -> tuple[list[str], torch.Tensor, pd.DataFrame]:
    targets = load_included_targets(manifest_path)
    names = targets["target_name"].tolist()
    moment_names, values = empirical_moments(inputs, names)
    if set(moment_names) != set(names):
        raise AssertionError("CUDA moment names and included empirical target names differ.")
    if moment_names != names:
        raise AssertionError("CUDA moment order differs from manifest order after name mapping.")
    return moment_names, values, targets


def huber_loss(error: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    absolute = error.abs()
    quadratic = torch.minimum(absolute, torch.tensor(delta, dtype=error.dtype, device=error.device))
    linear = absolute - quadratic
    return 0.5 * quadratic.pow(2) + delta * linear


def named_empirical_loss(
    moment_names: list[str],
    simulated: torch.Tensor,
    targets: pd.DataFrame,
    *,
    failed: torch.Tensor | None = None,
    violations: torch.Tensor | None = None,
    block_weights: dict[str, float] | None = None,
    huber_delta: float = 1.0,
    failure_penalty: float = 1_000_000.0,
    invariant_penalty: float = 10_000.0,
) -> tuple[torch.Tensor, pd.DataFrame]:
    if len(moment_names) != simulated.shape[1]:
        raise ValueError("moment_names length must match simulated moment dimension.")
    if len(moment_names) != len(set(moment_names)):
        raise ValueError("Simulated moment names contain duplicates.")
    included = targets.loc[targets["included_in_loss"].astype(bool)].copy()
    if included["target_name"].duplicated().any():
        raise ValueError("Target manifest contains duplicate included target names.")
    target_names = included["target_name"].tolist()
    if set(moment_names) != set(target_names):
        raise AssertionError(
            f"Loss target coverage mismatch. Missing={sorted(set(target_names) - set(moment_names))}, "
            f"extra={sorted(set(moment_names) - set(target_names))}"
        )
    moment_index = {name: i for i, name in enumerate(moment_names)}
    ordered_sim = torch.stack([simulated[:, moment_index[name]] for name in target_names], dim=1)
    observed = torch.tensor(
        pd.to_numeric(included["observed_value"], errors="raise").to_numpy(),
        dtype=ordered_sim.dtype,
        device=ordered_sim.device,
    )
    scale = torch.tensor(
        pd.to_numeric(included["normalisation_scale"], errors="raise").to_numpy(),
        dtype=ordered_sim.dtype,
        device=ordered_sim.device,
    ).clamp_min(1e-12)
    errors = (ordered_sim - observed) / scale
    per_target = huber_loss(errors, huber_delta)
    squared_error = errors.square()
    weights = block_weights or DEFAULT_BLOCK_WEIGHTS
    # official calibration objective: every included target contributes
    # symmetrically in normalised units. this matches the live nrmse ranking.
    total = squared_error.mean(dim=1).sqrt()
    rows = []
    for block, rows_df in included.groupby("target_block", sort=False):
        idx = [target_names.index(name) for name in rows_df["target_name"]]
        block_loss = per_target[:, idx].mean(dim=1)
        weight = float(weights.get(block, 0.0))
        rows.append({"target_block": block, "weight": weight, "target_count": len(idx)})
    if failed is not None:
        total = total + failed.to(ordered_sim.device, dtype=ordered_sim.dtype) * failure_penalty
    if violations is not None:
        total = total + violations.to(ordered_sim.device, dtype=ordered_sim.dtype) * invariant_penalty
    diagnostics = included[["target_name", "target_block", "observed_value", "normalisation_scale"]].copy()
    diagnostics["mean_standardised_error"] = errors.detach().cpu().mean(dim=0).numpy()
    diagnostics["mean_huber_loss"] = per_target.detach().cpu().mean(dim=0).numpy()
    diagnostics["mean_squared_normalised_error"] = (
        squared_error.detach().cpu().mean(dim=0).numpy()
    )
    diagnostics["block_weight"] = diagnostics["target_block"].map(weights).fillna(0.0)
    return total, diagnostics
