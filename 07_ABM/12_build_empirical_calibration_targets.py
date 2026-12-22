from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "01_data" / "funding_stress_index_inputs"
WINDOW_CONFIG = Path(__file__).with_name("empirical_calibration_windows.json")
OUTPUT_ROOT = DATA_ROOT / "empirical_calibration" / "targets"
EXTERNAL_TARGET_TABLES = (
    DATA_ROOT / "empirical_calibration" / "external_funding" / "external_funding_targets.csv",
    DATA_ROOT / "empirical_calibration" / "external_balance_sheet" / "external_balance_sheet_targets.csv",
)


@dataclass(frozen=True)
class SeriesSpec:
    target_name: str
    target_block: str
    source_file: Path
    column_patterns: tuple[str, ...]
    unit: str
    source_role: str
    included_in_loss: bool
    abm_output_name: str
    used_in_fsi: bool = True
    used_as_cuda_input: bool = True


ASSET_SPECS = [
    SeriesSpec("drawdown_broad_risky_asset", "asset_market", ROOT / "01_data" / "funding_buckets" / "equity_market_stress.csv", ("US | SPX Index", "PX_LAST"), "return", "ABM_outcome_target", True, "asset_price:broad_risky_asset"),
    SeriesSpec("drawdown_credit_sensitive_asset", "asset_market", ROOT / "01_data" / "funding_buckets" / "credit_stress.csv", ("US | BCBAOAS Index", "PX_LAST"), "spread_inverse_return_proxy", "ABM_outcome_target", True, "asset_price:credit_sensitive_asset"),
    SeriesSpec("drawdown_financial_sector_equity_asset", "asset_market", ROOT / "01_data" / "funding_buckets" / "bank_equity_stress.csv", ("US | BKX Index", "PX_LAST"), "return", "ABM_outcome_target", True, "asset_price:financial_sector_equity_asset"),
    SeriesSpec("drawdown_liquidity_sensitive_etf_market_dislocation_asset", "asset_market", ROOT / "01_data" / "funding_buckets" / "credit_etf_dislocation.csv", ("US | LQD US Equity", "PX_LAST"), "return", "ABM_outcome_target", True, "asset_price:liquidity_sensitive_etf_market_dislocation_asset"),
    SeriesSpec("drawdown_real_estate_collateral_sensitive_asset", "asset_market", ROOT / "01_data" / "funding_buckets" / "collateral_sensitive_assets.csv", ("US | RMZ Index", "PX_LAST"), "return", "ABM_outcome_target", True, "asset_price:real_estate_collateral_sensitive_asset"),
    SeriesSpec("drawdown_safe_asset", "asset_market", ROOT / "01_data" / "funding_buckets" / "safe_asset_demand.csv", ("US | IEF US Equity", "PX_LAST"), "return", "ABM_outcome_target", True, "asset_price:safe_asset"),
]


def load_windows(path: Path = WINDOW_CONFIG) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["windows"]


def read_dated_csv(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=columns)
    df["Dates"] = pd.to_datetime(df["Dates"])
    return df.sort_values("Dates")


def between(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    dates = pd.to_datetime(df["Dates"])
    return df.loc[dates.between(pd.Timestamp(start), pd.Timestamp(end))].copy()


def choose_column(path: Path, patterns: tuple[str, ...]) -> str | None:
    columns = pd.read_csv(path, nrows=0).columns
    matches = [
        column for column in columns if column != "Dates"
        and all(pattern.lower() in column.lower() for pattern in patterns)
    ]
    if matches:
        return matches[0]
    numeric = [column for column in columns if column != "Dates"]
    return numeric[0] if numeric else None


def price_index(spec: SeriesSpec) -> tuple[pd.Series, str]:
    column = choose_column(spec.source_file, spec.column_patterns)
    if column is None:
        raise ValueError(f"No usable column in {spec.source_file}")
    df = read_dated_csv(spec.source_file, ["Dates", column])
    values = pd.to_numeric(df[column], errors="coerce")
    if "inverse" in spec.unit:
        values = -values
        values = values - values.min() + 1.0
    series = pd.Series(values.to_numpy(), index=df["Dates"], name=spec.target_name).replace([np.inf, -np.inf], np.nan).dropna()
    return series, column


def max_drawdown(series: pd.Series, start: str, end: str) -> float:
    window = series.loc[pd.Timestamp(start):pd.Timestamp(end)].dropna()
    if len(window) < 2:
        return np.nan
    peak = window.cummax()
    return float((window / peak - 1.0).min())


def max_drawdown_array(sample: pd.Series) -> float:
    values = pd.to_numeric(sample, errors="coerce").dropna()
    if len(values) < 2:
        return np.nan
    peak = values.cummax()
    return float((values / peak - 1.0).min())


def realised_vol_peak(series: pd.Series, start: str, end: str, window: int = 20) -> float:
    values = series.loc[pd.Timestamp(start):pd.Timestamp(end)].dropna()
    returns = np.log(values).diff()
    return float(returns.rolling(window).std().mul(np.sqrt(252)).max())


def total_return(series: pd.Series, start: str, end: str) -> float:
    values = series.loc[pd.Timestamp(start):pd.Timestamp(end)].dropna()
    if len(values) < 2:
        return np.nan
    return float(values.iloc[-1] / values.iloc[0] - 1.0)


def correlation_change(series_list: list[pd.Series], baseline: dict, crisis: dict) -> float:
    frame = pd.concat(series_list, axis=1).sort_index().ffill().dropna(how="all")
    returns = np.log(frame).diff()
    base = returns.loc[pd.Timestamp(baseline["start"]):pd.Timestamp(baseline["end"])].corr()
    acute = returns.loc[pd.Timestamp(crisis["start"]):pd.Timestamp(crisis["end"])].corr()
    def mean_offdiag(matrix: pd.DataFrame) -> float:
        values = matrix.to_numpy(dtype=float)
        mask = ~np.eye(values.shape[0], dtype=bool)
        return float(np.nanmean(values[mask]))
    return mean_offdiag(acute) - mean_offdiag(base)


def recovery_ratio(basket: pd.Series, trough_date: pd.Timestamp, horizon: int, pre_price: float) -> float:
    values = basket.loc[basket.index >= trough_date].dropna()
    if values.empty:
        return np.nan
    trough_price = float(values.iloc[0])
    if len(values) <= horizon or pre_price == trough_price:
        return np.nan
    horizon_price = float(values.iloc[horizon])
    return float((horizon_price - trough_price) / (pre_price - trough_price))


def block_bootstrap_scale(values: pd.Series, func: Callable[[pd.Series], float], block: int = 20, draws: int = 300) -> tuple[float, float, float]:
    clean = values.dropna()
    if len(clean) < max(block * 2, 40):
        value = func(clean)
        scale = max(abs(value) * 0.25, 1e-6)
        return value - scale, value + scale, scale
    rng = np.random.default_rng(20260720)
    estimates = []
    array = clean.to_numpy()
    for _ in range(draws):
        pieces = []
        while sum(len(piece) for piece in pieces) < len(array):
            start = int(rng.integers(0, len(array) - block + 1))
            pieces.append(array[start:start + block])
        sample = pd.Series(np.concatenate(pieces)[:len(array)])
        estimates.append(func(sample))
    estimates = np.asarray(estimates, dtype=float)
    estimates = estimates[np.isfinite(estimates)]
    if estimates.size == 0:
        value = func(clean)
        scale = max(abs(value) * 0.25, 1e-6)
        return value - scale, value + scale, scale
    lower, upper = np.nanquantile(estimates, [0.05, 0.95])
    scale = max(float(np.nanstd(estimates, ddof=1)), float((upper - lower) / 3.29), 1e-6)
    return float(lower), float(upper), scale


def add_target(
    rows: list[dict], *, name: str, block: str, value: float, unit: str,
    source: str, window: str, abm: str, included: bool, role: str,
    notes: str = "", normalisation_method: str = "explicit_empirical_tolerance",
    used_in_fsi: bool = False, used_as_cuda_input: bool = False,
    derived_from_cpu_abm: bool = False, derived_from_cuda_abm: bool = False,
    external_observation: bool = True, provisional_proxy: bool = False,
) -> None:
    scale = max(abs(value) * 0.25, 1e-4) if np.isfinite(value) else np.nan
    source_file, source_column = (source.split("::", 1) + [""])[:2] if "::" in source else (source, "")
    no_scale = not np.isfinite(scale) or scale <= 0.0 or "arbitrary" in normalisation_method.lower()
    exclusion_reasons = []
    if derived_from_cpu_abm or derived_from_cuda_abm:
        exclusion_reasons.append("generated_by_abm")
    if used_as_cuda_input:
        exclusion_reasons.append("exact_quantity_supplied_to_cuda")
    if provisional_proxy:
        exclusion_reasons.append("provisional_proxy")
    if no_scale:
        exclusion_reasons.append("no_independently_justified_normalisation_scale")
    allowed = bool(included) and not exclusion_reasons
    rows.append({
        "target_name": name,
        "target_block": block,
        "source_file": source_file,
        "source_column": source_column,
        "observed_value": value,
        "lower_bound": value - scale if np.isfinite(value) else np.nan,
        "upper_bound": value + scale if np.isfinite(value) else np.nan,
        "normalisation_scale": scale,
        "normalisation_method": normalisation_method,
        "unit": unit,
        "data_source": source,
        "calibration_window": window,
        "abm_output_name": abm,
        "used_in_fsi": bool(used_in_fsi),
        "used_as_cuda_input": bool(used_as_cuda_input),
        "derived_from_cpu_abm": bool(derived_from_cpu_abm),
        "derived_from_cuda_abm": bool(derived_from_cuda_abm),
        "external_observation": bool(external_observation),
        "included_in_loss": allowed,
        "requested_in_loss": bool(included),
        "exclusion_reason": ";".join(exclusion_reasons),
        "source_role": role,
        "status": "ready" if np.isfinite(value) else "missing",
        "notes": notes,
    })


def append_external_targets(rows: list[dict]) -> None:
    required = {
        "target_name", "target_block", "observed_value", "normalisation_scale",
        "normalisation_method", "source_file", "source_column", "abm_output_name",
        "used_in_fsi", "used_as_cuda_input", "derived_from_cpu_abm",
        "derived_from_cuda_abm", "external_observation", "included_in_loss",
        "exclusion_reason",
    }
    for path in EXTERNAL_TARGET_TABLES:
        if not path.exists():
            continue
        external = pd.read_csv(path)
        missing = sorted(required - set(external.columns))
        if missing:
            raise ValueError(f"External target table {path} is missing required columns: {missing}")
        for record in external.to_dict("records"):
            if record.get("included_in_loss", False):
                if bool(record.get("used_as_cuda_input", False)):
                    raise ValueError(f"External target {record['target_name']} is marked both included and used_as_cuda_input.")
                if bool(record.get("derived_from_cpu_abm", False)) or bool(record.get("derived_from_cuda_abm", False)):
                    raise ValueError(f"External target {record['target_name']} is marked both included and ABM-derived.")
                if not bool(record.get("external_observation", False)):
                    raise ValueError(f"Included target {record['target_name']} must be an external observation.")
            record.setdefault("unit", "")
            record.setdefault("data_source", record.get("source_file", ""))
            record.setdefault("calibration_window", "")
            record.setdefault("source_role", record.get("role", "external_observation"))
            record.setdefault("status", "ready" if np.isfinite(record.get("observed_value", np.nan)) else "missing")
            record.setdefault("notes", "")
            record.setdefault("requested_in_loss", bool(record.get("included_in_loss", False)))
            rows.append(record)


def build_targets(output_root: Path = OUTPUT_ROOT) -> dict[str, Path]:
    windows = load_windows()
    baseline = windows["pre_crisis_baseline"]
    buildup = windows["crisis_buildup"]
    acute = windows["acute_crisis"]
    recovery = windows["recovery"]
    rows: list[dict] = []
    manifest: list[dict] = []
    asset_series: list[pd.Series] = []

    for spec in ASSET_SPECS:
        series, column = price_index(spec)
        asset_series.append(series.rename(spec.target_name))
        value = max_drawdown(series, buildup["start"], acute["end"])
        lower, upper, scale = block_bootstrap_scale(
            series.loc[pd.Timestamp(buildup["start"]):pd.Timestamp(acute["end"])],
            max_drawdown_array,
        )
        add_target(
            rows, name=spec.target_name, block=spec.target_block, value=value,
            unit=spec.unit, source=f"{spec.source_file.relative_to(ROOT)}::{column}",
            window="crisis_buildup_plus_acute", abm=spec.abm_output_name,
            included=spec.included_in_loss, role=spec.source_role,
            notes=(
                "External market proxy chosen by configured column pattern. The same historical market path is supplied "
                "to the CUDA window as asset-return calibration, so this is not independent calibration evidence."
            ),
            normalisation_method="block_bootstrap_20_trading_day_300_draws",
            used_in_fsi=spec.used_in_fsi,
            used_as_cuda_input=spec.used_as_cuda_input,
            external_observation=True,
        )
        rows[-1]["lower_bound"] = lower
        rows[-1]["upper_bound"] = upper
        rows[-1]["normalisation_scale"] = scale
        manifest.append({
            "target_name": spec.target_name,
            "source_file": str(spec.source_file.relative_to(ROOT)),
            "source_column": column,
            "source_role": spec.source_role,
            "used_in_fsi": spec.used_in_fsi,
            "used_as_cuda_input": spec.used_as_cuda_input,
            "external_observation": True,
        })

    risky = asset_series[0]
    safe = asset_series[-1]
    add_target(rows, name="peak_20d_realised_volatility_risky_basket", block="asset_market", value=realised_vol_peak(risky, buildup["start"], acute["end"]), unit="annualised_volatility", source="01_data/funding_buckets/equity_market_stress.csv::SPX proxy", window="crisis_buildup_plus_acute", abm="asset_return_volatility:risky_basket", included=True, role="ABM_outcome_target", normalisation_method="historical_iqr_daily_return_volatility", used_in_fsi=True, used_as_cuda_input=True, notes="Excluded from empirical loss because the same market path is supplied to CUDA as asset-return calibration.")
    add_target(rows, name="safe_minus_risky_return_acute", block="asset_market", value=total_return(safe, acute["start"], acute["end"]) - total_return(risky, acute["start"], acute["end"]), unit="return_spread", source="01_data/funding_buckets/safe_asset_demand.csv::IEF minus SPX proxy", window="acute_crisis", abm="safe_asset_return_minus_risky_asset_return", included=True, role="ABM_outcome_target", normalisation_method="block_bootstrap_20_trading_day_300_draws", used_in_fsi=True, used_as_cuda_input=True, notes="Excluded from empirical loss because the same market path is supplied to CUDA as asset-return calibration.")
    add_target(rows, name="cross_asset_loss_correlation_increase", block="asset_market", value=correlation_change(asset_series, baseline, acute), unit="correlation_difference", source="01_data/funding_buckets/*.csv::representative local market proxies", window="pre_crisis_baseline_vs_acute_crisis", abm="cross_asset_return_correlation_change", included=True, role="ABM_outcome_target", normalisation_method="historical_iqr_cross_asset_correlation", used_in_fsi=True, used_as_cuda_input=True, notes="Excluded from empirical loss because the same cross-asset market path is supplied to CUDA as asset-return calibration.")

    basket = pd.concat(asset_series[:5], axis=1).sort_index().ffill().mean(axis=1)
    crisis_slice = basket.loc[pd.Timestamp(buildup["start"]):pd.Timestamp(acute["end"])].dropna()
    pre_price = float(basket.loc[pd.Timestamp(baseline["start"]):pd.Timestamp(baseline["end"])].dropna().iloc[-1])
    trough_date = crisis_slice.idxmin()
    onset = pd.Timestamp(buildup["start"])
    add_target(rows, name="trading_days_crisis_onset_to_trough", block="timing_recovery", value=float((crisis_slice.index <= trough_date).sum()), unit="trading_days", source="01_data/funding_buckets/*.csv::representative risky-asset basket", window="crisis_buildup_plus_acute", abm="time_to_trough", included=True, role="ABM_outcome_target", notes=f"Onset check date {onset.date()}, trough {trough_date.date()}. Excluded because the same market path is supplied to CUDA as asset-return calibration.", normalisation_method="explicit_historical_event_timing_tolerance", used_in_fsi=True, used_as_cuda_input=True)
    for horizon in (60, 120, 252):
        add_target(rows, name=f"drawdown_recovered_after_{horizon}d", block="timing_recovery", value=recovery_ratio(basket, trough_date, horizon, pre_price), unit="recovery_ratio", source="01_data/funding_buckets/*.csv::representative risky-asset basket", window="recovery", abm=f"recovery_ratio_{horizon}d", included=True, role="ABM_outcome_target", notes="Not clipped; overshooting and further deterioration are preserved. Excluded because the same market path is supplied to CUDA as asset-return calibration.", normalisation_method="block_bootstrap_20_trading_day_300_draws", used_in_fsi=True, used_as_cuda_input=True)

    system = read_dated_csv(DATA_ROOT / "recovery_final_deterministic_v2_2007_2011" / "48_abm_system_state_history.csv")
    system_window = between(system, buildup["start"], recovery["end"])
    add_target(rows, name="max_aggregate_financial_sector_asset_contraction", block="balance_sheet_funding", value=float(system_window["aggregate_assets"].min() / system_window["aggregate_assets"].iloc[0] - 1.0), unit="simulated_proxy_return", source="01_data/funding_stress_index_inputs/recovery_final_deterministic_v2_2007_2011/48_abm_system_state_history.csv::aggregate_assets", window="gfc_full", abm="aggregate_assets", included=True, role="model_input_or_proxy", notes="Replace with Federal Reserve Z.1 sector financial assets before final empirical calibration.", normalisation_method="provisional_proxy_scale", derived_from_cpu_abm=True, external_observation=False, provisional_proxy=True)
    add_target(rows, name="max_leverage_reduction", block="balance_sheet_funding", value=float(system_window["aggregate_leverage"].min() / system_window["aggregate_leverage"].iloc[0] - 1.0), unit="simulated_proxy_return", source="01_data/funding_stress_index_inputs/recovery_final_deterministic_v2_2007_2011/48_abm_system_state_history.csv::aggregate_leverage", window="gfc_full", abm="aggregate_leverage", included=True, role="model_input_or_proxy", notes="Replace with empirical sector leverage proxy before final empirical calibration.", normalisation_method="provisional_proxy_scale", derived_from_cpu_abm=True, external_observation=False, provisional_proxy=True)
    short_funding = system_window.get("aggregate_bilateral_funding_withdrawal", pd.Series(0.0, index=system_window.index))
    add_target(rows, name="max_short_term_funding_contraction", block="balance_sheet_funding", value=float(pd.to_numeric(short_funding, errors="coerce").max()), unit="simulated_proxy_level", source="01_data/funding_stress_index_inputs/recovery_final_deterministic_v2_2007_2011/48_abm_system_state_history.csv::aggregate_bilateral_funding_withdrawal", window="gfc_full", abm="aggregate_bilateral_funding_withdrawal", included=True, role="model_input_or_proxy", notes="Replace with New York Fed Primary Dealer or Z.1 funding series.", normalisation_method="provisional_proxy_scale", derived_from_cpu_abm=True, external_observation=False, provisional_proxy=True)
    add_target(rows, name="max_repo_secured_financing_contraction", block="balance_sheet_funding", value=float(pd.to_numeric(short_funding, errors="coerce").max()), unit="simulated_proxy_level", source="01_data/funding_stress_index_inputs/recovery_final_deterministic_v2_2007_2011/48_abm_system_state_history.csv::aggregate_bilateral_funding_withdrawal", window="gfc_full", abm="repo_or_secured_financing_contraction", included=True, role="model_input_or_proxy", notes="Replace with repo or secured-financing contraction series.", normalisation_method="provisional_proxy_scale", derived_from_cpu_abm=True, external_observation=False, provisional_proxy=True)
    add_target(rows, name="cumulative_default_or_severe_distress_rate", block="systemic_damage", value=float(system_window["default_count"].max() / 50.0), unit="share", source="01_data/funding_stress_index_inputs/recovery_final_deterministic_v2_2007_2011/48_abm_system_state_history.csv::default_count", window="gfc_full", abm="default_or_distress_rate", included=False, role="validation_only_variable", notes="Validation or stylised-fact output unless a matched empirical institution population is built.", normalisation_method="validation_only_no_loss_scale", derived_from_cpu_abm=True, external_observation=False, provisional_proxy=True)
    add_target(rows, name="peak_equity_depletion", block="systemic_damage", value=float(1.0 - system_window["aggregate_equity"].min() / system_window["aggregate_equity"].iloc[0]), unit="simulated_proxy_share", source="01_data/funding_stress_index_inputs/recovery_final_deterministic_v2_2007_2011/48_abm_system_state_history.csv::aggregate_equity", window="gfc_full", abm="peak_equity_depletion", included=True, role="model_input_or_proxy", normalisation_method="provisional_proxy_scale", derived_from_cpu_abm=True, external_observation=False, provisional_proxy=True)

    agents = pd.read_csv(DATA_ROOT / "recovery_final_deterministic_v2_2007_2011" / "46_abm_agent_state_history.csv", usecols=["Dates", "agent_id", "equity"])
    agents["Dates"] = pd.to_datetime(agents["Dates"])
    agent_window = between(agents, buildup["start"], recovery["end"])
    piv = agent_window.pivot(index="Dates", columns="agent_id", values="equity").ffill()
    losses = (piv.iloc[0] - piv.min()).clip(lower=0.0)
    concentration = float((losses / losses.sum()).pow(2).sum()) if losses.sum() > 0 else 0.0
    add_target(rows, name="institution_loss_concentration_hhi", block="systemic_damage", value=concentration, unit="hhi", source="01_data/funding_stress_index_inputs/recovery_final_deterministic_v2_2007_2011/46_abm_agent_state_history.csv::equity", window="gfc_full", abm="loss_concentration_hhi", included=True, role="model_input_or_proxy", notes="Replace with empirical institution loss concentration when available.", normalisation_method="provisional_proxy_scale", derived_from_cpu_abm=True, external_observation=False, provisional_proxy=True)

    append_external_targets(rows)
    targets = pd.DataFrame(rows)
    if targets["target_name"].duplicated().any():
        duplicates = targets.loc[targets["target_name"].duplicated(), "target_name"].tolist()
        raise ValueError(f"Duplicate calibration target names after external merge: {duplicates}")
    output_root.mkdir(parents=True, exist_ok=True)
    target_path = output_root / "empirical_calibration_targets.csv"
    manifest_path = output_root / "empirical_target_manifest.csv"
    audit_path = output_root / "empirical_target_audit.csv"
    corr_path = output_root / "empirical_target_correlations.csv"
    targets.to_csv(target_path, index=False)
    pd.DataFrame(manifest).to_csv(manifest_path, index=False)
    audit_columns = [
        "target_name", "source_file", "source_column", "target_block",
        "used_in_fsi", "used_as_cuda_input", "derived_from_cpu_abm",
        "derived_from_cuda_abm", "external_observation",
        "normalisation_method", "included_in_loss", "exclusion_reason",
    ]
    audit = targets.assign(
        has_value=targets["observed_value"].notna(),
        has_nonzero_scale=pd.to_numeric(targets["normalisation_scale"], errors="coerce").fillna(0.0).gt(0.0),
        circularity_warning=(
            targets["source_role"].isin(["model_input", "stress_to_constraint_mapping_target", "model_input_or_proxy"])
            | targets["used_as_cuda_input"]
            | targets["derived_from_cpu_abm"]
            | targets["derived_from_cuda_abm"]
        ),
    )
    audit["loss_gate_passed"] = audit["included_in_loss"] & audit["has_value"] & audit["has_nonzero_scale"] & audit["exclusion_reason"].fillna("").eq("")
    audit.to_csv(audit_path, index=False)
    audit[audit_columns].to_csv(output_root / "empirical_target_independence_audit.csv", index=False)
    corr_frame = pd.concat(asset_series, axis=1).sort_index().ffill().pct_change().loc[pd.Timestamp(baseline["start"]):pd.Timestamp(recovery["end"])]
    corr_frame.corr().to_csv(corr_path)
    return {
        "targets": target_path,
        "manifest": manifest_path,
        "audit": audit_path,
        "correlations": corr_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build empirical calibration target tables.")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    paths = build_targets(args.output_root)
    print(json.dumps({key: str(value) for key, value in paths.items()}, indent=2))


if __name__ == "__main__":
    main()
