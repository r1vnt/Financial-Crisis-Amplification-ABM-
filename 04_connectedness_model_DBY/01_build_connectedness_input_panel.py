from __future__ import annotations
from importlib import import_module
import gc
from pathlib import Path
import re
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numba as nb
import numpy as np
import pandas as pd
import polars as pl

core_fsi_inputs_module = import_module("03_funding_stress_index.01_get_FSI_core_inputs")
funding_stress_index_module = import_module("03_funding_stress_index.06_build_funding_stress_index")

DEFAULT_OUTPUT_ROOT = core_fsi_inputs_module.DEFAULT_OUTPUT_ROOT
PROJECT_DIR = core_fsi_inputs_module.PROJECT_DIR
FSI_CATEGORY_SUBINDICES_FILE = funding_stress_index_module.FSI_CATEGORY_SUBINDICES_FILE
STRESS_SIGNAL_PANEL_FILE = funding_stress_index_module.STRESS_SIGNAL_PANEL_FILE
STRESS_SIGNAL_MANIFEST_FILE = funding_stress_index_module.STRESS_SIGNAL_MANIFEST_FILE
FSI_CATEGORY_MAP = funding_stress_index_module.FSI_CATEGORY_MAP
aggregate_bucket_signals = funding_stress_index_module.aggregate_bucket_signals

REGIME_OUTPUT_FILE_NAME = "19_regime_detection_outputs.csv"
THRESHOLD_REGIME_FILE_NAME = "12_threshold_regimes.csv"

CONNECTEDNESS_INPUT_PANEL_FILE = DEFAULT_OUTPUT_ROOT / "25_connectedness_input_panel.csv"
CONNECTEDNESS_INPUT_MANIFEST_FILE = DEFAULT_OUTPUT_ROOT / "25_connectedness_input_manifest.csv"
CONNECTEDNESS_INPUT_SUMMARY_FILE = DEFAULT_OUTPUT_ROOT / "25_connectedness_input_summary.csv"
CONNECTEDNESS_INPUT_GRAPH_FILE = PROJECT_DIR / "02_figures" / "15_connectedness_input_panel.png"

CONNECTEDNESS_DISPLAY_LABELS = {
    "collateral_sensitive_stress": "Collateral-sensitive asset stress",
    "credit_index_loss_stress": "Credit-index loss stress",
    "credit_spread_cds_stress": "Credit-spread and credit default swap stress",
    "financial_sector_equity_stress": "Financial-sector equity stress",
    "funding_interbank_repo_stress": "Funding, interbank and repurchase-agreement stress",
    "market_liquidity_etf_dislocation": "Market liquidity and exchange-traded-fund dislocation",
    "safe_asset_demand_flight_to_quality": "Safe-asset demand and flight to quality",
    "volatility_uncertainty": "Volatility and uncertainty",
}

CONNECTEDNESS_COMPONENT_LABELS = {
    "bank_equity_stress": "Bank-equity stress index",
    "collateral_sensitive_assets": "Collateral-sensitive asset stress index",
    "credit_default_swap": "Credit default swap stress index",
    "credit_etf_dislocation": "Credit exchange-traded-fund dislocation index",
    "credit_index_loss_stress": "Credit-index loss stress index",
    "credit_stress": "Credit-spread stress index",
    "financial_equity_stress": "Financial-sector equity stress index",
    "funding_market_stress": "Funding-market stress index",
    "interbank_funding_stress": "Interbank-funding stress index",
    "market_liquidity": "Market-liquidity stress index",
    "repo_collateral_pressure": "Repurchase-agreement collateral-pressure index",
    "safe_asset_demand": "Safe-asset demand index",
    "volatility_stress": "Volatility and uncertainty index",
}

DEFAULT_REGIME_COLUMNS = [
    "threshold_regime", "threshold_crisis_indicator", "threshold_recovery_indicator", 
    "threshold_crisis_probability", "crisis_threshold", "severe_crisis_threshold", 
    "percentile_crisis_threshold", "hmm_regime", "hmm_crisis_indicator", 
    "hmm_crisis_probability", "hmm_feature_set", "hmm_n_states", 
    "hmm_covariance_type", "hmm_transformation", "hmm_difference_window",
]

ABM_NODE_MAPPING = {
    "funding_interbank_repo_stress": {"agent_class": "Commercial Bank; Broker-Dealer; Shadow Bank", "balance_sheet_side": "Liability-side", "liquidity_impact": "Funding liquidity shock", "constraint_mapping": "funding_cost; leverage_limit; cash_buffer", "behavioural_trigger": "Liquidity hoarding; deleveraging; funding withdrawal", "abm_node_type": "funding_channel"},
    "credit_index_loss_stress": {"agent_class": "Commercial Bank; Insurer; Asset Manager", "balance_sheet_side": "Asset-side", "liquidity_impact": "Credit-index mark-to-market loss", "constraint_mapping": "credit_loss; capital_buffer; risk_weight", "behavioural_trigger": "Credit-loss recognition; capital preservation; exposure reduction", "abm_node_type": "credit_loss_channel"},
    "credit_spread_cds_stress": {"agent_class": "Commercial Bank; Insurer; Asset Manager", "balance_sheet_side": "Asset-side", "liquidity_impact": "Credit-risk repricing", "constraint_mapping": "credit_loss; risk_weight; margin_requirement", "behavioural_trigger": "Risk reduction; credit exposure cutting", "abm_node_type": "credit_channel"},
    "volatility_uncertainty": {"agent_class": "All Leveraged Agents", "balance_sheet_side": "Risk-limit channel", "liquidity_impact": "Uncertainty and volatility shock", "constraint_mapping": "risk_limit; margin_requirement; target_leverage", "behavioural_trigger": "Risk-budget compression; margin calls", "abm_node_type": "volatility_channel"},
    "market_liquidity_etf_dislocation": {"agent_class": "Asset Manager; Broker-Dealer; Shadow Bank", "balance_sheet_side": "Asset-side", "liquidity_impact": "Market liquidity shock", "constraint_mapping": "market_depth; price_impact; liquidation_discount", "behavioural_trigger": "Fire-sale pressure; liquidity withdrawal", "abm_node_type": "liquidity_channel"},
    "financial_sector_equity_stress": {"agent_class": "Commercial Bank; Insurer; Broker-Dealer", "balance_sheet_side": "Capital channel", "liquidity_impact": "Financial-sector balance-sheet shock", "constraint_mapping": "capital_buffer; default_probability; leverage_limit", "behavioural_trigger": "Balance-sheet repair; asset sales", "abm_node_type": "financial_sector_channel"},
    "collateral_sensitive_stress": {"agent_class": "Commercial Bank; Shadow Bank; Leveraged Investor", "balance_sheet_side": "Collateral channel", "liquidity_impact": "Collateral value and haircut shock", "constraint_mapping": "collateral_haircut; borrowing_capacity; margin_requirement", "behavioural_trigger": "Collateral calls; forced deleveraging", "abm_node_type": "collateral_channel"},
    "safe_asset_demand_flight_to_quality": {"agent_class": "Commercial Bank; Asset Manager; Central Bank", "balance_sheet_side": "Portfolio allocation channel", "liquidity_impact": "Flight-to-quality shock", "constraint_mapping": "safe_asset_demand; risky_asset_demand; funding_spread", "behavioural_trigger": "Risky-asset selling; safe-asset hoarding", "abm_node_type": "safe_asset_channel"},
}


@nb.njit(fastmath=True)
def _numba_rolling_mean_std(arr: np.ndarray, window: int, min_periods: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(arr)
    means = np.empty(n, dtype=np.float64)
    stds = np.empty(n, dtype=np.float64)
    means[:] = np.nan
    stds[:] = np.nan

    buf = np.empty(window, dtype=np.float64)

    for i in range(n):
        start = max(0, i - window + 1)
        count = 0
        for j in range(start, i + 1):
            val = arr[j]
            if not np.isnan(val):
                buf[count] = val
                count += 1

        if count < min_periods:
            continue

        valid = buf[:count]
        m = np.mean(valid)
        s = np.std(valid)
        means[i] = m
        stds[i] = s

    return means, stds


def write_csv_chunked(df: pd.DataFrame, output_path: str | Path, chunksize: int = 10000) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.iloc[:0].to_csv(output_path, index=False)
    for i in range(0, len(df), chunksize):
        chunk = df.iloc[i : i + chunksize]
        chunk.to_csv(output_path, mode="a", header=False, index=False)


def read_csv_resilient(input_path: str | Path) -> pd.DataFrame:
    input_path = Path(input_path)
    gc.collect()
    if input_path.suffix.lower() == ".parquet":
        return pl.read_parquet(input_path).to_pandas(use_pyarrow_extension_array=True)
    try:
        return pl.read_csv(input_path, infer_schema_length=10000).to_pandas(use_pyarrow_extension_array=True)
    except Exception:
        try:
            import pyarrow.csv as pv
            table = pv.read_csv(str(input_path))
            return table.to_pandas(split_blocks=True, self_destruct=True)
        except Exception as e:
            print(f"PyArrow CSV read failed; falling back to python engine. Error: {e}")
            gc.collect()
            return pd.read_csv(input_path, engine="python")


def clean_node_name(column_name: str) -> str:
    name = str(column_name)
    if name.startswith("S_"):
        name = name[2:]
    name = re.sub(r"[^A-Za-z0-9]+", "_", name)
    name = re.sub(r"_+", "_", name)
    return name.strip("_").lower()


def clean_node_label(column_name: str) -> str:
    name = str(column_name)
    if name.startswith("S_"):
        name = name[2:]
    name = name.replace("_", " ")
    return re.sub(r"\s+", " ", name).strip().title()


def infer_abm_metadata(column_name: str) -> dict[str, str]:
    node_name = clean_node_name(column_name)
    if node_name in ABM_NODE_MAPPING:
        return ABM_NODE_MAPPING[node_name].copy()
    for key, value in ABM_NODE_MAPPING.items():
        if key in node_name or node_name in key:
            return value.copy()
    return {
        "agent_class": "All Agents",
        "balance_sheet_side": "General stress channel",
        "liquidity_impact": "General stress shock",
        "constraint_mapping": "stress_multiplier",
        "behavioural_trigger": "Generic risk reduction",
        "abm_node_type": "general_stress_channel",
    }


def enforce_time_continuity(df: pd.DataFrame, date_col: str = "Dates", time_frequency: str = "B", max_forward_fill_gap: int = 5) -> pd.DataFrame:
    output = df.copy()
    output[date_col] = pd.to_datetime(output[date_col], errors="coerce")
    output = output.dropna(subset=[date_col]).sort_values(date_col)

    if output.empty:
        raise ValueError("Cannot enforce time continuity on an empty dataframe.")

    start, end = output[date_col].min(), output[date_col].max()
    continuous_dates = pd.date_range(start=start, end=end, freq=time_frequency)

    output = output.drop_duplicates(subset=[date_col], keep="last").set_index(date_col).reindex(continuous_dates)
    output.index.name = date_col

    output["is_synthetic_tick"] = output.index.isin(df[date_col]).astype(int) ^ 1
    output["calendar_days_since_previous_tick"] = output.index.to_series().diff().dt.days.fillna(0).astype(int)

    data_cols = output.columns.difference(["is_synthetic_tick", "calendar_days_since_previous_tick"])
    output[data_cols] = output[data_cols].ffill(limit=max_forward_fill_gap)

    return output.reset_index()


def standardise_features(features: pd.DataFrame, rolling_window: int = 252, min_periods: int = 60, lag: int = 1, fill_initial_value: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = features.apply(pd.to_numeric, errors="coerce").astype("float64")
    shifted = data.shift(lag)

    std_dict = {}
    history_dict = {}

    for col in shifted.columns:
        arr = shifted[col].to_numpy(dtype=np.float64)
        raw_arr = data[col].to_numpy(dtype=np.float64)
        
        means, stds = _numba_rolling_mean_std(arr, window=rolling_window, min_periods=min_periods)
        stds_safe = np.where(stds == 0, np.nan, stds)
        
        standardised_col = (raw_arr - means) / stds_safe
        valid_hist = (~np.isnan(raw_arr)) & (~np.isnan(means)) & (~np.isnan(stds_safe))

        if fill_initial_value is not None:
            standardised_col = np.where(np.isnan(standardised_col), fill_initial_value, standardised_col)

        std_dict[col] = standardised_col
        history_dict[col] = valid_hist.astype(int)

    standardised_df = pd.DataFrame(std_dict, index=features.index)
    valid_history_df = pd.DataFrame(history_dict, index=features.index)
    return standardised_df, valid_history_df


def build_rolling_shock_flags(transformed_features: pd.DataFrame, shock_window: int = 252, shock_quantile: float = 0.95, min_periods: int = 60, lag: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = transformed_features.apply(pd.to_numeric, errors="coerce")
    historical_data = data.shift(lag)
    shock_thresholds = historical_data.rolling(window=shock_window, min_periods=min_periods).quantile(shock_quantile)
    shock_flags = data.gt(shock_thresholds).fillna(False).astype(int)
    return shock_flags, shock_thresholds


def load_category_subindices(input_root: str | Path = DEFAULT_OUTPUT_ROOT, date_col: str = "Dates") -> pd.DataFrame:
    input_root = Path(input_root).expanduser()
    category_path = input_root / FSI_CATEGORY_SUBINDICES_FILE.name

    if not category_path.exists():
        raise FileNotFoundError(f"Could not find category sub-index file: {category_path}.\nRun build_funding_stress_index first.")

    category_df = read_csv_resilient(category_path)

    if date_col not in category_df.columns:
        raise ValueError(f"Could not find date column: {date_col}")

    category_df[date_col] = pd.to_datetime(category_df[date_col], errors="coerce")
    category_df = category_df.dropna(subset=[date_col]).sort_values(date_col)

    cols_to_convert = category_df.columns.difference([date_col])
    category_df[cols_to_convert] = category_df[cols_to_convert].apply(pd.to_numeric, errors="coerce").astype("float64")

    print(f"Loaded category sub-indices ({len(category_df)} observations): {category_path}")
    return category_df

import logging
from typing import Optional

def find_regime_output_file(input_root: str | Path = DEFAULT_OUTPUT_ROOT) -> Optional[Path]:
    input_root = Path(input_root).expanduser()
    candidates = [
        input_root / Path(REGIME_OUTPUT_FILE_NAME).with_suffix(".parquet"),
        input_root / REGIME_OUTPUT_FILE_NAME,
        input_root / Path(THRESHOLD_REGIME_FILE_NAME).with_suffix(".parquet"),
        input_root / THRESHOLD_REGIME_FILE_NAME,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    logging.warning(f"No valid regime output file found in {input_root}")
    return None

def load_regime_outputs(
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
    date_col: str = "Dates"
) -> pd.DataFrame | None:

    regime_path = find_regime_output_file(input_root=input_root)
    if not regime_path:
        print("No regime output file found. Connectedness panel will be created without regimes.")
        return None

    # load and clean
    regime_df = read_csv_resilient(regime_path)
    if date_col not in regime_df.columns:
        print(f"Regime file found but date column '{date_col}' is missing: {regime_path}")
        return None

    regime_df[date_col] = pd.to_datetime(regime_df[date_col], errors="coerce")
    regime_df = regime_df.dropna(subset=[date_col]).sort_values(date_col)

    # standardise column names
    rename_map = {
        "crisis_indicator": "threshold_crisis_indicator",
        "recovery_indicator": "threshold_recovery_indicator",
        "p_crisis": "hmm_crisis_probability"
    }
    regime_df = regime_df.rename(columns=rename_map)

    # filter columns safely
    # assumes default_regime_columns is a global list of expected keys
    available_cols = [c for c in DEFAULT_REGIME_COLUMNS if c in regime_df.columns]
    regime_df = regime_df[[date_col] + available_cols].copy()

    for col in available_cols:
        original = regime_df[col]
        coerced = pd.to_numeric(original, errors="coerce")
        # arrowdtype's .notna()/.isna() treats a coerced float nan as "present"
        # (distinct from a true pyarrow null), so check the raw numpy values instead.
        coerced_values = coerced.to_numpy(dtype="float64", na_value=np.nan)
        if not np.isnan(coerced_values).all():
            regime_df[col] = coerced
        # else: numeric coercion produced all-nan from a non-null string/categorical
        # column (e.g. threshold_regime, hmm_regime) -- keep the original labels.
            
    print(f"Loaded regime outputs ({len(regime_df)} rows): {regime_path}")
    return regime_df

def select_connectedness_category_columns(category_df: pd.DataFrame, date_col: str = "Dates", prefix: str = "S_") -> list[str]:
    category_columns = [col for col in category_df.columns if col != date_col and col.startswith(prefix)]
    if not category_columns:
        raise ValueError(f"No columns found with prefix '{prefix}' in the provided dataframe. Available columns: {list(category_df.columns)}")
    return category_columns

def transform_connectedness_features(features: pd.DataFrame, transformation: str = "diff", difference_window: int = 1) -> pd.DataFrame:
    transformed = features.apply(pd.to_numeric, errors="coerce")

    if transformation == "diff":
        transformed = transformed.diff(periods=difference_window)
    elif transformation == "rolling_change":
        transformed = transformed.diff(periods=1).rolling(window=difference_window, min_periods=1).mean()
    elif transformation == "level":
        pass 
    else:
        raise ValueError("transformation must be 'diff', 'rolling_change', or 'level'.")

    return transformed.replace([np.inf, -np.inf], np.nan)

def build_connectedness_manifest(
    category_columns: list[str],
    level_columns: list[str],
    delta_columns: list[str],
    connectedness_columns: list[str],
    shock_columns: list[str],
    shock_threshold_columns: list[str],
    valid_history_columns: list[str],
    transformation: str,
    difference_window: int,
    standardise: bool,
    rolling_standardisation_window: int,
    rolling_min_periods: int,
    shock_window: int,
    shock_quantile: float,
) -> pd.DataFrame:

    lengths = [
        len(columns)
        for columns in (
            category_columns,
            level_columns,
            delta_columns,
            connectedness_columns,
            shock_columns,
            shock_threshold_columns,
            valid_history_columns,
        )
    ]
    if len(set(lengths)) > 1:
        raise ValueError(f"Column list length mismatch. Lengths: {dict(zip(['cat', 'level', 'delta'], lengths))}")

    rows = []

    for (original_col, level_col, delta_col, connectedness_col, shock_col, shock_threshold_col, valid_history_col) in zip(
        category_columns, level_columns, delta_columns, connectedness_columns, shock_columns, shock_threshold_columns, valid_history_columns
    ):
        abm_metadata = infer_abm_metadata(original_col)
        rows.append({
            "original_column": original_col,
            "level_column": level_col,
            "delta_column": delta_col,
            "connectedness_column": connectedness_col,
            "shock_column": shock_col,
            "shock_threshold_column": shock_threshold_col,
            "valid_history_column": valid_history_col,
            "node_name": clean_node_name(original_col),
            "node_label": clean_node_label(original_col),
            "transformation": transformation,
            "difference_window": difference_window,
            "standardised": standardise,
            "standardisation_method": "rolling_point_in_time",
            "rolling_standardisation_window": rolling_standardisation_window,
            "rolling_min_periods": rolling_min_periods,
            "shock_window": shock_window,
            "shock_quantile": shock_quantile,
            **abm_metadata,
        })

    return pd.DataFrame(rows)

def summarise_connectedness_input_panel(
    connectedness_panel: pd.DataFrame,
    connectedness_columns: list[str],
    shock_columns: list[str],
    date_col: str = "Dates",
    transformation: str = "diff",
    difference_window: int = 1,
    standardise: bool = True,
    rolling_standardisation_window: int = 252,
    shock_window: int = 252,
    shock_quantile: float = 0.95,
) -> pd.DataFrame:
    row = {
        "start_date": connectedness_panel[date_col].min(),
        "end_date": connectedness_panel[date_col].max(),
        "observations": len(connectedness_panel),
        "connectedness_variables": len(connectedness_columns),
        "transformation": transformation,
        "difference_window": difference_window,
        "standardised": standardise,
        "standardisation_method": "rolling_point_in_time",
        "rolling_standardisation_window": rolling_standardisation_window,
        "shock_window": shock_window,
        "shock_quantile": shock_quantile,
        "minimum_missing_share": connectedness_panel[connectedness_columns].isna().mean().min(),
        "maximum_missing_share": connectedness_panel[connectedness_columns].isna().mean().max(),
        "mean_shock_rate": connectedness_panel[shock_columns].mean().mean() if shock_columns else np.nan,
    }

    if "is_synthetic_tick" in connectedness_panel.columns:
        row["synthetic_tick_share"] = connectedness_panel["is_synthetic_tick"].mean()

    if "abm_warmup_indicator" in connectedness_panel.columns:
        row["abm_warmup_share"] = connectedness_panel["abm_warmup_indicator"].mean()

    if "connectedness_valid_indicator" in connectedness_panel.columns:
        row["connectedness_valid_share"] = connectedness_panel["connectedness_valid_indicator"].mean()

    if "threshold_regime" in connectedness_panel.columns:
        regime_counts = connectedness_panel["threshold_regime"].value_counts(normalize=True)
        for regime_name, share in regime_counts.items():
            row[f"threshold_{regime_name}_share"] = share

    if "hmm_regime" in connectedness_panel.columns:
        hmm_counts = connectedness_panel["hmm_regime"].value_counts(normalize=True)
        for regime_name, share in hmm_counts.items():
            row[f"hmm_{regime_name}_share"] = share

    return pd.DataFrame([row])

def plot_connectedness_input_panel(
    connectedness_panel: pd.DataFrame,
    manifest: pd.DataFrame,
    output_path: str | Path = CONNECTEDNESS_INPUT_GRAPH_FILE,
    date_col: str = "Dates",
    smoothing_window: int = 15,
    exponential_smoothing_span: int | None = 30,
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
) -> None:

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if smoothing_window < 1:
        raise ValueError("smoothing_window must be positive.")
    if exponential_smoothing_span is not None and exponential_smoothing_span < 1:
        raise ValueError("exponential_smoothing_span must be positive or None.")

    plot_df = connectedness_panel.copy()
    plot_df[date_col] = pd.to_datetime(plot_df[date_col], errors="coerce")
    plot_df = plot_df[plot_df[date_col].notna()].sort_values(date_col)

    input_root = Path(input_root).expanduser()
    signal_panel_path = input_root / STRESS_SIGNAL_PANEL_FILE.name
    signal_manifest_path = input_root / STRESS_SIGNAL_MANIFEST_FILE.name
    if not signal_panel_path.exists() or not signal_manifest_path.exists():
        raise FileNotFoundError("Connectedness constituent plots require the stress-signal panel and manifest.", f"Missing: {signal_panel_path if not signal_panel_path.exists() else signal_manifest_path}")

    signal_panel = read_csv_resilient(signal_panel_path)
    signal_manifest = read_csv_resilient(signal_manifest_path)
    signal_panel[date_col] = pd.to_datetime(signal_panel[date_col], errors="coerce")
    signal_panel = signal_panel[signal_panel[date_col].notna()].copy()

    bucket_indexes = {}
    for bucket, bucket_manifest in signal_manifest.groupby("bucket"):
        signal_columns = [column for column in bucket_manifest["stress_signal_column"].tolist() if column in signal_panel.columns]
        if not signal_columns or bucket not in FSI_CATEGORY_MAP:
            continue
        bucket_indexes[bucket] = aggregate_bucket_signals(signal_panel[signal_columns], bucket_manifest, bucket)

    bucket_frame = pd.DataFrame(bucket_indexes)
    bucket_frame.index = signal_panel[date_col]
    bucket_frame = bucket_frame[~bucket_frame.index.duplicated(keep="last")]
    bucket_frame = bucket_frame.reindex(pd.DatetimeIndex(plot_df[date_col]))
    bucket_frame = bucket_frame.ffill(limit=5)
    bucket_frame = bucket_frame.reset_index(drop=True)

    manifest_settings = manifest.iloc[0]
    transformed_buckets = transform_connectedness_features(
        bucket_frame, 
        transformation=str(manifest_settings["transformation"]), 
        difference_window=int(manifest_settings["difference_window"])
    )
    if bool(manifest_settings["standardised"]):
        connectedness_buckets, _ = standardise_features(
            transformed_buckets, 
            rolling_window=int(manifest_settings["rolling_standardisation_window"]), 
            min_periods=int(manifest_settings["rolling_min_periods"]), 
            lag=1, 
            fill_initial_value=0.0
        )
    else:
        connectedness_buckets = transformed_buckets

    available_signal_manifest = signal_manifest[
        signal_manifest["bucket"].isin(FSI_CATEGORY_MAP) & 
        signal_manifest["stress_signal_column"].isin(signal_panel.columns)
    ].drop_duplicates("stress_signal_column").copy()
    
    signal_columns = available_signal_manifest["stress_signal_column"].tolist()
    aligned_signals = signal_panel.set_index(date_col)[signal_columns]
    aligned_signals = aligned_signals[~aligned_signals.index.duplicated(keep="last")]
    aligned_signals = aligned_signals.reindex(pd.DatetimeIndex(plot_df[date_col]))
    aligned_signals = aligned_signals.ffill(limit=5).reset_index(drop=True)
    
    transformed_signals = transform_connectedness_features(
        aligned_signals, 
        transformation=str(manifest_settings["transformation"]), 
        difference_window=int(manifest_settings["difference_window"])
    )
    if bool(manifest_settings["standardised"]):
        connectedness_signals, _ = standardise_features(
            transformed_signals, 
            rolling_window=int(manifest_settings["rolling_standardisation_window"]), 
            min_periods=int(manifest_settings["rolling_min_periods"]), 
            lag=1, 
            fill_initial_value=0.0
        )
    else:
        connectedness_signals = transformed_signals

    plot_series = []

    for _, row in manifest.iterrows():
        col = row["connectedness_column"]

        if col not in plot_df.columns:
            continue

        values = pd.to_numeric(plot_df[col], errors="coerce")
        rolling_series = values.rolling(window=smoothing_window, min_periods=1).mean()
        exponential_series = None
        if exponential_smoothing_span is not None:
            exponential_series = values.ewm(span=exponential_smoothing_span, adjust=False, min_periods=1).mean()

        component_series = []
        for bucket, category in FSI_CATEGORY_MAP.items():
            if category != row["node_name"] or bucket not in connectedness_buckets.columns:
                continue
            component_values = pd.to_numeric(connectedness_buckets[bucket], errors="coerce")
            component_rolling = component_values.rolling(window=smoothing_window, min_periods=1).mean()
            component_exponential = None
            if exponential_smoothing_span is not None:
                component_exponential = component_values.ewm(span=exponential_smoothing_span, adjust=False, min_periods=1).mean()
            component_series.append({
                "bucket": bucket, 
                "label": CONNECTEDNESS_COMPONENT_LABELS.get(bucket, clean_node_label(bucket)), 
                "rolling": component_rolling, 
                "exponential": component_exponential
            })

        underlying_series = []
        category_buckets = {bucket for bucket, category in FSI_CATEGORY_MAP.items() if category == row["node_name"]}
        category_signal_manifest = available_signal_manifest[available_signal_manifest["bucket"].isin(category_buckets)]
        
        for _, signal_row in category_signal_manifest.iterrows():
            signal_column = signal_row["stress_signal_column"]
            signal_values = pd.to_numeric(connectedness_signals[signal_column], errors="coerce")
            signal_rolling = signal_values.rolling(window=smoothing_window, min_periods=1).mean()
            signal_exponential = None
            if exponential_smoothing_span is not None:
                signal_exponential = signal_values.ewm(span=exponential_smoothing_span, adjust=False, min_periods=1).mean()
            
            signal_name = str(signal_row.get("name", "")).strip()
            if " (" in signal_name:
                signal_name = signal_name.split(" (", 1)[0].strip()
            if not signal_name or signal_name.lower() == "nan":
                signal_name = str(signal_row.get("ticker", signal_column)).strip()
            underlying_series.append({
                "signal_column": signal_column, 
                "label": signal_name, 
                "rolling": signal_rolling, 
                "exponential": signal_exponential
            })

        plot_series.append({
            "node_name": row["node_name"], 
            "label": CONNECTEDNESS_DISPLAY_LABELS.get(row["node_name"], row["node_label"]), 
            "rolling": rolling_series, 
            "exponential": exponential_series, 
            "components": component_series, 
            "underlying_indexes": underlying_series
        })

    if not plot_series:
        raise ValueError("No connectedness input series were available to plot.")

    high_contrast_colours = [
        "#0072B2", "#D55E00", "#009E73", "#CC0077", "#E69F00", "#6A3D9A", "#E31A1C", "#00A6D6", 
        "#33A02C", "#FF4D00", "#7A0177", "#1F78B4", "#B15928", "#008B8B", "#C51B7D", "#4D4DFF", 
        "#A6761D", "#00B050", "#DC143C", "#8A2BE2", "#006400", "#FF1493", "#0047AB", "#B8860B"
    ]

    component_buckets = list(dict.fromkeys(component["bucket"] for item in plot_series for component in item["components"]))
    component_palette = [high_contrast_colours[index % len(high_contrast_colours)] for index in range(len(component_buckets))]
    component_colours = dict(zip(component_buckets, component_palette))

    underlying_columns = list(dict.fromkeys(underlying_index["signal_column"] for item in plot_series for underlying_index in item["underlying_indexes"]))
    underlying_palette = [high_contrast_colours[(index * 7) % len(high_contrast_colours)] for index in range(len(underlying_columns))]
    underlying_colours = dict(zip(underlying_columns, underlying_palette))

import gc
import logging
from pathlib import Path
from typing import Optional

import bottleneck as bn
from joblib import Parallel, delayed
import matplotlib
matplotlib.use("Agg")  # enforce non-interactive backend for headless batch execution
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

def axis_limit(series_collection) -> float:
    finite_values = []
    for series in series_collection:
        if series is None:
            continue
        values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        valid = values[np.isfinite(values)]
        if valid.size > 0:
            finite_values.append(bn.nanmax(np.abs(valid)))
    if not finite_values:
        return 1.0
    return max(float(max(finite_values)), 1e-6) * 1.05

def panel_limits(item) -> tuple[float, float, float]:
    focal_series = [item["rolling"], item["exponential"]]
    focal_series.extend(component["exponential"] if component["exponential"] is not None else component["rolling"] for component in item["components"])
    constituent_series = [component["exponential"] if component["exponential"] is not None else component["rolling"] for component in item["components"]]
    underlying_series = [underlying_index["exponential"] if underlying_index["exponential"] is not None else underlying_index["rolling"] for underlying_index in item["underlying_indexes"]]
    return (axis_limit(focal_series), axis_limit(constituent_series), axis_limit(underlying_series),)

def style_axis(ax, y_limit: float) -> None:
    ax.axhline(0, linestyle="--", linewidth=0.7, color="#555555", alpha=0.65)
    ax.set_ylim(-y_limit, y_limit)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.45, alpha=0.45)

def draw_background_indexes(ax, highlighted_index: int, plot_series, plot_df, date_col, component_colours, *, foreground_detail: bool = False) -> None:
    line_width = 1.15 if foreground_detail else 0.9
    line_alpha = 0.88 if foreground_detail else 0.58
    date_vals = plot_df[date_col].to_numpy()
    for component in plot_series[highlighted_index]["components"]:
        background_series = (component["exponential"] if component["exponential"] is not None else component["rolling"])
        ax.plot(date_vals, background_series.to_numpy(), color=component_colours[component["bucket"]], linewidth=line_width, alpha=line_alpha, zorder=1)

def draw_focal_index(ax, highlighted_index: int, plot_series, plot_df, date_col) -> None:
    highlighted = plot_series[highlighted_index]
    date_vals = plot_df[date_col].to_numpy()
    if highlighted["exponential"] is not None:
        ax.plot(date_vals, highlighted["rolling"].to_numpy(), color="#A6A6A6", linewidth=0.9, alpha=0.70, zorder=3)
        foreground_series = highlighted["exponential"]
    else:
        foreground_series = highlighted["rolling"]
    ax.plot(date_vals, foreground_series.to_numpy(), color="black", linewidth=1.5, alpha=1.0, zorder=4)

def draw_underlying_indexes(ax, highlighted_index: int, plot_series, plot_df, date_col, underlying_colours) -> None:
    date_vals = plot_df[date_col].to_numpy()
    for underlying_index in plot_series[highlighted_index]["underlying_indexes"]:
        display_series = (underlying_index["exponential"] if underlying_index["exponential"] is not None else underlying_index["rolling"])
        ax.plot(date_vals, display_series.to_numpy(), color=underlying_colours[underlying_index["signal_column"]], linewidth=0.9, alpha=0.82, zorder=1)

def find_regime_output_file(input_root: str | Path = DEFAULT_OUTPUT_ROOT) -> Optional[Path]:
    input_root = Path(input_root).expanduser()
    candidates = [
        input_root / Path(REGIME_OUTPUT_FILE_NAME).with_suffix(".parquet"),
        input_root / REGIME_OUTPUT_FILE_NAME,
        input_root / Path(THRESHOLD_REGIME_FILE_NAME).with_suffix(".parquet"),
        input_root / THRESHOLD_REGIME_FILE_NAME,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    logging.warning(f"No valid regime output file found in {input_root}")
    return None

def load_regime_outputs(
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
    date_col: str = "Dates"
) -> pd.DataFrame | None:

    regime_path = find_regime_output_file(input_root=input_root)
    if not regime_path:
        print("No regime output file found. Connectedness panel will be created without regimes.")
        return None

    regime_df = read_csv_resilient(regime_path)
    if date_col not in regime_df.columns:
        print(f"Regime file found but date column '{date_col}' is missing: {regime_path}")
        return None

    regime_df[date_col] = pd.to_datetime(regime_df[date_col], errors="coerce")
    regime_df = regime_df.dropna(subset=[date_col]).sort_values(date_col)

    rename_map = {
        "crisis_indicator": "threshold_crisis_indicator",
        "recovery_indicator": "threshold_recovery_indicator",
        "p_crisis": "hmm_crisis_probability"
    }
    regime_df = regime_df.rename(columns=rename_map)

    available_cols = [c for c in DEFAULT_REGIME_COLUMNS if c in regime_df.columns]
    regime_df = regime_df[[date_col] + available_cols].copy()

    for col in available_cols:
        original = regime_df[col]
        coerced = pd.to_numeric(original, errors="coerce")
        # arrowdtype's .notna()/.isna() treats a coerced float nan as "present"
        # (distinct from a true pyarrow null), so check the raw numpy values instead.
        coerced_values = coerced.to_numpy(dtype="float64", na_value=np.nan)
        if not np.isnan(coerced_values).all():
            regime_df[col] = coerced
        # else: numeric coercion produced all-nan from a non-null string/categorical
        # column (e.g. threshold_regime, hmm_regime) -- keep the original labels.
            
    print(f"Loaded regime outputs ({len(regime_df)} rows): {regime_path}")
    return regime_df

def select_connectedness_category_columns(category_df: pd.DataFrame, date_col: str = "Dates", prefix: str = "S_") -> list[str]:
    category_columns = [col for col in category_df.columns if col != date_col and col.startswith(prefix)]
    if not category_columns:
        raise ValueError(f"No columns found with prefix '{prefix}' in the provided dataframe. Available columns: {list(category_df.columns)}")
    return category_columns

def transform_connectedness_features(features: pd.DataFrame, transformation: str = "diff", difference_window: int = 1) -> pd.DataFrame:
    transformed = features.apply(pd.to_numeric, errors="coerce")

    if transformation == "diff":
        transformed = transformed.diff(periods=difference_window)
    elif transformation == "rolling_change":
        transformed = transformed.diff(periods=1).rolling(window=difference_window, min_periods=1).mean()
    elif transformation == "level":
        pass 
    else:
        raise ValueError("transformation must be 'diff', 'rolling_change', or 'level'.")

    return transformed.replace([np.inf, -np.inf], np.nan)

def build_connectedness_manifest(
    category_columns: list[str],
    level_columns: list[str],
    delta_columns: list[str],
    connectedness_columns: list[str],
    shock_columns: list[str],
    shock_threshold_columns: list[str],
    valid_history_columns: list[str],
    transformation: str,
    difference_window: int,
    standardise: bool,
    rolling_standardisation_window: int,
    rolling_min_periods: int,
    shock_window: int,
    shock_quantile: float,
) -> pd.DataFrame:

    lengths = [
        len(columns)
        for columns in (
            category_columns,
            level_columns,
            delta_columns,
            connectedness_columns,
            shock_columns,
            shock_threshold_columns,
            valid_history_columns,
        )
    ]
    if len(set(lengths)) > 1:
        raise ValueError(f"Column list length mismatch. Lengths: {dict(zip(['cat', 'level', 'delta'], lengths))}")

    rows = []

    for (original_col, level_col, delta_col, connectedness_col, shock_col, shock_threshold_col, valid_history_col) in zip(
        category_columns, level_columns, delta_columns, connectedness_columns, shock_columns, shock_threshold_columns, valid_history_columns
    ):
        abm_metadata = infer_abm_metadata(original_col)
        rows.append({
            "original_column": original_col,
            "level_column": level_col,
            "delta_column": delta_col,
            "connectedness_column": connectedness_col,
            "shock_column": shock_col,
            "shock_threshold_column": shock_threshold_col,
            "valid_history_column": valid_history_col,
            "node_name": clean_node_name(original_col),
            "node_label": clean_node_label(original_col),
            "transformation": transformation,
            "difference_window": difference_window,
            "standardised": standardise,
            "standardisation_method": "rolling_point_in_time",
            "rolling_standardisation_window": rolling_standardisation_window,
            "rolling_min_periods": rolling_min_periods,
            "shock_window": shock_window,
            "shock_quantile": shock_quantile,
            **abm_metadata,
        })

    return pd.DataFrame(rows)

def summarise_connectedness_input_panel(
    connectedness_panel: pd.DataFrame,
    connectedness_columns: list[str],
    shock_columns: list[str],
    date_col: str = "Dates",
    transformation: str = "diff",
    difference_window: int = 1,
    standardise: bool = True,
    rolling_standardisation_window: int = 252,
    shock_window: int = 252,
    shock_quantile: float = 0.95,
) -> pd.DataFrame:
    row = {
        "start_date": connectedness_panel[date_col].min(),
        "end_date": connectedness_panel[date_col].max(),
        "observations": len(connectedness_panel),
        "connectedness_variables": len(connectedness_columns),
        "transformation": transformation,
        "difference_window": difference_window,
        "standardised": standardise,
        "standardisation_method": "rolling_point_in_time",
        "rolling_standardisation_window": rolling_standardisation_window,
        "shock_window": shock_window,
        "shock_quantile": shock_quantile,
        "minimum_missing_share": connectedness_panel[connectedness_columns].isna().mean().min(),
        "maximum_missing_share": connectedness_panel[connectedness_columns].isna().mean().max(),
        "mean_shock_rate": connectedness_panel[shock_columns].mean().mean() if shock_columns else np.nan,
    }

    if "is_synthetic_tick" in connectedness_panel.columns:
        row["synthetic_tick_share"] = connectedness_panel["is_synthetic_tick"].mean()

    if "abm_warmup_indicator" in connectedness_panel.columns:
        row["abm_warmup_share"] = connectedness_panel["abm_warmup_indicator"].mean()

    if "connectedness_valid_indicator" in connectedness_panel.columns:
        row["connectedness_valid_share"] = connectedness_panel["connectedness_valid_indicator"].mean()

    if "threshold_regime" in connectedness_panel.columns:
        regime_counts = connectedness_panel["threshold_regime"].value_counts(normalize=True)
        for regime_name, share in regime_counts.items():
            row[f"threshold_{regime_name}_share"] = share

    if "hmm_regime" in connectedness_panel.columns:
        hmm_counts = connectedness_panel["hmm_regime"].value_counts(normalize=True)
        for regime_name, share in hmm_counts.items():
            row[f"hmm_{regime_name}_share"] = share

    return pd.DataFrame([row])

def plot_connectedness_input_panel(
    connectedness_panel: pd.DataFrame,
    manifest: pd.DataFrame,
    output_path: str | Path = CONNECTEDNESS_INPUT_GRAPH_FILE,
    date_col: str = "Dates",
    smoothing_window: int = 15,
    exponential_smoothing_span: int | None = 30,
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
) -> None:

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if smoothing_window < 1:
        raise ValueError("smoothing_window must be positive.")
    if exponential_smoothing_span is not None and exponential_smoothing_span < 1:
        raise ValueError("exponential_smoothing_span must be positive or None.")

    plot_df = connectedness_panel.copy()
    plot_df[date_col] = pd.to_datetime(plot_df[date_col], errors="coerce")
    plot_df = plot_df[plot_df[date_col].notna()].sort_values(date_col)

    input_root = Path(input_root).expanduser()
    signal_panel_path = input_root / STRESS_SIGNAL_PANEL_FILE.name
    signal_manifest_path = input_root / STRESS_SIGNAL_MANIFEST_FILE.name
    if not signal_panel_path.exists() or not signal_manifest_path.exists():
        raise FileNotFoundError("Connectedness constituent plots require the stress-signal panel and manifest.", f"Missing: {signal_panel_path if not signal_panel_path.exists() else signal_manifest_path}")

    signal_panel = read_csv_resilient(signal_panel_path)
    signal_manifest = read_csv_resilient(signal_manifest_path)
    signal_panel[date_col] = pd.to_datetime(signal_panel[date_col], errors="coerce")
    signal_panel = signal_panel[signal_panel[date_col].notna()].copy()

    bucket_indexes = {}
    for bucket, bucket_manifest in signal_manifest.groupby("bucket"):
        signal_columns = [column for column in bucket_manifest["stress_signal_column"].tolist() if column in signal_panel.columns]
        if not signal_columns or bucket not in FSI_CATEGORY_MAP:
            continue
        bucket_indexes[bucket] = aggregate_bucket_signals(signal_panel[signal_columns], bucket_manifest, bucket)

    bucket_frame = pd.DataFrame(bucket_indexes)
    bucket_frame.index = signal_panel[date_col]
    bucket_frame = bucket_frame[~bucket_frame.index.duplicated(keep="last")]
    bucket_frame = bucket_frame.reindex(pd.DatetimeIndex(plot_df[date_col]))
    bucket_frame = bucket_frame.ffill(limit=5)
    bucket_frame = bucket_frame.reset_index(drop=True)

    manifest_settings = manifest.iloc[0]
    transformed_buckets = transform_connectedness_features(
        bucket_frame, 
        transformation=str(manifest_settings["transformation"]), 
        difference_window=int(manifest_settings["difference_window"])
    )
    if bool(manifest_settings["standardised"]):
        connectedness_buckets, _ = standardise_features(
            transformed_buckets, 
            rolling_window=int(manifest_settings["rolling_standardisation_window"]), 
            min_periods=int(manifest_settings["rolling_min_periods"]), 
            lag=1, 
            fill_initial_value=0.0
        )
    else:
        connectedness_buckets = transformed_buckets

    available_signal_manifest = signal_manifest[
        signal_manifest["bucket"].isin(FSI_CATEGORY_MAP) & 
        signal_manifest["stress_signal_column"].isin(signal_panel.columns)
    ].drop_duplicates("stress_signal_column").copy()
    
    signal_columns = available_signal_manifest["stress_signal_column"].tolist()
    aligned_signals = signal_panel.set_index(date_col)[signal_columns]
    aligned_signals = aligned_signals[~aligned_signals.index.duplicated(keep="last")]
    aligned_signals = aligned_signals.reindex(pd.DatetimeIndex(plot_df[date_col]))
    aligned_signals = aligned_signals.ffill(limit=5).reset_index(drop=True)
    
    transformed_signals = transform_connectedness_features(
        aligned_signals, 
        transformation=str(manifest_settings["transformation"]), 
        difference_window=int(manifest_settings["difference_window"])
    )
    if bool(manifest_settings["standardised"]):
        connectedness_signals, _ = standardise_features(
            transformed_signals, 
            rolling_window=int(manifest_settings["rolling_standardisation_window"]), 
            min_periods=int(manifest_settings["rolling_min_periods"]), 
            lag=1, 
            fill_initial_value=0.0
        )
    else:
        connectedness_signals = transformed_signals

    plot_series = []

    for _, row in manifest.iterrows():
        col = row["connectedness_column"]

        if col not in plot_df.columns:
            continue

        values = pd.to_numeric(plot_df[col], errors="coerce")
        rolling_series = values.rolling(window=smoothing_window, min_periods=1).mean()
        exponential_series = None
        if exponential_smoothing_span is not None:
            exponential_series = values.ewm(span=exponential_smoothing_span, adjust=False, min_periods=1).mean()

        component_series = []
        for bucket, category in FSI_CATEGORY_MAP.items():
            if category != row["node_name"] or bucket not in connectedness_buckets.columns:
                continue
            component_values = pd.to_numeric(connectedness_buckets[bucket], errors="coerce")
            component_rolling = component_values.rolling(window=smoothing_window, min_periods=1).mean()
            component_exponential = None
            if exponential_smoothing_span is not None:
                component_exponential = component_values.ewm(span=exponential_smoothing_span, adjust=False, min_periods=1).mean()
            component_series.append({
                "bucket": bucket, 
                "label": CONNECTEDNESS_COMPONENT_LABELS.get(bucket, clean_node_label(bucket)), 
                "rolling": component_rolling, 
                "exponential": component_exponential
            })

        underlying_series = []
        category_buckets = {bucket for bucket, category in FSI_CATEGORY_MAP.items() if category == row["node_name"]}
        category_signal_manifest = available_signal_manifest[available_signal_manifest["bucket"].isin(category_buckets)]
        
        for _, signal_row in category_signal_manifest.iterrows():
            signal_column = signal_row["stress_signal_column"]
            signal_values = pd.to_numeric(connectedness_signals[signal_column], errors="coerce")
            signal_rolling = signal_values.rolling(window=smoothing_window, min_periods=1).mean()
            signal_exponential = None
            if exponential_smoothing_span is not None:
                signal_exponential = signal_values.ewm(span=exponential_smoothing_span, adjust=False, min_periods=1).mean()
            
            signal_name = str(signal_row.get("name", "")).strip()
            if " (" in signal_name:
                signal_name = signal_name.split(" (", 1)[0].strip()
            if not signal_name or signal_name.lower() == "nan":
                signal_name = str(signal_row.get("ticker", signal_column)).strip()
            underlying_series.append({
                "signal_column": signal_column, 
                "label": signal_name, 
                "rolling": signal_rolling, 
                "exponential": signal_exponential
            })

        plot_series.append({
            "node_name": row["node_name"], 
            "label": CONNECTEDNESS_DISPLAY_LABELS.get(row["node_name"], row["node_label"]), 
            "rolling": rolling_series, 
            "exponential": exponential_series, 
            "components": component_series, 
            "underlying_indexes": underlying_series
        })

    if not plot_series:
        raise ValueError("No connectedness input series were available to plot.")

    high_contrast_colours = [
        "#0072B2", "#D55E00", "#009E73", "#CC0077", "#E69F00", "#6A3D9A", "#E31A1C", "#00A6D6", 
        "#33A02C", "#FF4D00", "#7A0177", "#1F78B4", "#B15928", "#008B8B", "#C51B7D", "#4D4DFF", 
        "#A6761D", "#00B050", "#DC143C", "#8A2BE2", "#006400", "#FF1493", "#0047AB", "#B8860B"
    ]

    component_buckets = list(dict.fromkeys(component["bucket"] for item in plot_series for component in item["components"]))
    component_palette = [high_contrast_colours[index % len(high_contrast_colours)] for index in range(len(component_buckets))]
    component_colours = dict(zip(component_buckets, component_palette))

    underlying_columns = list(dict.fromkeys(underlying_index["signal_column"] for item in plot_series for underlying_index in item["underlying_indexes"]))
    underlying_palette = [high_contrast_colours[(index * 7) % len(high_contrast_colours)] for index in range(len(underlying_columns))]
    underlying_colours = dict(zip(underlying_columns, underlying_palette))

    legend_handles = [Line2D([0],[0], color=component_palette[0], linewidth=1.0, alpha=0.70, label=( f"Constituent indexes: {exponential_smoothing_span}-day exponential smoother" if exponential_smoothing_span is not None else f"Constituent indexes: {smoothing_window}-day rolling mean" ),),]
    legend_handles.append(Line2D([0], [0], color=underlying_palette[len(underlying_palette) // 2], linewidth=0.9, alpha=0.65, label=( f"Underlying market indexes: {exponential_smoothing_span}-day exponential smoother" if exponential_smoothing_span is not None else f"Underlying market indexes: {smoothing_window}-day rolling mean"),))
    if exponential_smoothing_span is not None:
        legend_handles.append(Line2D([0],[0],color="#A6A6A6",linewidth=1.2,label=f"Focal index: {smoothing_window}-day rolling mean",))
        foreground_label = f"Focal index: {exponential_smoothing_span}-day exponential smoother"
    else:
        foreground_label = f"Focal index: {smoothing_window}-day rolling mean"
    legend_handles.append(Line2D([0], [0], color="black", linewidth=1.5, label=foreground_label))

    for index, item in enumerate(plot_series):
        letter = chr(ord("A") + index)
        individual_output_path = (output_path.parent / f"15_{letter}_connectedness_{item['node_name']}.png")
        individual_fig, individual_axes = plt.subplots(3, 1, figsize=(22, 12), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.0, 1.0]})
        focal_ax, background_ax, underlying_ax = individual_axes
        focal_limit, constituent_limit, underlying_limit = panel_limits(item)
        
        draw_background_indexes(focal_ax, index, plot_series, plot_df, date_col, component_colours)
        draw_focal_index(focal_ax, index, plot_series, plot_df, date_col)
        style_axis(focal_ax, focal_limit)
        
        draw_background_indexes(background_ax, index, plot_series, plot_df, date_col, component_colours, foreground_detail=True)
        style_axis(background_ax, constituent_limit)
        
        draw_underlying_indexes(underlying_ax, index, plot_series, plot_df, date_col, underlying_colours)
        style_axis(underlying_ax, underlying_limit)
        
        focal_ax.set_title(f"{item['label']} Connectedness", pad=28)
        background_ax.set_title("Constituent indexes", loc="left", fontsize=9, pad=3)
        underlying_ax.set_title("Indexes within constituent indexes", loc="left", fontsize=9, pad=3)
        underlying_ax.set_xlabel("Date")

        individual_fig.supylabel("Rolling point-in-time standardised stress change")
        individual_fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.36, 0.94), ncol=len(legend_handles), frameon=False, fontsize=9)
        individual_index_handles = [Line2D([0],[0], color=component_colours[component["bucket"]], linewidth=1.1, alpha=0.80, label=component["label"]) for component in item["components"]]
        individual_fig.legend(handles=individual_index_handles, title="Constituent indexes", loc="upper right", bbox_to_anchor=(0.995, 0.80), ncol=1, frameon=False, fontsize=8.5, title_fontsize=9)
        individual_underlying_handles = [Line2D([0],[0], color=underlying_colours[underlying_index["signal_column"]], linewidth=0.9, alpha=0.75, label=underlying_index["label"]) for underlying_index in item["underlying_indexes"]]
        individual_fig.legend(handles=individual_underlying_handles, title="Indexes within constituent indexes", loc="center right", bbox_to_anchor=(0.995, 0.38), ncol=(2 if len(individual_underlying_handles) > 12 else 1), frameon=False, fontsize=6.5, title_fontsize=8)
        
        individual_fig.tight_layout(rect=(0.02, 0, 0.68, 0.90))
        individual_fig.savefig(individual_output_path, dpi=180, bbox_inches="tight")
        plt.close(individual_fig)
        print(f"Generated PNG: {individual_output_path.resolve()}")

    fig = plt.figure(figsize=(28, 24))
    outer_grid = fig.add_gridspec(4, 2, hspace=0.26, wspace=0.12)

    for index, item in enumerate(plot_series):
        row, column = divmod(index, 2)
        inner_grid = outer_grid[row, column].subgridspec(3, 1, hspace=0.06)
        focal_ax = fig.add_subplot(inner_grid[0])
        background_ax = fig.add_subplot(inner_grid[1], sharex=focal_ax)
        underlying_ax = fig.add_subplot(inner_grid[2], sharex=focal_ax)
        
        focal_limit, constituent_limit, underlying_limit = panel_limits(item)
        
        draw_background_indexes(focal_ax, index, plot_series, plot_df, date_col, component_colours)
        draw_focal_index(focal_ax, index, plot_series, plot_df, date_col)
        style_axis(focal_ax, focal_limit)
        
        draw_background_indexes(background_ax, index, plot_series, plot_df, date_col, component_colours, foreground_detail=True)
        style_axis(background_ax, constituent_limit)
        
        draw_underlying_indexes(underlying_ax, index, plot_series, plot_df, date_col, underlying_colours)
        style_axis(underlying_ax, underlying_limit)
        
        focal_ax.set_title(str(item["label"]), loc="left", fontsize=9, pad=3)
        background_ax.text(0.005, 0.92, "Constituent indexes", transform=background_ax.transAxes, fontsize=7.5, color="#555555", va="top")
        underlying_ax.text(0.005, 0.92, "Indexes within constituent indexes", transform=underlying_ax.transAxes, fontsize=7.5, color="#555555", va="top")
        focal_ax.tick_params(axis="x", labelbottom=False)
        background_ax.tick_params(axis="x", labelbottom=False)

    fig.suptitle("Connectedness and ABM Input Panel by Stress Category", y=0.995)
    fig.supxlabel("Date")
    fig.supylabel("Rolling point-in-time standardised stress change")
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.34, 0.978), ncol=len(legend_handles), frameon=False, fontsize=9)
    master_index_handles = [Line2D([0],[0], color=component_colours[bucket], linewidth=1.1, alpha=0.75, label=CONNECTEDNESS_COMPONENT_LABELS.get(bucket, clean_node_label(bucket))) for bucket in component_buckets]
    fig.legend(handles=master_index_handles, title="Constituent indexes", loc="upper right", bbox_to_anchor=(0.995, 0.86), ncol=1, frameon=False, fontsize=9, title_fontsize=10)
    
    underlying_labels = {}
    for item in plot_series:
        for underlying_index in item["underlying_indexes"]:
            underlying_labels.setdefault(underlying_index["signal_column"], underlying_index["label"])
    master_underlying_handles = [Line2D([0],[0], color=underlying_colours[signal_column], linewidth=0.8, alpha=0.75, label=label) for signal_column, label in underlying_labels.items()]

    fig.legend(handles=master_underlying_handles, title="Indexes within constituent indexes", loc="center right", bbox_to_anchor=(0.995, 0.40), ncol=1, frameon=False, fontsize=5.0, title_fontsize=7)
    fig.subplots_adjust(left=0.045, right=0.62, bottom=0.035, top=0.95)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"Generated PNG: {output_path.resolve()}")

def build_connectedness_input_panel(
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
    date_col: str = "Dates",
    transformation: str = "diff",
    difference_window: int = 1,
    standardise: bool = True,
    rolling_standardisation_window: int = 252,
    rolling_min_periods: int = 60,
    shock_window: int = 252,
    shock_quantile: float = 0.95,
    time_frequency: str | None = "B",
    max_forward_fill_gap: int | None = 5,
    fill_initial_standardised_value: float | None = None,
    drop_incomplete_rows: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    input_root = Path(input_root).expanduser()

    category_df = load_category_subindices(input_root=input_root, date_col=date_col)
    category_df = enforce_time_continuity(df=category_df, date_col=date_col, time_frequency=time_frequency, max_forward_fill_gap=max_forward_fill_gap)
    category_df["tick_id"] = np.arange(len(category_df), dtype=int)

    regime_df = load_regime_outputs(input_root=input_root, date_col=date_col)

    if regime_df is not None:
        regime_df = enforce_time_continuity(df=regime_df, date_col=date_col, time_frequency=time_frequency, max_forward_fill_gap=max_forward_fill_gap)

    category_columns = select_connectedness_category_columns(category_df=category_df, date_col=date_col)

    raw_features = category_df[category_columns].copy()
    transformed_features = transform_connectedness_features(features=raw_features, transformation=transformation, difference_window=difference_window)

    node_names = [clean_node_name(col) for col in category_columns]
    level_columns = [f"LEVEL_{node}" for node in node_names]
    delta_columns = [f"DELTA_{node}" for node in node_names]
    connectedness_columns = [f"DC_{node}" for node in node_names]
    shock_columns = [f"SHOCK_{node}" for node in node_names]
    shock_threshold_columns = [f"SHOCK_THRESHOLD_{node}" for node in node_names]
    valid_history_columns = [f"VALID_HISTORY_{node}" for node in node_names]

    level_features = raw_features.copy()
    level_features.columns = level_columns

    delta_features = transformed_features.copy()
    delta_features.columns = delta_columns

    if standardise:
        standardised_features, valid_history = standardise_features(transformed_features, rolling_window=rolling_standardisation_window, min_periods=rolling_min_periods, lag=1, fill_initial_value=fill_initial_standardised_value)
    else:
        standardised_features = transformed_features.copy()
        valid_history = transformed_features.notna().astype(int)

    standardised_features.columns = connectedness_columns
    valid_history.columns = valid_history_columns

    shock_flags, shock_thresholds = build_rolling_shock_flags(transformed_features=transformed_features, shock_window=shock_window, shock_quantile=shock_quantile, min_periods=rolling_min_periods, lag=1)
    shock_flags.columns = shock_columns
    shock_thresholds.columns = shock_threshold_columns

    connectedness_panel = pd.concat([
        category_df[[date_col, "tick_id", "is_synthetic_tick", "calendar_days_since_previous_tick"]].reset_index(drop=True),
        level_features.reset_index(drop=True),
        delta_features.reset_index(drop=True),
        standardised_features.reset_index(drop=True),
        shock_flags.reset_index(drop=True),
        shock_thresholds.reset_index(drop=True),
        valid_history.reset_index(drop=True),
    ], axis=1)
    
    valid_history_matrix = connectedness_panel[valid_history_columns].apply(pd.to_numeric, errors="coerce")
    connectedness_panel["abm_warmup_indicator"] = (valid_history_matrix.min(axis=1).fillna(0).eq(0).astype(int))
    connectedness_panel["connectedness_valid_indicator"] = (valid_history_matrix.min(axis=1).fillna(0).eq(1).astype(int))
    connectedness_panel["any_abm_shock_indicator"] = (connectedness_panel[shock_columns].sum(axis=1).gt(0).astype(int))

    if regime_df is not None:
        regime_keep = [col for col in regime_df.columns if col not in ["tick_id", "is_synthetic_tick", "calendar_days_since_previous_tick"]]
        connectedness_panel = connectedness_panel.merge(regime_df[regime_keep], on=date_col, how="left")
        regime_cols = [col for col in regime_keep if col != date_col]
        if regime_cols:
            connectedness_panel[regime_cols] = connectedness_panel[regime_cols].ffill()

    if drop_incomplete_rows:
        connectedness_panel = connectedness_panel.dropna(subset=connectedness_columns, how="any").copy()

    connectedness_panel = connectedness_panel.sort_values(date_col)

    manifest = build_connectedness_manifest(
        category_columns=category_columns, level_columns=level_columns, delta_columns=delta_columns,
        connectedness_columns=connectedness_columns, shock_columns=shock_columns,
        shock_threshold_columns=shock_threshold_columns, valid_history_columns=valid_history_columns,
        transformation=transformation, difference_window=difference_window, standardise=standardise,
        rolling_standardisation_window=rolling_standardisation_window, rolling_min_periods=rolling_min_periods,
        shock_window=shock_window, shock_quantile=shock_quantile
    )

    def _compute_manifest_stats(idx, row):
        col = row["connectedness_column"]
        shock_col = row["shock_column"]
        return idx, {
            "missing_share": connectedness_panel[col].isna().mean(),
            "mean": connectedness_panel[col].mean(skipna=True),
            "standard_deviation": connectedness_panel[col].std(skipna=True),
            "shock_rate": connectedness_panel[shock_col].mean(skipna=True)
        }

    stats_results = Parallel(n_jobs=-1)(
        delayed(_compute_manifest_stats)(idx, row) for idx, row in manifest.iterrows()
    )
    for idx, stats in stats_results:
        for k, v in stats.items():
            manifest.loc[idx, k] = v

    summary = summarise_connectedness_input_panel(
        connectedness_panel=connectedness_panel, connectedness_columns=connectedness_columns,
        shock_columns=shock_columns, date_col=date_col, transformation=transformation,
        difference_window=difference_window, standardise=standardise,
        rolling_standardisation_window=rolling_standardisation_window, shock_window=shock_window,
        shock_quantile=shock_quantile
    )

    panel_path = input_root / CONNECTEDNESS_INPUT_PANEL_FILE.name
    manifest_path = input_root / CONNECTEDNESS_INPUT_MANIFEST_FILE.name
    summary_path = input_root / CONNECTEDNESS_INPUT_SUMMARY_FILE.name

    gc.collect()
    write_csv_chunked(connectedness_panel, panel_path)
    write_csv_chunked(manifest, manifest_path)
    write_csv_chunked(summary, summary_path)

    plot_connectedness_input_panel(
        connectedness_panel=connectedness_panel, manifest=manifest,
        output_path=CONNECTEDNESS_INPUT_GRAPH_FILE, date_col=date_col,
        smoothing_window=15, input_root=input_root
    )

    print(f"Saved connectedness and ABM input panel: {panel_path}\nSaved connectedness and ABM input manifest: {manifest_path}\nSaved connectedness and ABM input summary: {summary_path}\nConnectedness and ABM input summary:")
    print(summary)
    print("\nConnectedness and ABM input variables:")
    print(manifest[["connectedness_column", "shock_column", "node_label", "agent_class", "constraint_mapping", "behavioural_trigger"]])

    return connectedness_panel, manifest, summary


if __name__ == "__main__":
    build_connectedness_input_panel(
        input_root=DEFAULT_OUTPUT_ROOT,
        transformation="diff",
        difference_window=1,
        standardise=True,
        rolling_standardisation_window=252,
        rolling_min_periods=60,
        shock_window=252,
        shock_quantile=0.95,
        time_frequency="B",
        max_forward_fill_gap=5,
        fill_initial_standardised_value=None,
        drop_incomplete_rows=False,
    )