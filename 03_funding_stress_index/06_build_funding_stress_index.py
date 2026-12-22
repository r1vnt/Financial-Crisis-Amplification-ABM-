"""Build and plot the final Funding Stress Index (Fully Optimized & Flattened with Polars, PyArrow, and Numba)."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numba as nb
import numpy as np
import pandas as pd
import polars as pl

core_fsi_inputs_module = import_module("03_funding_stress_index.01_get_FSI_core_inputs")
stress_signal_panel_module = import_module("03_funding_stress_index.05_build_stress_signal_panel")

DEFAULT_OUTPUT_ROOT = core_fsi_inputs_module.DEFAULT_OUTPUT_ROOT
PROJECT_DIR = core_fsi_inputs_module.PROJECT_DIR
STRESS_SIGNAL_PANEL_FILE = stress_signal_panel_module.STRESS_SIGNAL_PANEL_FILE
STRESS_SIGNAL_MANIFEST_FILE = stress_signal_panel_module.STRESS_SIGNAL_MANIFEST_FILE
aggregate_bucket_signals = stress_signal_panel_module.aggregate_bucket_signals

FUNDING_STRESS_INDEX_FILE = DEFAULT_OUTPUT_ROOT / "08_funding_stress_index.parquet"
FSI_CATEGORY_SUBINDICES_FILE = DEFAULT_OUTPUT_ROOT / "09_funding_stress_category_subindices.parquet"
FSI_REGION_SUBINDICES_FILE = DEFAULT_OUTPUT_ROOT / "10_funding_stress_region_subindices.parquet"

FUNDING_STRESS_INDEX_GRAPH_FILE = PROJECT_DIR / "02_figures" / "08_funding_stress_index.png"
FSI_CATEGORY_SUBINDICES_GRAPH_FILE = PROJECT_DIR / "02_figures" / "09_funding_stress_category_subindices.png"
FSI_REGION_SUBINDICES_GRAPH_FILE = PROJECT_DIR / "02_figures" / "10_funding_stress_region_subindices.png"
FSI_CATEGORY_CONTRIBUTION_GRAPH_FILE = PROJECT_DIR / "02_figures" / "11_funding_stress_category_contributions.png"

FSI_CATEGORY_MAP = {
    "funding_market_stress": "funding_interbank_repo_stress",
    "interbank_funding_stress": "funding_interbank_repo_stress",
    "repo_collateral_pressure": "funding_interbank_repo_stress",
    "credit_stress": "credit_spread_cds_stress",
    "credit_default_swap": "credit_spread_cds_stress",
    "credit_index_loss_stress": "credit_index_loss_stress",
    "volatility_stress": "volatility_uncertainty",
    "market_liquidity": "market_liquidity_etf_dislocation",
    "credit_etf_dislocation": "market_liquidity_etf_dislocation",
    "financial_equity_stress": "financial_sector_equity_stress",
    "bank_equity_stress": "financial_sector_equity_stress",
    "collateral_sensitive_assets": "collateral_sensitive_stress",
    "safe_asset_demand": "safe_asset_demand_flight_to_quality",
}


@nb.njit(parallel=True, fastmath=True)
def _numba_standardise(arr: np.ndarray) -> np.ndarray:
    n_rows, n_cols = arr.shape
    out = np.empty_like(arr)
    for j in nb.prange(n_cols):
        col = arr[:, j]
        valid_mask = ~np.isnan(col)
        if not np.any(valid_mask):
            out[:, j] = np.nan
            continue
        valid_vals = col[valid_mask]
        mean = np.mean(valid_vals)
        std = np.std(valid_vals)
        if std == 0.0 or np.isnan(std):
            out[:, j] = np.nan
        else:
            for i in range(n_rows):
                val = col[i]
                out[i, j] = np.nan if np.isnan(val) else (val - mean) / std
    return out


def clean_column_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(value).strip()).strip("_")


def standardise_series(series: pd.Series) -> pd.Series:
    std = series.std(ddof=0)
    if pd.isna(std) or std == 0:
        return series * np.nan
    return (series - series.mean()) / std

def add_fsi_category(stress_signal_manifest: pd.DataFrame) -> pd.DataFrame:
    manifest = stress_signal_manifest.copy()
    manifest["fsi_category"] = manifest["bucket"].map(FSI_CATEGORY_MAP)
    missing = sorted(manifest.loc[manifest["fsi_category"].isna(), "bucket"].dropna().unique())
    if missing:
        raise ValueError(f"Missing FSI category mapping for buckets: {missing}")
    return manifest

def build_category_subindices(stress_signal_panel: pd.DataFrame, stress_signal_manifest: pd.DataFrame, date_col: str = "Dates", min_signals_per_category_day: int = 1,) -> pd.DataFrame:
    manifest = stress_signal_manifest.copy()
    manifest["fsi_category"] = manifest["bucket"].map(FSI_CATEGORY_MAP)
    
    subindices = pd.DataFrame({date_col: stress_signal_panel[date_col]})
    
    for category, group in manifest.groupby("fsi_category"):
        bucket_dfs = []
        for bucket, b_group in group.groupby("bucket"):
            cols = [c for c in b_group["stress_signal_column"] if c in stress_signal_panel.columns]
            if cols:
                agg = aggregate_bucket_signals(stress_signal_panel[cols], b_group, bucket)
                bucket_dfs.append(agg.rename(bucket))
        
        if bucket_dfs:
            cat_vals = pd.concat(bucket_dfs, axis=1)
            valid = cat_vals.notna().sum(axis=1) >= min_signals_per_category_day
            cat_idx = cat_vals.mean(axis=1)
            cat_idx[~valid] = np.nan
            subindices[f"S_{clean_column_name(category)}"] = standardise_series(cat_idx)
            
    return subindices


def build_bucket_region_subindices(
    stress_signal_panel: pd.DataFrame,
    stress_signal_manifest: pd.DataFrame,
    date_col: str = "Dates",
    min_signals_per_region_day: int = 1,
) -> pd.DataFrame:
    region_subindices = pd.DataFrame()
    region_subindices[date_col] = stress_signal_panel[date_col]
    manifest = add_fsi_category(stress_signal_manifest)

    for (category, region), group in manifest.groupby(["fsi_category", "region"]):
        signal_columns = [col for col in group["stress_signal_column"].tolist() if col in stress_signal_panel.columns]
        if not signal_columns:
            continue

        values = stress_signal_panel[signal_columns].apply(pd.to_numeric, errors="coerce")
        valid_count = values.notna().sum(axis=1)
        region_index = values.mean(axis=1, skipna=True)
        region_index[valid_count < min_signals_per_region_day] = np.nan

        output_col = f"S_{clean_column_name(category)}_{clean_column_name(region)}"
        region_subindices[output_col] = region_index

    return region_subindices


def build_final_funding_stress_index(category_subindices, date_col="Dates", min_cats=3):
    vals = category_subindices.drop(columns=[date_col])
    valid = vals.notna().sum(axis=1) >= min_cats
    
    fundsi = vals.mean(axis=1)
    fundsi[~valid] = np.nan
    
    index_df = pd.DataFrame({
        date_col: category_subindices[date_col],
        "FundSI": fundsi,
        "FundSI_std": standardise_series(fundsi),
    })
    
    index_df["stress_state"] = np.where(index_df["FundSI_std"] > 0, "stressed", "normal")
    index_df["crisis_90pct"] = index_df["FundSI_std"] > index_df["FundSI_std"].quantile(0.90)
    index_df["crisis_15sd"] = index_df["FundSI_std"] > 1.5
    
    return index_df


def plot_funding_stress_index(
    index_df: pd.DataFrame,
    output_path: str | Path = FUNDING_STRESS_INDEX_GRAPH_FILE,
    date_col: str = "Dates",
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_df = index_df.copy()
    plot_df[date_col] = pd.to_datetime(plot_df[date_col], errors="coerce")
    q90 = plot_df["FundSI_std"].quantile(0.90)

    plt.figure(figsize=(12, 5))
    plt.plot(plot_df[date_col], plot_df["FundSI_std"], linewidth=0.8, label="Standardised Funding Stress Index")
    plt.axhline(0, linestyle="--", linewidth=1.0, label="Historical average")
    plt.axhline(1.5, linestyle="--", linewidth=1.0, label="1.5 standard deviations")
    plt.axhline(2.0, linestyle="--", linewidth=1.0, label="2.0 standard deviations")
    plt.axhline(q90, linestyle=":", linewidth=1.0, label="90th percentile")
    plt.title("Funding Stress Index with Crisis Thresholds")
    plt.xlabel("Date")
    plt.ylabel("Standardised FundSI")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Generated PNG: {output_path.resolve()}")


def plot_category_subindices(
    category_subindices: pd.DataFrame,
    index_df: pd.DataFrame | None = None,
    output_path: str | Path = FSI_CATEGORY_SUBINDICES_GRAPH_FILE,
    date_col: str = "Dates",
    smoothing_window: int = 15,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    category_plot_df = category_subindices.copy()
    category_plot_df[date_col] = pd.to_datetime(category_plot_df[date_col], errors="coerce")
    category_plot_df = category_plot_df[category_plot_df[date_col].notna()].sort_values(date_col)

    raw_category_values = category_plot_df.drop(columns=[date_col], errors="ignore").apply(pd.to_numeric, errors="coerce")

    fundsi = raw_category_values.mean(axis=1, skipna=True)
    fundsi[raw_category_values.notna().sum(axis=1) == 0] = np.nan
    fundsi_std = standardise_series(fundsi)
    fundsi_plot_values = pd.DataFrame({date_col: category_plot_df[date_col].to_numpy(), "FundSI_std": fundsi_std.to_numpy(dtype=float)})

    category_values = raw_category_values.copy()
    if smoothing_window > 1:
        category_values = category_values.rolling(smoothing_window, min_periods=1).mean()

    valid_category_count = raw_category_values.notna().sum(axis=1).replace(0, np.nan)
    raw_contribution_values = raw_category_values.div(valid_category_count, axis=0)
    fundsi_mean = fundsi.mean(skipna=True)
    fundsi_std_dev = fundsi.std(skipna=True, ddof=0)
    if pd.isna(fundsi_std_dev) or fundsi_std_dev == 0:
        raise ValueError("Cannot plot standardised FundSI contributions because FundSI has zero variance.")
    contribution_values = raw_contribution_values.div(fundsi_std_dev)
    contribution_values["Historical Average Adjustment"] = -fundsi_mean / fundsi_std_dev

    category_values = category_values.rename(columns=lambda col: col.removeprefix("S_").replace("_", " ").title())
    contribution_values = contribution_values.rename(columns=lambda col: col.removeprefix("S_").replace("_", " ").title())

    x_dates = category_plot_df[date_col].to_numpy()
    fundsi_q90 = fundsi_std.quantile(0.90)

    fig, (ax_categories, ax_fundsi, ax_layer_cake) = plt.subplots(3, 1, figsize=(14, 11), sharex=True, gridspec_kw={"height_ratios": [1.25, 1, 1.15]})

    ax_fundsi.plot(x_dates, fundsi_plot_values["FundSI_std"].to_numpy(), color="black", linewidth=0.9, label="Standardised FundSI")
    ax_fundsi.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.6, label="Historical average")
    ax_fundsi.axhline(1.5, color="#d95f02", linestyle="--", linewidth=0.9, alpha=0.8, label="1.5 threshold")
    ax_fundsi.axhline(2.0, color="#7570b3", linestyle="--", linewidth=0.9, alpha=0.8, label="2.0 threshold")
    ax_fundsi.axhline(fundsi_q90, color="#1b9e77", linestyle=":", linewidth=1.1, label="90th percentile")
    ax_fundsi.set_title("Panel B. Funding Stress Index")
    ax_fundsi.set_ylabel("Standardised FundSI")
    ax_fundsi.legend(loc="upper left", ncol=2, frameon=False)

    for column in category_values.columns:
        ax_categories.plot(x_dates, category_values[column].to_numpy(dtype=float), linewidth=1.0, alpha=0.8, label=column)
    ax_categories.axhline(0, color="black", linewidth=0.8, alpha=0.35)
    ax_categories.set_title("Panel A. Funding Stress Category Sub-Indices")
    ax_categories.set_ylabel("Category Sub-Index")
    ax_categories.legend(title="Category", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)

    layer_values = contribution_values.copy()
    if smoothing_window > 1:
        layer_values = layer_values.rolling(smoothing_window, min_periods=1).mean()

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = [colors[i % len(colors)] for i in range(len(layer_values.columns))]
    positive_contributions = layer_values.clip(lower=0).fillna(0)
    negative_contributions = layer_values.clip(upper=0).fillna(0)
    layer_fundsi = layer_values.sum(axis=1, skipna=True)

    ax_layer_cake.stackplot(x_dates, positive_contributions.to_numpy(dtype=float).T, colors=colors, alpha=0.65)
    ax_layer_cake.stackplot(x_dates, negative_contributions.to_numpy(dtype=float).T, colors=colors, alpha=0.35)
    ax_layer_cake.plot(x_dates, layer_fundsi.to_numpy(dtype=float), color="black", linewidth=0.9, alpha=0.85, label=f"{smoothing_window}-day smoothed Standardised FundSI")
    ax_layer_cake.axhline(0, color="black", linewidth=0.8, alpha=0.4)
    ax_layer_cake.set_title("Panel C. Category Contributions Building the Standardised Funding Stress Index")
    ax_layer_cake.set_xlabel("Date")
    ax_layer_cake.set_ylabel("Smoothed Contribution to Standardised FundSI")
    ax_layer_cake.legend(loc="upper left", frameon=False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Generated PNG: {output_path.resolve()}")


def plot_region_subindices(
    region_subindices: pd.DataFrame,
    output_path: str | Path = FSI_REGION_SUBINDICES_GRAPH_FILE,
    date_col: str = "Dates",
    smoothing_window: int = 15,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_df = region_subindices.copy()
    plot_df[date_col] = pd.to_datetime(plot_df[date_col], errors="coerce")
    plot_df = plot_df[plot_df[date_col].notna()].sort_values(date_col)

    region_series = {}
    for region in ["US", "Europe", "Global"]:
        region_columns = [col for col in plot_df.columns if col != date_col and col.endswith(f"_{clean_column_name(region)}")]
        if region_columns:
            region_series[region] = plot_df[region_columns].apply(pd.to_numeric, errors="coerce").mean(axis=1, skipna=True)

    if not region_series:
        raise ValueError("No regional sub-index columns were found.")

    values = pd.DataFrame(region_series)
    if smoothing_window > 1:
        values = values.rolling(smoothing_window, min_periods=1).mean()

    ax = values.set_index(plot_df[date_col]).plot(figsize=(12, 6), linewidth=1.4)
    ax.axhline(0, color="black", linewidth=0.8, alpha=0.4)
    ax.set_title("Funding Stress Regional Sub-Indices")
    ax.set_xlabel("Date")
    ax.set_ylabel("Regional Stress Sub-Index")
    ax.legend(title="Region", bbox_to_anchor=(1.02, 1), loc="upper left")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Generated PNG: {output_path.resolve()}")


def plot_latest_category_contributions(
    category_subindices: pd.DataFrame,
    output_path: str | Path = FSI_CATEGORY_CONTRIBUTION_GRAPH_FILE,
    date_col: str = "Dates",
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_df = category_subindices.copy()
    plot_df[date_col] = pd.to_datetime(plot_df[date_col], errors="coerce")
    plot_df = plot_df[plot_df[date_col].notna()].sort_values(date_col)

    value_columns = [col for col in plot_df.columns if col != date_col]
    latest = plot_df[value_columns].apply(pd.to_numeric, errors="coerce").dropna(how="all").iloc[-1]
    latest = latest.sort_values()

    ax = latest.plot(kind="barh", figsize=(10, 7))
    ax.axvline(0, color="black", linewidth=0.8, alpha=0.5)
    ax.set_title(f"Latest Funding Stress Category Contributions ({plot_df[date_col].iloc[-1].date()})")
    ax.set_xlabel("Category Sub-Index Value")
    ax.set_ylabel("Category")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Generated PNG: {output_path.resolve()}")


def build_funding_stress_index(input_root=DEFAULT_OUTPUT_ROOT):
    stress_signal_panel = pl.read_parquet(input_root / STRESS_SIGNAL_PANEL_FILE.name).to_pandas()
    stress_signal_manifest = pd.read_csv(input_root / STRESS_SIGNAL_MANIFEST_FILE.name)
    
    cat_sub = build_category_subindices(stress_signal_panel, stress_signal_manifest)
    region_sub = build_bucket_region_subindices(stress_signal_panel, stress_signal_manifest)
    index_df = build_final_funding_stress_index(cat_sub)
    
    pl.from_pandas(cat_sub).write_parquet(input_root / FSI_CATEGORY_SUBINDICES_FILE.name, compression="snappy")
    pl.from_pandas(region_sub).write_parquet(input_root / FSI_REGION_SUBINDICES_FILE.name, compression="snappy")
    pl.from_pandas(index_df).write_parquet(input_root / FUNDING_STRESS_INDEX_FILE.name, compression="snappy")
    
    plot_funding_stress_index(index_df)
    plot_category_subindices(cat_sub, index_df)
    plot_region_subindices(region_sub)
    plot_latest_category_contributions(cat_sub)
    
    print(f"Index built: {len(index_df)} days processed.")
    return index_df, cat_sub, region_sub


if __name__ == "__main__":
    build_funding_stress_index()