from __future__ import annotations
from importlib import import_module
from pathlib import Path

import matplotlib.pyplot as plt
import numba as nb
import numpy as np
import pandas as pd
import polars as pl

core_module = import_module("03_funding_stress_index.01_get_FSI_core_inputs")
manifest_module = import_module("03_funding_stress_index.manifest_signal_builder")

PROJECT_DIR = core_module.PROJECT_DIR
DEFAULT_INPUT_FILE = core_module.DEFAULT_INPUT_FILE
DEFAULT_OUTPUT_ROOT = core_module.DEFAULT_OUTPUT_ROOT

TRANSFORMED_STRESS_PANEL_FILE = DEFAULT_OUTPUT_ROOT / "06_transformed_stress_panel_raw.parquet"
STRESS_SIGNAL_PANEL_FILE = DEFAULT_OUTPUT_ROOT / "06_stress_signal_panel.parquet"
STRESS_SIGNAL_MANIFEST_FILE = DEFAULT_OUTPUT_ROOT / "06_stress_signal_manifest.csv"
STRESS_SIGNAL_OUTPUT_ASSET_LIST_FILE = DEFAULT_OUTPUT_ROOT / "07_stress_signal_output_asset_list.csv"
STRESS_SIGNAL_GRAPH_FILE = PROJECT_DIR / "02_figures" / "06_build_stress_signal_panel.png"
STRESS_SIGNAL_OUTPUT_GRAPH_FILE = PROJECT_DIR / "02_figures" / "07_stress_signal_panel_outputs.png"

OUTPUT_BUCKET_LABELS = {key: value for key, value in manifest_module.OUTPUT_BUCKET_MAP.items()}


@nb.njit(parallel=True, fastmath=True)
def _numba_weighted_mean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    n_rows, n_cols = values.shape
    out = np.empty(n_rows, dtype=np.float64)
    for i in nb.prange(n_rows):
        total_weight = 0.0
        weighted_sum = 0.0
        for j in range(n_cols):
            v = values[i, j]
            w = weights[j]
            if not np.isnan(v) and not np.isnan(w):
                weighted_sum += v * w
                total_weight += w
        out[i] = weighted_sum / total_weight if total_weight > 0.0 else np.nan
    return out


def aggregate_bucket_signals(values: pd.DataFrame, bucket_manifest: pd.DataFrame, bucket: str) -> pd.Series:
    subgroup_col = "signal_subgroup" if "signal_subgroup" in bucket_manifest.columns else bucket_manifest.columns[1]
    group_sub = bucket_manifest.loc[bucket_manifest["bucket"].eq(bucket)]
    
    if "weight" in group_sub.columns:
        weights_map = dict(zip(group_sub["stress_signal_column"], group_sub["weight"]))
        weights = np.array([weights_map.get(col, 1.0) for col in values.columns], dtype=np.float64)
    else:
        weights = np.ones(values.shape[1], dtype=np.float64)
        
    arr = values.to_numpy(dtype=np.float64)
    res = _numba_weighted_mean(arr, weights)
    return pd.Series(res, index=values.index)


def build_stress_signal_panel(
    input_path: str | Path = DEFAULT_INPUT_FILE,
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
    min_non_missing_ratio: float = 0.0,
    date_col: str = "Dates",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    input_path, input_root = Path(input_path), Path(input_root)
    input_root.mkdir(parents=True, exist_ok=True)
    
    signal_panel, raw_panel, manifest = manifest_module.build_manifest_signal_panel(input_path=input_path, date_col=date_col)
    
    if min_non_missing_ratio > 0 and not manifest.empty:
        keep = manifest["post_transformation_non_missing_ratio"].ge(min_non_missing_ratio)
        manifest = manifest.loc[keep].copy()
        columns = [date_col, *manifest["stress_signal_column"].loc[manifest["stress_signal_column"].isin(signal_panel.columns)].tolist()]
        signal_panel = signal_panel.loc[:, columns]

    # convert to polars and store via pyarrow engine using snappy compression
    pl.from_pandas(signal_panel).write_parquet(input_root / STRESS_SIGNAL_PANEL_FILE.name, compression="snappy")
    pl.from_pandas(raw_panel).write_parquet(input_root / TRANSFORMED_STRESS_PANEL_FILE.name, compression="snappy")
    manifest.to_csv(input_root / STRESS_SIGNAL_MANIFEST_FILE.name, index=False)
    
    output_assets = manifest[[col for col in ("bucket", "signal_subgroup", "ticker", "stress_signal_column", "original_column", "post_transformation_non_missing_ratio") if col in manifest.columns]].copy()
    output_assets.to_csv(input_root / STRESS_SIGNAL_OUTPUT_ASSET_LIST_FILE.name, index=False)
    
    print(f"Saved optimized stress signal panel: {input_root / STRESS_SIGNAL_PANEL_FILE.name}")
    print(f"Saved stress signal manifest: {input_root / STRESS_SIGNAL_MANIFEST_FILE.name}")
    return signal_panel, manifest


def plot_stress_signal_panel_summary(
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
    output_path: str | Path = STRESS_SIGNAL_GRAPH_FILE,
    date_col: str = "Dates",
) -> None:
    panel = pl.read_parquet(Path(input_root) / STRESS_SIGNAL_PANEL_FILE.name).to_pandas()
    manifest = pd.read_csv(Path(input_root) / STRESS_SIGNAL_MANIFEST_FILE.name)
    
    figure, axis = plt.subplots(figsize=(15, 8))
    for bucket, group in manifest.groupby("bucket", sort=True):
        columns = [c for c in group["stress_signal_column"] if c in panel.columns]
        if not columns:
            continue
        series = aggregate_bucket_signals(panel[columns], group, str(bucket))
        axis.plot(panel[date_col], series.rolling(15, min_periods=1).mean(), linewidth=1.0, label=str(bucket).replace("_", " ").title())
        
    axis.axhline(0, color="black", linewidth=0.8, alpha=0.5)
    axis.set(title="Manifest-driven funding stress signal panel", xlabel="Date", ylabel="Standardised stress")
    axis.legend(frameon=False, fontsize=8, ncol=2)
    axis.grid(alpha=0.2)
    figure.tight_layout()
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_stress_signal_panel_outputs(
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
    output_path: str | Path = STRESS_SIGNAL_OUTPUT_GRAPH_FILE,
    date_col: str = "Dates",
) -> None:
    input_root = Path(input_root)
    panel = pl.read_parquet(input_root / STRESS_SIGNAL_PANEL_FILE.name).to_pandas()
    manifest = pd.read_csv(input_root / STRESS_SIGNAL_MANIFEST_FILE.name)
    
    buckets = list(manifest["bucket"].dropna().drop_duplicates())
    figure, axes = plt.subplots(len(buckets), 1, figsize=(15, max(4, 2.4 * len(buckets))), sharex=True)
    axes = np.atleast_1d(axes)
    
    for axis, bucket in zip(axes, buckets):
        group = manifest.loc[manifest["bucket"].eq(bucket)]
        columns = [c for c in group["stress_signal_column"] if c in panel.columns]
        values = panel[columns].apply(pd.to_numeric, errors="coerce")
        aggregate = aggregate_bucket_signals(values, group, str(bucket))
        axis.plot(panel[date_col], aggregate, color="black", linewidth=1.0)
        axis.axhline(0, color="grey", linewidth=0.7)
        axis.set_ylabel(str(bucket).replace("_", " "), fontsize=8)
        axis.grid(alpha=0.15)
        
    axes[-1].set_xlabel("Date")
    figure.suptitle("Funding stress signal outputs")
    figure.tight_layout(rect=(0, 0, 1, 0.99))
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)

    reverse_names = {value: key for key, value in OUTPUT_BUCKET_LABELS.items()}
    for bucket in buckets:
        group = manifest.loc[manifest["bucket"].eq(bucket)]
        columns = [c for c in group["stress_signal_column"] if c in panel.columns]
        if not columns:
            continue
        detail = panel.set_index(date_col)[columns].rolling(15, min_periods=1).mean()
        axis = detail.plot(figsize=(14, 7), linewidth=0.8, legend=False)
        axis.set_title(str(bucket).replace("_", " ").title())
        axis.set_ylabel("Standardised stress")
        axis.axhline(0, color="black", linewidth=0.7)
        detail_figure = axis.get_figure()
        detail_figure.tight_layout()
        prefix = reverse_names.get(str(bucket), str(bucket))
        detail_figure.savefig(output_path.parent / f"07_{prefix}.png", dpi=220, bbox_inches="tight")
        plt.close(detail_figure)


if __name__ == "__main__":
    build_stress_signal_panel()
    plot_stress_signal_panel_summary()
    plot_stress_signal_panel_outputs()