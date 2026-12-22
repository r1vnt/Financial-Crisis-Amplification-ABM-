import functools
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from importlib import import_module
from concurrent.futures import ThreadPoolExecutor, as_completed
import polars as pl
import pandas as pd

credit_classification_module = import_module("03_funding_stress_index.credit_instrument_classification")
classify_credit_ticker = credit_classification_module.classify_credit_ticker

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_FILE = PROJECT_DIR / "01_data" / "financial_data.csv"
DEFAULT_OUTPUT_ROOT = PROJECT_DIR / "01_data" / "funding_stress_index_inputs"
CORE_FSI_OUTPUT_FILE = DEFAULT_OUTPUT_ROOT / "01_core_fsi_inputs.parquet"
CORE_FSI_MANIFEST_FILE = DEFAULT_OUTPUT_ROOT / "01_core_fsi_manifest.csv"
CORE_BUCKET_REGION_ROOT = DEFAULT_OUTPUT_ROOT / "01_core_by_bucket_region"
CORE_FSI_INPUT_GRAPH_FILE = PROJECT_DIR / "02_figures" / "01_get_FSI_core_inputs.png"
CORE_FSI_BUCKETS = {
    "funding_market_stress", "interbank_funding_stress", "repo_collateral_pressure",
    "credit_stress", "credit_default_swap", "credit_index_loss_stress",
    "credit_etf_dislocation", "volatility_stress", "market_liquidity",
    "financial_equity_stress", "bank_equity_stress", "collateral_sensitive_assets",
    "safe_asset_demand",
}

@functools.lru_cache(maxsize=2048)
def clean_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", value.strip()).strip("_")

@functools.lru_cache(maxsize=2048)
def parse_financial_column(col: str) -> dict[str, str] | None:
    parts = [part.strip() for part in col.split("|")]
    if len(parts) != 5: return None
    bucket, region, name, ticker, field = parts
    return {"original_column": col, "bucket": classify_credit_ticker(ticker) or bucket, "region": region, "name": name, "ticker": ticker, "field": field}

def plot_core_fsi_input_counts(core_manifest: pd.DataFrame | None = None, input_root: str | Path = DEFAULT_OUTPUT_ROOT, output_image_path: str | Path = CORE_FSI_INPUT_GRAPH_FILE, figsize: tuple[int, int] = (12, 8)) -> pd.DataFrame:
    input_root, output_image_path = Path(input_root).expanduser(), Path(output_image_path)
    if core_manifest is None:
        if not (manifest_path := input_root / CORE_FSI_MANIFEST_FILE.name).exists(): raise FileNotFoundError(f"Could not find core FSI manifest at {manifest_path}")
        core_manifest = pd.read_csv(manifest_path)
    if missing_columns := {"bucket", "region"} - set(core_manifest.columns): raise ValueError(f"Core FSI manifest is missing required columns: {', '.join(sorted(missing_columns))}")
    
    count_table = (raw_counts := core_manifest.groupby(["bucket", "region"], observed=True).size().unstack(fill_value=0)).loc[(bucket_totals := raw_counts.sum(axis=1).sort_values(ascending=True)).index]
    output_image_path.parent.mkdir(parents=True, exist_ok=True)
    
    ax = count_table.plot(kind="barh", stacked=True, figsize=figsize)
    ax.set(xlabel="Number of Variables", ylabel="Core FSI Bucket", title="Core FSI Input Variables by Bucket and Region", xlim=(0, bucket_totals.max() * 1.08))
    ax.legend(title="Region", bbox_to_anchor=(1.02, 1), loc="upper left")
    
    [ax.text(total + 0.5, row_index, str(int(total)), va="center", fontsize=9) for row_index, total in enumerate(bucket_totals.values)]
    plt.tight_layout()
    plt.savefig(output_image_path, dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"Generated PNG: {output_image_path.resolve()}")
    return count_table

def _save_subset_parquet(df_subset, output_path: Path, bucket: str, region: str) -> str:
    output_path = output_path.with_suffix(".parquet")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_subset.to_parquet(output_path, index=False, compression="snappy")
    return f"Saved {bucket} / {region}: {output_path}"

def create_core_fsi_inputs(input_path: str | Path = DEFAULT_INPUT_FILE, output_root: str | Path = DEFAULT_OUTPUT_ROOT, date_col: str = "Dates", core_buckets: set[str] = CORE_FSI_BUCKETS) -> pd.DataFrame:
    input_path, output_root = Path(input_path), Path(output_root).expanduser()
    output_root.mkdir(parents=True, exist_ok=True)
    
    lazy_df = pl.scan_csv(input_path, low_memory=True)
    if date_col not in (all_columns := lazy_df.collect_schema().names()): raise ValueError(f"Could not find date column: {date_col}")
    
    valid_cols = [c for c in all_columns if c == date_col or parse_financial_column(c) is not None]
    manifest = pd.DataFrame([parsed for col in valid_cols if col != date_col and (parsed := parse_financial_column(col)) is not None])
    
    if (core_manifest := manifest[manifest["bucket"].isin(core_buckets)].copy()).empty: raise ValueError("No columns matched the core FSI buckets.")
    
    df = lazy_df.select([date_col] + core_manifest["original_column"].tolist()).sort(date_col).collect().to_pandas()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    
    df.to_parquet(output_root / CORE_FSI_OUTPUT_FILE.name, index=False, compression="snappy")
    core_manifest.to_csv(output_root / CORE_FSI_MANIFEST_FILE.name, index=False)
    
    bucket_region_root = output_root / CORE_BUCKET_REGION_ROOT.name
    print("\nWriting individual region files concurrently...")
    
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(_save_subset_parquet, df[[date_col] + group["original_column"].tolist()], bucket_region_root / clean_filename(bucket) / clean_filename(region) / "variables", bucket, region) for (bucket, region), group in core_manifest.groupby(["bucket", "region"])]
        [print(future.result()) for future in as_completed(futures)]
        
    print(f"\nDone.\nSaved full core FSI input file: {output_root / CORE_FSI_OUTPUT_FILE.name}\nSaved manifest: {output_root / CORE_FSI_MANIFEST_FILE.name}\nCore buckets: {core_manifest['bucket'].nunique()}\nRegions: {core_manifest['region'].nunique()}\nVariables: {len(core_manifest)}")
    plot_core_fsi_input_counts(core_manifest, input_root=output_root)
    return core_manifest

if __name__ == "__main__":
    create_core_fsi_inputs()