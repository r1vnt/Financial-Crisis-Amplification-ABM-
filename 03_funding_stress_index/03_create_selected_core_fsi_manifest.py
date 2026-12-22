from pathlib import Path
from importlib import import_module
import matplotlib.pyplot as plt
import pandas as pd
from joblib import Parallel, delayed

audit_core_fsi_inputs_module = import_module("03_funding_stress_index.02_audit_core_fsi_inputs")
core_fsi_inputs_module = import_module("03_funding_stress_index.01_get_FSI_core_inputs")

SELECTED_CORE_FSI_MANIFEST_FILE = audit_core_fsi_inputs_module.SELECTED_CORE_FSI_MANIFEST_FILE
parse_optional_date = audit_core_fsi_inputs_module.parse_optional_date
CORE_FSI_OUTPUT_FILE = core_fsi_inputs_module.CORE_FSI_OUTPUT_FILE
DEFAULT_OUTPUT_ROOT = core_fsi_inputs_module.DEFAULT_OUTPUT_ROOT
PROJECT_DIR = core_fsi_inputs_module.PROJECT_DIR

SELECTED_CORE_FSI_OUTPUT_FILE = DEFAULT_OUTPUT_ROOT / "03_selected_core_fsi_inputs.parquet"
SELECTED_BUCKET_REGION_ROOT = DEFAULT_OUTPUT_ROOT / "03_selected_by_bucket_region"
SELECTED_CORE_FSI_GRAPH_FILE = PROJECT_DIR / "02_figures" / "03_create_selected_core_fsi_manifest.png"

def clean_folder_name(value: str) -> str:
    return str(value).strip().replace(" ", "_").replace("/", "_").replace("\\", "_")

def _write_region_parquet(region_df: pd.DataFrame, output_path: Path, bucket: str, region: str, num_vars: int) -> str:
    output_path = output_path.with_suffix(".parquet")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    region_df.to_parquet(output_path, index=False, compression="snappy")
    return f"Saved {bucket} / {region}: {output_path} ({num_vars} variables)"

def create_selected_core_fsi_inputs(
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
    date_col: str = "Dates",
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    input_root, start_date, end_date = Path(input_root).expanduser(), parse_optional_date(start_date, "start_date"), parse_optional_date(end_date, "end_date")
    if start_date is not None and end_date is not None and start_date > end_date:
        raise ValueError(f"start_date must be on or before end_date: {start_date} > {end_date}")

    core_data_path = input_root / CORE_FSI_OUTPUT_FILE.name
    selected_manifest_path = input_root / SELECTED_CORE_FSI_MANIFEST_FILE.name

    if not core_data_path.exists(): raise FileNotFoundError(f"Could not find core FSI inputs at {core_data_path}")
    if not selected_manifest_path.exists(): raise FileNotFoundError(f"Could not find selected manifest at {selected_manifest_path}. Run create_selected_core_fsi_manifest first.")

    df = pd.read_parquet(core_data_path, engine="pyarrow")
    selected_manifest = pd.read_csv(selected_manifest_path)

    if date_col not in df.columns: raise ValueError(f"Could not find date column: {date_col}")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df[df[date_col].notna()]

    if start_date is not None: df = df[df[date_col] >= start_date]
    if end_date is not None: df = df[df[date_col] <= end_date]

    if missing := ({"original_column", "bucket", "region"} - set(selected_manifest.columns)):
        raise ValueError(f"Selected manifest is missing required columns: {missing}")

    selected_columns = [col for col in selected_manifest["original_column"].tolist() if col in df.columns]
    if not selected_columns: raise ValueError("No selected columns were found in the core FSI input file.")

    selected_df = df[[date_col] + selected_columns].copy()
    output_path = input_root / SELECTED_CORE_FSI_OUTPUT_FILE.name
    selected_df.to_parquet(output_path, index=False, compression="snappy")

    bucket_region_root = input_root / SELECTED_BUCKET_REGION_ROOT.name
    bucket_region_root.mkdir(parents=True, exist_ok=True)

    print("\nWriting bucket-region files concurrently with Joblib...")
    tasks = []
    for (bucket, region), group in selected_manifest.groupby(["bucket", "region"]):
        bucket_columns = [col for col in group["original_column"].tolist() if col in df.columns]
        if not bucket_columns: continue
        
        region_output_path = bucket_region_root / clean_folder_name(bucket) / clean_folder_name(region) / "variables"
        region_df = df[[date_col] + bucket_columns].copy()
        tasks.append((region_df, region_output_path, bucket, region, len(bucket_columns)))

    results = Parallel(n_jobs=-1, backend="threading")(
        delayed(_write_region_parquet)(r_df, r_path, b, r, n_v) 
        for r_df, r_path, b, r, n_v in tasks
    )
    [print(res) for res in results]

    print(f"\nSaved selected core FSI inputs: {output_path}\nSelected variables: {len(selected_columns)}\nSaved bucket-region folders to: {bucket_region_root}")
    return selected_df

def plot_selected_core_fsi_counts(
    input_root: str | Path = DEFAULT_OUTPUT_ROOT, 
    output_image_path: str | Path = SELECTED_CORE_FSI_GRAPH_FILE, 
    figsize: tuple[int, int] = (12, 8),
) -> pd.DataFrame:
    input_root, output_image_path = Path(input_root).expanduser(), Path(output_image_path)
    if not (selected_manifest_path := input_root / SELECTED_CORE_FSI_MANIFEST_FILE.name).exists():
        raise FileNotFoundError(f"Could not find selected manifest at {selected_manifest_path}. Run create_selected_core_fsi_manifest first.")

    selected_manifest = pd.read_csv(selected_manifest_path)
    if missing := ({"bucket", "region"} - set(selected_manifest.columns)):
        raise ValueError(f"Selected manifest is missing required columns: {', '.join(sorted(missing))}")

    count_table = selected_manifest.groupby(["bucket", "region"]).size().unstack(fill_value=0)
    bucket_totals = count_table.sum(axis=1).sort_values(ascending=True)
    count_table = count_table.loc[bucket_totals.index]

    output_image_path.parent.mkdir(parents=True, exist_ok=True)
    ax = count_table.plot(kind="barh", stacked=True, figsize=figsize)
    ax.set(xlabel="Number of Selected Variables", ylabel="Core FSI Bucket", title="Selected Core FSI Variables by Bucket and Region", xlim=(0, bucket_totals.max() * 1.08))
    ax.legend(title="Region", bbox_to_anchor=(1.02, 1), loc="upper left")
    [ax.text(total + 0.5, row_index, str(int(total)), va="center", fontsize=9) for row_index, total in enumerate(bucket_totals.loc[count_table.index])]

    plt.tight_layout()
    plt.savefig(output_image_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Generated PNG: {output_image_path.resolve()}")
    return count_table

if __name__ == "__main__":
    create_selected_core_fsi_inputs()
    plot_selected_core_fsi_counts()