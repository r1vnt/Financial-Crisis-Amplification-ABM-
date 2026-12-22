import functools
from pathlib import Path
from importlib import import_module
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

core_fsi_inputs_module = import_module("03_funding_stress_index.01_get_FSI_core_inputs")
credit_classification_module = import_module("03_funding_stress_index.credit_instrument_classification")

is_allowed_cds = credit_classification_module.is_allowed_cds
is_oas = credit_classification_module.is_oas
CORE_FSI_MANIFEST_FILE = core_fsi_inputs_module.CORE_FSI_MANIFEST_FILE
CORE_FSI_OUTPUT_FILE = core_fsi_inputs_module.CORE_FSI_OUTPUT_FILE
DEFAULT_INPUT_FILE = core_fsi_inputs_module.DEFAULT_INPUT_FILE
DEFAULT_OUTPUT_ROOT = core_fsi_inputs_module.DEFAULT_OUTPUT_ROOT
PROJECT_DIR = core_fsi_inputs_module.PROJECT_DIR
create_core_fsi_inputs = core_fsi_inputs_module.create_core_fsi_inputs

CORE_FSI_AUDIT_FILE = DEFAULT_OUTPUT_ROOT / "02_core_fsi_audit.csv"
SELECTED_CORE_FSI_MANIFEST_FILE = DEFAULT_OUTPUT_ROOT / "02_selected_core_fsi_manifest.csv"
CORE_FSI_VARIABLE_COUNTS_FILE = DEFAULT_OUTPUT_ROOT / "04_core_fsi_variable_counts_by_bucket_region.csv"
CORE_FSI_AUDIT_GRAPH_FILE = PROJECT_DIR / "02_figures" / "02_audit_core_fsi_inputs.png"
CORE_FSI_VARIABLE_GRAPH_FILE = PROJECT_DIR / "02_figures" / "04_core_fsi_variable_counts_by_bucket_region.png"
AUDIT_COLUMNS = [
    "original_column", "bucket", "region", "name", "ticker", "field", 
    "audit_start_date", "audit_end_date", "observations", "non_missing", 
    "missing", "missing_pct", "non_missing_ratio", "active_observations", 
    "active_non_missing_ratio", "first_valid_date", "last_valid_date", 
    "passes_coverage_check",
]

def is_genuine_cds_spread(row: pd.Series | dict) -> bool: return is_allowed_cds(str(row.get("ticker", "")))
def uses_inception_aware_credit_coverage(row: pd.Series | dict) -> bool: return is_allowed_cds(ticker := str(row.get("ticker", ""))) or is_oas(ticker)
def parse_optional_date(value: str | pd.Timestamp | None, label: str) -> pd.Timestamp | None: return None if value is None else (parsed if not pd.isna(parsed := pd.to_datetime(value, errors="coerce")) else (_ for _ in ()).throw(ValueError(f"Could not parse {label}: {value}")))

def _audit_single_column(col_name: str, series: pd.Series, date_series: pd.Series, row_meta: dict, audit_start_date: pd.Timestamp, audit_end_date: pd.Timestamp, min_non_missing_ratio: float) -> dict:
    series_values, valid_mask = series.values, ~pd.isna(series.values)
    total, non_missing = len(series_values), valid_mask.sum()
    missing, non_missing_ratio = total - non_missing, (non_missing / total if total > 0 else 0.0)
    valid_positions = np.nonzero(valid_mask)[0]
    
    if len(valid_positions) > 0:
        first_pos, last_pos = valid_positions[0], valid_positions[-1]
        active_observations, active_non_missing_ratio = int(last_pos - first_pos + 1), float(valid_mask[first_pos:last_pos + 1].sum() / int(last_pos - first_pos + 1))
        first_valid_date, last_valid_date = date_series.iloc[first_pos], date_series.iloc[last_pos]
    else:
        active_observations, active_non_missing_ratio, first_valid_date, last_valid_date = 0, 0.0, pd.NaT, pd.NaT

    passes = non_missing_ratio >= min_non_missing_ratio or (uses_inception_aware_credit_coverage(row_meta) and non_missing >= 252 and active_non_missing_ratio >= min_non_missing_ratio)
    return {
        "original_column": col_name, "bucket": row_meta["bucket"], "region": row_meta["region"], "name": row_meta["name"], "ticker": row_meta["ticker"], "field": row_meta["field"],
        "audit_start_date": audit_start_date, "audit_end_date": audit_end_date, "observations": total, "non_missing": non_missing, "missing": missing, "missing_pct": missing / total if total > 0 else 1.0,
        "non_missing_ratio": non_missing_ratio, "active_observations": active_observations, "active_non_missing_ratio": active_non_missing_ratio, "first_valid_date": first_valid_date, "last_valid_date": last_valid_date, "passes_coverage_check": passes,
    }

def audit_core_fsi_inputs(input_root: str | Path = DEFAULT_OUTPUT_ROOT, date_col: str = "Dates", min_non_missing_ratio: float = 0.7, start_date: str | pd.Timestamp | None = None, end_date: str | pd.Timestamp | None = None) -> pd.DataFrame:
    input_root, start_date, end_date = Path(input_root).expanduser(), parse_optional_date(start_date, "start_date"), parse_optional_date(end_date, "end_date")
    if start_date is not None and end_date is not None and start_date > end_date: raise ValueError(f"start_date must be on or before end_date: {start_date} > {end_date}")
    if not (data_path := input_root / CORE_FSI_OUTPUT_FILE.name).exists(): raise FileNotFoundError(f"Could not find core FSI inputs at {data_path}")
    if not (manifest_path := input_root / CORE_FSI_MANIFEST_FILE.name).exists(): raise FileNotFoundError(f"Could not find core FSI manifest at {manifest_path}")

    df, manifest = pd.read_parquet(data_path, engine="pyarrow"), pd.read_csv(manifest_path)
    if date_col not in df.columns: raise ValueError(f"Could not find date column: {date_col}")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df[df[date_col].notna()].sort_values(date_col).reset_index(drop=True)
    if start_date is not None: df = df[df[date_col] >= start_date]
    if end_date is not None: df = df[df[date_col] <= end_date]

    audit_start_date, audit_end_date, date_series = (df[date_col].min() if not df.empty else pd.NaT), (df[date_col].max() if not df.empty else pd.NaT), df[date_col]
    print("\nAuditing variables concurrently with Joblib...")

    tasks = [(row["original_column"], pd.to_numeric(df[row["original_column"]], errors="coerce"), row.to_dict()) for _, row in manifest.iterrows() if row["original_column"] in df.columns]
    audit_rows = Parallel(n_jobs=-1, backend="threading")(delayed(_audit_single_column)(col, series, date_series, row_meta, audit_start_date, audit_end_date, min_non_missing_ratio) for col, series, row_meta in tasks)
    
    audit = pd.DataFrame(audit_rows, columns=AUDIT_COLUMNS)
    if not audit.empty: audit = audit.sort_values(by=["bucket", "region", "passes_coverage_check", "non_missing_ratio"], ascending=[True, True, False, False])
    
    audit.to_csv(output_path := input_root / CORE_FSI_AUDIT_FILE.name, index=False)
    print(f"Saved audit file: {output_path}\nObserved date window: {audit_start_date.date() if pd.notna(audit_start_date) else 'none'} to {audit_end_date.date() if pd.notna(audit_end_date) else 'none'}\nTotal variables checked: {len(audit)}")
    print(f"Variables passing coverage check: {audit['passes_coverage_check'].sum() if not audit.empty else 0}\nVariables failing coverage check: {(~audit['passes_coverage_check']).sum() if not audit.empty else 0}")
    return audit

def create_selected_core_fsi_manifest(input_root: str | Path = DEFAULT_OUTPUT_ROOT, min_non_missing_ratio: float = 0.70) -> pd.DataFrame:
    input_root = Path(input_root).expanduser()
    if not (audit_path := input_root / CORE_FSI_AUDIT_FILE.name).exists(): raise FileNotFoundError(f"Missing audit file: {audit_path}. Run audit_core_fsi_inputs first.")
    
    audit = pd.read_csv(audit_path)
    if "active_non_missing_ratio" not in audit.columns: audit["active_non_missing_ratio"] = audit["non_missing_ratio"]
    
    selected = audit[((audit["non_missing_ratio"] >= min_non_missing_ratio) & ~audit["bucket"].eq("credit_default_swap")) | (audit.apply(is_genuine_cds_spread, axis=1) & (audit["non_missing"] >= 252) & (audit["active_non_missing_ratio"] >= min_non_missing_ratio)) | (audit["ticker"].apply(is_oas) & (audit["non_missing"] >= 252) & (audit["active_non_missing_ratio"] >= min_non_missing_ratio))].copy()
    selected.to_csv(output_path := input_root / SELECTED_CORE_FSI_MANIFEST_FILE.name, index=False)
    print(f"Saved selected manifest: {output_path}\nSelected variables: {len(selected)}")
    return selected

def plot_core_fsi_audit_coverage(input_root: str | Path = DEFAULT_OUTPUT_ROOT, output_image_path: str | Path = CORE_FSI_AUDIT_GRAPH_FILE, figsize: tuple[int, int] = (12, 8)) -> pd.DataFrame:
    input_root, output_image_path = Path(input_root).expanduser(), Path(output_image_path)
    if not (audit_path := input_root / CORE_FSI_AUDIT_FILE.name).exists(): raise FileNotFoundError(f"Missing audit file: {audit_path}. Run audit_core_fsi_inputs first.")
    
    audit = pd.read_csv(audit_path)
    if missing := ({"bucket", "passes_coverage_check"} - set(audit.columns)): raise ValueError(f"Audit file is missing required columns: {', '.join(sorted(missing))}")
    
    audit["coverage_status"] = audit["passes_coverage_check"].map({True: "Pass", False: "Fail"})
    count_table = audit.groupby(["bucket", "coverage_status"]).size().unstack(fill_value=0).reindex(columns=["Pass", "Fail"], fill_value=0)
    count_table = count_table.loc[(bucket_totals := count_table.sum(axis=1).sort_values(ascending=True)).index]
    
    output_image_path.parent.mkdir(parents=True, exist_ok=True)
    ax = count_table.plot(kind="barh", stacked=True, figsize=figsize, color=["#2ca02c", "#d62728"])
    ax.set(xlabel="Number of Variables", ylabel="Core FSI Bucket", title="Core FSI Audit Coverage by Bucket", xlim=(0, bucket_totals.max() * 1.08))
    ax.legend(title="Coverage Check", bbox_to_anchor=(1.02, 1), loc="upper left")
    [ax.text(total + 0.5, row_index, str(int(total)), va="center", fontsize=9) for row_index, total in enumerate(bucket_totals.loc[count_table.index])]
    
    plt.tight_layout()
    plt.savefig(output_image_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Generated PNG: {output_image_path.resolve()}")
    return count_table

def plot_core_fsi_variable_counts(input_root: str | Path = DEFAULT_OUTPUT_ROOT, output_image_path: str | Path | None = None, output_summary_path: str | Path | None = None, figsize: tuple[int, int] = (12, 8)) -> pd.DataFrame:
    input_root = Path(input_root).expanduser()
    inventory = pd.read_csv(audit_path) if (audit_path := input_root / CORE_FSI_AUDIT_FILE.name).exists() else (pd.read_csv(manifest_path) if (manifest_path := input_root / CORE_FSI_MANIFEST_FILE.name).exists() else (_ for _ in ()).throw(FileNotFoundError(f"Missing inventory source.")))
    if missing := ({"bucket", "region"} - set(inventory.columns)): raise ValueError(f"Inventory source is missing required columns: {', '.join(sorted(missing))}")
    
    count_table = inventory.groupby(["bucket", "region"]).size().unstack(fill_value=0)
    count_table = count_table.loc[(bucket_totals := count_table.sum(axis=1).sort_values(ascending=True)).index]
    
    output_summary_path, output_image_path = Path(output_summary_path or CORE_FSI_VARIABLE_COUNTS_FILE), Path(output_image_path or CORE_FSI_VARIABLE_GRAPH_FILE)
    output_summary_path.parent.mkdir(parents=True, exist_ok=True)
    output_image_path.parent.mkdir(parents=True, exist_ok=True)
    count_table.to_csv(output_summary_path)

    ax = count_table.plot(kind="barh", stacked=True, figsize=figsize)
    ax.set(xlabel="Number of Variables", ylabel="Core FSI Bucket", title="Core Funding Stress Index Variables by Bucket and Region")
    ax.legend(title="Region", bbox_to_anchor=(1.02, 1), loc="upper left")
    [ax.text(total + 0.5, row_index, str(int(total)), va="center", fontsize=9) for row_index, total in enumerate(bucket_totals.loc[count_table.index])]
    
    plt.tight_layout()
    plt.savefig(output_image_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved variable count summary: {output_summary_path}\nGenerated PNG: {output_image_path.resolve()}")
    return count_table

if __name__ == "__main__":
    if not CORE_FSI_OUTPUT_FILE.exists() or not CORE_FSI_MANIFEST_FILE.exists(): create_core_fsi_inputs(input_path=DEFAULT_INPUT_FILE, output_root=DEFAULT_OUTPUT_ROOT)
    audit_core_fsi_inputs(input_root=DEFAULT_OUTPUT_ROOT, min_non_missing_ratio=0.70)
    create_selected_core_fsi_manifest(input_root=DEFAULT_OUTPUT_ROOT, min_non_missing_ratio=0.70)
    plot_core_fsi_audit_coverage(input_root=DEFAULT_OUTPUT_ROOT)
    plot_core_fsi_variable_counts(input_root=DEFAULT_OUTPUT_ROOT)