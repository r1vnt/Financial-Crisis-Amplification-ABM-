from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "01_data" / "funding_stress_index_inputs"
WINDOW_CONFIG = Path(__file__).with_name("empirical_calibration_windows.json")
OUTPUT_ROOT = DATA_ROOT / "empirical_calibration" / "external_balance_sheet"
Z1_RELEASE_URL = "https://www.federalreserve.gov/releases/z1/default.htm"
Z1_TABLE = "L.130 Security Brokers and Dealers"


@dataclass(frozen=True)
class Z1Series:
    code: str
    label: str
    target_name: str
    role: str
    include_by_default: bool
    abm_output_name: str


Z1_LEVEL_SERIES = (
    Z1Series("FL664090005", "total financial assets", "aggregate_asset_contraction", "Primary", True, "aggregate_assets"),
    Z1Series("FL664190005", "total liabilities", "liability_contraction", "Validation", False, "aggregate_liabilities"),
    Z1Series("FL662151003", "security repurchase agreements, liability", "z1_repo_liability_contraction", "Validation", False, "secured_financing"),
    Z1Series("FL664123005", "loans, liability", "loan_liability_contraction", "Validation", False, "loan_liabilities"),
    Z1Series("FL663181105", "equity and investment fund shares, liability", "equity_depletion", "Primary", True, "aggregate_equity"),
)


def windows() -> dict:
    return json.loads(WINDOW_CONFIG.read_text(encoding="utf-8"))["windows"]


def _date_column(columns: list[str]) -> str | None:
    aliases = {"date", "dates", "quarter", "time_period", "period", "observation_date"}
    for column in columns:
        if column.lower().strip().replace(" ", "_") in aliases:
            return column
    return None


def read_quarterly(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    date_col = _date_column(list(df.columns))
    if date_col is None:
        raise ValueError("Z.1 input needs a quarterly date column.")
    df = df.rename(columns={date_col: "Dates"})
    raw_dates = df["Dates"].astype(str).str.strip()
    quarter_dates = raw_dates.str.extract(r"^(?P<year>\d{4})[:\-\s]?Q(?P<quarter>[1-4])$", expand=True)
    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    quarter_mask = quarter_dates["year"].notna()
    if quarter_mask.any():
        periods = pd.PeriodIndex(
            quarter_dates.loc[quarter_mask, "year"] + "Q" + quarter_dates.loc[quarter_mask, "quarter"],
            freq="Q",
        )
        parsed.loc[quarter_mask] = periods.to_timestamp(how="end").normalize()
    if (~quarter_mask).any():
        parsed.loc[~quarter_mask] = pd.to_datetime(raw_dates.loc[~quarter_mask], errors="coerce")
    df["Dates"] = parsed
    return df.dropna(subset=["Dates"]).sort_values("Dates")


def find_code_column(df: pd.DataFrame, code: str) -> str | None:
    exact = [column for column in df.columns if column == code]
    if exact:
        return exact[0]
    contains = [column for column in df.columns if code.lower() in column.lower()]
    return contains[0] if len(contains) == 1 else None


def sha256_file(path: Path | None) -> str:
    if path is None or not path.exists():
        return "not_provided"
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pre_to_min_contraction(series: pd.Series) -> float:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < 2:
        return np.nan
    base = float(clean.iloc[0])
    if base == 0.0:
        return np.nan
    return float(clean.min() / base - 1.0)


def pre_to_min_depletion(series: pd.Series) -> float:
    contraction = pre_to_min_contraction(series)
    return -contraction if np.isfinite(contraction) else np.nan


def leverage_contraction(asset_series: pd.Series, equity_series: pd.Series) -> float:
    assets = pd.to_numeric(asset_series, errors="coerce")
    equity = pd.to_numeric(equity_series, errors="coerce")
    lev = (assets / equity.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).dropna()
    if len(lev) < 2:
        return np.nan
    base = float(lev.iloc[0])
    if base == 0.0:
        return np.nan
    return float(lev.min() / base - 1.0)


def empirical_scale(series: pd.Series, value: float) -> tuple[float, str]:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) >= 8:
        changes = clean.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        iqr = float(changes.quantile(0.75) - changes.quantile(0.25)) if len(changes) >= 4 else np.nan
        if np.isfinite(iqr) and iqr > 0:
            return max(iqr, 1e-4), "historical_quarterly_iqr"
    return max(abs(value) * 0.25, 1e-4) if np.isfinite(value) else np.nan, "explicit_empirical_tolerance_pending"


def row(
    *,
    target_name: str,
    value: float,
    code: str,
    label: str,
    included: bool,
    reason: str,
    role: str,
    abm_output_name: str,
    scale_series: pd.Series | None = None,
    requested_in_loss: bool | None = None,
) -> dict:
    scale, method = empirical_scale(scale_series if scale_series is not None else pd.Series(dtype=float), value)
    return {
        "target_name": target_name,
        "target_block": "balance_sheet_funding",
        "observed_value": value,
        "lower_bound": value - scale if np.isfinite(value) and np.isfinite(scale) else np.nan,
        "upper_bound": value + scale if np.isfinite(value) and np.isfinite(scale) else np.nan,
        "normalisation_scale": scale,
        "normalisation_method": method,
        "source_file": "external_balance_sheet_raw.csv",
        "source_column": code,
        "data_source": "Federal Reserve Financial Accounts Z.1",
        "frequency": "quarterly",
        "calibration_window": "quarterly_pre_crisis_to_recovery_minimum",
        "abm_output_name": abm_output_name,
        "used_in_fsi": False,
        "used_as_cuda_input": False,
        "derived_from_cpu_abm": False,
        "derived_from_cuda_abm": False,
        "external_observation": bool(np.isfinite(value)),
        "provisional_proxy": False,
        "included_in_loss": bool(included and np.isfinite(value) and np.isfinite(scale) and scale > 0.0),
        "requested_in_loss": bool(included if requested_in_loss is None else requested_in_loss),
        "exclusion_reason": reason,
        "role": role,
        "source_identifier": code,
        "source_description": label,
        "calculation": "L.130 level series, pre-crisis quarterly level to crisis/recovery minimum",
        "notes": "Use L.130 level amounts outstanding, not F.130 transaction flows. Compare to quarterly/crisis-window ABM aggregates only.",
    }


def frequency_audit(df: pd.DataFrame, selected: dict[str, str | None]) -> pd.DataFrame:
    rows = []
    for target_name, column in selected.items():
        if column is None:
            rows.append({"target_name": target_name, "source_column": "", "status": "not_selected"})
            continue
        if column not in df.columns:
            rows.append({
                "target_name": target_name,
                "source_column": column,
                "status": "derived_series_or_missing_raw_column",
            })
            continue
        series = pd.to_numeric(df[column], errors="coerce")
        dates = df.loc[series.notna(), "Dates"]
        gaps = dates.diff().dt.days.dropna()
        rows.append({
            "target_name": target_name,
            "source_column": column,
            "first_date": dates.min().date().isoformat() if not dates.empty else "",
            "last_date": dates.max().date().isoformat() if not dates.empty else "",
            "observations": int(series.notna().sum()),
            "median_day_gap": float(gaps.median()) if not gaps.empty else np.nan,
            "max_day_gap": float(gaps.max()) if not gaps.empty else np.nan,
            "status": "quarterly_or_near_quarterly" if not gaps.empty and 80 <= gaps.median() <= 100 else "frequency_review_needed",
        })
    return pd.DataFrame(rows)


def build_targets(
    input_file: Path | None,
    output_root: Path = OUTPUT_ROOT,
    release_vintage: str = "latest_revised",
    source_archive: Path | None = None,
) -> dict[str, str]:
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    selected: dict[str, str | None] = {}
    if input_file is not None and input_file.exists():
        shutil.copy2(input_file, output_root / "external_balance_sheet_raw.csv")
        if source_archive is not None and source_archive.exists():
            shutil.copy2(source_archive, output_root / source_archive.name)
        df = read_quarterly(input_file)
        w = windows()
        start = pd.Timestamp(w["pre_crisis_baseline"]["start"])
        end = pd.Timestamp(w["recovery"]["end"])
        window = df.loc[df["Dates"].between(start, end)].copy()
        columns = {series.code: find_code_column(window, series.code) for series in Z1_LEVEL_SERIES}
        selected.update({series.target_name: columns[series.code] for series in Z1_LEVEL_SERIES})
        for series in Z1_LEVEL_SERIES:
            column = columns[series.code]
            if column is None:
                rows.append(row(
                    target_name=series.target_name, value=np.nan, code=series.code, label=series.label,
                    included=False, reason="z1_code_column_not_found", role=series.role, abm_output_name=series.abm_output_name,
                    requested_in_loss=series.include_by_default,
                ))
                continue
            value = pre_to_min_depletion(window[column]) if series.target_name == "equity_depletion" else pre_to_min_contraction(window[column])
            rows.append(row(
                target_name=series.target_name, value=value, code=series.code, label=series.label,
                included=series.include_by_default, reason="" if series.include_by_default else "validation_or_robustness_target",
                role=series.role, abm_output_name=series.abm_output_name, scale_series=window[column],
                requested_in_loss=series.include_by_default,
            ))
        asset_col = columns["FL664090005"]
        equity_col = columns["FL663181105"]
        lev_value = leverage_contraction(window[asset_col], window[equity_col]) if asset_col and equity_col else np.nan
        lev_series = (pd.to_numeric(window[asset_col], errors="coerce") / pd.to_numeric(window[equity_col], errors="coerce").replace(0.0, np.nan)) if asset_col and equity_col else pd.Series(dtype=float)
        rows.append(row(
            target_name="leverage_contraction",
            value=lev_value,
            code="FL664090005/FL663181105",
            label="total financial assets divided by equity and investment fund shares liability",
            included=True,
            reason="" if np.isfinite(lev_value) else "required_z1_code_column_not_found",
            role="Primary",
            abm_output_name="aggregate_leverage",
            scale_series=lev_series,
            requested_in_loss=True,
        ))
        audit = frequency_audit(window, selected | {"leverage_contraction": "FL664090005/FL663181105" if asset_col and equity_col else None})
        status = "loaded"
    else:
        for series in Z1_LEVEL_SERIES:
            rows.append(row(
                target_name=series.target_name, value=np.nan, code=series.code, label=series.label,
                included=False, reason="missing_external_input_file", role=series.role, abm_output_name=series.abm_output_name,
                requested_in_loss=series.include_by_default,
            ))
        rows.append(row(
            target_name="leverage_contraction", value=np.nan, code="FL664090005/FL663181105",
            label="total financial assets divided by equity and investment fund shares liability",
            included=False, reason="missing_external_input_file", role="Primary", abm_output_name="aggregate_leverage",
            requested_in_loss=True,
        ))
        audit = frequency_audit(pd.DataFrame(columns=["Dates"]), {series.target_name: None for series in Z1_LEVEL_SERIES} | {"leverage_contraction": None})
        status = "missing_input_file"

    targets = pd.DataFrame(rows)
    target_path = output_root / "external_balance_sheet_targets.csv"
    audit_path = output_root / "external_balance_sheet_target_audit.csv"
    frequency_path = output_root / "external_balance_sheet_frequency_audit.csv"
    manifest_path = output_root / "external_balance_sheet_manifest.json"
    targets.to_csv(target_path, index=False)
    targets.to_csv(audit_path, index=False)
    audit.to_csv(frequency_path, index=False)
    manifest = {
        "source": "Federal Reserve Financial Accounts Z.1",
        "official_page": Z1_RELEASE_URL,
        "table": Z1_TABLE,
        "release_vintage": release_vintage,
        "status": status,
        "input_file": str(input_file) if input_file else "",
        "source_archive": str(source_archive) if source_archive else "",
        "source_archive_hash": sha256_file(source_archive),
        "series_rule": "Use L.130 level series, not F.130 transaction-flow series.",
        "frequency_rule": "Quarterly targets must be compared with quarterly/crisis-window ABM aggregates, not interpolated to daily observations.",
        "leverage_definition": "total financial assets divided by equity and investment fund shares liability; compare to ABM total assets divided by total equity.",
        "double_counting_rule": "Z.1 repo liabilities are validation/robustness by default when NY Fed secured financing is included.",
        "codes": {series.code: series.label for series in Z1_LEVEL_SERIES},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "targets": str(target_path),
        "audit": str(audit_path),
        "frequency_audit": str(frequency_path),
        "manifest": str(manifest_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build external Z.1 L.130 balance-sheet targets.")
    parser.add_argument("--input-file", type=Path)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--release-vintage", default="latest_revised")
    parser.add_argument("--source-archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(build_targets(args.input_file, args.output_root, args.release_vintage, args.source_archive), indent=2))


if __name__ == "__main__":
    main()
