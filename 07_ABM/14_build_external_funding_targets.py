from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "01_data" / "funding_stress_index_inputs"
WINDOW_CONFIG = Path(__file__).with_name("empirical_calibration_windows.json")
OUTPUT_ROOT = DATA_ROOT / "empirical_calibration" / "external_funding"

NYFED_PRIMARY_DEALER_URL = "https://www.newyorkfed.org/markets/counterparties/primary-dealers-statistics"
OFR_NYPD_URL = "https://www.financialresearch.gov/short-term-funding-monitor/datasets/nypd/"
XLSX_NS = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
SUPPLIED_SECURITIES_OUT_TOTAL = "supplied_primary_dealer_securities_out_total"


@dataclass(frozen=True)
class FundingSpec:
    target_name: str
    role: str
    include_by_default: bool
    required_any: tuple[str, ...]
    required_all: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = ()
    calculation: str = "pre_crisis_weekly_median_to_crisis_minimum"
    abm_output_name: str = ""


FUNDING_SPECS = (
    FundingSpec(
        "secured_financing_contraction",
        "Primary",
        True,
        required_any=("repo", "repurchase", "secured financing", "securities borrowed", "collateralized loan", "collateralised loan"),
        required_all=("financing",),
        forbidden=("reverse repo", "resale", "securities lent", "financing supplied", "asset"),
        abm_output_name="secured_financing",
    ),
    FundingSpec(
        "short_term_funding_contraction",
        "Primary",
        True,
        required_any=("total financing", "total dealer financing", "total primary dealer financing"),
        forbidden=("reverse", "supplied"),
        abm_output_name="short_term_funding",
    ),
    FundingSpec(
        "dealer_net_financing_change",
        "Validation",
        False,
        required_any=("net financing",),
        forbidden=(),
        calculation="crisis_end_minus_pre_crisis_weekly_median",
        abm_output_name="net_financing",
    ),
    FundingSpec(
        "settlement_fails_increase",
        "Validation",
        False,
        required_any=("fail", "fails"),
        forbidden=(),
        calculation="crisis_max_minus_pre_crisis_weekly_median",
        abm_output_name="settlement_fails",
    ),
)


def windows() -> dict:
    return json.loads(WINDOW_CONFIG.read_text(encoding="utf-8"))["windows"]


def _date_column(columns: list[str]) -> str | None:
    aliases = {"date", "dates", "asofdate", "as_of_date", "time_period", "week", "week_ending", "report_date"}
    for column in columns:
        if column.lower().strip().replace(" ", "_") in aliases:
            return column
    return None


def _xlsx_cell_text(cell: ET.Element) -> str:
    value = cell.find("a:v", XLSX_NS)
    if value is not None:
        return value.text or ""
    return "".join(t.text or "" for t in cell.findall(".//a:t", XLSX_NS))


def read_xlsx_long(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        rows = []
        for row in root.findall(".//a:sheetData/a:row", XLSX_NS):
            values = [_xlsx_cell_text(cell) for cell in row.findall("a:c", XLSX_NS)]
            if values:
                rows.append(values)
    if not rows:
        raise ValueError(f"No rows found in {path}")
    header = [str(item).strip() for item in rows[0]]
    frame = pd.DataFrame(rows[1:], columns=header)
    rename = {}
    for column in frame.columns:
        normalised = column.lower().strip().replace(" ", "_")
        if normalised in {"as_of_date", "date", "dates"}:
            rename[column] = "Dates"
        elif normalised in {"time_series", "series", "series_id"}:
            rename[column] = "series_id"
        elif "value" in normalised:
            rename[column] = "value"
    frame = frame.rename(columns=rename)
    required = {"Dates", "series_id", "value"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{path} must contain As Of Date, Time Series and Value columns.")
    frame["Dates"] = pd.to_datetime(frame["Dates"], errors="coerce")
    frame["series_id"] = frame["series_id"].astype(str)
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame["source_file"] = path.name
    return frame.dropna(subset=["Dates", "value"]).sort_values(["Dates", "series_id"])


def describe_supplied_series(series_id: str, source_file: str) -> str:
    families = {
        "PDFSOUST": "Financing, US Government securities out",
        "PDFSOFA": "Financing, federal agency securities out",
        "PDFSOMB": "Financing, mortgage-backed securities out",
        "PDFSOC": "Financing, corporate securities out",
    }
    suffixes = {
        "OC": "overnight and continuing component",
        "TA": "term-agreement component",
    }
    family = next((label for prefix, label in families.items() if series_id.startswith(prefix)), source_file)
    suffix = next((label for suffix, label in suffixes.items() if series_id.endswith(suffix)), "component")
    return f"{family}, {suffix}"


def read_observation_files(paths: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(paths) == 1 and paths[0].suffix.lower() == ".csv":
        observations = read_observations(paths[0])
        definitions = pd.DataFrame({
            "identifier": [column for column in observations.columns if column != "Dates"],
            "description": [column for column in observations.columns if column != "Dates"],
            "segment": ["csv_input"] * (len(observations.columns) - 1),
        })
        return observations, definitions
    long_frames = []
    for path in paths:
        if path.suffix.lower() != ".xlsx":
            raise ValueError(f"Only CSV single-file or XLSX multi-file funding inputs are supported: {path}")
        long_frames.append(read_xlsx_long(path))
    long = pd.concat(long_frames, ignore_index=True)
    wide = (
        long.pivot_table(index="Dates", columns="series_id", values="value", aggfunc="last")
        .sort_index()
        .reset_index()
    )
    component_columns = [column for column in wide.columns if column != "Dates"]
    wide[SUPPLIED_SECURITIES_OUT_TOTAL] = wide[component_columns].sum(axis=1, min_count=1)
    definitions = (
        long[["series_id", "source_file"]]
        .drop_duplicates()
        .assign(
            identifier=lambda df: df["series_id"],
            description=lambda df: [describe_supplied_series(sid, src) for sid, src in zip(df["series_id"], df["source_file"])],
            segment="2001_2013_series_break_export",
        )[["identifier", "description", "segment"]]
    )
    definitions = pd.concat([
        definitions,
        pd.DataFrame([{
            "identifier": SUPPLIED_SECURITIES_OUT_TOTAL,
            "description": "Sum of supplied Primary Dealer financing securities-out components: " + ", ".join(component_columns),
            "segment": "constructed_from_supplied_series_break_exports",
        }]),
    ], ignore_index=True)
    return wide, definitions


def read_observations(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    date_col = _date_column(list(df.columns))
    if date_col is None:
        raise ValueError("External funding observations need a date/report-date column.")
    df = df.rename(columns={date_col: "Dates"})
    df["Dates"] = pd.to_datetime(df["Dates"], errors="coerce")
    return df.dropna(subset=["Dates"]).sort_values("Dates")


def read_definitions(path: Path | None) -> pd.DataFrame:
    if path is None or not path.exists():
        return pd.DataFrame(columns=["identifier", "description", "segment"])
    df = pd.read_csv(path)
    lower = {c.lower().strip(): c for c in df.columns}
    identifier = lower.get("identifier") or lower.get("series_id") or lower.get("id") or lower.get("mnemonic")
    description = lower.get("description") or lower.get("series_description") or lower.get("name") or lower.get("label")
    segment = lower.get("segment") or lower.get("reporting_period") or lower.get("period") or lower.get("vintage")
    if identifier is None or description is None:
        raise ValueError("Funding definitions file must contain identifier/series_id and description/name columns.")
    out = pd.DataFrame({
        "identifier": df[identifier].astype(str),
        "description": df[description].astype(str),
        "segment": df[segment].astype(str) if segment else "",
    })
    return out


def _candidate_metadata(observations: pd.DataFrame, definitions: pd.DataFrame) -> pd.DataFrame:
    columns = [c for c in observations.columns if c != "Dates"]
    rows = []
    definition_by_id = {
        str(row.identifier): row
        for row in definitions.itertuples(index=False)
    }
    for column in columns:
        definition = definition_by_id.get(str(column))
        description = str(definition.description) if definition is not None else str(column)
        segment = str(definition.segment) if definition is not None else _segment_from_column(column)
        rows.append({
            "column": column,
            "identifier": str(column),
            "description": description,
            "segment": segment,
            "has_definition": definition is not None,
        })
    return pd.DataFrame(rows)


def _segment_from_column(column: str) -> str:
    text = column.lower()
    for token in ("1998", "2001", "2004", "2010", "2013", "2016", "2022"):
        if token in text:
            return f"contains_{token}"
    return "unclassified"


def _matches(spec: FundingSpec, description: str) -> bool:
    text = description.lower()
    return (
        any(term in text for term in spec.required_any)
        and all(term in text for term in spec.required_all)
        and not any(term in text for term in spec.forbidden)
    )


def select_series(observations: pd.DataFrame, definitions: pd.DataFrame, spec: FundingSpec) -> tuple[str | None, dict]:
    metadata = _candidate_metadata(observations, definitions)
    if spec.target_name == "secured_financing_contraction" and SUPPLIED_SECURITIES_OUT_TOTAL in observations.columns:
        row = metadata.loc[metadata["column"].eq(SUPPLIED_SECURITIES_OUT_TOTAL)].iloc[0]
        return SUPPLIED_SECURITIES_OUT_TOTAL, {
            "target_name": spec.target_name,
            "match_count": 1,
            "matched_identifiers": [SUPPLIED_SECURITIES_OUT_TOTAL],
            "matched_descriptions": [str(row["description"])],
            "status": "constructed_supplied_securities_out_total",
        }
    matched = metadata.loc[metadata["description"].map(lambda text: _matches(spec, str(text)))].copy()
    if matched.empty:
        matched = metadata.loc[metadata["column"].map(lambda text: _matches(spec, str(text)))].copy()
    info = {
        "target_name": spec.target_name,
        "match_count": int(len(matched)),
        "matched_identifiers": matched["identifier"].tolist(),
        "matched_descriptions": matched["description"].tolist(),
        "status": "no_matching_series",
    }
    if len(matched) == 1:
        info["status"] = "single_match"
        return str(matched.iloc[0]["column"]), info
    if len(matched) > 1:
        info["status"] = "ambiguous_multiple_matches"
    return None, info


def _pre_and_crisis_windows(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    w = windows()
    baseline = w["pre_crisis_baseline"]
    crisis = w["acute_crisis"]
    pre = df.loc[df["Dates"].between(pd.Timestamp(baseline["start"]), pd.Timestamp(baseline["end"]))]
    acute = df.loc[df["Dates"].between(pd.Timestamp(crisis["start"]), pd.Timestamp(crisis["end"]))]
    return pre, acute


def contraction_from_pre_median_to_crisis_minimum(pre: pd.Series, crisis: pd.Series) -> float:
    pre_clean = pd.to_numeric(pre, errors="coerce").dropna()
    crisis_clean = pd.to_numeric(crisis, errors="coerce").dropna()
    if pre_clean.empty or crisis_clean.empty:
        return np.nan
    base = float(pre_clean.median())
    if base == 0.0:
        return np.nan
    return float(crisis_clean.min() / base - 1.0)


def level_change(pre: pd.Series, crisis: pd.Series, *, use_max: bool) -> float:
    pre_clean = pd.to_numeric(pre, errors="coerce").dropna()
    crisis_clean = pd.to_numeric(crisis, errors="coerce").dropna()
    if pre_clean.empty or crisis_clean.empty:
        return np.nan
    base = float(pre_clean.median())
    extreme = float(crisis_clean.max() if use_max else crisis_clean.iloc[-1])
    return extreme - base


def scale_from_weekly_history(series: pd.Series, value: float) -> tuple[float, str]:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) >= 8:
        changes = clean.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        if len(changes) >= 4:
            iqr = float(changes.quantile(0.75) - changes.quantile(0.25))
            if np.isfinite(iqr) and iqr > 0:
                return max(iqr, 1e-4), "historical_weekly_iqr"
    return max(abs(value) * 0.25, 1e-4) if np.isfinite(value) else np.nan, "explicit_empirical_tolerance_pending"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_row(spec: FundingSpec, value: float, column: str | None, match_info: dict, included: bool, reason: str) -> dict:
    scale, method = scale_from_weekly_history(pd.Series(dtype=float), value)
    if column and np.isfinite(value):
        method = "historical_weekly_iqr_or_explicit_tolerance"
    return {
        "target_name": spec.target_name,
        "target_block": "balance_sheet_funding",
        "observed_value": value,
        "lower_bound": value - scale if np.isfinite(value) and np.isfinite(scale) else np.nan,
        "upper_bound": value + scale if np.isfinite(value) and np.isfinite(scale) else np.nan,
        "normalisation_scale": scale,
        "normalisation_method": method,
        "source_file": "external_funding_raw.csv",
        "source_column": column or "",
        "data_source": "New York Fed Primary Dealer Statistics",
        "frequency": "weekly",
        "calibration_window": "pre_crisis_baseline_to_acute_crisis",
        "abm_output_name": spec.abm_output_name or spec.target_name,
        "used_in_fsi": False,
        "used_as_cuda_input": False,
        "derived_from_cpu_abm": False,
        "derived_from_cuda_abm": False,
        "external_observation": bool(column),
        "provisional_proxy": False,
        "included_in_loss": bool(included and np.isfinite(value) and np.isfinite(scale) and scale > 0.0),
        "requested_in_loss": bool(spec.include_by_default),
        "exclusion_reason": reason,
        "role": spec.role,
        "source_identifier": column or "",
        "source_description": "; ".join(match_info.get("matched_descriptions", [])),
        "calculation": spec.calculation,
        "notes": "Direction must be dealer funding received; ambiguous/multiple matches are excluded pending manual selection.",
    }


def continuity_audit(observations: pd.DataFrame, definitions: pd.DataFrame, selected_columns: dict[str, str | None]) -> pd.DataFrame:
    metadata = _candidate_metadata(observations, definitions)
    rows = []
    for target_name, column in selected_columns.items():
        if column is None:
            rows.append({"target_name": target_name, "source_column": "", "segment": "", "status": "not_selected"})
            continue
        series = pd.to_numeric(observations[column], errors="coerce")
        dates = observations.loc[series.notna(), "Dates"]
        segment = metadata.loc[metadata["column"].eq(column), "segment"].iloc[0] if column in metadata["column"].tolist() else ""
        gaps = dates.diff().dt.days.dropna()
        rows.append({
            "target_name": target_name,
            "source_column": column,
            "segment": segment,
            "first_date": dates.min().date().isoformat() if not dates.empty else "",
            "last_date": dates.max().date().isoformat() if not dates.empty else "",
            "observations": int(series.notna().sum()),
            "median_day_gap": float(gaps.median()) if not gaps.empty else np.nan,
            "max_day_gap": float(gaps.max()) if not gaps.empty else np.nan,
            "status": "weekly_or_near_weekly" if not gaps.empty and gaps.median() <= 10 else "frequency_or_continuity_review_needed",
        })
    return pd.DataFrame(rows)


def build_targets(
    input_file: Path | None,
    definitions_file: Path | None = None,
    output_root: Path = OUTPUT_ROOT,
    input_files: list[Path] | None = None,
) -> dict[str, str]:
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    selected: dict[str, str | None] = {}
    selection_rows = []
    source_files = input_files or ([input_file] if input_file is not None else [])
    source_files = [path for path in source_files if path is not None]
    if source_files and all(path.exists() for path in source_files):
        for path in source_files:
            shutil.copy2(path, output_root / path.name)
        if definitions_file is not None and definitions_file.exists():
            shutil.copy2(definitions_file, output_root / "external_funding_definitions_raw.csv")
        if definitions_file is not None and definitions_file.exists():
            observations, inferred_definitions = read_observation_files(source_files)
            supplied_definitions = read_definitions(definitions_file)
            definitions = pd.concat([inferred_definitions, supplied_definitions], ignore_index=True).drop_duplicates("identifier", keep="last")
        else:
            observations, definitions = read_observation_files(source_files)
        raw_long_path = output_root / "external_funding_raw_long.csv"
        if any(path.suffix.lower() == ".xlsx" for path in source_files):
            long_frames = [read_xlsx_long(path) for path in source_files]
            pd.concat(long_frames, ignore_index=True).to_csv(raw_long_path, index=False)
        observations.to_csv(output_root / "external_funding_raw.csv", index=False)
        pre, crisis = _pre_and_crisis_windows(observations)
        for spec in FUNDING_SPECS:
            column, match_info = select_series(observations, definitions, spec)
            selected[spec.target_name] = column
            selection_rows.append(match_info)
            if column is None:
                rows.append(make_row(spec, np.nan, None, match_info, False, match_info["status"]))
                continue
            if spec.target_name == "settlement_fails_increase":
                value = level_change(pre[column], crisis[column], use_max=True)
            elif spec.target_name == "dealer_net_financing_change":
                value = level_change(pre[column], crisis[column], use_max=False)
            else:
                value = contraction_from_pre_median_to_crisis_minimum(pre[column], crisis[column])
            scale, method = scale_from_weekly_history(observations[column], value)
            row = make_row(spec, value, column, match_info, spec.include_by_default, "")
            row["normalisation_scale"] = scale
            row["normalisation_method"] = method
            row["lower_bound"] = value - scale if np.isfinite(value) and np.isfinite(scale) else np.nan
            row["upper_bound"] = value + scale if np.isfinite(value) and np.isfinite(scale) else np.nan
            row["included_in_loss"] = bool(spec.include_by_default and np.isfinite(value) and np.isfinite(scale) and scale > 0.0)
            rows.append(row)
        continuity = continuity_audit(observations, definitions, selected)
        status = "loaded"
    else:
        definitions = pd.DataFrame(columns=["identifier", "description", "segment"])
        for spec in FUNDING_SPECS:
            rows.append(make_row(spec, np.nan, None, {"status": "missing_external_input_file"}, False, "missing_external_input_file"))
        continuity = continuity_audit(pd.DataFrame(columns=["Dates"]), pd.DataFrame(), {spec.target_name: None for spec in FUNDING_SPECS})
        status = "missing_input_file"

    targets = pd.DataFrame(rows)
    target_path = output_root / "external_funding_targets.csv"
    audit_path = output_root / "external_funding_target_audit.csv"
    continuity_path = output_root / "external_funding_continuity_audit.csv"
    selection_path = output_root / "external_funding_series_selection_audit.csv"
    manifest_path = output_root / "external_funding_manifest.json"
    targets.to_csv(target_path, index=False)
    targets.to_csv(audit_path, index=False)
    continuity.to_csv(continuity_path, index=False)
    pd.DataFrame(selection_rows).to_csv(selection_path, index=False)
    definitions.to_csv(output_root / "external_funding_definitions.csv", index=False)
    manifest = {
        "source": "New York Fed Primary Dealer Statistics",
        "official_page": NYFED_PRIMARY_DEALER_URL,
        "ofr_dataset_page": OFR_NYPD_URL,
        "status": status,
        "input_file": str(input_file) if input_file else "",
        "input_files": [str(path) for path in source_files],
        "input_file_hashes": {str(path): sha256_file(path) for path in source_files if path.exists()},
        "definitions_file": str(definitions_file) if definitions_file else "",
        "frequency": "weekly",
        "direction_rule": "Selected financing series must represent dealer funding received, not reverse repo or financing supplied.",
        "harmonisation_rule": "Do not automatically sum economically different series across reporting breaks.",
        "double_counting_rule": "NY Fed secured financing is primary; related Z.1 repo liabilities should be validation/robustness unless explicitly reweighted.",
        "constructed_series": {
            SUPPLIED_SECURITIES_OUT_TOTAL: "Sum of all supplied securities-out component series. Component identifiers are preserved in external_funding_definitions.csv and external_funding_raw_long.csv."
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "targets": str(target_path),
        "audit": str(audit_path),
        "continuity_audit": str(continuity_path),
        "selection_audit": str(selection_path),
        "manifest": str(manifest_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build external Primary Dealer funding targets.")
    parser.add_argument("--input-file", type=Path)
    parser.add_argument("--input-files", nargs="*", type=Path)
    parser.add_argument("--definitions-file", type=Path)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    print(json.dumps(build_targets(args.input_file, args.definitions_file, args.output_root, args.input_files), indent=2))


if __name__ == "__main__":
    main()
