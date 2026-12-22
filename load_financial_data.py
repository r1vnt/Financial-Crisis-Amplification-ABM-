from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent # directory of the current script
OUTPUT_DIR = PROJECT_DIR / "01_data" # directory for output files
OUTPUT_FILE = OUTPUT_DIR / "financial_data.csv" # output csv file for financial data


SOURCE_FILES = {"Bank_Indexes.xlsx": "bank_equity_stress", "Bond_-_Credit_EETF_Dislocation_Variables.xlsx": "credit_etf_dislocation", "Broad_Indices.xlsx": "broad_market_controls","CDS.xlsx": "credit_default_swap","Collateral_Haircut_Repo_Pressure.xlsx": "repo_collateral_pressure",
    "Commodities.xlsx": "macro_market_controls",
    "Credit_Stress_Indicators.xlsx": "credit_stress",
    "Equities.xlsx": "equity_market_stress",
    "Financial_Sector_Equities.xlsx": "financial_equity_stress",
    "Funding_-_Market_Stress.xlsx": "funding_market_stress",
    "Funding_Interbank.xlsx": "interbank_funding_stress",
    "Individual_Bank_Equities_Static.xlsx": "bank_level_equity_stress",
    "Individual_Bank_Fundamental.xlsx": "bank_level_fundamentals",
    "Liquidity_Proxies.xlsx": "market_liquidity",
    "Macro_Property.xlsx": "property_macro_controls",
    "Real_Estate_and_Collateral_Sensitive_Assets.xlsx": "collateral_sensitive_assets",
    "Safe-Asset_Demand_and_Flight-To_Quality.xlsx": "safe_asset_demand",
    "Volatility.xlsx": "volatility_stress",
    "Yield.xlsx": "yield_curve_credit",
}


US_TICKER_MARKERS = (
    " US ",
    "USGG",
    "SOFR",
    "FEDL",
    "USB",
    "TGCR",
    "OBFR",
    "GCF",
    "NYR",
    "BKX",
    "SPX",
    "RTY",
    "VIX",
    "MOVE",
    "CDX",
    "HYG",
    "JNK",
    "LQD",
    "VNQ",
    "IYR",
)

EUROPE_TICKER_MARKERS = (
    " SX",
    "SXX",
    "V2X",
    "ITRX",
    "GDBR",
    "GUKG",
    "UKX",
    " UK ",
    "EUR",
    "EUO",
    "LP01",
    "SNRFIN",
    "CTDEM",
)

US_TICKER_OVERRIDES = {
    "BCBAOAS INDEX",
    "BOFA CDS USD SR 5Y D14 CORP",
    "CINC CDS USD SR 5Y D14 CORP",
    "GCFRMBS INDEX",
    "GCFRTSY INDEX",
    "GS CDS USD SR 5Y D14 CORP",
    "H0A0 INDEX",
    "HPI LEVL INDEX",
    "JPMCC CDS USD SR 5Y D14 CORP",
    "LF98OAS INDEX",
    "LF98TRUU INDEX",
    "LG30TRUU INDEX",
    "LUACOAS INDEX",
    "LUACTRUU INDEX",
    "MS CDS USD SR 5Y D14 CORP",
    "NYRPROWT INDEX",
    "RMZ INDEX",
    "SLF FSI INDEX",
    "UREPGATS INDEX",
    "USBGRATE INDEX",
    "WELLFARGO CDS USD SR 5Y D14 CORP",
}

EUROPE_TICKER_OVERRIDES = {
    "CPHS15I INDEX",
    "ECSISSUK INDEX",
    "EUOAIGTO INDEX",
    "IVUKX30 INDEX",
    "LECPTREU INDEX",
    "LP01OAS INDEX",
    "MCX INDEX",
    "NMX INDEX",
    "SNRFIN CDSI GEN 5Y CORP",
}

GLOBAL_TICKER_OVERRIDES = {
    "BASPTDSP INDEX",
    "BCOMIN INDEX",
    "CVIX INDEX",
    "DXY CURNCY",
    "GVZ INDEX",
    "OVX INDEX",
    "SMOVEU1M INDEX",
    "SPGSCI INDEX",
    "XAG CURNCY",
    "XAU CURNCY",
    "XPT CURNCY",
}


def find_input_dir() -> Path:
    for directory in (
        PROJECT_DIR / "00_inputs" / "raw_data",
        PROJECT_DIR / "01_data" / "raw_data",
        PROJECT_DIR / "01_data",
        PROJECT_DIR / "data" / "raw_data",
        PROJECT_DIR / "data",
        PROJECT_DIR / "processed_data",
    ):
        if directory.exists() and any(directory.glob("*.xlsx")):
            return directory
    raise FileNotFoundError(
        "No .xlsx files found in 00_inputs/raw_data/, 01_data/raw_data/, "
        "01_data/, data/raw_data/, data/, or processed_data/."
    )


def clean_label(value: object) -> str:
    return str(value).strip() if not pd.isna(value) else ""


def forward_fill_header_row(row: pd.Series) -> pd.Series:
    filled_values = []
    last_value = np.nan
    for value in row:
        if not pd.isna(value):
            last_value = value
        filled_values.append(last_value)
    return pd.Series(filled_values, index=row.index, dtype="object")


def infer_region(ticker: str) -> str:
    ticker = str(ticker).upper().strip()
    padded = f" {ticker} "

    if ticker in US_TICKER_OVERRIDES:
        return "US"
    if ticker in EUROPE_TICKER_OVERRIDES:
        return "Europe"
    if ticker in GLOBAL_TICKER_OVERRIDES:
        return "Global"

    # direct prefix rules
    if ticker.startswith((
        "US0", "USO", "USF", "FED", "SOFR", "OBFR", "TGCR",
        "USGG", "CDX", "SPX", "NDX", "RTY", "BKX", "VIX",
        "MOVE", "VVIX", "NFCI"
    )):
        return "US"

    if ticker.startswith((
        "EUR", "GUKG", "UK", ".UK", "GDBR", "CTDEM", "GTDEM",
        "SONIO", "ITRX", "SX", "SXXP", "SX5E", "SX7E", "V2X"
    )):
        return "Europe"

    if ticker.startswith((
        "MXWO", "MXEF",
    )):
        return "Global"

    # bloomberg exchange / asset-class markers
    us_markers = (
        " US EQUITY ",
        " US CORP ",
        " US GOVT ",
        " US INDEX ",
    )

    europe_markers = (
        " LN EQUITY ",   # london
        " FP EQUITY ",   # france
        " GY EQUITY ",   # germany
        " SW EQUITY ",   # switzerland
        " SM EQUITY ",   # spain
        " IM EQUITY ",   # italy
        " NA EQUITY ",   # netherlands
        " EU EQUITY ",
        " EU CORP ",
        " EUR ",
        " EURO ",
    )

    if any(marker in padded for marker in us_markers):
        return "US"

    if any(marker in padded for marker in europe_markers):
        return "Europe"

    if " COMDTY " in padded or " GLOBAL " in padded or " WORLD " in padded:
        return "Global"

    return "Other"


def parse_excel_dates(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values, errors="coerce")
    numeric_dates = pd.to_numeric(values, errors="coerce")
    plausible_serials = pd.Series(
        np.where(numeric_dates.between(20_000, 60_000), numeric_dates, np.nan),
        index=values.index,
        dtype="float64",
    )

    serial_dates = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    serial_mask = plausible_serials.notna()
    serial_dates.loc[serial_mask] = pd.to_datetime(
        plausible_serials.loc[serial_mask],
        origin="1899-12-30",
        unit="D",
        errors="coerce",
    )
    return parsed.fillna(serial_dates)


def load_bloomberg_workbook(path: Path, funding_bucket: str, source_order: int) -> pd.DataFrame:
    raw = pd.read_excel(path, header=None, dtype=object)
    date_header_matches = raw.index[raw.iloc[:, 0].astype(str).str.strip().eq("Dates")]
    if date_header_matches.empty:
        raise ValueError(f"Could not find a 'Dates' header row in {path.name}")

    date_header_row = int(date_header_matches[0])
    field_code_row = raw.iloc[date_header_row]
    if date_header_row >= 5:
        asset_name_row = forward_fill_header_row(raw.iloc[date_header_row - 3])
        ticker_row = forward_fill_header_row(raw.iloc[date_header_row - 2])
    else:
        asset_name_source_row = raw.iloc[date_header_row - 2] if date_header_row >= 2 else raw.iloc[date_header_row - 1]
        asset_name_row = forward_fill_header_row(asset_name_source_row)
        ticker_row = forward_fill_header_row(raw.iloc[date_header_row - 1])

    values = raw.iloc[date_header_row + 1 :].copy()
    values = values.rename(columns={0: "date"})
    values["date"] = parse_excel_dates(values["date"])
    values = values.dropna(subset=["date"])

    frames = []
    for column in values.columns:
        if column == "date":
            continue

        ticker = clean_label(ticker_row[column])
        asset_name = clean_label(asset_name_row[column])
        field_code = clean_label(field_code_row[column])
        if not ticker or not field_code:
            continue
        if not asset_name or asset_name.lower() == "name":
            asset_name = ticker

        series = values[["date", column]].rename(columns={column: "value"})
        series["value"] = series["value"].mask(series["value"].isin(["#N/A N/A", "#N/A Requesting Data..."]))
        series["value"] = pd.to_numeric(series["value"], errors="coerce")
        series = series.dropna(subset=["value"])
        if series.empty:
            continue

        region = infer_region(ticker)
        series["series_name"] = f"{funding_bucket} | {region} | {asset_name} | {ticker} | {field_code}"
        series["asset_name"] = asset_name
        series["ticker"] = ticker
        series["field_code"] = field_code
        series["region"] = region
        series["source_order"] = source_order
        frames.append(series)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_wide_dataset(input_dir: Path) -> tuple[pd.DataFrame, int]:
    frames = []
    missing_files = []

    for source_order, (file_name, funding_bucket) in enumerate(SOURCE_FILES.items()):
        path = input_dir / file_name
        if not path.exists():
            missing_files.append(file_name)
            continue
        frames.append(load_bloomberg_workbook(path, funding_bucket, source_order))

    if missing_files:
        missing = "\n".join(f"- {file_name}" for file_name in missing_files)
        raise FileNotFoundError(f"Missing expected Excel files in {input_dir}:\n{missing}")

    long_data = pd.concat(frames, ignore_index=True)
    duplicate_key = ["date", "region", "asset_name", "ticker", "field_code"]
    duplicate_count = int(long_data.duplicated(duplicate_key, keep=False).sum())

    deduped = (
        long_data.sort_values(["date", "ticker", "field_code", "source_order"])
        .drop_duplicates(duplicate_key, keep="first")
        .reset_index(drop=True)
    )

    wide = deduped.pivot(index="date", columns="series_name", values="value")
    wide = wide.sort_index().sort_index(axis=1)
    wide.index.name = "Dates"
    return wide, duplicate_count


def get_financial_data(output_file: str | Path = OUTPUT_FILE) -> Path:
    output_file = Path(output_file).expanduser()
    input_dir = find_input_dir()
    output_file.parent.mkdir(parents=True, exist_ok=True)

    wide_data, duplicate_count = build_wide_dataset(input_dir)
    wide_data.to_csv(output_file)

    print(f"Read Excel files from: {input_dir}")
    print(f"Wrote: {output_file}")
    print(f"Dates: {len(wide_data):,}")
    print(f"Series columns: {len(wide_data.columns):,}")
    print(f"Duplicate observations removed: {duplicate_count:,}")
    return output_file
