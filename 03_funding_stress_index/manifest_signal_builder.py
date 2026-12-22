from __future__ import annotations
from pathlib import Path
import re

import numba as nb
import numpy as np
import pandas as pd
import polars as pl

PROJECT_DIR = Path(__file__).resolve().parent.parent
MANIFEST_WORKBOOK = Path(__file__).with_name("complete_asset_signal_manifest.xlsx")
DEFAULT_INPUT_FILE = PROJECT_DIR / "01_data" / "financial_data.csv"

OUTPUT_BUCKET_MAP = {
    "A_bank_equity_stress": "bank_equity_stress",
    "B_collateral_sensitive_stress": "collateral_sensitive_assets",
    "C_cds_stress": "credit_default_swap",
    "D_credit_etf_dislocation": "credit_etf_dislocation",
    "E_credit_index_loss": "credit_index_loss_stress",
    "F_credit_spread_stress": "credit_stress",
    "G_financial_equity_stress": "financial_equity_stress",
    "H_funding_market_stress": "funding_market_stress",
    "I_interbank_funding_stress": "interbank_funding_stress",
    "J_market_liquidity_stress": "market_liquidity",
    "K_repo_collateral_pressure": "repo_collateral_pressure",
    "L_safe_asset_demand": "safe_asset_demand",
    "M_volatility_stress": "volatility_stress",
}

MODEL_BUCKET_MAP = {
    "A Bank Equity": "bank_equity_stress",
    "B Collateral Sensitive": "collateral_sensitive_assets",
    "C CDS Stress": "credit_default_swap",
    "D Credit ETF Dislocation": "credit_etf_dislocation",
    "E Credit Index Loss": "credit_index_loss_stress",
    "F Credit Spread": "credit_stress",
    "G Financial Equity": "financial_equity_stress",
    "H Funding Market": "funding_market_stress",
    "I Interbank Funding": "interbank_funding_stress",
    "J Market Liquidity": "market_liquidity",
    "K Repo Collateral Pressure": "repo_collateral_pressure",
    "L Safe Asset Demand": "safe_asset_demand",
    "M Volatility": "volatility_stress",
}

BUILD_TIERS = {"Primary FSI", "Supporting FSI", "Primary FSI leg", "Supporting FSI leg", "Raw leg"}

SUBGROUP_WEIGHTS = {
    "bank_equity_stress": {"US bank indexes": 0.25, "European bank indexes": 0.25, "US individual banks": 0.25, "European individual banks": 0.25},
    "collateral_sensitive_assets": {"Equity REITs": 0.40, "Mortgage REITs": 0.30, "US residential property": 0.15, "UK residential property": 0.15},
    "credit_default_swap": {"Investment-grade CDS": 0.30, "High-yield CDS": 0.25, "Financial CDS": 0.30, "Sovereign CDS": 0.15},
    "credit_etf_dislocation": {"Investment-grade ETF": 0.25, "High-yield and municipal ETFs": 0.25, "Leveraged-loan ETF": 0.25, "Emerging-market debt ETF": 0.25},
    "credit_index_loss_stress": {"Credit total-return indexes": 1.0},
    "credit_stress": {"Investment-grade OAS": 0.50, "High-yield OAS": 0.50},
    "financial_equity_stress": {"US broad financials": 0.25, "European broad financials": 0.25, "Market infrastructure": 0.25, "Insurance": 0.25},
    "funding_market_stress": {"Structured-credit funding": 0.425, "Corporate issuance access": 0.425, "Cross-border dollar pressure": 0.15},
    "interbank_funding_stress": {"FRA-OIS term structure": 0.40, "TED funding subindex": 0.30, "Unsecured-secured premium": 0.30},
    "market_liquidity": {"Broad equity liquidity": 0.20, "Financial equity liquidity": 0.20, "Credit ETF liquidity": 0.20, "Treasury ETF liquidity": 0.20, "Real-estate ETF liquidity": 0.20},
    "repo_collateral_pressure": {"Treasury repo premium": 0.70, "MBS collateral premium": 0.30},
    "safe_asset_demand": {"US sovereign yields": 0.20, "German sovereign yields": 0.20, "UK sovereign yields": 0.20, "Treasury ETFs": 0.25, "Gold and US dollar": 0.15},
    "volatility_stress": {"Equity volatility": 0.35, "Rates volatility": 0.25, "Tail volatility": 0.15, "Commodity volatility": 0.25},
}


@nb.njit(fastmath=True)
def _numba_rolling_median_mad_zscore(arr: np.ndarray, window: int, min_periods: int, clip: float) -> np.ndarray:
    """Blazing fast Numba kernel for lagged rolling robust z-score calculation in a single pass."""
    n = len(arr)
    out = np.empty(n, dtype=np.float64)
    out[:] = np.nan
    
    # preallocate sliding buffer workspace
    buf = np.empty(window, dtype=np.float64)
    abs_buf = np.empty(window, dtype=np.float64)

    for i in range(1, n):
        # shifted history bounds: [max(0, i - window), i)
        start = max(0, i - window)
        count = 0
        for j in range(start, i):
            val = arr[j]
            if not np.isnan(val):
                buf[count] = val
                count += 1
                
        if count < min_periods:
            continue
            
        valid_buf = buf[:count]
        median_val = np.median(valid_buf)
        
        # calculate mad
        c_abs = 0
        for k in range(count):
            abs_buf[c_abs] = abs(valid_buf[k] - median_val)
            c_abs += 1
        mad_val = np.median(abs_buf[:c_abs])
        robust_scale = 1.4826 * mad_val
        
        # fallback to std if robust scale is near zero
        scale = robust_scale
        if scale <= 1e-12:
            mean_val = np.mean(valid_buf)
            var_sum = 0.0
            for k in range(count):
                var_sum += (valid_buf[k] - mean_val) ** 2
            scale = np.sqrt(var_sum / count)
            
        cur_val = arr[i]
        if np.isnan(cur_val) or scale == 0.0 or np.isnan(scale):
            continue
            
        z = (cur_val - median_val) / scale
        if z > clip:
            z = clip
        elif z < -clip:
            z = -clip
        out[i] = z
        
    return out


def normalise_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value).strip()).upper()


def load_asset_signal_spec(workbook_path: str | Path = MANIFEST_WORKBOOK) -> pd.DataFrame:
    workbook_path = Path(workbook_path)
    if not workbook_path.exists():
        raise FileNotFoundError(f"Asset signal manifest not found: {workbook_path}")

    spec = pd.read_excel(workbook_path, sheet_name="Asset Signal Table", header=3)
    spec = spec[spec["Model bucket"].isin(MODEL_BUCKET_MAP) & spec["Inclusion tier"].isin(BUILD_TIERS)].copy()
    spec["bucket"] = spec["Model bucket"].map(MODEL_BUCKET_MAP)
    spec["ticker"] = spec["Canonical ticker"].astype(str).str.strip()
    spec["ticker_key"] = spec["ticker"].map(normalise_text)
    spec["signal_subgroup"] = spec["Signal subgroup"].astype(str).str.strip()
    spec["transform_code"] = spec["Transform code"].astype(str).str.strip()
    spec = spec.sort_values(["Source row"]).drop_duplicates(["bucket", "ticker_key", "signal_subgroup", "transform_code"], keep="first")
    return spec.reset_index(drop=True)


def parse_financial_inventory(columns: list[str] | pd.Index) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    for column in columns:
        if column == "Dates":
            continue
        parts = [part.strip() for part in str(column).split("|")]
        if len(parts) != 5:
            continue
        source_bucket, region, name, ticker, field = parts
        rows.append({
            "original_column": column,
            "source_bucket": source_bucket,
            "region": region,
            "name": name,
            "ticker": ticker,
            "ticker_key": normalise_text(ticker),
            "field": field.upper(),
        })
    return pd.DataFrame(rows)


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def safe_log(series: pd.Series) -> pd.Series:
    values = safe_numeric(series)
    return np.log(values.where(values > 0.0))


def lagged_rolling_robust_zscore(series: pd.Series, window: int = 756, min_periods: int = 252, clip: float = 5.0) -> pd.Series:
    arr = safe_numeric(series).to_numpy(dtype=np.float64)
    res_arr = _numba_rolling_median_mad_zscore(arr, window=window, min_periods=min_periods, clip=clip)
    return pd.Series(res_arr, index=series.index, dtype=float)


def smooth_signal(series: pd.Series, span: int = 5) -> pd.Series:
    return safe_numeric(series).ewm(span=span, adjust=False, min_periods=1).mean()


def full_sample_standardise(series: pd.Series) -> pd.Series:
    values = safe_numeric(series)
    std = values.std(ddof=0, skipna=True)
    if not np.isfinite(std) or std == 0.0:
        return pd.Series(np.nan, index=values.index, dtype=float)
    return (values - values.mean(skipna=True)) / std


def choose_source_column(df: pd.DataFrame, inventory: pd.DataFrame, ticker: str, preferred_fields: list[str]) -> tuple[str | None, pd.Series | None]:
    matches = inventory[inventory["ticker_key"].eq(normalise_text(ticker))].copy()
    if matches.empty:
        return None, None

    for field in preferred_fields:
        field_matches = matches[matches["field"].eq(field.upper())].copy()
        if field_matches.empty:
            continue
        field_matches["coverage"] = field_matches["original_column"].map(lambda column: safe_numeric(df[column]).notna().sum())
        selected = field_matches.sort_values("coverage", ascending=False).iloc[0]
        if int(selected["coverage"]) == 0:
            continue
        column = str(selected["original_column"])
        return column, safe_numeric(df[column])
    return None, None


def choose_price_series(df: pd.DataFrame, inventory: pd.DataFrame, ticker: str) -> tuple[str | None, pd.Series | None]:
    return choose_source_column(df, inventory, ticker, ["TOT_RETURN_INDEX_GROSS_DVDS", "PX_LAST", "LAST_PRICE", "PX_MID"])


def crisis_direction(series: pd.Series, dates: pd.DatetimeIndex) -> float:
    values = safe_numeric(series)
    crisis = ((dates >= "2007-07-01") & (dates <= "2009-06-30")) | ((dates >= "2020-02-15") & (dates <= "2020-06-30"))
    crisis_median = values.loc[crisis].median(skipna=True)
    ordinary_median = values.loc[~crisis].median(skipna=True)
    if not np.isfinite(crisis_median) or not np.isfinite(ordinary_median):
        return 1.0
    return 1.0 if crisis_median >= ordinary_median else -1.0


def build_spread_level_signal(series: pd.Series) -> pd.Series:
    log_level = safe_log(series)
    level = lagged_rolling_robust_zscore(log_level)
    widening = lagged_rolling_robust_zscore(log_level.diff(5))
    return smooth_signal((0.70 * level + 0.30 * widening).clip(-5.0, 5.0))


def build_loss_signal(series: pd.Series) -> pd.Series:
    return smooth_signal(lagged_rolling_robust_zscore(-safe_log(series).diff(5)))


def build_collateral_equity_signal(series: pd.Series) -> pd.Series:
    prices = safe_numeric(series).where(lambda x: x > 0.0)
    loss = lagged_rolling_robust_zscore(-safe_log(prices).diff(5))
    drawdown = 1.0 - prices / prices.rolling(63, min_periods=20).max()
    drawdown = lagged_rolling_robust_zscore(drawdown.clip(lower=0.0))
    return smooth_signal((0.60 * loss + 0.40 * drawdown).clip(-5.0, 5.0))


def build_property_yoy_signal(series: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    monthly = pd.Series(safe_numeric(series).to_numpy(), index=dates).resample("ME").last()
    transformed = -safe_log(monthly).diff(12)
    score = lagged_rolling_robust_zscore(transformed, window=120, min_periods=36)
    daily = score.reindex(dates, method="ffill")
    daily.index = series.index
    return smooth_signal(daily)


def rolling_winsorise(series: pd.Series) -> pd.Series:
    values = safe_numeric(series)
    history = values.shift(1)
    lower = history.rolling(756, min_periods=252).quantile(0.005)
    upper = history.rolling(756, min_periods=252).quantile(0.995)
    return values.clip(lower=lower, upper=upper)


def build_etf_dislocation_signal(df: pd.DataFrame, inventory: pd.DataFrame, ticker: str) -> tuple[pd.Series | None, str]:
    price_col, price = choose_source_column(df, inventory, ticker, ["PX_LAST", "LAST_PRICE"])
    bid_col, bid = choose_source_column(df, inventory, ticker, ["PX_BID"])
    ask_col, ask = choose_source_column(df, inventory, ticker, ["PX_ASK"])
    nav_col, nav = choose_source_column(df, inventory, ticker, ["FUND_NET_ASSET_VAL"])
    volume_col, volume = choose_source_column(df, inventory, ticker, ["PX_VOLUME", "TURNOVER"])
    components: dict[str, pd.Series] = {}
    sources: list[str] = []
    if price is not None and bid is not None and ask is not None:
        midpoint = (ask + bid) / 2.0
        relative_spread = ((ask - bid) / midpoint).where(midpoint.gt(0.0) & ask.ge(bid))
        components["relative_spread"] = lagged_rolling_robust_zscore(rolling_winsorise(relative_spread))
        sources.extend([str(price_col), str(bid_col), str(ask_col)])
    if price is not None and nav is not None:
        nav_gap = (price / nav - 1.0).abs().where(nav.gt(0.0))
        components["nav_gap"] = lagged_rolling_robust_zscore(rolling_winsorise(nav_gap))
        sources.extend([str(price_col), str(nav_col)])
    if price is not None and volume is not None:
        dollar_volume = price.abs() * volume.abs()
        amihud = safe_log(price).diff().abs() / dollar_volume.replace(0.0, np.nan)
        components["amihud"] = lagged_rolling_robust_zscore(rolling_winsorise(amihud))
        sources.extend([str(price_col), str(volume_col)])
    if len(components) < 2:
        return None, "; ".join(dict.fromkeys(sources))
    component_frame = pd.DataFrame(components)
    weights = pd.Series({"relative_spread": 0.40, "nav_gap": 0.40, "amihud": 0.20})
    available_weight = component_frame.notna().mul(weights, axis=1).sum(axis=1)
    combined = component_frame.mul(weights, axis=1).sum(axis=1, min_count=2)
    combined = combined.div(available_weight.where(available_weight > 0.0))
    return smooth_signal(combined.clip(-5.0, 5.0)), "; ".join(dict.fromkeys(sources))


def canonical_subgroup(bucket: str, subgroup: str) -> str:
    if bucket == "bank_equity_stress":
        if subgroup in {"US bank index", "US bank index/ETF"}:
            return "US bank indexes"
        if subgroup == "European bank index":
            return "European bank indexes"
    if bucket == "credit_default_swap":
        if "investment-grade" in subgroup.lower():
            return "Investment-grade CDS"
        if "high-yield" in subgroup.lower():
            return "High-yield CDS"
        if subgroup in {"Financial CDS index", "Single-name bank CDS"}:
            return "Financial CDS"
    if bucket == "credit_etf_dislocation":
        if subgroup in {"Corporate high-yield ETF", "Municipal high-yield ETF"}:
            return "High-yield and municipal ETFs"
    if bucket == "credit_index_loss_stress":
        return "Credit total-return indexes"
    if bucket == "safe_asset_demand" and subgroup in {"Gold", "US dollar"}:
        return "Gold and US dollar"
    return subgroup


def output_column(bucket: str, ticker: str, transform_code: str) -> str:
    return f"{bucket} | Global | {ticker} | {ticker} | {transform_code.lower()}"


def _infer_region_from_source(original_column: str) -> str:
    """Recover the real region tag from one or more '|'-delimited source
    columns (semicolon-joined for constructed/composite signals). Raw
    columns are named 'bucket | region | name | ticker | field'. A
    composite built from legs that share one region inherits that region;
    legs spanning multiple regions are genuinely cross-region and fall
    back to Global rather than mislabelling them as one side or the other.
    """
    regions: set[str] = set()
    for part in str(original_column).split(";"):
        pieces = [piece.strip() for piece in part.strip().split("|")]
        if len(pieces) == 5:
            regions.add(pieces[1])
    if len(regions) == 1:
        return next(iter(regions))
    return "Global"


def _append_signal(signal_data: dict[str, pd.Series], manifest_rows: list[dict[str, object]], *, bucket: str, subgroup: str, ticker: str, transform_code: str, signal: pd.Series, original_column: str, inclusion_tier: str, description: str = "", region: str | None = None) -> None:
    subgroup = canonical_subgroup(bucket, subgroup)
    column = output_column(bucket, ticker, transform_code)
    signal_data[column] = safe_numeric(signal)
    resolved_region = region if region is not None else _infer_region_from_source(original_column)
    manifest_rows.append({
        "stress_signal_column": column,
        "original_column": original_column,
        "bucket": bucket,
        "source_bucket": "manifest_driven",
        "region": resolved_region,
        "name": description or ticker,
        "ticker": ticker,
        "field": "COMPOSITE" if ";" in original_column else "CANONICAL",
        "transformation": transform_code.lower(),
        "transform_code": transform_code,
        "signal_subgroup": subgroup,
        "subgroup_weight": SUBGROUP_WEIGHTS.get(bucket, {}).get(subgroup, np.nan),
        "inclusion_tier": inclusion_tier,
        "derived": transform_code in {"ETF_DISLOCATION", "REPO_SPREAD"},
        "one_signal_per_instrument": True,
    })


def build_manifest_transformation_rules(input_path: str | Path = DEFAULT_INPUT_FILE, workbook_path: str | Path = MANIFEST_WORKBOOK) -> pd.DataFrame:
    header = pd.read_csv(input_path, nrows=0)
    inventory = parse_financial_inventory(header.columns)
    spec = load_asset_signal_spec(workbook_path)
    rows: list[dict[str, object]] = []
    for _, row in spec.iterrows():
        matches = inventory[inventory["ticker_key"].eq(row["ticker_key"])]
        available_fields = ";".join(sorted(matches["field"].unique()))
        rows.append({
            "original_column": "; ".join(matches["original_column"].tolist()),
            "bucket": row["bucket"],
            "region": "Manifest",
            "name": row.get("Description", row["ticker"]),
            "ticker": row["ticker"],
            "field": available_fields,
            "bucket_role": "core_fsi" if "leg" not in str(row["Inclusion tier"]).lower() else "raw_leg",
            "transformation": str(row["transform_code"]).lower(),
            "transform_code": row["transform_code"],
            "signal_subgroup": canonical_subgroup(row["bucket"], row["signal_subgroup"]),
            "inclusion_tier": row["Inclusion tier"],
            "include_in_stress_signal_panel": row["Inclusion tier"] not in {"Raw leg", "Primary FSI leg", "Supporting FSI leg"},
            "include_in_core_fsi": row["Inclusion tier"] not in {"Raw leg", "Primary FSI leg", "Supporting FSI leg"},
            "manual_check_required": row["transform_code"] in {"FRA_OIS", "FUNDING_INDEX"},
            "available_in_source": not matches.empty,
            "notes": row.get("Implementation note", ""),
        })
    return pd.DataFrame(rows)


def build_manifest_signal_panel(input_path: str | Path = DEFAULT_INPUT_FILE, workbook_path: str | Path = MANIFEST_WORKBOOK, date_col: str = "Dates") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(input_path, low_memory=False)
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df[df[date_col].notna()].sort_values(date_col).reset_index(drop=True)
    dates = pd.DatetimeIndex(df[date_col])
    inventory = parse_financial_inventory(df.columns)
    spec = load_asset_signal_spec(workbook_path)

    signal_data: dict[str, pd.Series] = {}
    raw_data: dict[str, pd.Series] = {}
    manifest_rows: list[dict[str, object]] = []

    direct_spec = spec[~spec["Inclusion tier"].str.contains("leg", case=False, na=False)]
    for _, row in direct_spec.iterrows():
        bucket = str(row["bucket"])
        ticker = str(row["ticker"])
        subgroup = str(row["signal_subgroup"])
        code = str(row["transform_code"])
        source_col: str | None = None
        source_text = ""
        signal: pd.Series | None = None
        transformed: pd.Series | None = None

        if code == "ETF_DISLOCATION":
            signal, source_text = build_etf_dislocation_signal(df, inventory, ticker)
            transformed = signal
        else:
            if code in {"BANK_EQ_LOSS_5D", "COLLATERAL_EQ", "SAFE_PRICE_RALLY"}:
                source_col, series = choose_price_series(df, inventory, ticker)
            elif code == "SAFE_YIELD_RALLY":
                source_col, series = choose_source_column(df, inventory, ticker, ["YLD_YTM_MID", "PX_LAST", "LAST_PRICE", "PX_MID"])
            else:
                source_col, series = choose_source_column(df, inventory, ticker, ["PX_LAST", "LAST_PRICE", "PX_MID", "YLD_YTM_MID"])
            source_text = source_col or ""
            if series is None:
                continue
            if code in {"BANK_EQ_LOSS_5D", "TRI_LOSS_5D"}:
                transformed = -safe_log(series).diff(5)
                signal = build_loss_signal(series)
            elif code in {"CDS_SPREAD", "OAS_SPREAD"}:
                transformed = safe_log(series)
                signal = build_spread_level_signal(series)
            elif code == "COLLATERAL_EQ":
                transformed = -safe_log(series).diff(5)
                signal = build_collateral_equity_signal(series)
            elif code == "PROPERTY_YOY":
                transformed = -safe_log(series).diff(252)
                signal = build_property_yoy_signal(series, dates)
            elif code == "FRA_OIS":
                sign = crisis_direction(series, dates)
                transformed = sign * series
                signal = smooth_signal(lagged_rolling_robust_zscore(transformed))
            elif code == "FUNDING_INDEX":
                sign = crisis_direction(series, dates)
                transformed = sign * series
                signal = smooth_signal(lagged_rolling_robust_zscore(transformed))
            elif code == "FX_USD_STRESS":
                transformed = -safe_log(series).diff(5)
                signal = smooth_signal(lagged_rolling_robust_zscore(transformed))
            elif code == "SAFE_YIELD_RALLY":
                transformed = -series.diff(5)
                signal = smooth_signal(lagged_rolling_robust_zscore(transformed))
            elif code == "SAFE_PRICE_RALLY":
                transformed = safe_log(series).diff(5)
                signal = smooth_signal(lagged_rolling_robust_zscore(transformed))
            elif code == "VOL_LEVEL":
                transformed = safe_log(series)
                signal = smooth_signal(lagged_rolling_robust_zscore(transformed))

        if signal is None or signal.notna().sum() == 0:
            continue
        _append_signal(signal_data, manifest_rows, bucket=bucket, subgroup=subgroup, ticker=ticker, transform_code=code, signal=signal, original_column=source_text, inclusion_tier=str(row["Inclusion tier"]), description=str(row.get("Description", ticker)))
        raw_data[output_column(bucket, ticker, code)] = transformed if transformed is not None else signal

    def raw_leg(ticker: str) -> tuple[str | None, pd.Series | None]:
        return choose_source_column(df, inventory, ticker, ["PX_LAST", "PX_MID", "LAST_PRICE"])

    sofr_col, sofr = raw_leg("SOFRRATE Index")
    if sofr is not None:
        repo_specs = [
            ("TGCRRATE Index", "Treasury repo premium"),
            ("GCFRTSY Index", "Treasury repo premium"),
            ("UREPGATS Index", "Treasury repo premium"),
            ("NYRPROWT Index", "Treasury repo premium"),
        ]
        for ticker, subgroup in repo_specs:
            leg_col, leg = raw_leg(ticker)
            if leg is None:
                continue
            spread = leg - sofr
            score = smooth_signal(lagged_rolling_robust_zscore(spread))
            _append_signal(signal_data, manifest_rows, bucket="repo_collateral_pressure", subgroup=subgroup, ticker=f"{ticker} - SOFRRATE Index", transform_code="REPO_SPREAD", signal=score, original_column=f"{leg_col}; {sofr_col}", inclusion_tier="Constructed Primary FSI", region="US")
            raw_data[output_column("repo_collateral_pressure", f"{ticker} - SOFRRATE Index", "REPO_SPREAD")] = spread
        mbs_col, mbs = raw_leg("GCFRMBS Index")
        tsy_col, tsy = raw_leg("GCFRTSY Index")
        if mbs is not None and tsy is not None:
            spread = mbs - tsy
            score = smooth_signal(lagged_rolling_robust_zscore(spread))
            ticker = "GCFRMBS Index - GCFRTSY Index"
            _append_signal(signal_data, manifest_rows, bucket="repo_collateral_pressure", subgroup="MBS collateral premium", ticker=ticker, transform_code="REPO_SPREAD", signal=score, original_column=f"{mbs_col}; {tsy_col}", inclusion_tier="Constructed Primary FSI", region="US")
            raw_data[output_column("repo_collateral_pressure", ticker, "REPO_SPREAD")] = spread
        obfr_col, obfr = raw_leg("OBFR01 Index")
        fallback_col, fallback = raw_leg("FEDL01 Index")
        unsecured = obfr if obfr is not None else fallback
        unsecured_col = obfr_col if obfr is not None else fallback_col
        if unsecured is not None:
            spread = unsecured - sofr
            score = smooth_signal(lagged_rolling_robust_zscore(spread))
            ticker = f"{'OBFR01 Index' if obfr is not None else 'FEDL01 Index'} - SOFRRATE Index"
            _append_signal(signal_data, manifest_rows, bucket="interbank_funding_stress", subgroup="Unsecured-secured premium", ticker=ticker, transform_code="REPO_SPREAD", signal=score, original_column=f"{unsecured_col}; {sofr_col}", inclusion_tier="Constructed Primary FSI", region="US")
            raw_data[output_column("interbank_funding_stress", ticker, "REPO_SPREAD")] = spread

    signal_values = pd.DataFrame(signal_data, index=df.index)
    raw_values = pd.DataFrame(raw_data, index=df.index)
    manifest = pd.DataFrame(manifest_rows).drop_duplicates("stress_signal_column")

    signal_panel = signal_values.copy()
    signal_panel.insert(0, date_col, df[date_col])
    raw_panel = raw_values.copy()
    raw_panel.insert(0, date_col, df[date_col])

    if not manifest.empty:
        coverage = signal_values.notna().mean().to_dict()
        manifest["post_transformation_non_missing_ratio"] = manifest["stress_signal_column"].map(coverage)
        manifest["active_non_missing_ratio"] = manifest["post_transformation_non_missing_ratio"]
    return signal_panel, raw_panel, manifest


def aggregate_manifest_bucket(values: pd.DataFrame, bucket_manifest: pd.DataFrame, bucket: str) -> pd.Series:
    values = values.apply(pd.to_numeric, errors="coerce")
    manifest = bucket_manifest.drop_duplicates("stress_signal_column").copy()
    manifest = manifest[manifest["stress_signal_column"].isin(values.columns)]
    if manifest.empty:
        return pd.Series(np.nan, index=values.index, dtype=float)
    subgroup_components: dict[str, pd.Series] = {}
    for subgroup, group in manifest.groupby("signal_subgroup", sort=False):
        columns = group["stress_signal_column"].tolist()
        subgroup_values = values[columns]
        if bucket == "credit_default_swap" and subgroup == "Financial CDS":
            index_columns = group.loc[group["ticker"].astype(str).str.contains("SNRFIN", case=False), "stress_signal_column"].tolist()
            bank_columns = [column for column in columns if column not in index_columns]
            pieces = []
            if index_columns:
                pieces.append(subgroup_values[index_columns].mean(axis=1).rename("index"))
            if bank_columns:
                pieces.append(subgroup_values[bank_columns].median(axis=1).rename("banks"))
            component = pd.concat(pieces, axis=1).mean(axis=1, skipna=True)
        elif bucket == "repo_collateral_pressure" and subgroup == "Treasury repo premium":
            component = subgroup_values.median(axis=1, skipna=True)
        elif bucket == "bank_equity_stress" and "individual banks" in subgroup:
            component = subgroup_values.median(axis=1, skipna=True)
        elif bucket == "interbank_funding_stress" and subgroup == "FRA-OIS term structure":
            component = subgroup_values.median(axis=1, skipna=True)
        else:
            component = subgroup_values.mean(axis=1, skipna=True)
        component = component.where(subgroup_values.notna().any(axis=1))
        subgroup_components[str(subgroup)] = component

    components = pd.DataFrame(subgroup_components)
    weights = pd.Series(SUBGROUP_WEIGHTS.get(bucket, {}), dtype=float)
    weights = weights.reindex(components.columns).fillna(0.0)
    if weights.sum() <= 0.0:
        combined = components.mean(axis=1, skipna=True)
    else:
        available = components.notna().mul(weights, axis=1).sum(axis=1)
        combined = components.mul(weights, axis=1).sum(axis=1, min_count=1)
        combined = combined.div(available.where(available > 0.0))
    combined = combined.where(components.notna().any(axis=1))
    return full_sample_standardise(combined)