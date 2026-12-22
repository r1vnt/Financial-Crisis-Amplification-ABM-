from pathlib import Path
from importlib import import_module
import pandas as pd
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

core_fsi_inputs_module = import_module("03_funding_stress_index.01_get_FSI_core_inputs")
credit_classification_module = import_module("03_funding_stress_index.credit_instrument_classification")
manifest_signal_module = import_module("03_funding_stress_index.manifest_signal_builder")

DEFAULT_INPUT_FILE = core_fsi_inputs_module.DEFAULT_INPUT_FILE
DEFAULT_OUTPUT_ROOT = core_fsi_inputs_module.DEFAULT_OUTPUT_ROOT
CORE_FSI_MANIFEST_FILE = core_fsi_inputs_module.CORE_FSI_MANIFEST_FILE
CORE_FSI_BUCKETS = core_fsi_inputs_module.CORE_FSI_BUCKETS
PROJECT_DIR = core_fsi_inputs_module.PROJECT_DIR
parse_financial_column = core_fsi_inputs_module.parse_financial_column
is_allowed_cds = credit_classification_module.is_allowed_cds
is_oas = credit_classification_module.is_oas

STRESS_TRANSFORMATION_RULES_FILE = DEFAULT_OUTPUT_ROOT / "05_stress_transformation_rules.parquet"
STRESS_TRANSFORMATION_SUMMARY_FILE = DEFAULT_OUTPUT_ROOT / "05_stress_transformation_rule_summary.parquet"
STRESS_TRANSFORMATION_GRAPH_FILE = PROJECT_DIR / "02_figures" / "05_fsi_stress_transformation.png"
SELECTED_CORE_FSI_MANIFEST_FILE = DEFAULT_OUTPUT_ROOT / "02_selected_core_fsi_manifest.csv"

CONTROL_BUCKETS = {"broad_market_controls", "macro_market_controls", "property_macro_controls", "yield_curve_credit", "equity_market_stress"}
ABM_BUCKETS = {"bank_level_fundamentals", "bank_level_equity_stress"}
PRICE_STRESS_BUCKETS = {"financial_equity_stress", "bank_equity_stress", "collateral_sensitive_assets"}
POSITIVE_LEVEL_STRESS_BUCKETS = {"funding_market_stress", "interbank_funding_stress", "repo_collateral_pressure", "credit_stress", "credit_default_swap", "volatility_stress"}
DERIVED_LIQUIDITY_BUCKETS = {"market_liquidity", "credit_etf_dislocation"}
SAFE_ASSET_BUCKETS = {"safe_asset_demand"}


def looks_like_cds_spread(name: str, ticker: str) -> bool:
    return is_allowed_cds(ticker)

def looks_like_bank_equity_index(name: str, ticker: str) -> bool:
    text = f"{name} {ticker}".upper()
    return not any(token in text for token in (" FSI ", "ECSISS"))

def collateral_instrument_type(name: str, ticker: str) -> str:
    text = f"{name} {ticker}".upper()
    if any(token in text for token in (" OAS", "SPREAD", "MORTGAGE RATE")):
        return "mortgage_spread"
    if any(token in text for token in ("HOUSE PRICE", "HOME PRICE", "HPI")):
        return "house_price_index"
    return "traded_property_price"

def get_bucket_role(bucket: str) -> str:
    if bucket in CORE_FSI_BUCKETS:
        return "core_fsi"
    if bucket in CONTROL_BUCKETS:
        return "control_or_validation"
    if bucket in ABM_BUCKETS:
        return "abm_calibration"
    return "unknown"

def load_variable_inventory(input_path: str | Path = DEFAULT_INPUT_FILE,input_root: str | Path = DEFAULT_OUTPUT_ROOT,use_core_manifest: bool = True,use_selected_manifest: bool = False, core_only: bool = True,) -> pd.DataFrame:
    input_path, input_root = Path(input_path), Path(input_root).expanduser()
    
    if use_selected_manifest:
        manifest_path = input_root / SELECTED_CORE_FSI_MANIFEST_FILE.name
        if not manifest_path.exists():
            raise FileNotFoundError(f"Could not find selected core FSI manifest at {manifest_path}. Run create_selected_core_fsi_manifest first.")
        inventory = pd.read_csv(manifest_path)
    elif use_core_manifest:
        manifest_path = input_root / CORE_FSI_MANIFEST_FILE.name
        if not manifest_path.exists():
            raise FileNotFoundError(f"Could not find core FSI manifest at {manifest_path}. Run create_core_fsi_inputs first, or set use_core_manifest=False.")
        inventory = pd.read_csv(manifest_path)
    else:
        df_header = pd.read_csv(input_path, nrows=0, low_memory=False)
        records = [parse_financial_column(col) for col in df_header.columns if col != "Dates"]
        inventory = pd.DataFrame([r for r in records if r is not None])

    required_columns = {"original_column", "bucket", "region", "name", "ticker", "field"}
    if missing := (required_columns - set(inventory.columns)):
        raise ValueError(f"Variable inventory is missing required columns: {', '.join(sorted(missing))}")

    inventory["bucket_role"] = inventory["bucket"].apply(get_bucket_role)
    if core_only:
        inventory = inventory[inventory["bucket"].isin(CORE_FSI_BUCKETS)].copy()

    return inventory


def infer_stress_transformation_rule(bucket: str, region: str, name: str, ticker: str, field: str, bucket_role: str,) -> dict[str, object]:
    bucket, region, name, ticker, field, bucket_role = str(bucket), str(region), str(name), str(ticker), str(field).upper(), str(bucket_role)
    text = f"{name} {ticker} {field}".upper()

    transformation, stress_direction, transformed_variable_type, include_in_stress_signal_panel, include_in_core_fsi, manual_check_required, notes = "exclude_from_core_fsi", 0, "not_used", False, False, False, ""

    if bucket_role != "core_fsi":
        return {
            "transformation": transformation, "stress_direction": stress_direction, "transformed_variable_type": transformed_variable_type,
            "include_in_stress_signal_panel": include_in_stress_signal_panel, "include_in_core_fsi": include_in_core_fsi,
            "manual_check_required": manual_check_required, "notes": f"Bucket role is {bucket_role}; excluded from core FSI transformation.",
        }

    if is_oas(ticker) and field in {"PX_LAST", "LAST_PRICE", "PX_MID"}:
        transformation, stress_direction, transformed_variable_type, include_in_stress_signal_panel, include_in_core_fsi, notes = "oas_spread_signal", 1, "option_adjusted_spread_stress", True, True, "Log OAS level transformed with a lagged rolling point-in-time z-score."
    elif bucket == "credit_index_loss_stress" and field in {"PX_LAST", "LAST_PRICE", "PX_MID"}:
        transformation, stress_direction, transformed_variable_type, include_in_stress_signal_panel, include_in_core_fsi, notes = "negative_log_return", 1, "credit_index_loss_stress", True, True, "Negative log return on a credit total-return index; index losses indicate stress."
    elif bucket == "collateral_sensitive_assets" and field in {"PX_LAST", "LAST_PRICE", "PX_MID"}:
        collateral_type = collateral_instrument_type(name, ticker)
        transformation = "collateral_spread_widening_signal" if collateral_type == "mortgage_spread" else "collateral_price_loss_signal"
        transformed_variable_type = "mortgage_spread_stress" if collateral_type == "mortgage_spread" else f"{collateral_type}_loss_stress"
        stress_direction, include_in_stress_signal_panel, include_in_core_fsi = 1, True, True
        notes = "Mortgage spread changes use a lagged rolling point-in-time z-score." if collateral_type == "mortgage_spread" else "Negative log price change uses a lagged rolling point-in-time z-score; falling collateral-sensitive prices indicate stress."
    elif bucket == "collateral_sensitive_assets" and field in {"PX_VOLUME", "TURNOVER", "OPEN_INT", "PX_BID", "PX_ASK", "FUND_NET_ASSET_VAL"}:
        transformation, stress_direction, transformed_variable_type, include_in_stress_signal_panel, include_in_core_fsi, notes = "exclude_from_core_fsi", 0, "collateral_instrument_liquidity_component", False, False, "Excluded from collateral-value stress; volume, bid-ask and NAV dislocation belong to liquidity diagnostics rather than asset values."
    elif bucket == "bank_equity_stress" and field in {"PX_LAST", "LAST_PRICE", "PX_MID"}:
        if looks_like_bank_equity_index(name, ticker):
            transformation, stress_direction, transformed_variable_type, include_in_stress_signal_panel, include_in_core_fsi, notes = "bank_equity_loss_5d", 1, "bank_equity_accumulated_loss_stress", True, True, "Five-day accumulated negative log return transformed with a lagged rolling z-score; bank-equity losses indicate stress."
        else:
            transformation, stress_direction, transformed_variable_type, include_in_stress_signal_panel, include_in_core_fsi, notes = "exclude_from_core_fsi", 0, "non_equity_proxy", False, False, "Excluded because this is not a bank-equity price index."
    elif looks_like_cds_spread(name, ticker) and field in {"PX_LAST", "LAST_PRICE", "PX_MID"}:
        transformation, stress_direction, transformed_variable_type, include_in_stress_signal_panel, include_in_core_fsi, notes = "cds_spread_signal", 1, "cds_spread_stress", True, True, "Log CDS spread transformed into a lagged rolling level/widening z-score; higher spreads and widening indicate greater stress."
    elif bucket == "credit_default_swap":
        transformation, stress_direction, transformed_variable_type, include_in_stress_signal_panel, include_in_core_fsi, notes = "exclude_from_core_fsi", 0, "non_cds_proxy", False, False, "Excluded because the CDS bucket only accepts quoted CDS spreads."
    elif field in {"PX_BID", "PX_ASK"}:
        transformation, stress_direction, transformed_variable_type, include_in_stress_signal_panel, include_in_core_fsi, notes = "bid_ask_component", 1, "liquidity_spread_component", True, False, "Use with PX_LAST to derive bid-ask spread: (PX_ASK - PX_BID) / PX_LAST."
    elif field == "FUND_NET_ASSET_VAL":
        transformation, stress_direction, transformed_variable_type, include_in_stress_signal_panel, include_in_core_fsi, notes = "nav_dislocation_component", 1, "etf_nav_component", True, False, "Use with PX_LAST to derive ETF NAV dislocation: abs(PX_LAST / NAV - 1)."
    elif field in {"PX_VOLUME", "TURNOVER", "OPEN_INT"}:
        transformation, stress_direction, transformed_variable_type, include_in_stress_signal_panel, include_in_core_fsi, manual_check_required, notes = "negative_log_change", 1, "liquidity_quantity_stress", True, True, True, "Falling volume, turnover or open interest may indicate weaker liquidity. Review before final use."
    elif field in {"CUR_MKT_CAP", "EQY_SH_OUT", "PX_OPEN", "PX_HIGH", "PX_LOW"}:
        transformation, stress_direction, transformed_variable_type, include_in_stress_signal_panel, include_in_core_fsi, notes = "exclude_from_core_fsi", 0, "size_or_scale_variable" if field in {"CUR_MKT_CAP", "EQY_SH_OUT"} else "intraday_price_component", False, False, "Useful for scaling or liquidity ratios, but not a direct stress signal."
    elif field == "CHG_PCT_1D":
        if bucket in PRICE_STRESS_BUCKETS:
            transformation, stress_direction, transformed_variable_type, include_in_stress_signal_panel, include_in_core_fsi, notes = "negative_level", 1, "return_stress", True, True, "Negative daily returns indicate greater stress."
        else:
            transformation, stress_direction, transformed_variable_type, include_in_stress_signal_panel, include_in_core_fsi, manual_check_required, notes = "level", 1, "daily_change_stress", True, True, True, "Daily percentage change used as a stress signal. Review sign manually."
    elif field == "TOT_RETURN_INDEX_GROSS_DVDS":
        transformation, stress_direction, transformed_variable_type, include_in_stress_signal_panel, include_in_core_fsi, notes = "negative_log_return", 1, "total_return_price_stress", True, True, "Falling total return index indicates greater stress."
    elif field == "YLD_YTM_MID":
        if bucket in SAFE_ASSET_BUCKETS:
            transformation, stress_direction, transformed_variable_type, include_in_stress_signal_panel, include_in_core_fsi, manual_check_required, notes = "negative_change", 1, "safe_yield_flight_to_quality", True, True, True, "Falling safe yields may indicate flight-to-quality stress. Review manually."
        else:
            transformation, stress_direction, transformed_variable_type, include_in_stress_signal_panel, include_in_core_fsi, manual_check_required, notes = "level", 1, "yield_stress", True, True, True, "Yield variable outside safe-asset bucket. Review manually."
    elif field in {"PX_LAST", "LAST_PRICE", "PX_MID"}:
        if bucket in PRICE_STRESS_BUCKETS:
            transformation, stress_direction, transformed_variable_type, include_in_stress_signal_panel, include_in_core_fsi, notes = "negative_log_return", 1, "price_stress", True, True, "Falling prices or returns indicate greater stress."
        elif bucket in POSITIVE_LEVEL_STRESS_BUCKETS:
            transformation, stress_direction, transformed_variable_type, include_in_stress_signal_panel, include_in_core_fsi, notes = "level", 1, "level_stress", True, True, "Higher levels are assumed to indicate greater stress."
        elif bucket in DERIVED_LIQUIDITY_BUCKETS:
            transformation, stress_direction, transformed_variable_type, include_in_stress_signal_panel, include_in_core_fsi, notes = "derived_component_price", 1, "derived_liquidity_component", True, False, "Use as price component for bid-ask spread or ETF NAV dislocation."
        elif bucket in SAFE_ASSET_BUCKETS:
            if any(token in text for token in ["USGG", "GUKG", "GDBR", "GTDEM", "CTDEM", "GOVT", "YIELD"]):
                transformation, stress_direction, transformed_variable_type, include_in_stress_signal_panel, include_in_core_fsi, manual_check_required, notes = "negative_change", 1, "safe_yield_flight_to_quality", True, True, True, "Falling safe yields may indicate flight-to-quality stress. Review manually."
            elif any(token in text for token in ["XAU", "GOLD", "DXY", "USD"]):
                transformation, stress_direction, transformed_variable_type, include_in_stress_signal_panel, include_in_core_fsi, manual_check_required, notes = "log_return", 1, "safe_haven_return", True, True, True, "Rising gold or dollar may indicate safe-haven demand. Review manually."
            else:
                transformation, stress_direction, transformed_variable_type, include_in_stress_signal_panel, include_in_core_fsi, manual_check_required, notes = "log_return", 1, "safe_asset_return", True, True, True, "Safe-asset price rule requires manual review."
    else:
        transformation, stress_direction, transformed_variable_type, include_in_stress_signal_panel, include_in_core_fsi, manual_check_required, notes = "manual_review", -1, "unclassified_field", False, False, True, f"Field {field} was not automatically classified."

    return {
        "transformation": transformation, "stress_direction": stress_direction, "transformed_variable_type": transformed_variable_type,
        "include_in_stress_signal_panel": include_in_stress_signal_panel, "include_in_core_fsi": include_in_core_fsi,
        "manual_check_required": manual_check_required, "notes": notes,
    }


def create_stress_transformation_rules(
    input_path: str | Path = DEFAULT_INPUT_FILE,
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
    output_path: str | Path = STRESS_TRANSFORMATION_RULES_FILE,
    summary_output_path: str | Path = STRESS_TRANSFORMATION_SUMMARY_FILE,
    use_core_manifest: bool = True,
    use_selected_manifest: bool = False,
    core_only: bool = True,
) -> pd.DataFrame:
    input_root, output_path, summary_output_path = Path(input_root).expanduser(), Path(output_path).expanduser(), Path(summary_output_path).expanduser()

    if manifest_signal_module.MANIFEST_WORKBOOK.exists():
        rules = manifest_signal_module.build_manifest_transformation_rules(input_path=input_path, workbook_path=manifest_signal_module.MANIFEST_WORKBOOK)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        summary_output_path.parent.mkdir(parents=True, exist_ok=True)
        rules.to_parquet(output_path, index=False, compression="snappy")
        
        summary = rules.groupby(["bucket_role", "bucket", "region", "field", "transformation", "include_in_core_fsi", "manual_check_required"], dropna=False).size().reset_index(name="count").sort_values(["bucket", "transformation"])
        summary.to_parquet(summary_output_path, index=False, compression="snappy")
        return rules

    inventory = load_variable_inventory(input_path=input_path, input_root=input_root, use_core_manifest=use_core_manifest, use_selected_manifest=use_selected_manifest, core_only=core_only)
    
    # accelerated inference using joblib multi-threading
    print("\nInferring transformation rules concurrently with Joblib...")
    records = Parallel(n_jobs=-1, backend="threading")(
        delayed(infer_stress_transformation_rule)(row.bucket, row.region, row.name, row.ticker, row.field, row.bucket_role)
        for row in inventory.itertuples(index=False)
    )

    rules = pd.concat([inventory.reset_index(drop=True), pd.DataFrame(records)], axis=1)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_output_path.parent.mkdir(parents=True, exist_ok=True)
    rules.to_parquet(output_path, index=False, compression="snappy")
    
    summary = rules.groupby(["bucket_role", "bucket", "region", "field", "transformation", "include_in_core_fsi", "manual_check_required"]).size().reset_index(name="count").sort_values(["bucket_role", "bucket", "region", "count"], ascending=[True, True, True, False])
    summary.to_parquet(summary_output_path, index=False, compression="snappy")

    print(f"Saved stress transformation rules: {output_path}\nSaved transformation summary: {summary_output_path}\nVariables classified: {len(rules)}")
    return rules


def plot_stress_transformation_rules(
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
    output_image_path: str | Path = STRESS_TRANSFORMATION_GRAPH_FILE,
    figsize: tuple[int, int] = (12, 7),
) -> pd.DataFrame:
    input_root, output_image_path = Path(input_root).expanduser(), Path(output_image_path)
    rules_path = input_root / STRESS_TRANSFORMATION_RULES_FILE.name

    if not rules_path.exists():
        raise FileNotFoundError(f"Could not find stress transformation rules at {rules_path}. Run create_stress_transformation_rules first.")

    rules = pd.read_parquet(rules_path)
    if missing := ({"transformation", "include_in_core_fsi", "manual_check_required"} - set(rules.columns)):
        raise ValueError(f"Stress transformation rules are missing required columns: {', '.join(sorted(missing))}")

    transformation_counts = rules["transformation"].value_counts().sort_values(ascending=True)
    output_image_path.parent.mkdir(parents=True, exist_ok=True)

    ax = transformation_counts.plot(kind="barh", figsize=figsize)
    ax.set(xlabel="Number of Variables", ylabel="Transformation Rule", title="FSI Stress Transformation Rules", xlim=(0, transformation_counts.max() * 1.12))
    [ax.text(total + 0.5, row_index, str(int(total)), va="center", fontsize=9) for row_index, total in enumerate(transformation_counts)]

    plt.tight_layout()
    plt.savefig(output_image_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Generated PNG: {output_image_path.resolve()}")
    return transformation_counts.to_frame(name="count")


if __name__ == "__main__":
    create_stress_transformation_rules(use_core_manifest=True, core_only=True)
    plot_stress_transformation_rules()