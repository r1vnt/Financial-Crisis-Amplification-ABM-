from pathlib import Path
from importlib import import_module
from datetime import datetime, timezone
import gc
import re
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


core_fsi_inputs_module = import_module("03_funding_stress_index.01_get_FSI_core_inputs")
DEFAULT_OUTPUT_ROOT = core_fsi_inputs_module.DEFAULT_OUTPUT_ROOT
PROJECT_DIR = core_fsi_inputs_module.PROJECT_DIR


ABM_AGENT_STATE_HISTORY_FILE = DEFAULT_OUTPUT_ROOT / "46_abm_agent_state_history.csv"
ABM_ASSET_STATE_HISTORY_FILE = DEFAULT_OUTPUT_ROOT / "47_abm_asset_state_history.csv"
ABM_SYSTEM_STATE_HISTORY_FILE = DEFAULT_OUTPUT_ROOT / "48_abm_system_state_history.csv"
ABM_TRADE_HISTORY_FILE = DEFAULT_OUTPUT_ROOT / "49_abm_trade_history.csv"
ABM_DEFAULT_HISTORY_FILE = DEFAULT_OUTPUT_ROOT / "50_abm_default_history.csv"
ABM_SIMULATION_SUMMARY_FILE = DEFAULT_OUTPUT_ROOT / "50_abm_simulation_summary.csv"
ABM_PORTFOLIO_OVERLAP_SUMMARY_FILE = DEFAULT_OUTPUT_ROOT / "51_abm_portfolio_overlap_summary.csv"
ABM_SCENARIO_METADATA_FILE = DEFAULT_OUTPUT_ROOT / "51_abm_scenario_metadata.csv"
ABM_BILATERAL_EXPOSURE_HISTORY_FILE = DEFAULT_OUTPUT_ROOT / "51_abm_bilateral_exposure_network_history.csv"

ABM_EVALUATION_SUMMARY_FILE = DEFAULT_OUTPUT_ROOT / "52_abm_evaluation_summary.csv"
ABM_OUTPUT_MANIFEST_FILE = DEFAULT_OUTPUT_ROOT / "52_abm_output_manifest.csv"
ABM_RUN_METADATA_FILE = DEFAULT_OUTPUT_ROOT / "52_abm_run_metadata.csv"
ABM_REPRODUCIBILITY_DATABASE_FILE = DEFAULT_OUTPUT_ROOT / "53_abm_experiment_results.sqlite"

ABM_SYSTEM_GRAPH_FILE = PROJECT_DIR / "02_figures" / "27_abm_system_outputs.png"
ABM_ASSET_PRICE_GRAPH_FILE = PROJECT_DIR / "02_figures" / "28_abm_asset_price_paths.png"
ABM_ASSET_STRESS_GRAPH_FILE = PROJECT_DIR / "02_figures" / "29_abm_asset_stress_and_spillovers.png"
ABM_AGENT_GRAPH_FILE = PROJECT_DIR / "02_figures" / "30_abm_agent_balance_sheet_outputs.png"
ABM_DEFAULT_GRAPH_FILE = PROJECT_DIR / "02_figures" / "31_abm_default_and_forced_sale_outputs.png"
ABM_NETWORK_GRAPH_FILE = PROJECT_DIR / "02_figures" / "32_abm_portfolio_overlap_network_summary.png"
ABM_EVALUATION_GRAPH_FILE = PROJECT_DIR / "02_figures" / "33_abm_evaluation_metrics.png"


REQUIRED_OUTPUT_COLUMNS = {
    "system_history": {
        "Dates", "aggregate_assets", "aggregate_equity", "aggregate_leverage",
        "aggregate_forced_sales", "default_count", "new_defaults",
    },
    "agent_history": {
        "Dates", "agent_id", "agent_class", "cash", "cash_required",
        "equity", "leverage", "unpaid_margin_call", "funding_shortfall_i_t",
    },
    "asset_history": {
        "Dates", "asset_id", "asset_class", "price", "aggregate_forced_sales",
        "price_impact_return", "Shock_spillover_j_t",
    },
}

OPTIONAL_OUTPUT_READ_COLUMNS = {
    "agent_history": [
        "Dates", "agent_id", "agent_class", "cash", "cash_required",
        "equity", "leverage", "unpaid_margin_call", "funding_shortfall_i_t",
        "margin_call_due", "margin_call_paid", "Breach_i_t", "Loss_spillover_i_t",
        "perceived_crisis_probability",
    ],
    "asset_history": [
        "Dates", "asset_id", "asset_class", "price", "aggregate_forced_sales",
        "price_impact_return", "Shock_spillover_j_t", "stabilising_buy_filled_quantity",
        "external_buy_filled_quantity", "external_sell_filled_quantity",
        "mark_to_market_loss", "current_tick_mark_to_market_loss",
        "cumulative_mark_to_market_loss", "market_depth_ratio", "sale_to_depth_ratio",
    ],
    "system_history": [
        "Dates", "aggregate_assets", "aggregate_equity", "aggregate_leverage",
        "aggregate_forced_sales", "default_count", "new_defaults",
        "maximum_price_impact", "market_depth_deterioration", "maximum_spillover_shock",
        "aggregate_unpaid_margin", "aggregate_posted_margin", "aggregate_funding_shortfall",
        "aggregate_direct_default_losses", "aggregate_bilateral_funding_withdrawal",
        "aggregate_bilateral_exposure", "remaining_stabilising_capacity",
        "external_market_cash", "external_market_inventory",
    ],
    "trade_history": [
        "Dates", "trade_type", "trade_value", "quantity", "execution_price",
        "trade_value_before_impact", "executed_trade_value",
    ],
    "default_history": [
        "Dates", "agent_class", "cascade_round",
    ],
    "simulation_summary": ["metric", "value", "description"],
    "portfolio_overlap_summary": [
        "Dates", "portfolio_similarity", "funding_similarity", "overlap_contagion_weight",
        "mean_portfolio_similarity", "mean_funding_similarity", "mean_overlap_contagion_weight",
        "max_overlap_contagion_weight",
    ],
    "scenario_metadata": ["field", "value"],
    "bilateral_exposure_history": [
        "Dates", "tick_id", "edge_id", "is_active", "exposure_value",
        "funding_repayment_requested", "funding_repayment_paid", "funding_shortfall",
        "default_loss_realised", "external_resolution_cash_paid",
    ],
}


def read_csv_resilient(input_path: str | Path, usecols: list[str] | None = None) -> pd.DataFrame:
    """
    Read CSV inputs with PyArrow first, then fall back safely.
    """

    input_path = Path(input_path)
    gc.collect()

    if usecols is not None:
        header = pd.read_csv(input_path, nrows=0).columns
        usecols = [col for col in usecols if col in header]

    kwargs = {"usecols": usecols}

    try:
        return pd.read_csv(input_path, engine="pyarrow", **kwargs)
    except Exception as pyarrow_error:
        try:
            import pyarrow.csv as pv

            table = pv.read_csv(str(input_path), usecols=usecols)
            return table.to_pandas(split_blocks=True, self_destruct=True)
        except Exception as direct_pyarrow_error:
            print(
                "PyArrow CSV read failed; falling back to pandas python engine. "
                f"PyArrow error: {pyarrow_error}. Direct PyArrow error: {direct_pyarrow_error}"
            )
            gc.collect()
            return pd.read_csv(input_path, engine="python", **kwargs)


def write_csv_chunked(
    df: pd.DataFrame,
    output_path: str | Path,
    chunksize: int = 500,
) -> None:
    """
    Write CSV output in chunks to reduce memory pressure.
    """

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, chunksize=chunksize)


def load_bilateral_exposure_history(
    path: str | Path,
    date_col: str = "Dates",
    usecols: list[str] | None = None,
) -> pd.DataFrame:
    """
    Load only the final-tick bilateral exposure rows for evaluation.
    This avoids materialising the entire 791 MB edge-history file in memory.
    """

    path = Path(path)
    if usecols is None:
        usecols = OPTIONAL_OUTPUT_READ_COLUMNS["bilateral_exposure_history"]

    tick_reader = pd.read_csv(path, usecols=["tick_id"], engine="python", chunksize=250_000)
    final_tick = 0
    for chunk in tick_reader:
        final_tick = max(final_tick, int(pd.to_numeric(chunk["tick_id"], errors="coerce").max()))

    chunk_frames = []
    for chunk in pd.read_csv(path, usecols=usecols, engine="python", chunksize=250_000):
        if "tick_id" not in chunk.columns:
            continue
        chunk_frames.append(chunk.loc[pd.to_numeric(chunk["tick_id"], errors="coerce").eq(final_tick)].copy())

    df = pd.concat(chunk_frames, ignore_index=True) if chunk_frames else pd.DataFrame(columns=usecols)

    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df[df[date_col].notna()].copy().sort_values(date_col)

    print(f"Loaded ABM output: {path}")
    return df


def load_optional_output(
    path: str | Path,
    date_col: str = "Dates",
    usecols: list[str] | None = None,
) -> pd.DataFrame:
    """
    Load an ABM output if available.
    """

    path = Path(path)

    if not path.exists():
        print(f"Optional ABM output not found: {path}")
        return pd.DataFrame()

    if path.stat().st_size == 0:
        print(f"Optional ABM output is empty: {path}")
        return pd.DataFrame()

    if path.name == ABM_BILATERAL_EXPOSURE_HISTORY_FILE.name:
        return load_bilateral_exposure_history(path, date_col=date_col, usecols=usecols)

    try:
        df = read_csv_resilient(path, usecols=usecols)
    except pd.errors.EmptyDataError:
        print(f"Optional ABM output has no parseable rows: {path}")
        return pd.DataFrame()

    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df[df[date_col].notna()].copy().sort_values(date_col)

    print(f"Loaded ABM output: {path}")

    return df


def load_abm_output_files(
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
    date_col: str = "Dates",
) -> dict[str, pd.DataFrame]:
    """
    Load all simulation output files used by the evaluation and plotting layer.
    """

    input_root = Path(input_root).expanduser()

    system_path = input_root / ABM_SYSTEM_STATE_HISTORY_FILE.name

    if not system_path.exists():
        raise FileNotFoundError(
            f"Missing {system_path}. Run build_balance_sheet_abm() before plot_abm_outputs()."
        )

    outputs = {
        "agent_history": load_optional_output(input_root / ABM_AGENT_STATE_HISTORY_FILE.name, date_col, usecols=OPTIONAL_OUTPUT_READ_COLUMNS["agent_history"]),
        "asset_history": load_optional_output(input_root / ABM_ASSET_STATE_HISTORY_FILE.name, date_col, usecols=OPTIONAL_OUTPUT_READ_COLUMNS["asset_history"]),
        "system_history": load_optional_output(system_path, date_col, usecols=OPTIONAL_OUTPUT_READ_COLUMNS["system_history"]),
        "trade_history": load_optional_output(input_root / ABM_TRADE_HISTORY_FILE.name, date_col, usecols=OPTIONAL_OUTPUT_READ_COLUMNS["trade_history"]),
        "default_history": load_optional_output(input_root / ABM_DEFAULT_HISTORY_FILE.name, date_col, usecols=OPTIONAL_OUTPUT_READ_COLUMNS["default_history"]),
        "simulation_summary": load_optional_output(input_root / ABM_SIMULATION_SUMMARY_FILE.name, date_col, usecols=OPTIONAL_OUTPUT_READ_COLUMNS["simulation_summary"]),
        "portfolio_overlap_summary": load_optional_output(input_root / ABM_PORTFOLIO_OVERLAP_SUMMARY_FILE.name, date_col, usecols=OPTIONAL_OUTPUT_READ_COLUMNS["portfolio_overlap_summary"]),
        "scenario_metadata": load_optional_output(input_root / ABM_SCENARIO_METADATA_FILE.name, date_col, usecols=OPTIONAL_OUTPUT_READ_COLUMNS["scenario_metadata"]),
        "bilateral_exposure_history": load_optional_output(input_root / ABM_BILATERAL_EXPOSURE_HISTORY_FILE.name, date_col, usecols=OPTIONAL_OUTPUT_READ_COLUMNS["bilateral_exposure_history"]),
    }

    return outputs


def validate_abm_output_contract(
    outputs: dict[str, pd.DataFrame],
) -> None:
    """Fail early when a required revised-ABM output is empty or malformed."""

    errors = []

    for output_name, required_columns in REQUIRED_OUTPUT_COLUMNS.items():
        df = outputs.get(output_name, pd.DataFrame())
        if df.empty:
            errors.append(f"{output_name} is empty")
            continue
        missing = sorted(required_columns.difference(df.columns))
        if missing:
            errors.append(f"{output_name} is missing columns: {', '.join(missing)}")

    if errors:
        raise ValueError("ABM output contract validation failed:\n- " + "\n- ".join(errors))


def numeric_series(
    df: pd.DataFrame,
    col: str,
    default: float = np.nan,
) -> pd.Series:
    """
    Safely return a numeric column.
    """

    if df.empty or col not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)

    series = pd.to_numeric(df[col], errors="coerce")
    return series.fillna(default) if not pd.isna(default) else series


def get_metadata_value(
    scenario_metadata: pd.DataFrame,
    field: str,
    default,
):
    """
    Extract a value from the scenario metadata file.
    """

    if scenario_metadata.empty:
        return default

    if "field" not in scenario_metadata.columns or "value" not in scenario_metadata.columns:
        return default

    matches = scenario_metadata[scenario_metadata["field"].astype(str) == field]

    if matches.empty:
        return default

    value = matches["value"].iloc[0]

    if pd.isna(value):
        return default

    return value


def build_run_metadata(
    outputs: dict[str, pd.DataFrame],
    input_root: str | Path,
    scenario_name: str | None = None,
    scenario_type: str | None = None,
    run_id: str | None = None,
) -> pd.DataFrame:
    """
    Build run metadata linking the output files, scenario label and run ID.
    """

    scenario_metadata = outputs.get("scenario_metadata", pd.DataFrame())

    resolved_scenario_name = scenario_name or get_metadata_value(
        scenario_metadata,
        "scenario_name",
        "baseline",
    )

    resolved_scenario_type = scenario_type or get_metadata_value(
        scenario_metadata,
        "scenario_type",
        "baseline",
    )

    if run_id is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{resolved_scenario_name}_{timestamp}"

    system_history = outputs.get("system_history", pd.DataFrame())

    metadata = {}
    if {"field", "value"}.issubset(scenario_metadata.columns):
        for _, row in scenario_metadata.iterrows():
            metadata[str(row["field"])] = row["value"]

    metadata.update({
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scenario_name": resolved_scenario_name,
        "scenario_type": resolved_scenario_type,
        "input_root": str(Path(input_root).expanduser()),
        "simulation_start_date": system_history["Dates"].min() if "Dates" in system_history.columns and not system_history.empty else np.nan,
        "simulation_end_date": system_history["Dates"].max() if "Dates" in system_history.columns and not system_history.empty else np.nan,
        "simulation_ticks": len(system_history),
    })
    metadata.setdefault("uses_empirical_conditioning", True)
    metadata.setdefault("uses_dynamic_connectedness", True)
    metadata.setdefault("uses_heterogeneous_agents", True)
    metadata.setdefault("price_formation", "orders_then_price_then_cash_and_quantity_settlement")
    metadata.setdefault("default_channels", "solvency; unpaid_margin; funding_rollover")
    metadata.setdefault(
        "reduced_form_mechanisms",
        "funding_provider; policy_authority; fundamental_investor; external_market",
    )
    metadata.setdefault("active_specialist_agents", "liquidity_provider")

    return pd.DataFrame([{"field": field, "value": value} for field, value in metadata.items()])


def find_first_event_date(
    df: pd.DataFrame,
    date_col: str,
    condition: pd.Series,
):
    """
    Return the first date where a condition is true.
    """

    if df.empty or date_col not in df.columns or len(condition) == 0:
        return pd.NaT

    local = df.copy()
    local[date_col] = pd.to_datetime(local[date_col], errors="coerce")
    local = local[local[date_col].notna()].copy()

    if len(local) != len(condition):
        condition = condition.reindex(local.index).fillna(False)

    matches = local[condition.astype(bool)]

    if matches.empty:
        return pd.NaT

    return matches[date_col].min()


def calculate_default_clustering(
    default_history: pd.DataFrame,
    date_col: str = "Dates",
) -> tuple[float, float, str]:
    """
    Calculate simple default-clustering diagnostics.

    Returns:
        maximum defaults in one tick
        largest class share among defaults
        dominant default class
    """

    if default_history.empty:
        return 0.0, 0.0, "none"

    max_tick_defaults = 0.0

    grouping_col = "tick_id" if "tick_id" in default_history.columns else date_col
    if grouping_col in default_history.columns:
        grouped = default_history.groupby(grouping_col).size()

        if not grouped.empty:
            max_tick_defaults = float(grouped.max())

    dominant_class = "unknown"
    dominant_share = 0.0

    if "agent_class" in default_history.columns and len(default_history) > 0:
        class_counts = default_history["agent_class"].astype(str).value_counts()

        if not class_counts.empty:
            dominant_class = class_counts.index[0]
            dominant_share = float(class_counts.iloc[0] / class_counts.sum())

    return max_tick_defaults, dominant_share, dominant_class


def calculate_liquidity_shortfalls(agent_history: pd.DataFrame) -> dict[str, float]:
    """Return distinct cash-buffer, margin and funding shortfall diagnostics."""

    if agent_history.empty:
        return {}

    cash_buffer_shortfall = (
        numeric_series(agent_history, "cash_required")
        - numeric_series(agent_history, "cash")
    ).clip(lower=0.0)
    unpaid_margin = numeric_series(agent_history, "unpaid_margin_call").clip(lower=0.0)
    funding_shortfall = numeric_series(agent_history, "funding_shortfall_i_t").clip(lower=0.0)
    margin_due = numeric_series(agent_history, "margin_call_due").clip(lower=0.0)
    margin_paid = numeric_series(agent_history, "margin_call_paid").clip(lower=0.0)
    posted_margin = numeric_series(agent_history, "posted_margin_cash").clip(lower=0.0)

    return {
        "maximum_individual_cash_buffer_shortfall": cash_buffer_shortfall.max(),
        "total_agent_tick_cash_buffer_shortfall": cash_buffer_shortfall.sum(min_count=1),
        "maximum_individual_unpaid_margin": unpaid_margin.max(),
        "total_agent_tick_unpaid_margin": unpaid_margin.sum(min_count=1),
        "maximum_individual_funding_shortfall": funding_shortfall.max(),
        "total_agent_tick_funding_shortfall": funding_shortfall.sum(min_count=1),
        "total_agent_tick_margin_due": margin_due.sum(min_count=1),
        "total_agent_tick_margin_paid": margin_paid.sum(min_count=1),
        "maximum_posted_margin_balance": posted_margin.max(),
    }


def summarise_trade_history(trade_history: pd.DataFrame) -> dict[str, float]:
    """Count compact and detailed events consistently and value executed fills."""

    if trade_history.empty:
        return {}

    local = trade_history.copy()
    trade_type = local.get("trade_type", pd.Series("unknown", index=local.index)).astype(str).str.lower()
    recorded_count = pd.to_numeric(
        local.get("trade_count", pd.Series(np.nan, index=local.index)), errors="coerce"
    )
    event_count = recorded_count.where(recorded_count.notna(), 1.0)

    value = pd.to_numeric(
        local.get("trade_value", pd.Series(np.nan, index=local.index)), errors="coerce"
    )
    quantity = pd.to_numeric(
        local.get("quantity", pd.Series(np.nan, index=local.index)), errors="coerce"
    )
    execution_price = pd.to_numeric(
        local.get("execution_price", pd.Series(np.nan, index=local.index)), errors="coerce"
    )
    legacy_value = pd.to_numeric(
        local.get("trade_value_before_impact", pd.Series(np.nan, index=local.index)), errors="coerce"
    )
    value = value.fillna(quantity * execution_price).fillna(legacy_value)

    forced = trade_type.str.contains("forced_sale", regex=False, na=False)
    bilateral_loss = trade_type.str.contains("bilateral_default_loss", regex=False, na=False)
    direct_loss = pd.to_numeric(
        local.get("direct_counterparty_loss", pd.Series(np.nan, index=local.index)), errors="coerce"
    )

    return {
        "recorded_event_count": event_count.sum(min_count=1),
        "executed_forced_sale_count": event_count[forced].sum(min_count=1),
        "executed_forced_sale_quantity": quantity[forced].sum(min_count=1),
        "executed_forced_sale_value": value[forced].sum(min_count=1),
        "bilateral_loss_event_count": event_count[bilateral_loss].sum(min_count=1),
        "realised_direct_counterparty_loss": direct_loss[bilateral_loss].sum(min_count=1),
    }


def calculate_asset_drawdowns(
    asset_history: pd.DataFrame,
    date_col: str = "Dates",
) -> tuple[float, float]:
    """Calculate worst opening-to-trough and peak-to-trough drawdown per asset."""

    if asset_history.empty or not {"asset_id", "price"}.issubset(asset_history.columns):
        return np.nan, np.nan

    local = asset_history.copy()
    local["price_numeric"] = pd.to_numeric(local["price"], errors="coerce")
    sort_cols = [col for col in ["asset_id", date_col, "tick_id"] if col in local.columns]
    local = local.sort_values(sort_cols)

    first_price = local.groupby("asset_id")["price_numeric"].transform("first")
    if "initial_price" in local.columns:
        explicit_initial = pd.to_numeric(local["initial_price"], errors="coerce")
        opening_price = explicit_initial.fillna(first_price)
    else:
        opening_price = first_price

    opening_drawdown = 1.0 - local["price_numeric"] / opening_price.replace(0.0, np.nan)
    running_peak = local.groupby("asset_id")["price_numeric"].cummax()
    peak_drawdown = 1.0 - local["price_numeric"] / running_peak.replace(0.0, np.nan)

    return float(opening_drawdown.max()), float(peak_drawdown.max())


def build_abm_evaluation_summary(
    system_history: pd.DataFrame,
    agent_history: pd.DataFrame,
    asset_history: pd.DataFrame,
    trade_history: pd.DataFrame,
    default_history: pd.DataFrame,
    bilateral_exposure_history: pd.DataFrame | None = None,
    portfolio_overlap_summary: pd.DataFrame | None = None,
    date_col: str = "Dates",
) -> pd.DataFrame:
    """
    Build summary metrics for baseline, benchmark and counterfactual comparison.

    The metric set follows the implementation section: aggregate forced sales,
    price impact, market-depth deterioration, contagion losses, default counts,
    default clustering, aggregate equity losses, leverage reduction, liquidity
    shortfalls and timing from empirical stress signals to simulated outcomes.
    """

    rows = []
    bilateral_exposure_history = bilateral_exposure_history if bilateral_exposure_history is not None else pd.DataFrame()
    portfolio_overlap_summary = portfolio_overlap_summary if portfolio_overlap_summary is not None else pd.DataFrame()

    def add_metric(
        metric: str,
        value,
        description: str,
        category: str = "system",
        source: str = "system_history",
    ) -> None:
        is_available = not (
            value is None
            or (not isinstance(value, str) and pd.isna(value))
        )
        rows.append({
            "metric": metric,
            "value": value,
            "category": category,
            "source": source,
            "status": "available" if is_available else "unavailable",
            "description": description,
        })

    add_metric(
        "simulation_ticks",
        len(system_history),
        "Number of simulated ABM ticks.",
        "metadata",
        "system_history",
    )

    trade_metrics = summarise_trade_history(trade_history)

    if not system_history.empty:
        aggregate_forced_sales = numeric_series(system_history, "aggregate_forced_sales")
        default_count = numeric_series(system_history, "default_count")
        new_defaults = numeric_series(system_history, "new_defaults")
        aggregate_equity = numeric_series(system_history, "aggregate_equity")
        aggregate_leverage = numeric_series(system_history, "aggregate_leverage").replace([np.inf, -np.inf], np.nan)

        add_metric(
            "maximum_submitted_forced_sale_value",
            aggregate_forced_sales.max(),
            "Largest forced-sale order value submitted in one tick.",
            "forced_sales",
        )
        add_metric(
            "total_submitted_forced_sale_value",
            aggregate_forced_sales.sum(min_count=1),
            "Total forced-sale order value submitted across all ticks.",
            "forced_sales",
        )
        executed_forced_value = trade_metrics.get("executed_forced_sale_value", np.nan)
        submitted_forced_value = aggregate_forced_sales.sum(min_count=1)
        add_metric(
            "total_executed_forced_sale_value",
            executed_forced_value,
            "Value of forced-sale orders actually filled.",
            "forced_sales",
            "trade_history",
        )
        add_metric(
            "forced_sale_value_fill_rate",
            executed_forced_value / submitted_forced_value
            if pd.notna(executed_forced_value) and submitted_forced_value > 0 else np.nan,
            "Executed forced-sale value divided by submitted forced-sale value.",
            "forced_sales",
            "system_history; trade_history",
        )
        add_metric(
            "worst_price_impact_return",
            numeric_series(system_history, "maximum_price_impact").min(),
            "Most negative price-impact return across the system.",
            "price_impact",
        )
        add_metric(
            "maximum_market_depth_deterioration",
            numeric_series(system_history, "market_depth_deterioration").max(),
            "Largest market-depth deterioration.",
            "liquidity",
        )
        add_metric(
            "worst_spillover_shock",
            numeric_series(system_history, "maximum_spillover_shock").min(),
            "Most negative connectedness spillover shock.",
            "contagion",
        )
        add_metric(
            "maximum_aggregate_unpaid_margin",
            numeric_series(system_history, "aggregate_unpaid_margin").max(),
            "Largest aggregate unpaid margin balance after settlement.",
            "constraints",
        )
        add_metric(
            "maximum_aggregate_posted_margin",
            numeric_series(system_history, "aggregate_posted_margin").max(),
            "Largest aggregate posted-margin balance.",
            "constraints",
        )
        add_metric(
            "maximum_aggregate_funding_shortfall",
            numeric_series(system_history, "aggregate_funding_shortfall").max(),
            "Largest aggregate bilateral funding-repayment shortfall.",
            "constraints",
        )
        add_metric(
            "final_cumulative_direct_bilateral_default_loss",
            numeric_series(system_history, "aggregate_direct_default_losses").iloc[-1]
            if "aggregate_direct_default_losses" in system_history.columns else np.nan,
            "Cumulative direct counterparty loss at the final tick.",
            "bilateral_network",
        )
        add_metric(
            "maximum_bilateral_funding_withdrawal",
            numeric_series(system_history, "aggregate_bilateral_funding_withdrawal").max(),
            "Largest direct bilateral funding withdrawal in a single tick.",
            "bilateral_network",
        )
        add_metric(
            "final_bilateral_exposure",
            numeric_series(system_history, "aggregate_bilateral_exposure").iloc[-1] if "aggregate_bilateral_exposure" in system_history.columns else np.nan,
            "Remaining active bilateral exposure at the final tick.",
            "bilateral_network",
        )
        add_metric(
            "final_default_count",
            default_count.iloc[-1],
            "Cumulative default count at the final tick.",
            "defaults",
        )
        add_metric(
            "total_new_defaults",
            new_defaults.sum(min_count=1),
            "Total new defaults recorded across the simulation.",
            "defaults",
        )
        add_metric(
            "minimum_aggregate_equity",
            aggregate_equity.min(),
            "Lowest aggregate equity.",
            "balance_sheet",
        )
        add_metric(
            "final_aggregate_equity",
            aggregate_equity.iloc[-1],
            "Aggregate equity at the final tick.",
            "balance_sheet",
        )

        if len(aggregate_equity) > 1:
            add_metric(
                "aggregate_equity_loss_from_first_recorded_tick",
                aggregate_equity.iloc[0] - aggregate_equity.iloc[-1],
                "Loss of aggregate equity between the first recorded and final tick; this is not an opening-state measure unless tick zero is recorded.",
                "balance_sheet",
            )

        if len(aggregate_leverage.dropna()) > 1:
            add_metric(
                "aggregate_leverage_reduction_from_peak",
                aggregate_leverage.max() - aggregate_leverage.iloc[-1],
                "Reduction in aggregate leverage from peak to final tick.",
                "balance_sheet",
            )
            add_metric(
                "maximum_aggregate_leverage",
                aggregate_leverage.max(),
                "Highest aggregate leverage.",
                "balance_sheet",
            )

        stress_col = None

        for candidate in ["public_crisis_probability", "constraint_intensity"]:
            if candidate in system_history.columns:
                stress_col = candidate
                break

        if stress_col is not None:
            stress_condition = numeric_series(system_history, stress_col).ge(0.70)
            first_stress = find_first_event_date(system_history, date_col, stress_condition)
        else:
            first_stress = pd.NaT

        first_forced_sale = find_first_event_date(
            system_history,
            date_col,
            aggregate_forced_sales.gt(0),
        )

        first_default = find_first_event_date(
            system_history,
            date_col,
            new_defaults.gt(0),
        )

        if pd.notna(first_stress) and pd.notna(first_forced_sale):
            add_metric(
                "days_from_empirical_stress_to_forced_sales",
                (first_forced_sale - first_stress).days,
                "Calendar days between first high empirical stress signal and first simulated forced-sale tick.",
                "timing",
            )

        if pd.notna(first_stress) and pd.notna(first_default):
            add_metric(
                "days_from_empirical_stress_to_defaults",
                (first_default - first_stress).days,
                "Calendar days between first high empirical stress signal and first simulated default tick.",
                "timing",
            )

        initial_capacity = numeric_series(system_history, "remaining_stabilising_capacity").iloc[0] if "remaining_stabilising_capacity" in system_history.columns else np.nan
        final_capacity = numeric_series(system_history, "remaining_stabilising_capacity").iloc[-1] if "remaining_stabilising_capacity" in system_history.columns else np.nan
        add_metric(
            "stabilising_capacity_used",
            initial_capacity - final_capacity if pd.notna(initial_capacity) and pd.notna(final_capacity) else np.nan,
            "Reduction in reduced-form stabilising-demand capacity over the run.",
            "market_support",
        )
        add_metric(
            "final_remaining_stabilising_capacity",
            final_capacity,
            "Stabilising-demand capacity remaining at the final tick.",
            "market_support",
        )
        add_metric(
            "final_external_market_cash",
            numeric_series(system_history, "external_market_cash").iloc[-1]
            if "external_market_cash" in system_history.columns else np.nan,
            "Reduced-form external market cash at the final tick.",
            "market_support",
        )
        add_metric(
            "final_external_market_inventory",
            numeric_series(system_history, "external_market_inventory").iloc[-1]
            if "external_market_inventory" in system_history.columns else np.nan,
            "Reduced-form external market inventory at the final tick.",
            "market_support",
        )

    if not agent_history.empty:
        add_metric(
            "maximum_agent_leverage",
            numeric_series(agent_history, "leverage").replace([np.inf, -np.inf], np.nan).max(),
            "Maximum leverage reached by any agent.",
            "agent",
        )
        add_metric(
            "maximum_constraint_breach",
            numeric_series(agent_history, "Breach_i_t").max(),
            "Maximum total constraint breach faced by any agent.",
            "agent",
        )
        add_metric(
            "maximum_agent_spillover_loss",
            numeric_series(agent_history, "Loss_spillover_i_t").max(),
            "Maximum connectedness spillover loss for any agent in one tick.",
            "contagion",
        )
        add_metric(
            "total_agent_spillover_losses",
            numeric_series(agent_history, "Loss_spillover_i_t").sum(),
            "Total agent-level connectedness spillover losses across the simulation.",
            "contagion",
        )

        for metric, value in calculate_liquidity_shortfalls(agent_history).items():
            add_metric(
                metric,
                value,
                metric.replace("_", " ").capitalize() + ".",
                "liquidity_and_funding",
                "agent_history",
            )

        margin_due = numeric_series(agent_history, "margin_call_due").sum(min_count=1)
        margin_paid = numeric_series(agent_history, "margin_call_paid").sum(min_count=1)
        add_metric(
            "margin_payment_rate",
            margin_paid / margin_due if pd.notna(margin_due) and margin_due > 0 else np.nan,
            "Aggregate margin paid divided by aggregate margin due across recorded agent ticks.",
            "constraints",
            "agent_history",
        )

    if not asset_history.empty:
        price = numeric_series(asset_history, "price", default=np.nan)
        add_metric(
            "minimum_asset_price",
            price.min(),
            "Lowest simulated asset price.",
            "asset",
        )

        opening_drawdown, peak_drawdown = calculate_asset_drawdowns(asset_history, date_col)
        add_metric(
            "largest_asset_opening_to_trough_drawdown",
            opening_drawdown,
            "Largest asset-specific drawdown from that asset's opening or first observed price.",
            "asset",
            "asset_history",
        )
        add_metric(
            "largest_asset_peak_to_trough_drawdown",
            peak_drawdown,
            "Largest within-asset peak-to-trough drawdown.",
            "asset",
            "asset_history",
        )

        add_metric(
            "maximum_asset_submitted_forced_sale_value",
            numeric_series(asset_history, "aggregate_forced_sales").max(),
            "Largest submitted forced-sale value for one asset in one tick.",
            "forced_sales",
        )
        add_metric(
            "maximum_mark_to_market_loss",
            numeric_series(asset_history, "mark_to_market_loss").max(),
            "Largest asset-level mark-to-market loss in one tick.",
            "asset",
        )

        stabilising_value = (
            numeric_series(asset_history, "stabilising_buy_filled_quantity")
            * numeric_series(asset_history, "price")
        ).sum(min_count=1)
        external_buy_value = (
            numeric_series(asset_history, "external_buy_filled_quantity")
            * numeric_series(asset_history, "price")
        ).sum(min_count=1)
        external_sell_value = (
            numeric_series(asset_history, "external_sell_filled_quantity")
            * numeric_series(asset_history, "price")
        ).sum(min_count=1)
        for metric, value, description in [
            ("total_stabilising_demand_fill_value", stabilising_value, "Value absorbed by reduced-form stabilising demand."),
            ("total_external_market_buy_fill_value", external_buy_value, "Value purchased by the reduced-form external market."),
            ("total_external_market_sell_fill_value", external_sell_value, "Value sold by the reduced-form external market."),
        ]:
            add_metric(metric, value, description, "market_support", "asset_history")

    max_tick_defaults, dominant_default_share, dominant_default_class = calculate_default_clustering(default_history, date_col)

    add_metric(
        "maximum_defaults_in_one_tick",
        max_tick_defaults,
        "Largest number of defaults occurring in the same simulation tick.",
        "defaults",
    )
    add_metric(
        "dominant_default_class_share",
        dominant_default_share,
        "Share of defaults accounted for by the most common defaulting agent class.",
        "defaults",
    )
    add_metric(
        "dominant_default_class",
        dominant_default_class,
        "Agent class with the largest share of default events.",
        "defaults",
    )

    for metric, value in trade_metrics.items():
        add_metric(
            metric,
            value,
            metric.replace("_", " ").capitalize() + ".",
            "trades_and_losses",
            "trade_history",
        )

    add_metric(
        "default_rows",
        len(default_history),
        "Number of default-event records.",
        "metadata",
        "default_history",
    )

    if not default_history.empty and "cascade_round" in default_history.columns:
        add_metric(
            "maximum_default_cascade_round",
            numeric_series(default_history, "cascade_round").max(),
            "Deepest endogenous default-propagation round reached.",
            "defaults",
            "default_history",
        )

    if not bilateral_exposure_history.empty:
        bilateral = bilateral_exposure_history.copy()
        final_tick = numeric_series(bilateral, "tick_id").max()
        final_rows = bilateral[numeric_series(bilateral, "tick_id").eq(final_tick)]
        final_exposure = numeric_series(final_rows, "exposure_value").sum(min_count=1)
        largest_exposure = numeric_series(final_rows, "exposure_value").max()
        bilateral_metrics = [
            ("final_active_bilateral_edges", numeric_series(final_rows, "is_active").sum(min_count=1), "Number of active lender-borrower edges at the final recorded tick."),
            ("final_bilateral_exposure", final_exposure, "Bilateral exposure outstanding at the final recorded tick."),
            ("final_largest_edge_exposure_share", largest_exposure / final_exposure if pd.notna(final_exposure) and final_exposure > 0 else np.nan, "Largest final bilateral edge as a share of total final exposure."),
            ("total_funding_repayment_requested", numeric_series(bilateral, "funding_repayment_requested").sum(min_count=1), "Total bilateral funding repayment requested across edge ticks."),
            ("total_funding_repayment_paid", numeric_series(bilateral, "funding_repayment_paid").sum(min_count=1), "Total bilateral funding repayment paid across edge ticks."),
            ("total_bilateral_funding_shortfall", numeric_series(bilateral, "funding_shortfall").sum(min_count=1), "Total bilateral funding shortfall across edge ticks."),
            ("total_realised_bilateral_default_loss", numeric_series(bilateral, "default_loss_realised").sum(min_count=1), "Total direct loss realised on bilateral edges."),
            ("total_external_resolution_cash", numeric_series(bilateral, "external_resolution_cash_paid").sum(min_count=1), "Cash supplied by the external resolution mechanism."),
        ]
        for metric, value, description in bilateral_metrics:
            add_metric(metric, value, description, "bilateral_network", "bilateral_exposure_history")

    if not portfolio_overlap_summary.empty:
        add_metric(
            "maximum_overlap_contagion_weight",
            numeric_series(portfolio_overlap_summary, "max_overlap_contagion_weight").max(),
            "Maximum portfolio-overlap contagion weight recorded.",
            "overlap_network",
            "portfolio_overlap_summary",
        )
        add_metric(
            "maximum_mean_portfolio_similarity",
            numeric_series(portfolio_overlap_summary, "mean_portfolio_similarity").max(),
            "Maximum cross-agent mean portfolio similarity.",
            "overlap_network",
            "portfolio_overlap_summary",
        )

    return pd.DataFrame(rows)


def build_abm_output_manifest(
    outputs: dict[str, pd.DataFrame],
    input_root: str | Path,
) -> pd.DataFrame:
    """
    Build an output manifest recording available simulation outputs.
    """

    input_root = Path(input_root).expanduser()

    file_map = {
        "agent_history": ABM_AGENT_STATE_HISTORY_FILE.name,
        "asset_history": ABM_ASSET_STATE_HISTORY_FILE.name,
        "system_history": ABM_SYSTEM_STATE_HISTORY_FILE.name,
        "trade_history": ABM_TRADE_HISTORY_FILE.name,
        "default_history": ABM_DEFAULT_HISTORY_FILE.name,
        "simulation_summary": ABM_SIMULATION_SUMMARY_FILE.name,
        "portfolio_overlap_summary": ABM_PORTFOLIO_OVERLAP_SUMMARY_FILE.name,
        "scenario_metadata": ABM_SCENARIO_METADATA_FILE.name,
        "bilateral_exposure_history": ABM_BILATERAL_EXPOSURE_HISTORY_FILE.name,
    }

    descriptions = {
        "agent_history": "Agent-level balance sheets, breaches, beliefs, forced-sale status and default status.",
        "asset_history": "Asset-level prices, market depth, selling pressure, price impact and spillover shocks.",
        "system_history": "System-level aggregate outcomes for each simulation tick.",
        "trade_history": "Compact forced-sale and counterparty-loss event summaries by tick.",
        "default_history": "Solvency and liquidity default events.",
        "simulation_summary": "Compact summary produced by the simulation engine.",
        "portfolio_overlap_summary": "Compact portfolio-similarity, funding-similarity and overlap-contagion diagnostics.",
        "scenario_metadata": "Run metadata used for reproducibility.",
        "bilateral_exposure_history": "Directed bilateral counterparty exposure history with funding withdrawals and realised default losses.",
    }

    rows = []

    for name, df in outputs.items():
        filename = file_map.get(name, "")
        file_path = input_root / filename if filename else ""

        file_exists = bool(filename) and Path(file_path).exists()
        rows.append({
            "output": name,
            "file": filename,
            "file_path": str(file_path),
            "rows": len(df),
            "columns": len(df.columns) if not df.empty else 0,
            "available": file_exists,
            "file_exists": file_exists,
            "has_rows": not df.empty,
            "description": descriptions.get(name, "ABM output file."),
        })

    return pd.DataFrame(rows)


def save_reproducibility_database(
    database_path: str | Path,
    run_metadata: pd.DataFrame,
    evaluation_summary: pd.DataFrame,
    output_manifest: pd.DataFrame,
) -> None:
    """
    Save lightweight SQLite tables for reproducibility without erasing prior runs.

    Tables:
        Runs
        Scenarios
        Parameters
        Outputs
        SummaryMetrics
    """

    def sqlite_safe_value(value):
        if isinstance(value, (pd.Timestamp, datetime)):
            return value.isoformat()
        if isinstance(value, np.generic):
            return value.item()
        return value

    def sqlite_safe_frame(df: pd.DataFrame) -> pd.DataFrame:
        return df.map(sqlite_safe_value)

    database_path = Path(database_path)
    database_path.parent.mkdir(parents=True, exist_ok=True)

    run_id = get_metadata_value(run_metadata, "run_id", f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    scenario_name = get_metadata_value(run_metadata, "scenario_name", "baseline")
    scenario_type = get_metadata_value(run_metadata, "scenario_type", "baseline")
    timestamp_utc = get_metadata_value(run_metadata, "timestamp_utc", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    random_seed = get_metadata_value(run_metadata, "random_seed", np.nan)

    runs = pd.DataFrame([{
        "run_id": run_id,
        "timestamp_utc": timestamp_utc,
        "scenario_name": scenario_name,
        "scenario_type": scenario_type,
        "random_seed": random_seed,
    }])

    scenarios = pd.DataFrame([{
        "run_id": run_id,
        "scenario_name": scenario_name,
        "scenario_type": scenario_type,
        "description": "Baseline, benchmark, robustness or counterfactual ABM run.",
    }])

    parameters = run_metadata.copy()
    parameters.insert(0, "run_id", run_id)

    outputs = output_manifest.copy()
    outputs.insert(0, "run_id", run_id)

    metrics = evaluation_summary.copy()
    metrics.insert(0, "run_id", run_id)

    def sqlite_column_type(series: pd.Series) -> str:
        if pd.api.types.is_bool_dtype(series) or pd.api.types.is_integer_dtype(series):
            return "INTEGER"
        if pd.api.types.is_numeric_dtype(series):
            return "REAL"
        return "TEXT"

    def upsert_run_frame(conn: sqlite3.Connection, table: str, frame: pd.DataFrame) -> None:
        frame = sqlite_safe_frame(frame)
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone() is not None

        if not exists:
            frame.to_sql(table, conn, if_exists="fail", index=False)
            return

        existing_columns = {
            row[1] for row in conn.execute(f'SELECT * FROM pragma_table_info("{table}")')
        }
        for column in frame.columns:
            if column not in existing_columns:
                column_type = sqlite_column_type(frame[column])
                escaped = column.replace('"', '""')
                conn.execute(f'ALTER TABLE "{table}" ADD COLUMN "{escaped}" {column_type}')

        conn.execute(f'DELETE FROM "{table}" WHERE run_id = ?', (str(run_id),))
        frame.to_sql(table, conn, if_exists="append", index=False)

    with sqlite3.connect(database_path) as conn:
        conn.execute("BEGIN")
        upsert_run_frame(conn, "Runs", runs)
        upsert_run_frame(conn, "Scenarios", scenarios)
        upsert_run_frame(conn, "Parameters", parameters)
        upsert_run_frame(conn, "Outputs", outputs)
        upsert_run_frame(conn, "SummaryMetrics", metrics)
        conn.commit()

    print(f"Saved ABM reproducibility database: {database_path}")


def shade_regimes(
    ax,
    system_history: pd.DataFrame,
    date_col: str = "Dates",
) -> None:
    """
    Lightly shade crisis periods if a regime column is available.
    """

    if system_history.empty or date_col not in system_history.columns:
        return

    regime_col = None

    for col in ["threshold_regime", "abm_constraint_state"]:
        if col in system_history.columns:
            regime_col = col
            break

    if regime_col is None:
        return

    local = system_history[[date_col, regime_col]].copy()
    local[regime_col] = local[regime_col].astype(str).str.lower()

    crisis_mask = local[regime_col].str.contains("crisis|severe", regex=True, na=False)

    if not crisis_mask.any():
        return

    dates = pd.to_datetime(local[date_col], errors="coerce")

    start = None
    previous_date = None

    for date, is_crisis in zip(dates, crisis_mask):
        if is_crisis and start is None:
            start = date
        if not is_crisis and start is not None:
            ax.axvspan(start, previous_date, alpha=0.12)
            start = None
        previous_date = date

    if start is not None and previous_date is not None:
        ax.axvspan(start, previous_date, alpha=0.12)


def plot_system_outputs(
    system_history: pd.DataFrame,
    output_path: str | Path = ABM_SYSTEM_GRAPH_FILE,
    date_col: str = "Dates",
    smoothing_window: int = 15,
) -> None:
    """
    Plot system-level ABM outcomes.
    """

    if system_history.empty:
        print("System history is empty. Skipping system plot.")
        return

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = system_history.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df[df[date_col].notna()].copy().sort_values(date_col)

    fig, axes = plt.subplots(4, 1, figsize=(13, 12), sharex=True)

    ax = axes[0]
    if "aggregate_equity" in df.columns:
        ax.plot(df[date_col], numeric_series(df, "aggregate_equity"), linewidth=1.1, label="Aggregate equity")
    if "aggregate_assets" in df.columns:
        ax.plot(df[date_col], numeric_series(df, "aggregate_assets"), linewidth=1.1, label="Aggregate assets")
    shade_regimes(ax, df, date_col)
    ax.set_title("Panel A. Aggregate Balance-Sheet Outcomes")
    ax.set_ylabel("Value")
    ax.legend(loc="best", frameon=False, fontsize=8)

    ax = axes[1]
    for col, label in [
        ("aggregate_forced_sales", "Submitted forced-sale value"),
        ("aggregate_unpaid_margin", "Unpaid margin"),
        ("aggregate_funding_shortfall", "Funding shortfall"),
    ]:
        if col in df.columns:
            series = numeric_series(df, col).rolling(smoothing_window, min_periods=1).mean()
            ax.plot(df[date_col], series, linewidth=1.1, label=label)
    shade_regimes(ax, df, date_col)
    ax.set_title("Panel B. Submitted Liquidations and Unpaid Obligations")
    ax.set_ylabel("Value")
    ax.legend(loc="best", frameon=False, fontsize=8)

    ax = axes[2]
    for col, label in [
        ("maximum_price_impact", "Worst price impact"),
        ("maximum_spillover_shock", "Worst spillover shock"),
    ]:
        if col in df.columns:
            series = numeric_series(df, col).rolling(smoothing_window, min_periods=1).mean()
            ax.plot(df[date_col], series, linewidth=1.1, label=label)
    ax.axhline(0.0, linestyle="--", linewidth=0.8)
    shade_regimes(ax, df, date_col)
    ax.set_title("Panel C. Price Impact and Connectedness Spillovers")
    ax.set_ylabel("Return")
    ax.legend(loc="best", frameon=False, fontsize=8)

    ax = axes[3]
    if "default_count" in df.columns:
        ax.plot(df[date_col], numeric_series(df, "default_count"), linewidth=1.1, label="Default count")
    if "market_depth_deterioration" in df.columns:
        ax.plot(df[date_col], numeric_series(df, "market_depth_deterioration"), linewidth=1.1, label="Market-depth deterioration")
    shade_regimes(ax, df, date_col)
    ax.set_title("Panel D. Defaults and Market-Depth Deterioration")
    ax.set_ylabel("Count / Share")
    ax.set_xlabel("Date")
    ax.legend(loc="best", frameon=False, fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()

    print(f"Generated PNG: {output_path.resolve()}")


def plot_asset_price_paths(
    asset_history: pd.DataFrame,
    output_path: str | Path = ABM_ASSET_PRICE_GRAPH_FILE,
    date_col: str = "Dates",
) -> None:
    """
    Plot simulated asset price paths.
    """

    if asset_history.empty or "price" not in asset_history.columns:
        print("Asset history is empty or missing prices. Skipping asset price plot.")
        return

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = asset_history.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df[df[date_col].notna()].copy().sort_values(date_col)

    has_holdings = "remaining_holding_share" in df.columns
    if has_holdings:
        fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
        price_ax, holdings_ax = axes
    else:
        fig, price_ax = plt.subplots(figsize=(13, 6))
        holdings_ax = None

    for asset_class, group in df.groupby("asset_class"):
        price_ax.plot(group[date_col], numeric_series(group, "price"), linewidth=1.1, label=str(asset_class))
        if holdings_ax is not None:
            holdings_ax.plot(
                group[date_col],
                100.0 * numeric_series(group, "remaining_holding_share"),
                linewidth=1.1,
                label=str(asset_class),
            )

    price_ax.set_title("Panel A. Simulated Asset Price Paths" if has_holdings else "Simulated Asset Price Paths")
    price_ax.set_ylabel("Price")
    price_ax.legend(loc="best", frameon=False, fontsize=8)
    if holdings_ax is not None:
        holdings_ax.set_title("Panel B. Remaining ABM Agent Holdings")
        holdings_ax.set_ylabel("Percent of opening holdings")
        holdings_ax.set_xlabel("Date")
        holdings_ax.set_ylim(bottom=0.0, top=105.0)
    else:
        price_ax.set_xlabel("Date")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()

    print(f"Generated PNG: {output_path.resolve()}")


def plot_asset_stress_outputs(
    asset_history: pd.DataFrame,
    output_path: str | Path = ABM_ASSET_STRESS_GRAPH_FILE,
    date_col: str = "Dates",
    smoothing_window: int = 15,
) -> None:
    """
    Plot asset-level forced sales, price impact and spillover shocks.
    """

    if asset_history.empty:
        print("Asset history is empty. Skipping asset stress plot.")
        return

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = asset_history.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df[df[date_col].notna()].copy().sort_values(date_col)

    grouped = df.groupby(date_col, as_index=False).agg(
        aggregate_forced_sales=("aggregate_forced_sales", "sum"),
        worst_price_impact_return=("price_impact_return", "min"),
        worst_spillover_shock=("Shock_spillover_j_t", "min"),
        maximum_sale_to_depth_ratio=("sale_to_depth_ratio", "max"),
        minimum_market_depth_ratio=("market_depth_ratio", "min"),
        current_tick_mark_to_market_loss=("current_tick_mark_to_market_loss", "sum"),
        cumulative_mark_to_market_loss=("cumulative_mark_to_market_loss", "sum"),
    )

    fig, axes = plt.subplots(4, 1, figsize=(13, 13), sharex=True)

    ax = axes[0]
    ax.plot(
        grouped[date_col],
        numeric_series(grouped, "aggregate_forced_sales").rolling(smoothing_window, min_periods=1).mean(),
        linewidth=1.1,
    )
    ax.set_title("Panel A. Aggregate Asset Forced Sales")
    ax.set_ylabel("Value")

    ax = axes[1]
    for col, label in [
        ("worst_price_impact_return", "Worst price impact"),
        ("worst_spillover_shock", "Worst spillover shock"),
    ]:
        ax.plot(
            grouped[date_col],
            numeric_series(grouped, col).rolling(smoothing_window, min_periods=1).mean(),
            linewidth=1.1,
            label=label,
        )
    ax.axhline(0.0, linestyle="--", linewidth=0.8)
    ax.set_title("Panel B. Price Impact and Spillover Shocks")
    ax.set_ylabel("Return")
    ax.legend(loc="best", frameon=False, fontsize=8)

    ax = axes[2]
    ax.plot(
        grouped[date_col],
        numeric_series(grouped, "maximum_sale_to_depth_ratio").rolling(smoothing_window, min_periods=1).mean(),
        linewidth=1.1,
        label="Maximum sale-to-depth ratio",
    )
    ax.plot(
        grouped[date_col],
        numeric_series(grouped, "minimum_market_depth_ratio"),
        linewidth=1.1,
        label="Minimum remaining depth share",
    )
    ax.set_title("Panel C. Sale Pressure Relative to Market Depth")
    ax.set_ylabel("Ratio / Share")
    ax.legend(loc="best", frameon=False, fontsize=8)

    ax = axes[3]
    ax.plot(
        grouped[date_col],
        numeric_series(grouped, "current_tick_mark_to_market_loss").rolling(smoothing_window, min_periods=1).mean(),
        linewidth=1.1,
        label="Current-tick loss (flow)",
    )
    ax.plot(
        grouped[date_col],
        numeric_series(grouped, "cumulative_mark_to_market_loss"),
        linewidth=1.1,
        label="Loss relative to opening holdings (level)",
    )
    ax.set_title("Panel D. Agent-Holding Mark-to-Market Losses")
    ax.set_ylabel("Value")
    ax.set_xlabel("Date")
    ax.legend(loc="best", frameon=False, fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()

    print(f"Generated PNG: {output_path.resolve()}")


def plot_agent_outputs(
    agent_history: pd.DataFrame,
    output_path: str | Path = ABM_AGENT_GRAPH_FILE,
    date_col: str = "Dates",
    smoothing_window: int = 15,
) -> None:
    """
    Plot agent-level balance-sheet and constraint outcomes.
    """

    if agent_history.empty:
        print("Agent history is empty. Skipping agent plot.")
        return

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = agent_history.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df[df[date_col].notna()].copy().sort_values(date_col)

    grouped = df.groupby(date_col, as_index=False).agg(
        mean_leverage=("leverage", "mean"),
        max_leverage=("leverage", "max"),
        mean_breach=("Breach_i_t", "mean"),
        max_breach=("Breach_i_t", "max"),
        aggregate_spillover_loss=("Loss_spillover_i_t", "sum"),
        mean_perceived_crisis_probability=("perceived_crisis_probability", "mean"),
    )

    if "cash_required" in df.columns and "cash" in df.columns:
        local = df.copy()
        local["cash_buffer_shortfall"] = (
            numeric_series(local, "cash_required")
            - numeric_series(local, "cash")
        ).clip(lower=0.0)
        local["unpaid_margin"] = numeric_series(local, "unpaid_margin_call").clip(lower=0.0)
        local["funding_shortfall"] = numeric_series(local, "funding_shortfall_i_t").clip(lower=0.0)
        shortfall_grouped = local.groupby(date_col, as_index=False)[
            ["cash_buffer_shortfall", "unpaid_margin", "funding_shortfall"]
        ].sum()
        grouped = grouped.merge(shortfall_grouped, on=date_col, how="left")
    else:
        grouped["cash_buffer_shortfall"] = np.nan
        grouped["unpaid_margin"] = np.nan
        grouped["funding_shortfall"] = np.nan

    fig, axes = plt.subplots(4, 1, figsize=(13, 12), sharex=True)

    ax = axes[0]
    for col, label in [
        ("mean_leverage", "Mean leverage"),
        ("max_leverage", "Maximum leverage"),
    ]:
        ax.plot(
            grouped[date_col],
            numeric_series(grouped, col).rolling(smoothing_window, min_periods=1).mean(),
            linewidth=1.1,
            label=label,
        )
    ax.set_title("Panel A. Agent Leverage")
    ax.set_ylabel("Leverage")
    ax.legend(loc="best", frameon=False, fontsize=8)

    ax = axes[1]
    for col, label in [
        ("mean_breach", "Mean breach"),
        ("max_breach", "Maximum breach"),
    ]:
        ax.plot(
            grouped[date_col],
            numeric_series(grouped, col).rolling(smoothing_window, min_periods=1).mean(),
            linewidth=1.1,
            label=label,
        )
    ax.set_title("Panel B. Constraint Breaches")
    ax.set_ylabel("Breach")
    ax.legend(loc="best", frameon=False, fontsize=8)

    ax = axes[2]
    for col, label in [
        ("cash_buffer_shortfall", "Cash-buffer shortfall"),
        ("unpaid_margin", "Unpaid margin"),
        ("funding_shortfall", "Funding-repayment shortfall"),
    ]:
        ax.plot(
            grouped[date_col],
            numeric_series(grouped, col).rolling(smoothing_window, min_periods=1).mean(),
            linewidth=1.1,
            label=label,
        )
    ax.set_title("Panel C. Distinct Liquidity and Funding Shortfalls")
    ax.set_ylabel("Value")
    ax.legend(loc="best", frameon=False, fontsize=8)

    ax = axes[3]
    for col, label in [
        ("aggregate_spillover_loss", "Aggregate spillover loss"),
        ("mean_perceived_crisis_probability", "Mean perceived crisis probability"),
    ]:
        ax.plot(
            grouped[date_col],
            numeric_series(grouped, col).rolling(smoothing_window, min_periods=1).mean(),
            linewidth=1.1,
            label=label,
        )
    ax.set_title("Panel D. Beliefs and Spillover Losses")
    ax.set_ylabel("Value / Probability")
    ax.set_xlabel("Date")
    ax.legend(loc="best", frameon=False, fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()

    print(f"Generated PNG: {output_path.resolve()}")


def plot_default_and_trade_outputs(
    system_history: pd.DataFrame,
    trade_history: pd.DataFrame,
    default_history: pd.DataFrame,
    output_path: str | Path = ABM_DEFAULT_GRAPH_FILE,
    date_col: str = "Dates",
    smoothing_window: int = 15,
) -> None:
    """
    Plot default and forced-sale diagnostics.
    """

    if system_history.empty:
        print("System history is empty. Skipping default/trade plot.")
        return

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    system = system_history.copy()
    system[date_col] = pd.to_datetime(system[date_col], errors="coerce")
    system = system[system[date_col].notna()].copy().sort_values(date_col)

    # panel c may be categorical while panels a/b use calendar dates.
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=False)

    ax = axes[0]
    if "default_count" in system.columns:
        ax.plot(system[date_col], numeric_series(system, "default_count"), linewidth=1.1, label="Default count")
    if "new_defaults" in system.columns:
        ax.plot(system[date_col], numeric_series(system, "new_defaults"), linewidth=1.1, label="New defaults")
    ax.set_title("Panel A. Default Dynamics")
    ax.set_ylabel("Count")
    ax.legend(loc="best", frameon=False, fontsize=8)

    ax = axes[1]
    if "aggregate_forced_sales" in system.columns:
        ax.plot(
            system[date_col],
            numeric_series(system, "aggregate_forced_sales").rolling(smoothing_window, min_periods=1).mean(),
            linewidth=1.1,
            label="Submitted forced-sale value",
        )
    if "aggregate_unpaid_margin" in system.columns:
        ax.plot(
            system[date_col],
            numeric_series(system, "aggregate_unpaid_margin").rolling(smoothing_window, min_periods=1).mean(),
            linewidth=1.1,
            label="Unpaid margin",
        )
    if "aggregate_funding_shortfall" in system.columns:
        ax.plot(
            system[date_col],
            numeric_series(system, "aggregate_funding_shortfall").rolling(smoothing_window, min_periods=1).mean(),
            linewidth=1.1,
            label="Funding shortfall",
        )
    ax.set_title("Panel B. Submitted Forced Sales and Unpaid Obligations")
    ax.set_ylabel("Value")
    ax.legend(loc="best", frameon=False, fontsize=8)

    ax = axes[2]
    if not default_history.empty and "agent_class" in default_history.columns:
        default_counts = default_history["agent_class"].astype(str).value_counts()
        labels = list(default_counts.index)
        values = list(default_counts.values)
        ax.bar(labels, values)
        ax.tick_params(axis="x", rotation=30)
        ax.set_title("Panel C. Default Clustering by Agent Class")
        ax.set_ylabel("Defaults")
    elif not trade_history.empty:
        trade = trade_history.copy()
        trade[date_col] = pd.to_datetime(trade[date_col], errors="coerce")
        trade = trade[trade[date_col].notna()].copy()
        trade_type = trade.get("trade_type", pd.Series("", index=trade.index)).astype(str).str.lower()
        trade = trade[trade_type.str.contains("forced_sale", regex=False, na=False)].copy()
        missing = pd.Series(np.nan, index=trade.index)
        value = pd.to_numeric(trade.get("trade_value", missing), errors="coerce")
        quantity = pd.to_numeric(trade.get("quantity", missing), errors="coerce")
        execution_price = pd.to_numeric(trade.get("execution_price", missing), errors="coerce")
        legacy_value = pd.to_numeric(trade.get("trade_value_before_impact", missing), errors="coerce")
        trade["executed_trade_value"] = value.fillna(quantity * execution_price).fillna(legacy_value)
        trade_grouped = trade.groupby(date_col, as_index=False)["executed_trade_value"].sum()
        ax.plot(
            trade_grouped[date_col],
            numeric_series(trade_grouped, "executed_trade_value").rolling(smoothing_window, min_periods=1).mean(),
            linewidth=1.1,
            label="Executed forced-sale value",
        )
        ax.set_title("Panel C. Recorded Forced-Sale Trades")
        ax.set_ylabel("Value")
    else:
        ax.set_title("Panel C. Default Clustering by Agent Class")
        ax.set_ylabel("Defaults")
    ax.set_xlabel("Date / Agent class")

    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()

    print(f"Generated PNG: {output_path.resolve()}")


def plot_portfolio_overlap_network_summary(
    portfolio_overlap_summary: pd.DataFrame,
    output_path: str | Path = ABM_NETWORK_GRAPH_FILE,
    date_col: str = "Dates",
    smoothing_window: int = 15,
) -> None:
    """
    Plot summary diagnostics for the portfolio-overlap network.
    """

    if portfolio_overlap_summary.empty:
        print("Portfolio overlap summary is empty. Skipping overlap summary plot.")
        return

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = portfolio_overlap_summary.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df[df[date_col].notna()].copy().sort_values(date_col)

    summary_cols = [
        "mean_portfolio_similarity",
        "mean_funding_similarity",
        "mean_overlap_contagion_weight",
        "max_overlap_contagion_weight",
    ]

    if all(col in df.columns for col in summary_cols):
        grouped = df[[date_col] + summary_cols].copy()
    else:
        grouped = df.groupby(date_col, as_index=False).agg(
            mean_portfolio_similarity=("portfolio_similarity", "mean"),
            mean_funding_similarity=("funding_similarity", "mean"),
            mean_overlap_contagion_weight=("overlap_contagion_weight", "mean"),
            max_overlap_contagion_weight=("overlap_contagion_weight", "max"),
        )

    fig, ax = plt.subplots(figsize=(13, 6))

    for col, label in [
        ("mean_portfolio_similarity", "Mean portfolio similarity"),
        ("mean_funding_similarity", "Mean funding similarity"),
        ("mean_overlap_contagion_weight", "Mean overlap weight"),
        ("max_overlap_contagion_weight", "Maximum overlap weight"),
    ]:
        ax.plot(
            grouped[date_col],
            numeric_series(grouped, col).rolling(smoothing_window, min_periods=1).mean(),
            linewidth=1.1,
            label=label,
        )

    ax.set_title("ABM Portfolio-Overlap Summary")
    ax.set_xlabel("Date")
    ax.set_ylabel("Weight")
    ax.legend(loc="best", frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()

    print(f"Generated PNG: {output_path.resolve()}")


def plot_evaluation_metrics(
    evaluation_summary: pd.DataFrame,
    output_path: str | Path = ABM_EVALUATION_GRAPH_FILE,
) -> None:
    """
    Plot the main scalar evaluation metrics.
    """

    if evaluation_summary.empty:
        print("Evaluation summary is empty. Skipping evaluation metric plot.")
        return

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    panels = [
        (
            "Monetary market outcomes",
            [
                "total_submitted_forced_sale_value",
                "total_executed_forced_sale_value",
                "aggregate_equity_loss_from_first_recorded_tick",
            ],
        ),
        (
            "Rates and drawdowns",
            [
                "forced_sale_value_fill_rate",
                "margin_payment_rate",
                "largest_asset_opening_to_trough_drawdown",
                "largest_asset_peak_to_trough_drawdown",
            ],
        ),
        (
            "Counts",
            [
                "final_default_count",
                "maximum_defaults_in_one_tick",
                "maximum_default_cascade_round",
                "final_active_bilateral_edges",
            ],
        ),
        (
            "Funding and loss values",
            [
                "maximum_aggregate_funding_shortfall",
                "final_cumulative_direct_bilateral_default_loss",
                "total_realised_bilateral_default_loss",
                "total_external_resolution_cash",
            ],
        ),
    ]

    local = evaluation_summary.copy()
    local["value_numeric"] = pd.to_numeric(local["value"], errors="coerce")
    lookup = local.set_index("metric")["value_numeric"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    plotted = False
    for ax, (title, metric_names) in zip(axes.flat, panels):
        available = [(name, lookup.get(name, np.nan)) for name in metric_names]
        available = [(name, value) for name, value in available if pd.notna(value)]
        if not available:
            ax.text(0.5, 0.5, "Unavailable", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
            ax.set_axis_off()
            continue
        plotted = True
        labels = [name.replace("_", " ") for name, _ in available]
        values = [value for _, value in available]
        ax.barh(labels, values)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.2)

    if not plotted:
        plt.close(fig)
        print("No scalar metrics available for evaluation metric plot.")
        return

    fig.suptitle("ABM Evaluation Metrics by Comparable Unit Family")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()

    print(f"Generated PNG: {output_path.resolve()}")


def plot_abm_outputs(
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
    date_col: str = "Dates",
    smoothing_window: int = 15,
    scenario_name: str | None = None,
    scenario_type: str | None = None,
    run_id: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Plot, evaluate and store the baseline ABM outputs.

    Outputs:
        52_abm_evaluation_summary.csv
        52_abm_output_manifest.csv
        52_abm_run_metadata.csv
        53_abm_experiment_results.sqlite
        figures 27 to 33
    """

    input_root = Path(input_root).expanduser()

    outputs = load_abm_output_files(
        input_root=input_root,
        date_col=date_col,
    )

    validate_abm_output_contract(outputs)

    run_metadata = build_run_metadata(
        outputs=outputs,
        input_root=input_root,
        scenario_name=scenario_name,
        scenario_type=scenario_type,
        run_id=run_id,
    )
    resolved_run_id = str(get_metadata_value(run_metadata, "run_id", "unlabelled_run"))
    safe_run_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", resolved_run_id).strip("_") or "unlabelled_run"
    figure_root = ABM_SYSTEM_GRAPH_FILE.parent / safe_run_id

    evaluation_summary = build_abm_evaluation_summary(
        system_history=outputs["system_history"],
        agent_history=outputs["agent_history"],
        asset_history=outputs["asset_history"],
        trade_history=outputs["trade_history"],
        default_history=outputs["default_history"],
        bilateral_exposure_history=outputs["bilateral_exposure_history"],
        portfolio_overlap_summary=outputs["portfolio_overlap_summary"],
        date_col=date_col,
    )

    output_manifest = build_abm_output_manifest(
        outputs=outputs,
        input_root=input_root,
    )

    write_csv_chunked(evaluation_summary, input_root / ABM_EVALUATION_SUMMARY_FILE.name)
    write_csv_chunked(output_manifest, input_root / ABM_OUTPUT_MANIFEST_FILE.name)
    write_csv_chunked(run_metadata, input_root / ABM_RUN_METADATA_FILE.name)

    save_reproducibility_database(
        database_path=input_root / ABM_REPRODUCIBILITY_DATABASE_FILE.name,
        run_metadata=run_metadata,
        evaluation_summary=evaluation_summary,
        output_manifest=output_manifest,
    )

    plot_system_outputs(
        outputs["system_history"],
        output_path=figure_root / ABM_SYSTEM_GRAPH_FILE.name,
        date_col=date_col,
        smoothing_window=smoothing_window,
    )

    plot_asset_price_paths(
        outputs["asset_history"],
        output_path=figure_root / ABM_ASSET_PRICE_GRAPH_FILE.name,
        date_col=date_col,
    )

    plot_asset_stress_outputs(
        outputs["asset_history"],
        output_path=figure_root / ABM_ASSET_STRESS_GRAPH_FILE.name,
        date_col=date_col,
        smoothing_window=smoothing_window,
    )

    plot_agent_outputs(
        outputs["agent_history"],
        output_path=figure_root / ABM_AGENT_GRAPH_FILE.name,
        date_col=date_col,
        smoothing_window=smoothing_window,
    )

    plot_default_and_trade_outputs(
        outputs["system_history"],
        outputs["trade_history"],
        outputs["default_history"],
        output_path=figure_root / ABM_DEFAULT_GRAPH_FILE.name,
        date_col=date_col,
        smoothing_window=smoothing_window,
    )

    plot_portfolio_overlap_network_summary(
        outputs["portfolio_overlap_summary"],
        output_path=figure_root / ABM_NETWORK_GRAPH_FILE.name,
        date_col=date_col,
        smoothing_window=smoothing_window,
    )

    plot_evaluation_metrics(
        evaluation_summary=evaluation_summary,
        output_path=figure_root / ABM_EVALUATION_GRAPH_FILE.name,
    )

    print(f"Saved ABM evaluation summary: {input_root / ABM_EVALUATION_SUMMARY_FILE.name}")
    print(f"Saved ABM output manifest: {input_root / ABM_OUTPUT_MANIFEST_FILE.name}")
    print(f"Saved ABM run metadata: {input_root / ABM_RUN_METADATA_FILE.name}")
    print(f"Saved ABM reproducibility database: {input_root / ABM_REPRODUCIBILITY_DATABASE_FILE.name}")

    print("\nABM evaluation summary:")
    print(evaluation_summary)

    return evaluation_summary, output_manifest, run_metadata


if __name__ == "__main__":
    plot_abm_outputs(
        input_root=DEFAULT_OUTPUT_ROOT,
        smoothing_window=15,
    )