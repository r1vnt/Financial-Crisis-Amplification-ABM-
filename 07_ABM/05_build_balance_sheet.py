from pathlib import Path
from importlib import import_module
import csv
import gc
import time

import numpy as np
import pandas as pd
import warnings


core_fsi_inputs_module = import_module("03_funding_stress_index.01_get_FSI_core_inputs")
DEFAULT_OUTPUT_ROOT = core_fsi_inputs_module.DEFAULT_OUTPUT_ROOT


ABM_MASTER_STATE_PANEL_FILE = DEFAULT_OUTPUT_ROOT / "40_abm_master_state_panel.csv"
ABM_AGENT_BALANCE_SHEETS_FILE = DEFAULT_OUTPUT_ROOT / "42_initial_agent_balance_sheets.csv"
ABM_ASSET_MARKET_STATE_FILE = DEFAULT_OUTPUT_ROOT / "44_initial_asset_market_state.csv"
ABM_CONNECTEDNESS_LOOKUP_FILE = DEFAULT_OUTPUT_ROOT / "40_abm_connectedness_matrix_lookup.csv"
ABM_AGENT_CLASS_LOOKUP_FILE = DEFAULT_OUTPUT_ROOT / "40_abm_agent_class_constraint_lookup.csv"
ABM_ASSET_CLASS_LOOKUP_FILE = DEFAULT_OUTPUT_ROOT / "40_abm_asset_class_constraint_lookup.csv"
ABM_COUNTERPARTY_LOOKUP_FILE = DEFAULT_OUTPUT_ROOT / "40_abm_counterparty_constraint_lookup.csv"
ABM_BILATERAL_EXPOSURE_NETWORK_FILE = DEFAULT_OUTPUT_ROOT / "45_agent_bilateral_exposure_network.csv"
ABM_BILATERAL_EXPOSURE_VALIDATION_FILE = DEFAULT_OUTPUT_ROOT / "45_agent_bilateral_exposure_validation.csv"

ABM_AGENT_STATE_HISTORY_FILE = DEFAULT_OUTPUT_ROOT / "46_abm_agent_state_history.csv"
ABM_ASSET_STATE_HISTORY_FILE = DEFAULT_OUTPUT_ROOT / "47_abm_asset_state_history.csv"
ABM_SYSTEM_STATE_HISTORY_FILE = DEFAULT_OUTPUT_ROOT / "48_abm_system_state_history.csv"
ABM_TRADE_HISTORY_FILE = DEFAULT_OUTPUT_ROOT / "49_abm_trade_history.csv"
ABM_DEFAULT_HISTORY_FILE = DEFAULT_OUTPUT_ROOT / "50_abm_default_history.csv"
ABM_SIMULATION_SUMMARY_FILE = DEFAULT_OUTPUT_ROOT / "50_abm_simulation_summary.csv"
ABM_PORTFOLIO_OVERLAP_SUMMARY_FILE = DEFAULT_OUTPUT_ROOT / "51_abm_portfolio_overlap_summary.csv"
ABM_SCENARIO_METADATA_FILE = DEFAULT_OUTPUT_ROOT / "51_abm_scenario_metadata.csv"
ABM_BILATERAL_EXPOSURE_HISTORY_FILE = DEFAULT_OUTPUT_ROOT / "51_abm_bilateral_exposure_network_history.csv"

BILATERAL_EXPOSURE_HISTORY_COLUMNS = [
    "edge_id",
    "lender_agent_id",
    "borrower_agent_id",
    "lender_agent_class",
    "borrower_agent_class",
    "exposure_type",
    "exposure_value",
    "initial_exposure_value",
    "recovery_rate",
    "loss_given_default",
    "collateral_value",
    "net_loss_exposure",
    "maturity_bucket",
    "base_rollover_probability",
    "rollover_sensitivity_to_crisis",
    "is_active",
    "default_loss_realised",
    "funding_withdrawn_value",
    "cumulative_default_loss",
    "cumulative_funding_withdrawal",
    "connectedness_channel_multiplier",
    "exposure_value_before_rollover",
    "channel_adjusted_exposure_value",
    "effective_exposure_ij",
    "dominant_transmitter_channel",
    "dominant_receiver_channel",
    "lender_channel_exposure_weight",
    "borrower_channel_exposure_weight",
    "maturity_interval_ticks",
    "ticks_to_maturity",
    "rollover_probability",
    "funding_repayment_requested",
    "funding_repayment_paid",
    "funding_shortfall",
    "collateral_asset_id",
    "collateral_quantity",
    "external_resolution_cash_paid",
]


ASSET_COLUMN_MAP = {
    "credit_sensitive_asset": {
        "asset_class": "Credit-sensitive asset",
        "prefix": "credit_sensitive_asset",
        "quantity_aliases": [
            "q_credit_sensitive_asset",
            "credit_sensitive_asset_quantity",
            "credit_sensitive_asset_q",
            "quantity_credit_sensitive_asset",
        ],
        "value_aliases": [
            "credit_sensitive_asset",
            "credit_sensitive_asset_value",
            "value_credit_sensitive_asset",
        ],
        "weight_aliases": [
            "credit_sensitive_asset_weight",
            "portfolio_weight_credit_sensitive_asset",
        ],
    },
    "financial_sector_equity_asset": {
        "asset_class": "Financial-sector equity asset",
        "prefix": "financial_sector_equity_asset",
        "quantity_aliases": [
            "q_financial_sector_equity_asset",
            "financial_sector_equity_asset_quantity",
            "financial_equity_asset_quantity",
            "financial_equity_assets_quantity",
        ],
        "value_aliases": [
            "financial_sector_equity_asset",
            "financial_sector_equity_asset_value",
            "financial_equity_assets",
            "financial_equity_asset_value",
        ],
        "weight_aliases": [
            "financial_sector_equity_asset_weight",
            "portfolio_weight_financial_sector_equity_asset",
            "financial_equity_asset_weight",
        ],
    },
    "real_estate_collateral_sensitive_asset": {
        "asset_class": "Real estate / collateral-sensitive asset",
        "prefix": "real_estate_collateral_sensitive_asset",
        "quantity_aliases": [
            "q_real_estate_collateral_sensitive_asset",
            "real_estate_collateral_sensitive_asset_quantity",
            "collateral_sensitive_asset_quantity",
            "collateral_sensitive_assets_quantity",
        ],
        "value_aliases": [
            "real_estate_collateral_sensitive_asset",
            "real_estate_collateral_sensitive_asset_value",
            "collateral_sensitive_assets",
            "collateral_sensitive_asset_value",
        ],
        "weight_aliases": [
            "real_estate_collateral_sensitive_asset_weight",
            "portfolio_weight_real_estate_collateral_sensitive_asset",
            "collateral_sensitive_asset_weight",
        ],
    },
    "broad_risky_asset": {
        "asset_class": "Broad risky asset",
        "prefix": "broad_risky_asset",
        "quantity_aliases": [
            "q_broad_risky_asset",
            "broad_risky_asset_quantity",
            "risky_assets_quantity",
        ],
        "value_aliases": [
            "broad_risky_asset",
            "broad_risky_asset_value",
            "risky_assets",
        ],
        "weight_aliases": [
            "broad_risky_asset_weight",
            "portfolio_weight_broad_risky_asset",
            "risky_asset_weight",
        ],
    },
    "safe_asset": {
        "asset_class": "Safe asset",
        "prefix": "safe_asset",
        "quantity_aliases": [
            "q_safe_asset",
            "safe_asset_quantity",
            "safe_assets_quantity",
        ],
        "value_aliases": [
            "safe_asset",
            "safe_asset_value",
            "safe_assets",
        ],
        "weight_aliases": [
            "safe_asset_weight",
            "portfolio_weight_safe_asset",
        ],
    },
    "liquidity_sensitive_etf_market_dislocation_asset": {
        "asset_class": "Liquidity-sensitive ETF / market-dislocation asset",
        "prefix": "liquidity_sensitive_etf_market_dislocation_asset",
        "quantity_aliases": [
            "q_liquidity_sensitive_etf_market_dislocation_asset",
            "liquidity_sensitive_etf_market_dislocation_asset_quantity",
            "liquidity_sensitive_etf_asset_quantity",
            "market_dislocation_asset_quantity",
        ],
        "value_aliases": [
            "liquidity_sensitive_etf_market_dislocation_asset",
            "liquidity_sensitive_etf_market_dislocation_asset_value",
            "liquidity_sensitive_etf_asset",
            "liquidity_sensitive_etf_asset_value",
            "market_dislocation_asset_value",
        ],
        "weight_aliases": [
            "liquidity_sensitive_etf_market_dislocation_asset_weight",
            "portfolio_weight_liquidity_sensitive_etf_market_dislocation_asset",
            "liquidity_sensitive_etf_asset_weight",
        ],
    },
}



ASSET_RETURN_CALIBRATION = {
    "credit_sensitive_asset": {"crisis_entry_return": -0.015, "stressed_daily_return": -0.00010, "mean_reversion": 0.0030, "recovery_multiplier": 0.0020, "annual_fundamental_growth": 0.035, "spillover_sensitivity": 0.35, "lower_cap": -0.04, "upper_cap": 0.04},
    "financial_sector_equity_asset": {"crisis_entry_return": -0.030, "stressed_daily_return": -0.00015, "mean_reversion": 0.0040, "recovery_multiplier": 0.0030, "annual_fundamental_growth": 0.04, "spillover_sensitivity": 0.50, "lower_cap": -0.10, "upper_cap": 0.08},
    "real_estate_collateral_sensitive_asset": {"crisis_entry_return": -0.012, "stressed_daily_return": -0.00008, "mean_reversion": 0.0025, "recovery_multiplier": 0.0020, "annual_fundamental_growth": 0.03, "spillover_sensitivity": 0.25, "lower_cap": -0.05, "upper_cap": 0.04},
    "broad_risky_asset": {"crisis_entry_return": -0.022, "stressed_daily_return": -0.00012, "mean_reversion": 0.0035, "recovery_multiplier": 0.0025, "annual_fundamental_growth": 0.04, "spillover_sensitivity": 0.40, "lower_cap": -0.08, "upper_cap": 0.06},
    "safe_asset": {"crisis_entry_return": 0.005, "stressed_daily_return": 0.00001, "mean_reversion": 0.0045, "recovery_multiplier": 0.0015, "annual_fundamental_growth": 0.02, "spillover_sensitivity": 0.05, "lower_cap": -0.02, "upper_cap": 0.03},
    "liquidity_sensitive_etf_market_dislocation_asset": {"crisis_entry_return": -0.035, "stressed_daily_return": -0.00018, "mean_reversion": 0.0045, "recovery_multiplier": 0.0030, "annual_fundamental_growth": 0.035, "spillover_sensitivity": 0.45, "lower_cap": -0.10, "upper_cap": 0.08},
}

STABILISING_PARTICIPATION_RATE = 0.20
STABILISING_CAPACITY_RECOVERY_RATE = 0.002
STABILISING_INVENTORY_SALE_PREMIUM = 0.02
STABILISING_INVENTORY_SALE_DEPTH_SHARE = 0.10
ORDINARY_REENTRY_SENSITIVITY = 0.15


CANONICAL_ASSET_IDS = tuple(ASSET_COLUMN_MAP)
LIABILITY_COMPONENT_COLUMNS = (
    "long_term_debt",
    "repo_borrowing",
    "interbank_borrowing",
    "wholesale_funding",
    "other_liabilities",
)
NETWORK_LAYER_SPECS = {
    "repo": {
        "borrower_component": "repo_borrowing",
        "lender_component": "reverse_repo_assets",
        "lender_capacity": "repo_lending_capacity",
    },
    "unsecured_interbank": {
        "borrower_component": "interbank_borrowing",
        "lender_component": "interbank_loan_assets",
        "lender_capacity": "interbank_lending_capacity",
    },
}
MATURITY_INTERVAL_TICKS = {
    "overnight": 1,
    "one_week": 5,
    "one_month": 21,
    "three_month": 63,
}
TOLERANCE = 1e-8


def read_csv_resilient(input_path: str | Path) -> pd.DataFrame:
    """
    Read CSV inputs with PyArrow first, then fall back safely.
    """

    input_path = Path(input_path)
    gc.collect()

    try:
        return pd.read_csv(input_path, engine="pyarrow")
    except Exception as pyarrow_error:
        try:
            import pyarrow.csv as pv

            table = pv.read_csv(str(input_path))
            return table.to_pandas(split_blocks=True, self_destruct=True)
        except Exception as direct_pyarrow_error:
            print(
                "PyArrow CSV read failed; falling back to pandas python engine. "
                f"PyArrow error: {pyarrow_error}. Direct PyArrow error: {direct_pyarrow_error}"
            )
            gc.collect()
            return pd.read_csv(input_path, engine="python")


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


def normalise_name(value: str) -> str:
    """
    Normalise text labels for joins across modules.
    """

    return (
        str(value)
        .strip()
        .lower()
        .replace("&", "and")
        .replace("/", " ")
        .replace("-", " ")
        .replace("_", " ")
    )


def normalise_connectedness_node(value: str) -> str:
    """Normalise DBY node labels and remove their optional ``DC_`` prefix."""

    node = " ".join(normalise_name(value).split())
    if node.startswith("dc "):
        node = node[3:]
    return node


def scalar_float(value, default: float = 0.0) -> float:
    """
    Convert a scalar-like value to float.
    """

    try:
        value = pd.to_numeric(value, errors="coerce")
    except Exception:
        return default

    if pd.isna(value):
        return default

    return float(value)


def adjust_constraint_towards_target(
    current,
    target,
    *,
    tightening_when_higher: bool,
    tightening_speed: float = 0.35,
    easing_speed: float = 0.08,
):
    """Move realised constraint state part-way towards an empirical target."""

    current_values = np.asarray(current, dtype=float)
    target_values = np.asarray(target, dtype=float)
    tightening = (
        target_values > current_values
        if tightening_when_higher
        else target_values < current_values
    )
    speed = np.where(tightening, tightening_speed, easing_speed)
    adjusted = current_values + speed * (target_values - current_values)

    if isinstance(current, pd.Series):
        return pd.Series(adjusted, index=current.index)
    if np.ndim(adjusted) == 0:
        return float(adjusted)
    return adjusted


def format_duration(seconds: float | int | None) -> str:
    """
    Format elapsed seconds as a compact timer string.
    """

    if seconds is None or not np.isfinite(seconds):
        return "--:--"

    seconds = max(0, int(round(float(seconds))))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    if hours:
        return f"{hours:d}:{minutes:02d}:{seconds:02d}"

    return f"{minutes:02d}:{seconds:02d}"


def format_tick_duration(seconds: float | int | None) -> str:
    """
    Format per-tick timings with sub-second precision when useful.
    """

    if seconds is None or not np.isfinite(seconds):
        return "--"

    seconds = max(0.0, float(seconds))

    if seconds < 60:
        return f"{seconds:.2f}s"

    return format_duration(seconds)


def first_existing_column(
    df: pd.DataFrame,
    candidates: list[str],
) -> str | None:
    """
    Return the first matching column from a list of candidates.
    """

    for col in candidates:
        if col in df.columns:
            return col

    return None


def load_abm_simulation_inputs(
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
    date_col: str = "Dates",
    require_bilateral_network: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None]:
    """
    Load the master state panel, initial agents, initial assets and optional
    lookup tables used by the simulation engine.
    """

    input_root = Path(input_root).expanduser()

    required_paths = {
        "master_state": input_root / ABM_MASTER_STATE_PANEL_FILE.name,
        "agents": input_root / ABM_AGENT_BALANCE_SHEETS_FILE.name,
        "assets": input_root / ABM_ASSET_MARKET_STATE_FILE.name,
    }

    for name, path in required_paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing required ABM simulation input '{name}': {path}")

    master_state = read_csv_resilient(required_paths["master_state"])
    agents = read_csv_resilient(required_paths["agents"])
    assets = read_csv_resilient(required_paths["assets"])

    if date_col not in master_state.columns:
        raise ValueError(f"Master state is missing required date column '{date_col}'.")
    master_state[date_col] = pd.to_datetime(master_state[date_col], errors="coerce")
    if master_state[date_col].isna().any():
        raise ValueError("Master state contains invalid simulation dates.")
    if master_state[date_col].duplicated().any():
        raise ValueError("Master state must contain one row per simulation date.")
    master_state = master_state.sort_values(date_col).reset_index(drop=True)

    connectedness_lookup = None
    connectedness_path = input_root / ABM_CONNECTEDNESS_LOOKUP_FILE.name

    if connectedness_path.exists():
        connectedness_lookup = read_csv_resilient(connectedness_path)

        if date_col in connectedness_lookup.columns:
            connectedness_lookup[date_col] = pd.to_datetime(connectedness_lookup[date_col], errors="coerce")
            connectedness_lookup = connectedness_lookup[
                connectedness_lookup[date_col].notna()
            ].copy().sort_values(date_col)

            transmitter_col = first_existing_column(
                connectedness_lookup,
                ["transmitter", "from_node", "source", "shock_source"],
            )
            receiver_col = first_existing_column(
                connectedness_lookup,
                ["receiver", "to_node", "target", "shock_target"],
            )

            if transmitter_col is not None:
                connectedness_lookup["transmitter_key"] = connectedness_lookup[transmitter_col].map(normalise_connectedness_node)

            if receiver_col is not None:
                connectedness_lookup["receiver_key"] = connectedness_lookup[receiver_col].map(normalise_connectedness_node)
        else:
            connectedness_lookup = None

    agent_class_lookup = None
    agent_lookup_path = input_root / ABM_AGENT_CLASS_LOOKUP_FILE.name

    if agent_lookup_path.exists():
        agent_class_lookup = read_csv_resilient(agent_lookup_path)

        if date_col in agent_class_lookup.columns:
            agent_class_lookup[date_col] = pd.to_datetime(agent_class_lookup[date_col], errors="coerce")
            agent_class_lookup = agent_class_lookup[
                agent_class_lookup[date_col].notna()
            ].copy().sort_values(date_col)

            if "agent_class" in agent_class_lookup.columns:
                agent_class_lookup["agent_class_key"] = agent_class_lookup["agent_class"].map(normalise_name)
        else:
            agent_class_lookup = None

    asset_class_lookup = None
    asset_lookup_path = input_root / ABM_ASSET_CLASS_LOOKUP_FILE.name

    if asset_lookup_path.exists():
        asset_class_lookup = read_csv_resilient(asset_lookup_path)

        if date_col in asset_class_lookup.columns:
            asset_class_lookup[date_col] = pd.to_datetime(asset_class_lookup[date_col], errors="coerce")
            asset_class_lookup = asset_class_lookup[
                asset_class_lookup[date_col].notna()
            ].copy().sort_values(date_col)

            if "asset_class" in asset_class_lookup.columns:
                asset_class_lookup["asset_class_key"] = asset_class_lookup["asset_class"].map(normalise_name)
        else:
            asset_class_lookup = None

    print(f"Loaded ABM master state: {required_paths['master_state']}")
    print(f"Loaded initial agents: {required_paths['agents']}")
    print(f"Loaded initial assets: {required_paths['assets']}")

    if connectedness_lookup is not None:
        print(f"Loaded connectedness lookup: {connectedness_path}")

    if agent_class_lookup is not None:
        print(f"Loaded agent-class lookup: {agent_lookup_path}")

    if asset_class_lookup is not None:
        print(f"Loaded asset-class lookup: {asset_lookup_path}")

    counterparty_lookup = None
    counterparty_path = input_root / ABM_COUNTERPARTY_LOOKUP_FILE.name
    if counterparty_path.exists():
        counterparty_lookup = read_csv_resilient(counterparty_path)
        if date_col in counterparty_lookup.columns:
            counterparty_lookup[date_col] = pd.to_datetime(counterparty_lookup[date_col], errors="coerce")
            counterparty_lookup = counterparty_lookup[
                counterparty_lookup[date_col].notna()
            ].copy().sort_values(date_col)
        else:
            counterparty_lookup = None
        if counterparty_lookup is not None:
            print(f"Loaded counterparty-channel lookup: {counterparty_path}")

    bilateral_network = None
    bilateral_path = input_root / ABM_BILATERAL_EXPOSURE_NETWORK_FILE.name

    if bilateral_path.exists():
        bilateral_network = read_csv_resilient(bilateral_path)
        print(f"Loaded bilateral exposure network: {bilateral_path}")
        validation_path = input_root / ABM_BILATERAL_EXPOSURE_VALIDATION_FILE.name
        if require_bilateral_network:
            if not validation_path.exists():
                raise FileNotFoundError(f"Validated network scenario is missing: {validation_path}")
            network_validation = read_csv_resilient(validation_path)
            if "status" not in network_validation.columns or not network_validation["status"].astype(str).str.lower().eq("pass").all():
                raise ValueError("The bilateral network validation contains failed or missing checks.")
    else:
        if require_bilateral_network:
            raise FileNotFoundError(
                "The scenario enables bilateral contagion but its validated "
                f"network is missing: {bilateral_path}"
            )
        print(
            f"Bilateral exposure network not found: {bilateral_path}. "
            "This scenario explicitly disables bilateral contagion."
        )

    return master_state, agents, assets, connectedness_lookup, agent_class_lookup, asset_class_lookup, counterparty_lookup, bilateral_network


def prepare_asset_state(
    assets: pd.DataFrame,
    external_market_depth_multiple: float = 5.0,
) -> pd.DataFrame:
    """
    Prepare asset state with all runtime columns required by the simulation.
    """

    output = assets.copy()

    required = {
        "asset_id", "asset_class", "price", "Depth_j_t", "m_j_t", "h_j_t",
        "lambda_j_t", "q_outstanding_j_t", "base_market_depth",
        "base_margin_requirement", "base_collateral_haircut",
        "base_price_impact_parameter", "liquidity_provider_capacity_value",
        "stabilising_demand_capacity_value",
    }
    missing = sorted(required.difference(output.columns))
    if missing:
        raise ValueError(f"Initial asset state is missing required columns: {missing}")
    if output["asset_id"].isna().any() or output["asset_id"].duplicated().any():
        raise ValueError("Asset IDs must be complete and unique.")
    if set(output["asset_id"].astype(str)) != set(CANONICAL_ASSET_IDS):
        raise ValueError("Initial asset state must contain exactly the six canonical assets.")

    for col, default in [
        ("P_j_t", 100.0),
        ("Depth_j_t", 1000.0),
        ("m_j_t", 0.10),
        ("h_j_t", 0.05),
        ("lambda_j_t", 0.05),
        ("price", 100.0),
        ("market_depth", 1000.0),
        ("margin_requirement", 0.10),
        ("collateral_haircut", 0.05),
        ("price_impact_parameter", 0.05),
        ("liquidity_score", 0.50),
        ("liquidity_provider_capacity_value", 0.0),
        ("liquidity_provider_capacity_quantity", 0.0),
        ("stabilising_demand_capacity_value", 0.0),
        ("stabilising_demand_capacity_quantity", 0.0),
        ("q_outstanding_j_t", 10000.0),
    ]:
        if col not in output.columns:
            output[col] = default

        output[col] = pd.to_numeric(output[col], errors="coerce").fillna(default)

    strict_numeric = [
        "price", "Depth_j_t", "m_j_t", "h_j_t", "lambda_j_t",
        "q_outstanding_j_t", "base_market_depth", "base_margin_requirement",
        "base_collateral_haircut", "base_price_impact_parameter",
        "liquidity_provider_capacity_value", "stabilising_demand_capacity_value",
    ]
    converted = output[strict_numeric].apply(pd.to_numeric, errors="coerce")
    if converted.isna().any().any() or not np.isfinite(converted.to_numpy()).all():
        raise ValueError("Core asset-state parameters must be complete and finite.")
    output[strict_numeric] = converted
    if output["price"].le(0).any() or output["Depth_j_t"].le(0).any() or output["q_outstanding_j_t"].le(0).any():
        raise ValueError("Asset prices, depth and outstanding quantities must be positive.")
    if output["h_j_t"].lt(0).any() or output["h_j_t"].ge(1).any():
        raise ValueError("Asset haircuts must be in [0, 1).")
    if output["m_j_t"].lt(0).any() or output["m_j_t"].ge(1).any():
        raise ValueError("Asset margin requirements must be in [0, 1).")

    output["price"] = pd.to_numeric(output.get("price", output["P_j_t"]), errors="coerce").fillna(output["P_j_t"])
    output["P_j_t"] = output["price"]

    output["initial_price"] = pd.to_numeric(
        output.get("initial_price", output["price"]),
        errors="coerce",
    ).fillna(output["price"])
    output["fundamental_price"] = pd.to_numeric(
        output.get("fundamental_price", output["initial_price"]),
        errors="coerce",
    ).fillna(output["initial_price"])
    if output["fundamental_price"].le(0.0).any():
        raise ValueError("Fundamental asset prices must be positive.")

    output["base_market_depth"] = pd.to_numeric(
        output.get("base_market_depth", output["Depth_j_t"]),
        errors="coerce",
    ).fillna(output["Depth_j_t"])

    output["base_margin_requirement"] = pd.to_numeric(
        output.get("base_margin_requirement", output["m_j_t"]),
        errors="coerce",
    ).fillna(output["m_j_t"])

    output["base_collateral_haircut"] = pd.to_numeric(
        output.get("base_collateral_haircut", output["h_j_t"]),
        errors="coerce",
    ).fillna(output["h_j_t"])

    output["base_price_impact_parameter"] = pd.to_numeric(
        output.get("base_price_impact_parameter", output["lambda_j_t"]),
        errors="coerce",
    ).fillna(output["lambda_j_t"])

    for col in [
        "Q_sell_j_t",
        "buy_order_quantity",
        "sell_order_quantity",
        "aggregate_order_imbalance",
        "aggregate_forced_sales",
        "Shock_j_t",
        "Shock_spillover_j_t",
        "total_asset_shock_j_t",
        "fundamental_return",
        "shock_indicator",
        "previous_shock_indicator",
        "shock_entry_indicator",
        "crisis_entry_return",
        "stressed_daily_return",
        "mean_reversion_return",
        "recovery_return",
        "fundamental_price_gap",
        "liquidity_impact_return",
        "unclipped_total_return",
        "extreme_return_flag",
        "unclipped_price_impact_return",
        "direct_impact_cap_binding_flag",
        "return_cap_binding_flag",
        "return_cap_adjustment",
        "sale_to_depth_ratio",
        "market_depth_ratio",
        "current_tick_mark_to_market_loss",
        "cumulative_mark_to_market_loss",
        "price_impact_return",
        "price_return",
        "mark_to_market_loss",
        "default_liquidation_sales",
    ]:
        if col not in output.columns:
            output[col] = 0.0

    if external_market_depth_multiple <= 0:
        raise ValueError("external_market_depth_multiple must be positive.")
    output["remaining_stabilising_capacity_value"] = pd.to_numeric(
        output.get("remaining_stabilising_capacity_value", output["stabilising_demand_capacity_value"]),
        errors="coerce",
    ).fillna(output["stabilising_demand_capacity_value"]).clip(lower=0.0)
    output["initial_stabilising_capacity_value"] = pd.to_numeric(
        output.get(
            "initial_stabilising_capacity_value",
            output["stabilising_demand_capacity_value"],
        ),
        errors="coerce",
    ).fillna(output["stabilising_demand_capacity_value"]).clip(lower=0.0)
    stabilising_inventory = output.get(
        "stabilising_inventory_quantity", pd.Series(0.0, index=output.index)
    )
    output["stabilising_inventory_quantity"] = pd.to_numeric(
        stabilising_inventory, errors="coerce"
    ).fillna(0.0).clip(lower=0.0)
    initial_external_cash = output["Depth_j_t"] * output["price"] * float(external_market_depth_multiple)
    output["external_market_initial_cash"] = pd.to_numeric(
        output.get("external_market_initial_cash", initial_external_cash), errors="coerce"
    ).fillna(initial_external_cash).clip(lower=0.0)
    output["external_market_cash"] = pd.to_numeric(
        output.get("external_market_cash", output["external_market_initial_cash"]), errors="coerce"
    ).fillna(output["external_market_initial_cash"]).clip(lower=0.0)
    external_inventory = output.get(
        "external_market_inventory_quantity", pd.Series(0.0, index=output.index)
    )
    output["external_market_inventory_quantity"] = pd.to_numeric(
        external_inventory, errors="coerce"
    ).fillna(0.0).clip(lower=0.0)
    output["cumulative_stabilising_purchases_value"] = 0.0
    output["stabilising_capacity_replenishment_value"] = 0.0
    output["cumulative_stabilising_capacity_replenishment_value"] = 0.0
    output["stabilising_sell_order_quantity"] = 0.0
    output["stabilising_sell_filled_quantity"] = 0.0
    output["cumulative_external_market_net_purchase_value"] = 0.0
    output["pending_default_price_impact_quantity"] = 0.0
    output["deterministic_depth_j_t"] = output["Depth_j_t"]

    return output


def prepare_agent_state(
    agents: pd.DataFrame,
    assets: pd.DataFrame,
) -> pd.DataFrame:
    """
    Prepare agent balance sheets and ensure each agent has quantities for all
    six representative assets.
    """

    output = agents.copy()

    if "public_signal_weight" not in output.columns and "public_signal_weight_lambda" in output.columns:
        output["public_signal_weight"] = output["public_signal_weight_lambda"]

    required = {
        "agent_id", "agent_class", "agent_group", "strategy_type", "cash",
        "total_assets", "liabilities", "repo_borrowing", "interbank_borrowing",
        "wholesale_funding", "other_liabilities", "reverse_repo_assets",
        "interbank_loan_assets", "repo_lending_capacity",
        "interbank_lending_capacity", "is_active_trading_agent",
        "risk_tolerance", "liquidation_sensitivity", "public_signal_weight",
        "private_signal_weight", "liquidity_buffer_target",
        "price_impact_absorption_capacity",
    }
    for asset_id in CANONICAL_ASSET_IDS:
        required.add(f"quantity_{asset_id}")
        required.add(f"target_weight_{asset_id}")
    missing = sorted(required.difference(output.columns))
    if missing:
        raise ValueError(f"Initial agent state is missing required columns: {missing}")
    if output["agent_id"].isna().any() or output["agent_id"].duplicated().any():
        raise ValueError("Agent IDs must be complete and unique.")
    active_indicator = pd.to_numeric(output["is_active_trading_agent"], errors="coerce")
    if active_indicator.isna().any():
        raise ValueError(
            "Agent active-status flags must be numeric and complete in the ordinary balance-sheet table."
        )
    active_mask = active_indicator.eq(1)
    if not active_mask.all():
        warnings.warn(
            "Inactive or reduced-form mechanism rows were present in the ordinary balance-sheet input; "
            "only active agents will be used for ordinary balancing at this stage. "
            "Reduced-form mechanisms should be kept in their separate reduced-form mechanism table.",
            UserWarning,
            stacklevel=2,
        )
        output = output.loc[active_mask].copy()
    output["ordinary_trading_eligible"] = 1
    output["reentry_signal"] = 0.0
    output["portfolio_decision_speed"] = 0.0
    output["ordinary_default_eligible"] = 1
    output["ordinary_market_clearing_eligible"] = 1

    for col, default in [
        ("cash", 0.0),
        ("funding_dependence", 0.50),
        ("liquidity_buffer_target", 0.05),
        ("risk_tolerance", 0.50),
        ("liquidation_sensitivity", 0.25),
        ("public_signal_weight", 0.65),
        ("private_signal_weight", 0.35),
        ("default_status", 0),
        ("margin_call_status", 0),
        ("forced_sale_status", 0),
        ("reverse_repo_assets", 0.0),
        ("interbank_loan_assets", 0.0),
        ("repo_lending_capacity", 0.0),
        ("interbank_lending_capacity", 0.0),
    ]:
        if col not in output.columns:
            output[col] = default

        output[col] = pd.to_numeric(output[col], errors="coerce").fillna(default)

    if "long_term_debt" not in output.columns:
        output["long_term_debt"] = pd.to_numeric(
            output.get("debt", 0.0), errors="coerce"
        ).fillna(0.0)
    for col in LIABILITY_COMPONENT_COLUMNS:
        output[col] = pd.to_numeric(output.get(col, 0.0), errors="coerce").fillna(0.0)
    component_total = output[list(LIABILITY_COMPONENT_COLUMNS)].sum(axis=1)
    reported_liabilities = pd.to_numeric(output["liabilities"], errors="coerce")
    if reported_liabilities.isna().any() or not np.isfinite(reported_liabilities).all():
        raise ValueError("Reported liabilities must be complete and finite.")
    if not np.allclose(component_total, reported_liabilities, rtol=1e-9, atol=1e-8):
        residual = reported_liabilities - component_total
        if (residual < -TOLERANCE).any():
            raise ValueError("Liability components exceed reported total liabilities.")
        output["other_liabilities"] = output["other_liabilities"] + residual.clip(lower=0.0)
    output["short_term_funding"] = (
        output["repo_borrowing"]
        + output["interbank_borrowing"]
        + output["wholesale_funding"]
    )

    price_by_asset_id = {
        row["asset_id"]: scalar_float(row["price"], 100.0)
        for _, row in assets.iterrows()
    }

    reported_total_assets = pd.to_numeric(
        output.get("total_assets", output.get("assets", np.nan)),
        errors="coerce",
    )

    reported_cash = pd.to_numeric(output["cash"], errors="coerce").fillna(0.0)

    for asset_id, spec in ASSET_COLUMN_MAP.items():
        prefix = spec["prefix"]
        quantity_col = f"q_{prefix}"
        value_col = f"value_{prefix}"
        weight_col = f"weight_{prefix}"

        source_weight_col = first_existing_column(output, spec["weight_aliases"])

        # initialisation writes quantity_<asset> and value_<asset>, whereas
        # several legacy aliases use the reverse word order. prefer exact
        # initialisation columns so aggregate risky-assets fields cannot be
        # mistaken for the broad-risk position.
        exact_quantity_candidates = [f"quantity_{prefix}"]
        exact_value_candidates = [f"value_{prefix}"]
        if asset_id == "real_estate_collateral_sensitive_asset":
            exact_quantity_candidates.append("quantity_collateral_sensitive_asset")
            exact_value_candidates.append("value_collateral_sensitive_asset")
        if asset_id == "liquidity_sensitive_etf_market_dislocation_asset":
            exact_quantity_candidates.append("quantity_liquidity_sensitive_etf_asset")
            exact_value_candidates.append("value_liquidity_sensitive_etf_asset")

        source_quantity_col = first_existing_column(
            output, exact_quantity_candidates + spec["quantity_aliases"]
        )
        source_value_col = first_existing_column(
            output, exact_value_candidates + spec["value_aliases"]
        )

        price = price_by_asset_id.get(asset_id, 100.0)

        if source_quantity_col is not None:
            output[quantity_col] = pd.to_numeric(output[source_quantity_col], errors="coerce").fillna(0.0)
        elif source_value_col is not None:
            output[quantity_col] = (
                pd.to_numeric(output[source_value_col], errors="coerce").fillna(0.0)
                / max(price, 1e-8)
            )
        elif source_weight_col is not None and reported_total_assets.notna().any():
            investable_assets = (reported_total_assets.fillna(0.0) - reported_cash).clip(lower=0.0)
            output[quantity_col] = (
                pd.to_numeric(output[source_weight_col], errors="coerce").fillna(0.0)
                * investable_assets
                / max(price, 1e-8)
            )
        else:
            output[quantity_col] = 0.0

        output[value_col] = output[quantity_col] * price

        if reported_total_assets.notna().any():
            denominator = reported_total_assets.replace(0, np.nan)
            output[weight_col] = (output[value_col] / denominator).fillna(0.0)
        else:
            output[weight_col] = 0.0

    recompute_balance_sheets(output, assets)

    if "base_max_leverage" not in output.columns:
        if "max_leverage" in output.columns:
            output["base_max_leverage"] = pd.to_numeric(output["max_leverage"], errors="coerce")
        elif "target_leverage" in output.columns:
            output["base_max_leverage"] = pd.to_numeric(output["target_leverage"], errors="coerce") * 1.20
        else:
            output["base_max_leverage"] = output["leverage"].clip(lower=1.0) * 1.20

    output["base_max_leverage"] = output["base_max_leverage"].replace([np.inf, -np.inf], np.nan).fillna(6.0)
    output["max_leverage"] = output["base_max_leverage"]

    if "base_liquidity_buffer_target" not in output.columns:
        output["base_liquidity_buffer_target"] = pd.to_numeric(
            output["liquidity_buffer_target"],
            errors="coerce",
        ).fillna(0.05)

    if "base_funding_cost" not in output.columns:
        output["base_funding_cost"] = 0.03

    output["cumulative_forced_sales"] = 0.0
    output["cumulative_margin_calls"] = 0.0
    output["cumulative_funding_costs"] = 0.0
    output["cumulative_contagion_losses"] = 0.0
    output["cumulative_direct_counterparty_losses"] = 0.0
    output["perceived_crisis_probability"] = 0.0
    output["private_stress_signal"] = 0.0
    output["posted_margin_cash"] = pd.to_numeric(
        output.get("posted_margin_cash", pd.Series(0.0, index=output.index)),
        errors="coerce",
    ).fillna(0.0).clip(lower=0.0)
    output["required_margin_balance"] = output["posted_margin_cash"]
    output["margin_call_due"] = 0.0
    output["margin_call_paid"] = 0.0
    output["unpaid_margin_call"] = 0.0
    output["funding_repayment_requested_i_t"] = 0.0
    output["funding_repayment_paid_i_t"] = 0.0
    output["funding_shortfall_i_t"] = 0.0
    for asset_id in CANONICAL_ASSET_IDS:
        output[get_encumbered_quantity_col(asset_id)] = 0.0

    return output


def get_asset_quantity_col(asset_id: str) -> str:
    return f"q_{ASSET_COLUMN_MAP[asset_id]['prefix']}"


def get_asset_value_col(asset_id: str) -> str:
    return f"value_{ASSET_COLUMN_MAP[asset_id]['prefix']}"


def get_encumbered_quantity_col(asset_id: str) -> str:
    return f"encumbered_quantity_{ASSET_COLUMN_MAP[asset_id]['prefix']}"


def get_free_asset_quantity(
    agents: pd.DataFrame,
    agent_index,
    asset_id: str,
) -> float:
    """Return holdings available for ordinary sale after collateral reservation."""

    quantity = scalar_float(
        agents.at[agent_index, get_asset_quantity_col(asset_id)], 0.0
    )
    encumbered_col = get_encumbered_quantity_col(asset_id)
    encumbered = (
        scalar_float(agents.at[agent_index, encumbered_col], 0.0)
        if encumbered_col in agents.columns else 0.0
    )
    return max(0.0, quantity - encumbered)


def get_current_asset_class_lookup_for_date(
    asset_class_lookup: pd.DataFrame | None,
    date,
    date_col: str = "Dates",
) -> pd.DataFrame:
    """
    Extract the exact effective-date asset targets for the simulation tick.
    """

    if asset_class_lookup is None or asset_class_lookup.empty:
        return pd.DataFrame()

    if date_col not in asset_class_lookup.columns:
        return pd.DataFrame()

    current_date = pd.to_datetime(date, errors="coerce")
    if pd.isna(current_date):
        return pd.DataFrame()

    date_values = asset_class_lookup[date_col]
    available_mask = date_values.notna() & (date_values <= current_date)
    if not available_mask.any():
        return pd.DataFrame()
    latest_date = date_values[available_mask].max()
    return asset_class_lookup.loc[date_values.eq(latest_date)].copy()


def get_current_agent_class_lookup_for_date(
    agent_class_lookup: pd.DataFrame | None,
    date,
    date_col: str = "Dates",
) -> pd.DataFrame:
    """Extract the latest available agent-class targets for an ABM tick."""

    if agent_class_lookup is None or agent_class_lookup.empty or date_col not in agent_class_lookup.columns:
        return pd.DataFrame()

    current_date = pd.to_datetime(date, errors="coerce")
    if pd.isna(current_date):
        return pd.DataFrame()

    date_values = agent_class_lookup[date_col]
    available_mask = date_values.notna() & (date_values <= current_date)
    if not available_mask.any():
        return pd.DataFrame()

    latest_date = date_values[available_mask].max()
    available = agent_class_lookup.loc[date_values == latest_date].copy()
    if "agent_class_key" not in available.columns and "agent_class" in available.columns:
        available["agent_class_key"] = available["agent_class"].map(normalise_name)
    return available


def build_portfolio_overlap_network(
    agents: pd.DataFrame,
    date,
    tick_id,
) -> pd.DataFrame:
    """
    Build a simple agent-to-agent portfolio-overlap network.

    This implements the reduced-form agent exposure network described in the
    implementation section: agents with similar portfolios and similar funding
    dependence are more likely to experience distress together.
    """

    asset_ids = list(ASSET_COLUMN_MAP.keys())
    value_cols = [get_asset_value_col(asset_id) for asset_id in asset_ids]

    values = agents.reindex(columns=value_cols, fill_value=0.0).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    row_sums = values.sum(axis=1).replace(0, np.nan)
    weights = values.div(row_sums, axis=0).fillna(0.0)

    funding_dependence = pd.to_numeric(
        agents.get("funding_dependence", 0.5),
        errors="coerce",
    ).fillna(0.5).clip(0.0, 1.0)

    fragility = (
        pd.to_numeric(agents.get("leverage", 1.0), errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(1.0)
        / pd.to_numeric(agents.get("max_leverage", 6.0), errors="coerce")
        .replace(0, np.nan)
        .fillna(6.0)
    ).clip(0.0, 2.0)

    rows = []

    for i in range(len(agents)):
        for j in range(i + 1, len(agents)):
            wi = weights.iloc[i].to_numpy(dtype=float)
            wj = weights.iloc[j].to_numpy(dtype=float)

            portfolio_similarity = float(np.minimum(wi, wj).sum())
            funding_similarity = float(1.0 - abs(funding_dependence.iloc[i] - funding_dependence.iloc[j]))
            balance_sheet_fragility = float((fragility.iloc[i] + fragility.iloc[j]) / 2.0)

            overlap_weight = (
                0.55 * portfolio_similarity
                + 0.25 * funding_similarity
                + 0.20 * np.clip(balance_sheet_fragility / 2.0, 0.0, 1.0)
            )

            rows.append({
                "Dates": date,
                "tick_id": tick_id,
                "agent_i": agents.iloc[i].get("agent_id"),
                "agent_j": agents.iloc[j].get("agent_id"),
                "agent_i_class": agents.iloc[i].get("agent_class"),
                "agent_j_class": agents.iloc[j].get("agent_class"),
                "portfolio_similarity": portfolio_similarity,
                "funding_similarity": funding_similarity,
                "balance_sheet_fragility": balance_sheet_fragility,
                "overlap_contagion_weight": float(np.clip(overlap_weight, 0.0, 1.0)),
            })

    return pd.DataFrame(rows)


def build_portfolio_overlap_summary_row(
    agents: pd.DataFrame,
    date,
    tick_id,
) -> dict:
    """
    Record compact portfolio-overlap diagnostics without storing every edge.
    """

    n_agents = len(agents)
    if n_agents < 2:
        return {
            "Dates": date,
            "tick_id": tick_id,
            "edge_count": 0,
            "mean_portfolio_similarity": 0.0,
            "mean_funding_similarity": 0.0,
            "mean_overlap_contagion_weight": 0.0,
            "max_overlap_contagion_weight": 0.0,
        }

    asset_ids = list(ASSET_COLUMN_MAP.keys())
    value_cols = [get_asset_value_col(asset_id) for asset_id in asset_ids]

    values = agents.reindex(columns=value_cols, fill_value=0.0).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    row_sums = values.sum(axis=1).replace(0, np.nan)
    weights = values.div(row_sums, axis=0).fillna(0.0).to_numpy(dtype=float)

    funding_dependence = pd.to_numeric(
        agents.get("funding_dependence", 0.5),
        errors="coerce",
    ).fillna(0.5).clip(0.0, 1.0).to_numpy(dtype=float)

    fragility = (
        pd.to_numeric(agents.get("leverage", 1.0), errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(1.0)
        / pd.to_numeric(agents.get("max_leverage", 6.0), errors="coerce")
        .replace(0, np.nan)
        .fillna(6.0)
    ).clip(0.0, 2.0).to_numpy(dtype=float)

    i_idx, j_idx = np.triu_indices(n_agents, k=1)
    portfolio_similarity = np.minimum(weights[i_idx], weights[j_idx]).sum(axis=1)
    funding_similarity = 1.0 - np.abs(funding_dependence[i_idx] - funding_dependence[j_idx])
    balance_sheet_fragility = (fragility[i_idx] + fragility[j_idx]) / 2.0

    overlap_weight = np.clip(
        0.55 * portfolio_similarity
        + 0.25 * funding_similarity
        + 0.20 * np.clip(balance_sheet_fragility / 2.0, 0.0, 1.0),
        0.0,
        1.0,
    )

    return {
        "Dates": date,
        "tick_id": tick_id,
        "edge_count": int(len(overlap_weight)),
        "mean_portfolio_similarity": float(portfolio_similarity.mean()),
        "mean_funding_similarity": float(funding_similarity.mean()),
        "mean_overlap_contagion_weight": float(overlap_weight.mean()),
        "max_overlap_contagion_weight": float(overlap_weight.max()),
    }


def compute_agent_spillover_losses(
    agents: pd.DataFrame,
    assets: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute the connectedness-based spillover loss for each agent.

    The implementation defines:
        Loss^{spillover}_{i,t}
        =
        sum_j q_{i,j,t} P_{j,t} Shock^{spillover}_{j,t}.
    """

    losses = pd.Series(0.0, index=agents.index)

    for _, asset in assets.iterrows():
        asset_id = asset["asset_id"]
        quantity_col = get_asset_quantity_col(asset_id)

        if quantity_col not in agents.columns:
            continue

        price = scalar_float(asset.get("price", asset.get("P_j_t", 100.0)), 100.0)
        spillover_shock = scalar_float(asset.get("Shock_spillover_j_t", 0.0), 0.0)

        # only negative spillovers create losses. positive spillovers do not
        # offset losses in the contagion-loss accounting.
        loss_rate = max(0.0, -spillover_shock)

        losses = losses + (
            pd.to_numeric(agents[quantity_col], errors="coerce").fillna(0.0)
            * price
            * loss_rate
        )

    agents["Loss_spillover_i_t"] = losses

    return agents



def prepare_bilateral_exposure_network(
    bilateral_network: pd.DataFrame | None,
    agents: pd.DataFrame,
    rng: np.random.Generator | None = None,
    require_network: bool = True,
) -> pd.DataFrame:
    """
    Prepare the directed bilateral exposure network for simulation use.
    """

    if bilateral_network is None or bilateral_network.empty:
        if require_network:
            raise ValueError("A bilateral-network-enabled scenario requires a non-empty network.")
        return pd.DataFrame()

    network = bilateral_network.copy()

    required_columns = {
        "edge_id", "lender_agent_id", "borrower_agent_id", "exposure_type",
        "exposure_value", "initial_exposure_value", "base_rollover_probability",
        "rollover_sensitivity_to_crisis", "is_active", "default_loss_realised",
        "cumulative_default_loss", "cumulative_funding_withdrawal",
    }
    missing = sorted(required_columns.difference(network.columns))
    if missing:
        raise ValueError(f"Bilateral network is missing required columns: {missing}")
    if network["edge_id"].isna().any() or network["edge_id"].duplicated().any():
        raise ValueError("Bilateral edge IDs must be complete and unique.")
    if not set(network["exposure_type"].astype(str)).issubset(NETWORK_LAYER_SPECS):
        raise ValueError("Only repo and unsecured_interbank network layers are supported.")

    required_defaults = {
        "exposure_value": 0.0,
        "initial_exposure_value": 0.0,
        "recovery_rate": 0.40,
        "loss_given_default": 0.60,
        "collateral_value": 0.0,
        "net_loss_exposure": np.nan,
        "base_rollover_probability": 0.85,
        "rollover_sensitivity_to_crisis": 0.40,
        "is_active": 1,
        "default_loss_realised": 0,
        "funding_withdrawn_value": 0.0,
        "cumulative_default_loss": 0.0,
        "cumulative_funding_withdrawal": 0.0,
    }

    for col, default in required_defaults.items():
        if col not in network.columns:
            network[col] = default

    numeric_cols = list(required_defaults.keys())

    for col in numeric_cols:
        network[col] = pd.to_numeric(network[col], errors="coerce").fillna(required_defaults[col])

    unsecured = network["exposure_type"].astype(str).eq("unsecured_interbank")
    network.loc[unsecured, "net_loss_exposure"] = (
        network.loc[unsecured, "exposure_value"]
        * network.loc[unsecured, "loss_given_default"]
    )
    network.loc[~unsecured, "net_loss_exposure"] = 0.0

    valid_agents = set(agents["agent_id"].astype(str))

    invalid_reference = ~(
        network["lender_agent_id"].astype(str).isin(valid_agents)
        & network["borrower_agent_id"].astype(str).isin(valid_agents)
        & (network["lender_agent_id"].astype(str) != network["borrower_agent_id"].astype(str))
    )
    if invalid_reference.any():
        raise ValueError("Bilateral network contains missing agents or self-links.")
    if (network["exposure_value"] <= 0).any() or not np.isfinite(network["exposure_value"]).all():
        raise ValueError("Bilateral exposures must be finite and positive.")

    if rng is None:
        rng = np.random.default_rng(0)
    network["maturity_interval_ticks"] = network.get(
        "maturity_bucket", pd.Series("overnight", index=network.index)
    ).astype(str).map(MATURITY_INTERVAL_TICKS).fillna(1).astype(int)
    if "ticks_to_maturity" not in network.columns:
        network["ticks_to_maturity"] = [
            int(rng.integers(1, interval + 1))
            for interval in network["maturity_interval_ticks"]
        ]
    network["ticks_to_maturity"] = pd.to_numeric(
        network["ticks_to_maturity"], errors="coerce"
    ).fillna(network["maturity_interval_ticks"]).clip(lower=0).astype(int)
    network["funding_repayment_requested"] = 0.0
    network["funding_repayment_paid"] = 0.0
    network["funding_shortfall"] = 0.0

    indexed_agents = agents.set_index(agents["agent_id"].astype(str))
    for exposure_type, spec in NETWORK_LAYER_SPECS.items():
        layer = network.loc[network["exposure_type"].astype(str).eq(exposure_type)]
        borrower_edges = layer.groupby(layer["borrower_agent_id"].astype(str))["exposure_value"].sum()
        lender_edges = layer.groupby(layer["lender_agent_id"].astype(str))["exposure_value"].sum()
        borrower_required = pd.to_numeric(indexed_agents[spec["borrower_component"]], errors="coerce").fillna(0.0)
        lender_required = pd.to_numeric(indexed_agents[spec["lender_component"]], errors="coerce").fillna(0.0)
        lender_capacity = pd.to_numeric(indexed_agents[spec["lender_capacity"]], errors="coerce").fillna(0.0)
        if not np.allclose(borrower_edges.reindex(indexed_agents.index, fill_value=0.0), borrower_required, rtol=1e-9, atol=TOLERANCE):
            raise ValueError(f"{exposure_type} edges do not reconcile to borrower liabilities.")
        if not np.allclose(lender_edges.reindex(indexed_agents.index, fill_value=0.0), lender_required, rtol=1e-9, atol=TOLERANCE):
            raise ValueError(f"{exposure_type} edges do not reconcile to lender claim assets.")
        if (lender_required > lender_capacity + TOLERANCE).any():
            raise ValueError(f"{exposure_type} lender claims exceed lending capacity.")

    return network.reset_index(drop=True)


def synchronise_agent_encumbrance(
    agents: pd.DataFrame,
    bilateral_network: pd.DataFrame,
) -> pd.DataFrame:
    """Rebuild borrower encumbrance from live repo edges."""

    for asset_id in CANONICAL_ASSET_IDS:
        agents[get_encumbered_quantity_col(asset_id)] = 0.0
    if bilateral_network.empty:
        return agents
    repo = bilateral_network.loc[
        bilateral_network["exposure_type"].astype(str).eq("repo")
        & pd.to_numeric(bilateral_network["is_active"], errors="coerce").fillna(0).eq(1)
        & pd.to_numeric(bilateral_network["exposure_value"], errors="coerce").fillna(0).gt(TOLERANCE)
    ]
    agent_index = {str(agent_id): idx for idx, agent_id in agents["agent_id"].items()}
    for (borrower_id, asset_id), quantity in repo.groupby(
        [repo["borrower_agent_id"].astype(str), repo["collateral_asset_id"].astype(str)]
    )["collateral_quantity"].sum().items():
        if borrower_id not in agent_index or asset_id not in CANONICAL_ASSET_IDS:
            raise ValueError("Repo encumbrance references an invalid borrower or collateral asset.")
        agents.at[agent_index[borrower_id], get_encumbered_quantity_col(asset_id)] = float(quantity)
    return agents


def _legacy_apply_bilateral_funding_rollover_pressure(
    agents: pd.DataFrame,
    bilateral_network: pd.DataFrame,
    state_row: pd.Series,
    connectedness_lookup: pd.DataFrame | None = None,
    date_col: str = "Dates",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Apply direct bilateral funding rollover stress.

    A fall in rollover probability requires the borrower to repay maturing
    funding. Cash and the corresponding liability must decline together;
    otherwise repayment is incorrectly booked as an equity loss.

    Repayment reduces the borrower's matching liability and converts the
    lender's matching claim asset into cash, preserving both balance sheets.
    """

    if bilateral_network.empty:
        agents["bilateral_funding_withdrawal_i_t"] = 0.0
        return agents, bilateral_network

    agents = agents.copy()
    network = bilateral_network.copy()

    agents["bilateral_funding_withdrawal_i_t"] = 0.0
    agents["bilateral_funding_received_i_t"] = 0.0

    public_crisis_probability = extract_public_crisis_probability(state_row)
    rollover_multiplier = scalar_float(state_row.get("target_funding_provider_rollover_multiplier", 1.0), 1.0)
    connectedness_valid = scalar_float(state_row.get("connectedness_valid_indicator", 0.0), 0.0) >= 1.0
    current_connectedness = get_connectedness_matrix_for_date(
        connectedness_lookup, state_row.get(date_col, state_row.get("Dates")), date_col
    ) if connectedness_valid else pd.DataFrame()
    channel_specs = [
        ("value_credit_sensitive_asset", "credit_spread_cds_stress", 0.50),
        ("value_credit_sensitive_asset", "credit_index_loss_stress", 0.50),
        ("value_financial_sector_equity_asset", "financial_sector_equity_stress", 1.00),
        ("value_real_estate_collateral_sensitive_asset", "collateral_sensitive_stress", 1.00),
        ("value_broad_risky_asset", "volatility_uncertainty", 1.00),
        ("value_safe_asset", "safe_asset_demand_flight_to_quality", 1.00),
        ("value_liquidity_sensitive_etf_market_dislocation_asset", "market_liquidity_etf_dislocation", 1.00),
    ]

    def agent_channel_profile(agent: pd.Series) -> tuple[dict[str, float], float]:
        exposures: dict[str, float] = {}
        for value_col, node, allocation in channel_specs:
            value = max(scalar_float(agent.get(value_col, 0.0), 0.0), 0.0) * allocation
            exposures[normalise_connectedness_node(node)] = exposures.get(
                normalise_connectedness_node(node), 0.0
            ) + value

        short_term_funding = sum(
            max(scalar_float(agent.get(col, 0.0), 0.0), 0.0)
            for col in ["short_term_funding", "repo_borrowing", "interbank_borrowing", "wholesale_funding"]
        )
        if short_term_funding <= 0.0:
            short_term_funding = max(scalar_float(agent.get("liabilities", 0.0), 0.0), 0.0) * max(
                scalar_float(agent.get("funding_dependence", 0.5), 0.5), 0.0
            )
        funding_node = normalise_connectedness_node("funding_interbank_repo_stress")
        exposures[funding_node] = exposures.get(funding_node, 0.0) + short_term_funding

        total_exposure = sum(exposures.values())
        if total_exposure <= 0.0:
            return {}, 0.0
        return {node: value / total_exposure for node, value in exposures.items()}, total_exposure

    matrix_weights: dict[tuple[str, str], float] = {}
    if not current_connectedness.empty:
        transmitter_col = first_existing_column(current_connectedness, ["transmitter", "from_node", "source"])
        receiver_col = first_existing_column(current_connectedness, ["receiver", "to_node", "target"])
        multiplier_col = first_existing_column(current_connectedness, ["connectedness_channel_multiplier"])
        value_col = multiplier_col or first_existing_column(current_connectedness, ["connectedness", "connectedness_weight", "value"])
        if transmitter_col and receiver_col and value_col:
            for _, matrix_row in current_connectedness.iterrows():
                transmitter = normalise_connectedness_node(matrix_row.get(transmitter_col, ""))
                receiver = normalise_connectedness_node(matrix_row.get(receiver_col, ""))
                if transmitter == receiver:
                    continue
                raw_value = scalar_float(matrix_row.get(value_col, 0.0), 0.0)
                if multiplier_col is not None:
                    weight = max(raw_value - 1.0, 0.0)
                else:
                    weight = max(raw_value, 0.0)
                    if weight > 1.0:
                        weight /= 100.0
                matrix_weights[(transmitter, receiver)] = float(np.clip(weight, 0.0, 1.0))

    id_to_index = {
        str(agent_id): idx
        for idx, agent_id in agents["agent_id"].astype(str).items()
    }
    channel_profiles = {
        str(agent_id): agent_channel_profile(agents.loc[idx])
        for idx, agent_id in agents["agent_id"].astype(str).items()
    }

    # agent and class risk metrics are exposure-weighted, not equal-node means.
    for agent_id, idx in id_to_index.items():
        profile, total_exposure = channel_profiles.get(agent_id, ({}, 0.0))
        outgoing = sum(
            transmitter_weight * matrix_weight
            for (transmitter, _), matrix_weight in matrix_weights.items()
            for node, transmitter_weight in profile.items()
            if transmitter == node
        )
        incoming = sum(
            receiver_weight * matrix_weight
            for (_, receiver), matrix_weight in matrix_weights.items()
            for node, receiver_weight in profile.items()
            if receiver == node
        )
        agents.at[idx, "connectedness_exposure_weight"] = total_exposure
        agents.at[idx, "exposure_weighted_directional_to"] = outgoing
        agents.at[idx, "exposure_weighted_directional_from"] = incoming
        agents.at[idx, "exposure_weighted_counterparty_risk"] = 0.5 * (outgoing + incoming)

    class_weight = pd.to_numeric(agents["connectedness_exposure_weight"], errors="coerce").fillna(0.0)
    for agent_class, class_rows in agents.groupby("agent_class"):
        indexes = class_rows.index
        weights = class_weight.loc[indexes]
        denominator = weights.sum()
        if denominator > 0.0:
            class_risk = float(np.average(
                pd.to_numeric(agents.loc[indexes, "exposure_weighted_counterparty_risk"], errors="coerce").fillna(0.0),
                weights=weights,
            ))
        else:
            class_risk = 0.0
        agents.loc[indexes, "class_exposure_weighted_counterparty_risk"] = class_risk

    active_mask = (
        pd.to_numeric(network.get("is_active", 1), errors="coerce").fillna(1).ge(1)
        & pd.to_numeric(network.get("default_loss_realised", 0), errors="coerce").fillna(0).eq(0)
    )

    for edge_idx, edge in network[active_mask].iterrows():
        lender_id = str(edge.get("lender_agent_id"))
        borrower_id = str(edge.get("borrower_agent_id"))

        if lender_id not in id_to_index or borrower_id not in id_to_index:
            continue

        lender_idx = id_to_index[lender_id]
        borrower_idx = id_to_index[borrower_id]

        if scalar_float(agents.at[lender_idx, "default_status"], 0.0) >= 1:
            continue

        if scalar_float(agents.at[borrower_idx, "default_status"], 0.0) >= 1:
            continue

        lender_stress = scalar_float(agents.at[lender_idx, "private_stress_signal"], 0.0)
        borrower_stress = scalar_float(agents.at[borrower_idx, "private_stress_signal"], 0.0)

        base_rollover_probability = scalar_float(edge.get("base_rollover_probability", 0.85), 0.85)
        sensitivity = scalar_float(edge.get("rollover_sensitivity_to_crisis", 0.40), 0.40)

        lender_profile, lender_exposure_weight = channel_profiles.get(lender_id, ({}, 0.0))
        borrower_profile, borrower_exposure_weight = channel_profiles.get(borrower_id, ({}, 0.0))
        channel_strength = sum(
            lender_weight * borrower_weight * matrix_weights.get((transmitter, receiver), 0.0)
            for transmitter, lender_weight in lender_profile.items()
            for receiver, borrower_weight in borrower_profile.items()
        )
        channel_multiplier = float(np.clip(1.0 + channel_strength, 1.0, 2.0))
        dominant_transmitter = max(lender_profile, key=lender_profile.get) if lender_profile else ""
        dominant_receiver = max(borrower_profile, key=borrower_profile.get) if borrower_profile else ""

        network.at[edge_idx, "connectedness_channel_multiplier"] = channel_multiplier
        network.at[edge_idx, "dominant_transmitter_channel"] = dominant_transmitter
        network.at[edge_idx, "dominant_receiver_channel"] = dominant_receiver
        network.at[edge_idx, "lender_channel_exposure_weight"] = lender_exposure_weight
        network.at[edge_idx, "borrower_channel_exposure_weight"] = borrower_exposure_weight

        rollover_probability = (
            base_rollover_probability
            * rollover_multiplier
            - sensitivity * public_crisis_probability * channel_multiplier
            - 0.15 * lender_stress
            - 0.10 * borrower_stress
        )
        rollover_probability = float(np.clip(rollover_probability, 0.0, 1.0))

        withdrawal_fraction = float(np.clip(0.65 - rollover_probability, 0.0, 0.75))
        exposure_value = scalar_float(edge.get("exposure_value", 0.0), 0.0)
        network.at[edge_idx, "exposure_value_before_rollover"] = exposure_value
        effective_exposure_value = exposure_value * channel_multiplier
        network.at[edge_idx, "channel_adjusted_exposure_value"] = effective_exposure_value
        network.at[edge_idx, "effective_exposure_ij"] = effective_exposure_value
        borrower_liabilities = scalar_float(agents.at[borrower_idx, "liabilities"], 0.0)
        funding_withdrawal = min(
            effective_exposure_value * withdrawal_fraction,
            max(borrower_liabilities, 0.0),
        )

        if funding_withdrawal <= 0:
            network.at[edge_idx, "funding_withdrawn_value"] = 0.0
            continue

        borrower_cash = scalar_float(agents.at[borrower_idx, "cash"], 0.0)
        agents.at[borrower_idx, "cash"] = borrower_cash - funding_withdrawal
        agents.at[borrower_idx, "liabilities"] = max(
            0.0,
            borrower_liabilities - funding_withdrawal,
        )
        exposure_type = str(edge.get("exposure_type", ""))
        if exposure_type == "repo":
            borrower_component = "repo_borrowing"
            lender_component = "reverse_repo_assets"
        elif exposure_type == "unsecured_interbank":
            borrower_component = "interbank_borrowing"
            lender_component = "interbank_loan_assets"
        else:
            raise ValueError(f"Unknown bilateral funding layer: {exposure_type}")
        agents.at[borrower_idx, borrower_component] = max(
            0.0,
            scalar_float(agents.at[borrower_idx, borrower_component], 0.0)
            - funding_withdrawal,
        )
        agents.at[borrower_idx, "short_term_funding"] = max(
            0.0,
            scalar_float(agents.at[borrower_idx, "short_term_funding"], 0.0)
            - funding_withdrawal,
        )
        agents.at[lender_idx, lender_component] = max(
            0.0,
            scalar_float(agents.at[lender_idx, lender_component], 0.0)
            - funding_withdrawal,
        )
        agents.at[lender_idx, "cash"] = (
            scalar_float(agents.at[lender_idx, "cash"], 0.0)
            + funding_withdrawal
        )

        agents.at[borrower_idx, "bilateral_funding_withdrawal_i_t"] = (
            scalar_float(agents.at[borrower_idx, "bilateral_funding_withdrawal_i_t"], 0.0)
            + funding_withdrawal
        )
        agents.at[lender_idx, "bilateral_funding_received_i_t"] = (
            scalar_float(agents.at[lender_idx, "bilateral_funding_received_i_t"], 0.0)
            + funding_withdrawal
        )

        network.at[edge_idx, "funding_withdrawn_value"] = funding_withdrawal
        network.at[edge_idx, "cumulative_funding_withdrawal"] = (
            scalar_float(network.at[edge_idx, "cumulative_funding_withdrawal"], 0.0)
            + funding_withdrawal
        )
        network.at[edge_idx, "exposure_value"] = max(0.0, exposure_value - funding_withdrawal)

    return agents, network


def apply_bilateral_funding_rollover_pressure(
    agents: pd.DataFrame,
    bilateral_network: pd.DataFrame,
    state_row: pd.Series,
    rng: np.random.Generator,
    connectedness_lookup: pd.DataFrame | None = None,
    date_col: str = "Dates",
    secured_funding_withdrawal_sensitivity: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Settle only maturing funding, without changing contractual notionals."""

    agents = agents.copy()
    network = bilateral_network.copy()
    for col in [
        "bilateral_funding_withdrawal_i_t", "bilateral_funding_received_i_t",
        "funding_repayment_requested_i_t", "funding_repayment_paid_i_t",
        "funding_shortfall_i_t",
    ]:
        agents[col] = 0.0
    if network.empty:
        return agents, network

    public_signal = extract_public_crisis_probability(state_row)
    rollover_multiplier = scalar_float(
        state_row.get("target_funding_provider_rollover_multiplier", 1.0), 1.0
    )
    current_matrix = get_connectedness_matrix_for_date(
        connectedness_lookup,
        state_row.get(date_col, state_row.get("Dates")),
        date_col,
    )
    if current_matrix.empty or "connectedness_weight" not in current_matrix.columns:
        channel_strength = 0.0
    else:
        weights = pd.to_numeric(current_matrix["connectedness_weight"], errors="coerce")
        if weights.isna().any() or not weights.between(0.0, 1.0).all():
            raise ValueError("Counterparty connectedness weights must be finite 0-1 shares.")
        channel_strength = float(weights.mean())

    id_to_index = {str(agent_id): idx for idx, agent_id in agents["agent_id"].items()}
    active = (
        pd.to_numeric(network["is_active"], errors="coerce").fillna(0).eq(1)
        & pd.to_numeric(network["default_loss_realised"], errors="coerce").fillna(0).eq(0)
        & pd.to_numeric(network["exposure_value"], errors="coerce").fillna(0).gt(TOLERANCE)
    )
    network.loc[active, "ticks_to_maturity"] = (
        pd.to_numeric(network.loc[active, "ticks_to_maturity"], errors="coerce")
        .fillna(1).astype(int) - 1
    ).clip(lower=0)

    for edge_idx, edge in network.loc[active & network["ticks_to_maturity"].le(0)].iterrows():
        lender_id = str(edge["lender_agent_id"])
        borrower_id = str(edge["borrower_agent_id"])
        lender_idx = id_to_index[lender_id]
        borrower_idx = id_to_index[borrower_id]
        if agents.at[lender_idx, "default_status"] or agents.at[borrower_idx, "default_status"]:
            continue

        def balance_sheet_signal(agent_idx) -> float:
            leverage = scalar_float(agents.at[agent_idx, "leverage"], 1.0)
            leverage_limit = max(scalar_float(agents.at[agent_idx, "max_leverage"], 1.0), TOLERANCE)
            total_assets = max(scalar_float(agents.at[agent_idx, "total_assets"], 0.0), TOLERANCE)
            cash_ratio = max(scalar_float(agents.at[agent_idx, "cash"], 0.0), 0.0) / total_assets
            cash_target = max(scalar_float(agents.at[agent_idx, "liquidity_buffer_target"], 0.05), TOLERANCE)
            leverage_pressure = np.clip(leverage / leverage_limit - 0.75, 0.0, 1.0)
            liquidity_pressure = np.clip((cash_target - cash_ratio) / cash_target, 0.0, 1.0)
            return float(0.60 * leverage_pressure + 0.40 * liquidity_pressure)

        lender_private = balance_sheet_signal(lender_idx)
        borrower_private = balance_sheet_signal(borrower_idx)
        stress = float(np.clip(
            0.55 * public_signal + 0.25 * lender_private + 0.20 * borrower_private,
            0.0, 1.0,
        ))
        sensitivity = scalar_float(edge.get("rollover_sensitivity_to_crisis", 0.4), 0.4)
        sensitivity *= float(np.clip(secured_funding_withdrawal_sensitivity, 0.25, 3.0))
        base_probability = scalar_float(edge.get("base_rollover_probability", 0.85), 0.85)
        rollover_probability = float(np.clip(
            base_probability * rollover_multiplier
            - sensitivity * stress * (1.0 + channel_strength),
            0.0, 1.0,
        ))
        network.at[edge_idx, "rollover_probability"] = rollover_probability
        network.at[edge_idx, "connectedness_channel_multiplier"] = 1.0 + channel_strength

        if rng.random() < rollover_probability:
            network.at[edge_idx, "ticks_to_maturity"] = int(edge["maturity_interval_ticks"])
            network.at[edge_idx, "funding_repayment_requested"] = 0.0
            network.at[edge_idx, "funding_repayment_paid"] = 0.0
            network.at[edge_idx, "funding_shortfall"] = 0.0
            continue

        exposure_before = scalar_float(edge["exposure_value"], 0.0)
        requested = exposure_before
        borrower_cash = max(scalar_float(agents.at[borrower_idx, "cash"], 0.0), 0.0)
        paid = min(requested, borrower_cash)
        shortfall = requested - paid
        spec = NETWORK_LAYER_SPECS[str(edge["exposure_type"])]

        if paid > 0.0:
            agents.at[borrower_idx, "cash"] = borrower_cash - paid
            agents.at[borrower_idx, spec["borrower_component"]] = max(
                0.0, scalar_float(agents.at[borrower_idx, spec["borrower_component"]], 0.0) - paid
            )
            agents.at[lender_idx, spec["lender_component"]] = max(
                0.0, scalar_float(agents.at[lender_idx, spec["lender_component"]], 0.0) - paid
            )
            agents.at[lender_idx, "cash"] = scalar_float(agents.at[lender_idx, "cash"], 0.0) + paid
            remaining_fraction = max(0.0, (exposure_before - paid) / max(exposure_before, TOLERANCE))
            network.at[edge_idx, "exposure_value"] = exposure_before - paid
            if str(edge["exposure_type"]) == "repo":
                network.at[edge_idx, "collateral_quantity"] = (
                    scalar_float(edge.get("collateral_quantity", 0.0), 0.0) * remaining_fraction
                )
                network.at[edge_idx, "collateral_value"] = (
                    scalar_float(edge.get("collateral_value", 0.0), 0.0) * remaining_fraction
                )

        network.at[edge_idx, "funding_repayment_requested"] = requested
        network.at[edge_idx, "funding_repayment_paid"] = paid
        network.at[edge_idx, "funding_shortfall"] = shortfall
        network.at[edge_idx, "funding_withdrawn_value"] = requested
        network.at[edge_idx, "cumulative_funding_withdrawal"] = (
            scalar_float(edge.get("cumulative_funding_withdrawal", 0.0), 0.0) + paid
        )
        agents.at[borrower_idx, "funding_repayment_requested_i_t"] += requested
        agents.at[borrower_idx, "funding_repayment_paid_i_t"] += paid
        agents.at[borrower_idx, "funding_shortfall_i_t"] += shortfall
        agents.at[borrower_idx, "bilateral_funding_withdrawal_i_t"] += requested
        agents.at[lender_idx, "bilateral_funding_received_i_t"] += paid
        if shortfall <= TOLERANCE and network.at[edge_idx, "exposure_value"] > TOLERANCE:
            network.at[edge_idx, "ticks_to_maturity"] = int(edge["maturity_interval_ticks"])

    agents["short_term_funding"] = (
        agents["repo_borrowing"] + agents["interbank_borrowing"] + agents["wholesale_funding"]
    )
    agents = synchronise_agent_encumbrance(agents, network)
    return agents, network


def _legacy_apply_bilateral_default_contagion(
    agents: pd.DataFrame,
    bilateral_network: pd.DataFrame,
    default_rows: list[dict],
    state_row: pd.Series,
    date,
    assets: pd.DataFrame | None = None,
    repo_liquidation_discount: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """
    Apply direct bilateral counterparty losses when borrowers default.

    If borrower j defaults, each lender i with an active exposure to j suffers:
        DirectLoss_{i,j,t}
        =
        max(0, Exposure_{i,j,t} - Recovery_{i,j,t})
    """

    if bilateral_network.empty or not default_rows:
        agents["direct_counterparty_loss_i_t"] = 0.0
        return agents, bilateral_network, []

    agents = agents.copy()
    network = bilateral_network.copy()
    agents["direct_counterparty_loss_i_t"] = 0.0

    id_to_index = {
        str(agent_id): idx
        for idx, agent_id in agents["agent_id"].astype(str).items()
    }

    defaulted_borrowers = {
        str(row.get("agent_id"))
        for row in default_rows
        if int(row.get("Default_i_t", 0)) == 1
    }

    contagion_rows = []

    active_mask = (
        pd.to_numeric(network.get("is_active", 1), errors="coerce").fillna(1).ge(1)
        & pd.to_numeric(network.get("default_loss_realised", 0), errors="coerce").fillna(0).eq(0)
    )

    for edge_idx, edge in network[active_mask].iterrows():
        borrower_id = str(edge.get("borrower_agent_id"))

        if borrower_id not in defaulted_borrowers:
            continue

        lender_id = str(edge.get("lender_agent_id"))

        if lender_id not in id_to_index:
            continue

        lender_idx = id_to_index[lender_id]

        exposure_value = scalar_float(edge.get("exposure_value", 0.0), 0.0)
        channel_multiplier = scalar_float(edge.get("connectedness_channel_multiplier", 1.0), 1.0)
        effective_exposure_value = exposure_value * max(channel_multiplier, 1.0)
        recovery_rate = scalar_float(edge.get("recovery_rate", 0.40), 0.40)
        exposure_type = str(edge.get("exposure_type", ""))
        if exposure_type == "repo":
            if assets is None or assets.empty:
                raise ValueError("Runtime repo default loss requires current asset prices.")
            collateral_asset_id = str(edge.get("collateral_asset_id", ""))
            current_asset = assets.loc[
                assets["asset_id"].astype(str).eq(collateral_asset_id)
            ]
            if len(current_asset) != 1:
                raise ValueError(
                    f"Missing current collateral price for {collateral_asset_id}."
                )
            current_collateral_price = scalar_float(
                current_asset.iloc[0].get("price"), np.nan
            )
            collateral_quantity = scalar_float(
                edge.get("collateral_quantity", 0.0), 0.0
            )
            collateral_proceeds = min(
                effective_exposure_value,
                collateral_quantity
                * current_collateral_price
                * (1.0 - repo_liquidation_discount),
            )
            recovered_value = collateral_proceeds
            direct_loss = max(0.0, effective_exposure_value - collateral_proceeds)
        elif exposure_type == "unsecured_interbank":
            loss_given_default = scalar_float(
                edge.get("loss_given_default", 1.0 - recovery_rate),
                1.0 - recovery_rate,
            )
            direct_loss = effective_exposure_value * loss_given_default
            recovered_value = effective_exposure_value - direct_loss
        else:
            raise ValueError(f"Unknown bilateral funding layer: {exposure_type}")

        if exposure_type == "repo":
            lender_component = "reverse_repo_assets"
        elif exposure_type == "unsecured_interbank":
            lender_component = "interbank_loan_assets"
        else:
            raise ValueError(f"Unknown bilateral funding layer: {exposure_type}")
        lender_claim = scalar_float(agents.at[lender_idx, lender_component], 0.0)
        agents.at[lender_idx, lender_component] = max(
            0.0, lender_claim - exposure_value
        )
        agents.at[lender_idx, "cash"] = (
            scalar_float(agents.at[lender_idx, "cash"], 0.0)
            + recovered_value
        )
        agents.at[lender_idx, "direct_counterparty_loss_i_t"] = (
            scalar_float(agents.at[lender_idx, "direct_counterparty_loss_i_t"], 0.0)
            + direct_loss
        )

        if "cumulative_direct_counterparty_losses" not in agents.columns:
            agents["cumulative_direct_counterparty_losses"] = 0.0

        agents.at[lender_idx, "cumulative_direct_counterparty_losses"] = (
            scalar_float(agents.at[lender_idx, "cumulative_direct_counterparty_losses"], 0.0)
            + direct_loss
        )

        network.at[edge_idx, "default_loss_realised"] = 1
        network.at[edge_idx, "is_active"] = 0
        network.at[edge_idx, "exposure_value"] = 0.0
        network.at[edge_idx, "cumulative_default_loss"] = (
            scalar_float(network.at[edge_idx, "cumulative_default_loss"], 0.0)
            + direct_loss
        )

        contagion_rows.append({
            "Dates": date,
            "tick_id": state_row.get("abm_tick", state_row.get("tick_id", np.nan)),
            "edge_id": edge.get("edge_id", edge_idx),
            "lender_agent_id": lender_id,
            "borrower_agent_id": borrower_id,
            "exposure_type": edge.get("exposure_type", np.nan),
            "exposure_value_before_default": exposure_value,
            "effective_exposure_before_default": effective_exposure_value,
            "connectedness_channel_multiplier": channel_multiplier,
            "recovered_value": recovered_value,
            "direct_counterparty_loss": direct_loss,
            "lender_cash_after_loss": agents.at[lender_idx, "cash"],
        })

    return agents, network, contagion_rows


def apply_bilateral_default_contagion(
    agents: pd.DataFrame,
    bilateral_network: pd.DataFrame,
    default_rows: list[dict],
    state_row: pd.Series,
    date,
    assets: pd.DataFrame,
    repo_liquidation_discount: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict]]:
    """Resolve contractual claims and transfer seized collateral exactly once."""

    agents = agents.copy()
    network = bilateral_network.copy()
    assets = assets.copy()
    agents["direct_counterparty_loss_i_t"] = 0.0
    if "cumulative_direct_counterparty_losses" not in agents.columns:
        agents["cumulative_direct_counterparty_losses"] = 0.0
    if network.empty or not default_rows:
        return agents, network, assets, []

    defaulted = {
        str(row["agent_id"]) for row in default_rows if int(row.get("Default_i_t", 0)) == 1
    }
    id_to_index = {str(agent_id): idx for idx, agent_id in agents["agent_id"].items()}
    asset_to_index = {str(asset_id): idx for idx, asset_id in assets["asset_id"].items()}
    contagion_rows = []
    active = (
        pd.to_numeric(network["is_active"], errors="coerce").fillna(0).eq(1)
        & pd.to_numeric(network["default_loss_realised"], errors="coerce").fillna(0).eq(0)
    )

    for edge_idx, edge in network.loc[active].iterrows():
        borrower_id = str(edge["borrower_agent_id"])
        if borrower_id not in defaulted:
            continue
        lender_id = str(edge["lender_agent_id"])
        lender_idx = id_to_index[lender_id]
        borrower_idx = id_to_index[borrower_id]
        exposure = max(scalar_float(edge["exposure_value"], 0.0), 0.0)
        layer = str(edge["exposure_type"])
        spec = NETWORK_LAYER_SPECS[layer]
        recovered = 0.0
        collateral_quantity = 0.0

        if layer == "repo":
            collateral_asset_id = str(edge["collateral_asset_id"])
            asset_idx = asset_to_index[collateral_asset_id]
            price = scalar_float(assets.at[asset_idx, "price"], 0.0)
            collateral_quantity = max(scalar_float(edge.get("collateral_quantity", 0.0), 0.0), 0.0)
            borrower_quantity_col = get_asset_quantity_col(collateral_asset_id)
            collateral_quantity = min(
                collateral_quantity,
                max(scalar_float(agents.at[borrower_idx, borrower_quantity_col], 0.0), 0.0),
            )
            gross_proceeds = min(
                exposure,
                collateral_quantity * price * (1.0 - repo_liquidation_discount),
            )
            external_cash = max(scalar_float(assets.at[asset_idx, "external_market_cash"], 0.0), 0.0)
            recovered = min(gross_proceeds, external_cash)
            quantity_transferred = min(
                collateral_quantity,
                recovered / max(price * (1.0 - repo_liquidation_discount), TOLERANCE),
            )
            agents.at[borrower_idx, borrower_quantity_col] = max(
                0.0, scalar_float(agents.at[borrower_idx, borrower_quantity_col], 0.0) - quantity_transferred
            )
            assets.at[asset_idx, "external_market_inventory_quantity"] += quantity_transferred
            assets.at[asset_idx, "external_market_cash"] -= recovered
            assets.at[asset_idx, "pending_default_price_impact_quantity"] += quantity_transferred
            assets.at[asset_idx, "default_liquidation_sales"] += quantity_transferred
        elif layer == "unsecured_interbank":
            lgd = float(np.clip(scalar_float(edge.get("loss_given_default", 0.60), 0.60), 0.0, 1.0))
            target_recovery = exposure * (1.0 - lgd)
            borrower_cash = max(scalar_float(agents.at[borrower_idx, "cash"], 0.0), 0.0)
            recovered = min(target_recovery, borrower_cash)
            agents.at[borrower_idx, "cash"] = borrower_cash - recovered
        else:
            raise ValueError(f"Unknown bilateral layer: {layer}")

        direct_loss = max(0.0, exposure - recovered)
        agents.at[lender_idx, spec["lender_component"]] = max(
            0.0, scalar_float(agents.at[lender_idx, spec["lender_component"]], 0.0) - exposure
        )
        agents.at[borrower_idx, spec["borrower_component"]] = max(
            0.0, scalar_float(agents.at[borrower_idx, spec["borrower_component"]], 0.0) - exposure
        )
        agents.at[lender_idx, "cash"] += recovered
        agents.at[lender_idx, "direct_counterparty_loss_i_t"] += direct_loss
        agents.at[lender_idx, "cumulative_direct_counterparty_losses"] += direct_loss
        network.at[edge_idx, "external_resolution_cash_paid"] = recovered
        network.at[edge_idx, "default_loss_realised"] = 1
        network.at[edge_idx, "is_active"] = 0
        network.at[edge_idx, "exposure_value"] = 0.0
        network.at[edge_idx, "collateral_quantity"] = 0.0
        network.at[edge_idx, "collateral_value"] = 0.0
        network.at[edge_idx, "cumulative_default_loss"] += direct_loss
        contagion_rows.append({
            "Dates": date,
            "tick_id": state_row.get("abm_tick", state_row.get("tick_id", np.nan)),
            "edge_id": edge["edge_id"],
            "lender_agent_id": lender_id,
            "borrower_agent_id": borrower_id,
            "exposure_type": layer,
            "exposure_value_before_default": exposure,
            "recovered_value": recovered,
            "direct_counterparty_loss": direct_loss,
            "collateral_quantity_transferred": collateral_quantity,
        })

    agents["short_term_funding"] = (
        agents["repo_borrowing"] + agents["interbank_borrowing"] + agents["wholesale_funding"]
    )
    agents = synchronise_agent_encumbrance(agents, network)
    return agents, network, assets, contagion_rows


def build_bilateral_exposure_history_rows(
    bilateral_network: pd.DataFrame,
    state_row: pd.Series,
    date,
) -> list[dict]:
    """
    Record bilateral network state by tick.
    """

    if bilateral_network.empty:
        return []

    rows = []
    tick_id = state_row.get("abm_tick", state_row.get("tick_id", np.nan))

    for _, edge in bilateral_network.iterrows():
        row = {
            "Dates": date,
            "tick_id": tick_id,
        }

        for col in BILATERAL_EXPOSURE_HISTORY_COLUMNS:
            row[col] = edge.get(col, np.nan)

        rows.append(row)

    return rows

def build_scenario_metadata(
    scenario_name: str,
    scenario_type: str,
    random_seed: int | None,
    max_ticks: int | None,
    record_agent_frequency: int,
    master_state: pd.DataFrame,
) -> pd.DataFrame:
    """
    Store lightweight scenario metadata for reproducibility.
    """

    rows = [
        {"field": "scenario_name", "value": scenario_name},
        {"field": "scenario_type", "value": scenario_type},
        {"field": "random_seed", "value": random_seed},
        {"field": "max_ticks", "value": max_ticks},
        {"field": "record_agent_frequency", "value": record_agent_frequency},
        {"field": "input_start_date", "value": master_state["Dates"].min() if "Dates" in master_state.columns else np.nan},
        {"field": "input_end_date", "value": master_state["Dates"].max() if "Dates" in master_state.columns else np.nan},
        {"field": "input_ticks", "value": len(master_state)},
        {"field": "uses_empirical_conditioning", "value": True},
        {"field": "uses_dynamic_connectedness", "value": True},
        {"field": "uses_heterogeneous_agents", "value": True},
        {"field": "price_formation", "value": "reduced_form_batch_clearing"},
        {"field": "default_channels", "value": "solvency_and_liquidity"},
        {"field": "reduced_form_mechanisms", "value": "funding_provider; policy_authority; fundamental_investor; external_market"},
        {"field": "active_specialist_agents", "value": "liquidity_provider"},
    ]

    return pd.DataFrame(rows)


def infer_periods_per_year(master_state: pd.DataFrame, date_col: str = "Dates") -> int:
    """Infer a regular simulation frequency and reject materially irregular grids."""

    dates = pd.to_datetime(master_state[date_col], errors="coerce").sort_values()
    if len(dates) < 2:
        return 252
    gaps = dates.diff().dropna().dt.total_seconds() / 86400.0
    if (gaps <= 0).any():
        raise ValueError("Simulation dates must be strictly increasing.")
    median_gap = float(gaps.median())
    if (gaps - median_gap).abs().max() > max(3.0, 2.0 * median_gap):
        raise ValueError("The simulation date grid is too irregular for fixed-period dynamics.")
    if median_gap <= 1.5:
        return 252
    if median_gap <= 9.0:
        return 52
    if median_gap <= 35.0:
        return 12
    return max(1, int(round(365.25 / median_gap)))


def recompute_balance_sheets(
    agents: pd.DataFrame,
    assets: pd.DataFrame,
) -> pd.DataFrame:
    """
    Revalue all agent portfolios and recompute assets, liabilities, equity and
    leverage.
    """

    total_asset_values = pd.Series(0.0, index=agents.index)

    for _, asset in assets.iterrows():
        asset_id = asset["asset_id"]
        quantity_col = get_asset_quantity_col(asset_id)
        value_col = get_asset_value_col(asset_id)

        if quantity_col not in agents.columns:
            agents[quantity_col] = 0.0

        agents[value_col] = (
            pd.to_numeric(agents[quantity_col], errors="coerce").fillna(0.0)
            * scalar_float(asset["price"], 100.0)
        )

        total_asset_values = total_asset_values + agents[value_col]

    agents["cash"] = pd.to_numeric(agents.get("cash", 0.0), errors="coerce").fillna(0.0)

    bilateral_claim_assets = (
        pd.to_numeric(agents.get("reverse_repo_assets", 0.0), errors="coerce").fillna(0.0)
        + pd.to_numeric(agents.get("interbank_loan_assets", 0.0), errors="coerce").fillna(0.0)
    )
    posted_margin = pd.to_numeric(
        agents.get("posted_margin_cash", pd.Series(0.0, index=agents.index)),
        errors="coerce",
    ).fillna(0.0).clip(lower=0.0)
    agents["posted_margin_cash"] = posted_margin
    agents["total_assets"] = (
        agents["cash"] + posted_margin + total_asset_values + bilateral_claim_assets
    )

    for col in LIABILITY_COMPONENT_COLUMNS:
        if col not in agents.columns:
            agents[col] = 0.0
        agents[col] = pd.to_numeric(agents[col], errors="coerce").fillna(0.0).clip(lower=0.0)
    agents["short_term_funding"] = (
        agents["repo_borrowing"]
        + agents["interbank_borrowing"]
        + agents["wholesale_funding"]
    )
    agents["liabilities"] = agents[list(LIABILITY_COMPONENT_COLUMNS)].sum(axis=1)

    agents["equity"] = agents["total_assets"] - agents["liabilities"]
    agents["leverage"] = agents["total_assets"] / agents["equity"].replace(0, np.nan)
    agents["leverage"] = agents["leverage"].replace([np.inf, -np.inf], np.nan).fillna(999.0)

    return agents


def assert_abm_invariants(
    agents: pd.DataFrame,
    assets: pd.DataFrame,
    tick_label,
    bilateral_network: pd.DataFrame | None = None,
    atol: float = 1e-8,
    rtol: float = 1e-10,
) -> None:
    """Fail fast when core accounting or state-domain invariants are broken."""

    total_assets = pd.to_numeric(agents["total_assets"], errors="coerce")
    liabilities = pd.to_numeric(agents["liabilities"], errors="coerce")
    equity = pd.to_numeric(agents["equity"], errors="coerce")
    residual = (total_assets - liabilities - equity).abs()
    tolerance = atol + rtol * total_assets.abs().clip(lower=1.0)

    if residual.isna().any() or (residual > tolerance).any():
        worst_idx = residual.fillna(np.inf).idxmax()
        raise AssertionError(
            f"Balance-sheet identity failed at {tick_label} for agent "
            f"{agents.at[worst_idx, 'agent_id']}: residual={residual.at[worst_idx]}."
        )

    for col in ["cash", "liabilities"]:
        values = pd.to_numeric(agents[col], errors="coerce")
        if values.isna().any() or (values < -atol).any():
            raise AssertionError(f"Invalid {col} at {tick_label}: minimum={values.min()}.")

    for asset_id in ASSET_COLUMN_MAP:
        quantity_col = get_asset_quantity_col(asset_id)
        if quantity_col in agents.columns:
            quantities = pd.to_numeric(agents[quantity_col], errors="coerce")
            if quantities.isna().any() or (quantities < -atol).any():
                raise AssertionError(
                    f"Invalid holding {quantity_col} at {tick_label}: minimum={quantities.min()}."
                )

    component_total = agents[list(LIABILITY_COMPONENT_COLUMNS)].apply(
        pd.to_numeric, errors="coerce"
    ).sum(axis=1)
    if not np.allclose(component_total, liabilities, rtol=rtol, atol=atol):
        raise AssertionError(f"Liability components do not reconcile at {tick_label}.")

    for _, asset in assets.iterrows():
        asset_id = str(asset["asset_id"])
        agent_quantity = pd.to_numeric(
            agents[get_asset_quantity_col(asset_id)], errors="coerce"
        ).fillna(0.0).sum()
        outside_quantity = (
            scalar_float(asset.get("external_market_inventory_quantity", 0.0), 0.0)
            + scalar_float(asset.get("stabilising_inventory_quantity", 0.0), 0.0)
        )
        outstanding = scalar_float(asset.get("q_outstanding_j_t", 0.0), 0.0)
        if not np.isclose(agent_quantity + outside_quantity, outstanding, rtol=rtol, atol=atol):
            raise AssertionError(
                f"Outstanding quantity is not conserved for {asset_id} at {tick_label}: "
                f"agents={agent_quantity}, outside={outside_quantity}, outstanding={outstanding}."
            )
        encumbered = pd.to_numeric(
            agents[get_encumbered_quantity_col(asset_id)], errors="coerce"
        ).fillna(0.0)
        holdings = pd.to_numeric(
            agents[get_asset_quantity_col(asset_id)], errors="coerce"
        ).fillna(0.0)
        if (encumbered < -atol).any() or (encumbered > holdings + atol).any():
            raise AssertionError(f"Invalid collateral encumbrance for {asset_id} at {tick_label}.")

    posted_margin = pd.to_numeric(agents["posted_margin_cash"], errors="coerce")
    remaining_support = pd.to_numeric(
        assets["remaining_stabilising_capacity_value"], errors="coerce"
    )
    external_cash = pd.to_numeric(assets["external_market_cash"], errors="coerce")
    if posted_margin.isna().any() or (posted_margin < -atol).any():
        raise AssertionError(f"Invalid posted margin at {tick_label}.")
    if remaining_support.isna().any() or (remaining_support < -atol).any():
        raise AssertionError(f"Stabilising capacity became negative at {tick_label}.")
    if external_cash.isna().any() or (external_cash < -atol).any():
        raise AssertionError(f"External-market cash became negative at {tick_label}.")

    if bilateral_network is not None and not bilateral_network.empty:
        indexed_agents = agents.set_index(agents["agent_id"].astype(str))
        active_edges = bilateral_network.loc[
            pd.to_numeric(bilateral_network["is_active"], errors="coerce").fillna(0).eq(1)
        ]
        for layer, spec in NETWORK_LAYER_SPECS.items():
            edges = active_edges.loc[active_edges["exposure_type"].astype(str).eq(layer)]
            borrower_edges = edges.groupby(edges["borrower_agent_id"].astype(str))["exposure_value"].sum().reindex(indexed_agents.index, fill_value=0.0)
            lender_edges = edges.groupby(edges["lender_agent_id"].astype(str))["exposure_value"].sum().reindex(indexed_agents.index, fill_value=0.0)
            if not np.allclose(borrower_edges, indexed_agents[spec["borrower_component"]], rtol=rtol, atol=atol):
                raise AssertionError(f"{layer} borrower liabilities diverged from edges at {tick_label}.")
            if not np.allclose(lender_edges, indexed_agents[spec["lender_component"]], rtol=rtol, atol=atol):
                raise AssertionError(f"{layer} lender claims diverged from edges at {tick_label}.")

    depth = pd.to_numeric(assets["Depth_j_t"], errors="coerce")
    base_depth = pd.to_numeric(assets["base_market_depth"], errors="coerce")
    depth_ratio = depth / base_depth.replace(0, np.nan)
    if depth_ratio.isna().any() or (depth_ratio < 0.05 - atol).any() or (depth_ratio > 1.50 + atol).any():
        raise AssertionError(
            f"Market depth left stochastic bounds [0.05, 1.50] at {tick_label}: "
            f"range=({depth_ratio.min()}, {depth_ratio.max()})."
        )


def extract_public_crisis_probability(state_row: pd.Series) -> float:
    """
    Extract public crisis probability p^C_t from the state row.
    """

    for col in [
        "public_crisis_probability",
        "hmm_crisis_probability",
        "threshold_crisis_probability",
        "constraint_intensity",
    ]:
        if col in state_row.index:
            value = scalar_float(state_row.get(col), np.nan)

            if not np.isnan(value):
                return float(np.clip(value, 0.0, 1.0))

    return 0.0


def update_agent_beliefs(
    agents: pd.DataFrame,
    assets: pd.DataFrame,
    state_row: pd.Series,
) -> pd.DataFrame:
    """
    Update private stress signals and perceived crisis probabilities.
    """

    public_crisis_probability = extract_public_crisis_probability(state_row)

    total_assets = pd.to_numeric(agents["total_assets"], errors="coerce").replace(0, np.nan)
    leverage = pd.to_numeric(agents["leverage"], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(999.0)
    max_leverage = pd.to_numeric(agents.get("max_leverage", 6.0), errors="coerce").replace(0, np.nan).fillna(6.0)

    leverage_pressure = (leverage / max_leverage).clip(lower=0.0, upper=2.0) / 2.0

    cash_ratio = pd.to_numeric(agents["cash"], errors="coerce").fillna(0.0) / total_assets
    cash_target = pd.to_numeric(agents.get("liquidity_buffer_target", 0.05), errors="coerce").fillna(0.05)

    liquidity_pressure = ((cash_target - cash_ratio).clip(lower=0.0) / cash_target.replace(0, np.nan)).fillna(0.0).clip(0.0, 1.0)

    stressed_asset_exposure = pd.Series(0.0, index=agents.index)

    for _, asset in assets.iterrows():
        asset_id = asset["asset_id"]
        value_col = get_asset_value_col(asset_id)
        stress_signal = scalar_float(asset.get("S_k_t", asset.get("Shock_j_t", 0.0)), 0.0)
        stress_component = np.clip(max(stress_signal, 0.0) / 4.0, 0.0, 1.0)

        if value_col in agents.columns:
            stressed_asset_exposure = stressed_asset_exposure + (
                pd.to_numeric(agents[value_col], errors="coerce").fillna(0.0)
                / total_assets
            ).fillna(0.0) * stress_component

    funding_dependence = pd.to_numeric(
        agents.get("funding_dependence", 0.5),
        errors="coerce",
    ).fillna(0.5).clip(0.0, 1.0)

    private_stress_signal = (
        0.35 * leverage_pressure
        + 0.25 * liquidity_pressure
        + 0.20 * funding_dependence * public_crisis_probability
        + 0.20 * stressed_asset_exposure.clip(0.0, 1.0)
    ).clip(0.0, 1.0)

    public_weight = pd.to_numeric(
        agents.get("public_signal_weight", 0.65),
        errors="coerce",
    ).fillna(0.65).clip(0.0, 1.0)
    private_weight = pd.to_numeric(
        agents.get("private_signal_weight", 0.35),
        errors="coerce",
    ).fillna(0.35).clip(0.0, 1.0)
    weight_total = public_weight + private_weight
    if weight_total.le(0).any():
        raise ValueError("Every agent must assign positive weight to public or private information.")
    public_weight = public_weight / weight_total
    private_weight = private_weight / weight_total

    agents["private_stress_signal"] = private_stress_signal
    agents["perceived_crisis_probability"] = (
        public_weight * public_crisis_probability
        + private_weight * private_stress_signal
    ).clip(0.0, 1.0)

    return agents


def update_agent_constraints(
    agents: pd.DataFrame,
    state_row: pd.Series,
    initialise: bool = False,
    agent_class_lookup: pd.DataFrame | None = None,
    date_col: str = "Dates",
    target_leverage_adjustment_speed: float = 1.0,
) -> pd.DataFrame:
    """
    Apply time-varying mapped constraints to agents.
    """

    date = state_row.get(date_col, state_row.get("Dates", np.nan))
    current_lookup = get_current_agent_class_lookup_for_date(
        agent_class_lookup,
        date,
        date_col,
    )

    target_specs = {
        "agent_target_funding_cost_multiplier": scalar_float(state_row.get("target_funding_cost_multiplier", 1.0), 1.0),
        "agent_target_collateral_haircut_multiplier": scalar_float(state_row.get("target_collateral_haircut_multiplier", 1.0), 1.0),
        "agent_target_leverage_limit_multiplier": scalar_float(state_row.get("target_leverage_limit_multiplier", 1.0), 1.0),
        "agent_target_margin_requirement_multiplier": scalar_float(state_row.get("target_margin_requirement_multiplier", 1.0), 1.0),
        "agent_target_cash_buffer_requirement_multiplier": scalar_float(state_row.get("target_cash_buffer_requirement_multiplier", 1.0), 1.0),
    }
    agent_keys = (
        agents["agent_class"].map(normalise_name)
        if "agent_class" in agents.columns
        else pd.Series("", index=agents.index, dtype=str)
    )
    for target_col, system_default in target_specs.items():
        targets = pd.Series(system_default, index=agents.index, dtype=float)
        if not current_lookup.empty and target_col in current_lookup.columns:
            lookup_values = (
                current_lookup.drop_duplicates("agent_class_key", keep="last")
                .set_index("agent_class_key")[target_col]
            )
            matched = pd.to_numeric(agent_keys.map(lookup_values), errors="coerce")
            targets = matched.combine_first(targets)
        agents[target_col] = targets

    funding_cost_multiplier = agents["agent_target_funding_cost_multiplier"]
    leverage_multiplier = agents["agent_target_leverage_limit_multiplier"]
    cash_buffer_multiplier = agents["agent_target_cash_buffer_requirement_multiplier"]

    base_max_leverage = pd.to_numeric(
        agents.get("base_max_leverage", agents.get("max_leverage", 6.0)),
        errors="coerce",
    ).fillna(6.0)
    target_max_leverage = (base_max_leverage * leverage_multiplier).clip(lower=1.0)

    if initialise:
        agents["max_leverage"] = target_max_leverage
        effective_cash_multiplier = pd.Series(cash_buffer_multiplier, index=agents.index)
        effective_funding_multiplier = pd.Series(funding_cost_multiplier, index=agents.index)
    else:
        previous_max_leverage = pd.to_numeric(
            agents.get("max_leverage", base_max_leverage), errors="coerce"
        ).fillna(base_max_leverage)
        recovery = str(state_row.get("threshold_regime", "")).lower() == "recovery"
        easing_speed = 0.04 if recovery else 0.08
        leverage_speed_scale = float(np.clip(target_leverage_adjustment_speed, 0.25, 3.0))
        agents["max_leverage"] = adjust_constraint_towards_target(
            previous_max_leverage, target_max_leverage,
            tightening_when_higher=False,
            tightening_speed=min(1.0, 0.35 * leverage_speed_scale),
            easing_speed=min(1.0, easing_speed * leverage_speed_scale),
        )

        previous_cash_multiplier = pd.to_numeric(
            agents.get("cash_buffer_multiplier", pd.Series(1.0, index=agents.index)), errors="coerce"
        ).fillna(1.0)
        effective_cash_multiplier = adjust_constraint_towards_target(
            previous_cash_multiplier, cash_buffer_multiplier,
            tightening_when_higher=True, easing_speed=easing_speed,
        )

        previous_funding_multiplier = pd.to_numeric(
            agents.get("funding_cost_multiplier", pd.Series(1.0, index=agents.index)), errors="coerce"
        ).fillna(1.0)
        effective_funding_multiplier = adjust_constraint_towards_target(
            previous_funding_multiplier, funding_cost_multiplier,
            tightening_when_higher=True, easing_speed=easing_speed,
        )

    agents["cash_buffer_multiplier"] = effective_cash_multiplier
    agents["funding_cost_multiplier"] = effective_funding_multiplier

    perceived_crisis = pd.to_numeric(
        agents.get("perceived_crisis_probability", 0.0),
        errors="coerce",
    ).fillna(0.0)

    strategy = agents["strategy_type"].astype(str).str.lower()

    hoarding_boost = np.where(strategy.str.contains("liquidity").to_numpy(), 0.75, 0.0)
    conservative_boost = np.where(strategy.str.contains("conservative").to_numpy(), 0.35, 0.0)

    agents["cash_required"] = (
        agents["total_assets"]
        * pd.to_numeric(agents.get("base_liquidity_buffer_target", 0.05), errors="coerce").fillna(0.05)
        * effective_cash_multiplier
        * (1.0 + hoarding_boost * perceived_crisis + conservative_boost * perceived_crisis)
    ).clip(lower=0.0, upper=pd.to_numeric(agents["total_assets"], errors="coerce").fillna(0.0))

    funding_base = pd.to_numeric(agents.get("base_funding_cost", 0.03), errors="coerce").fillna(0.03)
    agents["current_funding_cost_rate"] = funding_base * effective_funding_multiplier

    return agents


def apply_funding_costs(
    agents: pd.DataFrame,
    state_row: pd.Series,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """
    Deduct one-period funding costs from cash.
    """

    short_term_cols = ["repo_borrowing", "interbank_borrowing", "wholesale_funding"]

    short_term_funding = pd.Series(0.0, index=agents.index)

    for col in short_term_cols:
        if col in agents.columns:
            short_term_funding = short_term_funding + pd.to_numeric(agents[col], errors="coerce").fillna(0.0)

    current_rate = pd.to_numeric(
        agents.get("current_funding_cost_rate", 0.03),
        errors="coerce",
    ).fillna(0.03)
    base_rate = pd.to_numeric(
        agents.get("base_funding_cost", 0.03),
        errors="coerce",
    ).fillna(0.03)
    # baseline carry is offset by ordinary asset income in the going-concern
    # balance sheet. only the excess stress spread is an incremental loss.
    one_period_cost = (
        short_term_funding
        * (current_rate - base_rate).clip(lower=0.0)
        / periods_per_year
    )

    # resolved/defaulted agents no longer incur normal going-concern funding
    # expenses. continuing to charge them creates negative cash after they have
    # already been removed from trading.
    active_mask = pd.to_numeric(
        agents.get("default_status", pd.Series(0, index=agents.index)),
        errors="coerce",
    ).fillna(0).lt(1) & pd.to_numeric(
        agents.get("ordinary_trading_eligible", pd.Series(1, index=agents.index)),
        errors="coerce",
    ).fillna(0).eq(1)
    one_period_cost = one_period_cost.where(active_mask, 0.0)

    available_cash = pd.to_numeric(agents["cash"], errors="coerce").fillna(0.0).clip(lower=0.0)
    paid_cost = np.minimum(one_period_cost, available_cash)
    unpaid_cost = (one_period_cost - paid_cost).clip(lower=0.0)
    agents["cash"] = available_cash - paid_cost
    agents["other_liabilities"] = pd.to_numeric(
        agents.get("other_liabilities", 0.0), errors="coerce"
    ).fillna(0.0) + unpaid_cost
    agents["funding_cost_paid_i_t"] = paid_cost
    agents["unpaid_funding_cost_i_t"] = unpaid_cost
    agents["cumulative_funding_costs"] = pd.to_numeric(
        agents.get("cumulative_funding_costs", 0.0),
        errors="coerce",
    ).fillna(0.0) + one_period_cost

    return agents


def compute_margin_calls(
    agents: pd.DataFrame,
    assets: pd.DataFrame,
    initialise: bool = False,
) -> pd.DataFrame:
    """
    Compute new margin-call flows from changes in required margin collateral.

    ``margin_requirement_balance`` is a stock. ``margin_call`` is the positive
    increment in that stock during the current tick and is accumulated if this
    function is called more than once within the tick.
    """

    # upstream balance-sheet construction adds many heterogeneous asset
    # columns. consolidate pandas' internal blocks before adding the margin
    # state, avoiding repeated fragmented-frame inserts during cuda compile.
    agents = agents.copy()
    required_margin = pd.Series(0.0, index=agents.index)

    for _, asset in assets.iterrows():
        asset_id = asset["asset_id"]
        quantity_col = get_asset_quantity_col(asset_id)
        price = scalar_float(asset["price"], 100.0)
        margin_requirement = scalar_float(asset.get("m_j_t", asset.get("margin_requirement", 0.0)), 0.0)

        if quantity_col in agents.columns:
            required_margin = required_margin + (
                pd.to_numeric(agents[quantity_col], errors="coerce").fillna(0.0)
                * price
                * margin_requirement
            )

    ordinary_mask = pd.to_numeric(
        agents.get("ordinary_trading_eligible", pd.Series(1, index=agents.index)),
        errors="coerce",
    ).fillna(0).eq(1)
    required_margin = required_margin.where(ordinary_mask, 0.0)

    previous_required = pd.to_numeric(
        agents.get("required_margin_balance", pd.Series(0.0, index=agents.index)),
        errors="coerce",
    ).fillna(0.0)
    requirement_increase = (required_margin - previous_required).clip(lower=0.0)
    posted = pd.to_numeric(
        agents.get("posted_margin_cash", pd.Series(0.0, index=agents.index)),
        errors="coerce",
    ).fillna(0.0).clip(lower=0.0)
    release = (posted - required_margin).clip(lower=0.0)
    agents["cash"] = pd.to_numeric(agents["cash"], errors="coerce").fillna(0.0) + release
    posted = posted - release
    new_margin_call = (required_margin - posted).clip(lower=0.0)
    if initialise:
        initial_payment = np.minimum(
            new_margin_call,
            pd.to_numeric(agents["cash"], errors="coerce").fillna(0.0).clip(lower=0.0),
        )
        agents["cash"] = agents["cash"] - initial_payment
        posted = posted + initial_payment
        new_margin_call = (required_margin - posted).clip(lower=0.0)

    agents["posted_margin_cash"] = posted
    agents["required_margin_balance"] = required_margin
    agents["margin_requirement_balance"] = required_margin
    agents["margin_call_due"] = new_margin_call
    agents["margin_call"] = new_margin_call
    agents["margin_call_paid"] = 0.0
    agents["unpaid_margin_call"] = new_margin_call
    agents["cumulative_margin_calls"] = pd.to_numeric(
        agents.get("cumulative_margin_calls", 0.0),
        errors="coerce",
    ).fillna(0.0) + requirement_increase

    return agents


def settle_margin_calls(agents: pd.DataFrame) -> pd.DataFrame:
    """Move free cash into restricted margin and record any unpaid call."""

    due = pd.to_numeric(agents.get("margin_call_due", 0.0), errors="coerce").fillna(0.0).clip(lower=0.0)
    cash = pd.to_numeric(agents["cash"], errors="coerce").fillna(0.0).clip(lower=0.0)
    eligible = (
        pd.to_numeric(agents["ordinary_trading_eligible"], errors="coerce").fillna(0).eq(1)
        & pd.to_numeric(agents["default_status"], errors="coerce").fillna(0).eq(0)
    )
    paid = np.minimum(due, cash).where(eligible, 0.0)
    agents["cash"] = cash - paid
    agents["posted_margin_cash"] = pd.to_numeric(
        agents.get("posted_margin_cash", 0.0), errors="coerce"
    ).fillna(0.0) + paid
    agents["margin_call_paid"] = paid
    agents["unpaid_margin_call"] = (due - paid).clip(lower=0.0)
    agents["margin_call"] = agents["unpaid_margin_call"]
    return agents


def check_constraint_breaches(
    agents: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate leverage, liquidity and margin breaches.
    """

    agents = agents.copy()
    total_assets = pd.to_numeric(agents["total_assets"], errors="coerce").replace(0, np.nan).fillna(1.0)
    leverage = pd.to_numeric(agents["leverage"], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(999.0)
    max_leverage = pd.to_numeric(agents["max_leverage"], errors="coerce").replace(0, np.nan).fillna(6.0)

    agents["Breach_lev_i_t"] = ((leverage - max_leverage).clip(lower=0.0) / max_leverage).clip(0.0, 5.0)
    agents["Breach_cash_i_t"] = (
        (pd.to_numeric(agents["cash_required"], errors="coerce").fillna(0.0) - pd.to_numeric(agents["cash"], errors="coerce").fillna(0.0))
        .clip(lower=0.0)
        / total_assets
    ).clip(0.0, 5.0)
    agents["Breach_margin_i_t"] = (
        pd.to_numeric(agents.get("unpaid_margin_call", 0.0), errors="coerce").fillna(0.0)
        / total_assets
    ).clip(0.0, 5.0)

    agents["Breach_i_t"] = (
        agents["Breach_lev_i_t"]
        + agents["Breach_cash_i_t"]
        + agents["Breach_margin_i_t"]
    ).clip(0.0, 10.0)

    ordinary_mask = pd.to_numeric(
        agents.get("ordinary_trading_eligible", pd.Series(1, index=agents.index)),
        errors="coerce",
    ).fillna(0).eq(1)
    agents.loc[
        ~ordinary_mask,
        ["Breach_lev_i_t", "Breach_cash_i_t", "Breach_margin_i_t", "Breach_i_t"],
    ] = 0.0

    agents["margin_call_status"] = agents["Breach_margin_i_t"].gt(0).astype(int)
    agents["forced_sale_status"] = agents["Breach_i_t"].gt(0).astype(int)

    return agents


def convert_portfolio_to_cash(
    agents: pd.DataFrame,
    agent_index,
    amount: float,
    assets: pd.DataFrame,
) -> float:
    """Convert holdings proportionally into cash without generating a market trade."""

    amount = max(float(amount), 0.0)
    invested_value = 0.0
    positions = []

    for asset_idx, asset in assets.iterrows():
        quantity_col = get_asset_quantity_col(asset["asset_id"])
        quantity = scalar_float(agents.at[agent_index, quantity_col], 0.0)
        free_quantity = get_free_asset_quantity(
            agents, agent_index, asset["asset_id"]
        )
        price = scalar_float(asset.get("price", 100.0), 100.0)
        value = max(0.0, free_quantity * price)
        invested_value += value
        positions.append((asset_idx, quantity_col, quantity, free_quantity, price, value))

    converted = min(amount, invested_value)
    if converted <= 0.0:
        return 0.0

    sale_fraction = converted / max(invested_value, 1e-12)
    for asset_idx, quantity_col, quantity, free_quantity, price, _ in positions:
        quantity_sold = free_quantity * sale_fraction
        agents.at[agent_index, quantity_col] = max(0.0, quantity - quantity_sold)
        if quantity_sold > 0.0:
            external_inventory = max(
                scalar_float(assets.at[asset_idx, "external_market_inventory_quantity"], 0.0),
                0.0,
            )
            assets.at[asset_idx, "external_market_inventory_quantity"] = external_inventory + quantity_sold

    agents.at[agent_index, "cash"] = scalar_float(agents.at[agent_index, "cash"], 0.0) + converted
    return converted


def _legacy_initialise_agents_under_first_state(
    agents: pd.DataFrame,
    assets: pd.DataFrame,
    state_row: pd.Series,
    validate: bool = True,
    agent_class_lookup: pd.DataFrame | None = None,
    date_col: str = "Dates",
) -> pd.DataFrame:
    """Pre-position opening balance sheets so tick one is not a regime-switch artefact."""

    agents = update_agent_beliefs(agents, assets, state_row)
    agents = update_agent_constraints(
        agents, state_row, initialise=True,
        agent_class_lookup=agent_class_lookup, date_col=date_col,
    )
    recompute_balance_sheets(agents, assets)

    # deleveraging required by the opening empirical state belongs to the
    # initial condition, not to tick-one forced-sale flow.
    for agent_index, agent in agents.iterrows():
        if scalar_float(agent.get("ordinary_trading_eligible", 1), 1.0) < 1:
            continue
        equity = scalar_float(agent.get("equity", 0.0), 0.0)
        total_assets = scalar_float(agent.get("total_assets", 0.0), 0.0)
        liabilities = scalar_float(agent.get("liabilities", 0.0), 0.0)
        max_leverage = max(scalar_float(agent.get("max_leverage", 1.0), 1.0), 0.5)
        opening_leverage_target = max(1.0, 0.85 * max_leverage)
        repayment = min(
            max(0.0, total_assets - opening_leverage_target * max(equity, 0.0)),
            liabilities,
        )

        if repayment > 0.0:
            cash = scalar_float(agents.at[agent_index, "cash"], 0.0)
            convert_portfolio_to_cash(agents, agent_index, max(0.0, repayment - cash), assets)
            agents.at[agent_index, "cash"] = max(
                0.0,
                scalar_float(agents.at[agent_index, "cash"], 0.0) - repayment,
            )
            agents.at[agent_index, "liabilities"] = max(0.0, liabilities - repayment)

    recompute_balance_sheets(agents, assets)
    agents = update_agent_constraints(
        agents, state_row, initialise=True,
        agent_class_lookup=agent_class_lookup, date_col=date_col,
    )

    # meet the opening liquidity buffer by changing portfolio composition at
    # the opening price. this is an initial allocation, not simulated flow.
    for agent_index, agent in agents.iterrows():
        if scalar_float(agent.get("ordinary_trading_eligible", 1), 1.0) < 1:
            continue
        cash_shortfall = max(
            0.0,
            scalar_float(agent.get("cash_required", 0.0), 0.0)
            - scalar_float(agent.get("cash", 0.0), 0.0),
        )
        convert_portfolio_to_cash(agents, agent_index, cash_shortfall, assets)

    recompute_balance_sheets(agents, assets)
    agents = update_agent_constraints(
        agents, state_row, initialise=True,
        agent_class_lookup=agent_class_lookup, date_col=date_col,
    )
    agents = compute_margin_calls(agents, assets, initialise=True)
    agents = check_constraint_breaches(agents)

    if validate and pd.to_numeric(agents["Breach_i_t"], errors="coerce").fillna(np.inf).max() > 1e-8:
        raise AssertionError(
            "Agents still breach opening constraints after first-state initialisation: "
            f"maximum total={agents['Breach_i_t'].max()}, "
            f"leverage={agents['Breach_lev_i_t'].max()}, "
            f"cash={agents['Breach_cash_i_t'].max()}, "
            f"margin={agents['Breach_margin_i_t'].max()}."
        )

    return agents


def initialise_agents_under_first_state(
    agents: pd.DataFrame,
    assets: pd.DataFrame,
    state_row: pd.Series,
    agent_class_lookup: pd.DataFrame | None = None,
    date_col: str = "Dates",
    edges: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Apply opening constraints without changing networked opening positions."""

    agents = update_agent_beliefs(agents, assets, state_row)
    agents = update_agent_constraints(
        agents, state_row, initialise=True,
        agent_class_lookup=agent_class_lookup, date_col=date_col,
    )
    recompute_balance_sheets(agents, assets)

    agent_row_by_id = {
        str(agents.at[idx, "agent_id"]): idx for idx in agents.index
    }
    networked_components = {
        spec["borrower_component"]: (layer, spec)
        for layer, spec in NETWORK_LAYER_SPECS.items()
    }

    # initial opening leverage adjustments belong to the initial condition,
    # not to the first simulated forced-sale path.
    for agent_index, agent in agents.iterrows():
        if scalar_float(agent.get("ordinary_trading_eligible", 1), 1) < 1:
            continue
        equity = scalar_float(agent.get("equity", 0.0), 0.0)
        total_assets = scalar_float(agent.get("total_assets", 0.0), 0.0)
        liabilities = scalar_float(agent.get("liabilities", 0.0), 0.0)
        max_leverage = max(scalar_float(agent.get("max_leverage", 1.0), 1.0), 0.5)
        opening_leverage_target = max(1.0, 0.85 * max_leverage)
        repayment = min(
            max(0.0, total_assets - opening_leverage_target * max(equity, 0.0)),
            liabilities,
        )
        if repayment > 0.0:
            cash = scalar_float(agents.at[agent_index, "cash"], 0.0)
            convert_portfolio_to_cash(
                agents,
                agent_index,
                max(0.0, repayment - cash),
                assets,
            )
            agents.at[agent_index, "cash"] = max(0.0, cash - repayment)
            # recompute_balance_sheets derives the aggregate liabilities
            # column from the granular debt components, so the repayment
            # must be applied to those components directly. writing only
            # the aggregate field here is silently discarded by the very
            # next recompute below, leaving the cash outflow unmatched by
            # any liability reduction and destroying equity.
            if liabilities > 0.0:
                retained_share = max(0.0, liabilities - repayment) / liabilities
                for component in LIABILITY_COMPONENT_COLUMNS:
                    agents.at[agent_index, component] = (
                        scalar_float(agents.at[agent_index, component], 0.0)
                        * retained_share
                    )
                # repo_borrowing and interbank_borrowing are not free-standing
                # numbers: they are the scatter-sum of this agent's bilateral
                # exposure edges, and each edge is simultaneously the matching
                # lender's claim asset. scaling only the aggregate column here
                # (as above) leaves the edges - and therefore the lenders'
                # balance sheets - referencing the pre-repayment amount, which
                # breaks the exposure-ledger invariant checked at every tick.
                # mirror the same retained_share onto the edges and pass the
                # repaid principal to the lender as cash, exactly like an
                # ordinary bilateral repayment.
                if edges is not None and not edges.empty:
                    borrower_id = str(agent.get("agent_id"))
                    for component, (layer, _spec) in networked_components.items():
                        if component not in ("repo_borrowing", "interbank_borrowing"):
                            continue
                        edge_mask = (
                            edges["exposure_type"].astype(str).eq(layer)
                            & edges["borrower_agent_id"].astype(str).eq(borrower_id)
                            & pd.to_numeric(edges["is_active"], errors="coerce").fillna(0).eq(1)
                        )
                        if not edge_mask.any():
                            continue
                        old_values = pd.to_numeric(
                            edges.loc[edge_mask, "exposure_value"], errors="coerce"
                        ).fillna(0.0)
                        new_values = old_values * retained_share
                        edges.loc[edge_mask, "exposure_value"] = new_values
                        reduction_by_lender = (old_values - new_values).groupby(
                            edges.loc[edge_mask, "lender_agent_id"].astype(str)
                        ).sum()
                        lender_component = _spec["lender_component"]
                        for lender_id, reduction in reduction_by_lender.items():
                            if reduction <= 0.0:
                                continue
                            lender_index = agent_row_by_id.get(lender_id)
                            if lender_index is None:
                                raise ValueError(
                                    f"Bilateral edge references unknown lender {lender_id!r}."
                                )
                            agents.at[lender_index, "cash"] = (
                                scalar_float(agents.at[lender_index, "cash"], 0.0)
                                + reduction
                            )
                            agents.at[lender_index, lender_component] = max(
                                0.0,
                                scalar_float(agents.at[lender_index, lender_component], 0.0)
                                - reduction,
                            )
            agents.at[agent_index, "liabilities"] = max(0.0, liabilities - repayment)

    recompute_balance_sheets(agents, assets)
    agents = update_agent_constraints(
        agents, state_row, initialise=True,
        agent_class_lookup=agent_class_lookup, date_col=date_col,
    )

    # ensure opening liquidity buffers are funded before margin settlement.
    for agent_index, agent in agents.iterrows():
        if scalar_float(agent.get("ordinary_trading_eligible", 1), 1) < 1:
            continue
        cash_shortfall = max(
            0.0,
            scalar_float(agent.get("cash_required", 0.0), 0.0)
            - scalar_float(agent.get("cash", 0.0), 0.0),
        )
        if cash_shortfall > 0.0:
            convert_portfolio_to_cash(
                agents,
                agent_index,
                cash_shortfall,
                assets,
            )

    recompute_balance_sheets(agents, assets)
    agents = update_agent_constraints(
        agents, state_row, initialise=True,
        agent_class_lookup=agent_class_lookup, date_col=date_col,
    )
    agents = compute_margin_calls(agents, assets, initialise=True)
    agents = settle_margin_calls(agents)
    recompute_balance_sheets(agents, assets)

    # if necessary, top up cash again after paying initial margin calls.
    for agent_index, agent in agents.iterrows():
        if scalar_float(agent.get("ordinary_trading_eligible", 1), 1) < 1:
            continue
        cash = scalar_float(agent.get("cash", 0.0), 0.0)
        cash_required = scalar_float(agent.get("cash_required", 0.0), 0.0)
        unpaid_margin_call = scalar_float(agent.get("unpaid_margin_call", 0.0), 0.0)
        cash_shortfall = max(0.0, cash_required + unpaid_margin_call - cash)
        if cash_shortfall > 0.0:
            convert_portfolio_to_cash(
                agents,
                agent_index,
                cash_shortfall,
                assets,
            )

    recompute_balance_sheets(agents, assets)
    agents = update_agent_constraints(
        agents, state_row, initialise=True,
        agent_class_lookup=agent_class_lookup, date_col=date_col,
    )
    agents = compute_margin_calls(agents, assets, initialise=True)
    agents = settle_margin_calls(agents)
    recompute_balance_sheets(agents, assets)
    agents = check_constraint_breaches(agents)
    maximum_breach = pd.to_numeric(agents["Breach_i_t"], errors="coerce").fillna(np.inf).max()
    if maximum_breach > TOLERANCE:
        raise AssertionError(
            "Opening balance sheets are inconsistent with the first empirical state. "
            "Apply the first-state constraints before constructing the bilateral network; "
            f"maximum breach={maximum_breach}."
        )
    return agents


def select_liquidation_priority_column(strategy_type: str) -> str:
    """
    Choose asset-sale priority based on behavioural strategy.
    """

    strategy = str(strategy_type).lower()

    if "conservative" in strategy or "liquidity" in strategy:
        return "sale_priority_liquid_first"

    if "yield" in strategy or "risk" in strategy:
        return "sale_priority_loss_first"

    if "stabilis" in strategy or "fundamental" in strategy:
        return "sale_priority_margin_first"

    return "sale_priority_margin_first"


def _legacy_execute_forced_sales(
    agents: pd.DataFrame,
    assets: pd.DataFrame,
    state_row: pd.Series,
    date,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """
    Generate asset sales when agents breach leverage, liquidity or margin
    constraints.
    """

    trade_rows = []

    assets = assets.copy()
    assets["Q_sell_j_t"] = 0.0
    assets["sell_order_quantity"] = 0.0
    assets["buy_order_quantity"] = 0.0
    assets["aggregate_forced_sales"] = 0.0

    for agent_index, agent in agents.iterrows():
        if scalar_float(agent.get("ordinary_trading_eligible", 1), 1.0) < 1:
            continue
        if scalar_float(agent.get("default_status", 0), 0.0) >= 1:
            continue

        breach = scalar_float(agent.get("Breach_i_t", 0.0), 0.0)
        perceived_crisis = scalar_float(agent.get("perceived_crisis_probability", 0.0), 0.0)
        strategy = str(agent.get("strategy_type", "constraint_driven")).lower()

        if breach <= 0:
            continue

        phi_i = scalar_float(agent.get("liquidation_sensitivity", 0.25), 0.25)

        if "conservative" in strategy:
            phi_i *= 1.25
        elif "yield" in strategy or "risk" in strategy:
            phi_i *= 0.65
        elif "liquidity" in strategy:
            phi_i *= 1.10
        elif "stabilis" in strategy or "fundamental" in strategy:
            phi_i *= 0.35

        total_assets = scalar_float(agent.get("total_assets", 0.0), 0.0)
        equity = scalar_float(agent.get("equity", 0.0), 0.0)
        liabilities = scalar_float(agent.get("liabilities", 0.0), 0.0)
        cash = scalar_float(agent.get("cash", 0.0), 0.0)
        max_leverage = max(scalar_float(agent.get("max_leverage", 1.0), 1.0), 1.0)
        required_cash = max(
            scalar_float(agent.get("cash_required", 0.0), 0.0),
            scalar_float(agent.get("margin_call", 0.0), 0.0),
        )

        leverage_repayment = min(
            max(0.0, total_assets - max_leverage * max(equity, 0.0)),
            liabilities,
        )

        # use existing surplus cash for debt repayment before selling assets.
        cash_repayment = min(leverage_repayment, max(0.0, cash - required_cash))
        if cash_repayment > 0.0:
            cash -= cash_repayment
            liabilities -= cash_repayment
            leverage_repayment -= cash_repayment
            agents.at[agent_index, "cash"] = cash
            agents.at[agent_index, "liabilities"] = liabilities

        liquidity_shortfall = max(0.0, required_cash - cash)
        actual_shortfall = leverage_repayment + liquidity_shortfall
        adjustment_speed = float(np.clip(phi_i * (1.0 + 0.25 * perceived_crisis), 0.02, 0.50))
        desired_sale_value = max(-cash, actual_shortfall * adjustment_speed)

        if desired_sale_value <= 0:
            continue

        priority_col = select_liquidation_priority_column(strategy)
        sale_candidates = []

        for asset_idx, asset in assets.iterrows():
            priority = scalar_float(asset.get(priority_col, 3), 3)
            quantity_col = get_asset_quantity_col(asset["asset_id"])
            quantity_held = get_free_asset_quantity(
                agents, agent_index, asset["asset_id"]
            )

            if quantity_held > 0:
                sale_candidates.append((priority, asset_idx))

        remaining_sale_value = desired_sale_value

        for _, asset_idx in sorted(sale_candidates, key=lambda item: item[0]):
            if remaining_sale_value <= 1e-10:
                break

            asset = assets.loc[asset_idx]
            asset_id = asset["asset_id"]
            quantity_col = get_asset_quantity_col(asset_id)
            total_quantity = scalar_float(agents.at[agent_index, quantity_col], 0.0)
            quantity_held = get_free_asset_quantity(agents, agent_index, asset_id)

            if quantity_held <= 0:
                continue

            price = scalar_float(asset["price"], 100.0)
            quantity_sold = min(quantity_held, remaining_sale_value / max(price, 1e-8))

            if quantity_sold <= 0:
                continue

            sale_value = quantity_sold * price
            remaining_sale_value -= sale_value

            agents.at[agent_index, quantity_col] = total_quantity - quantity_sold
            agents.at[agent_index, "cash"] = scalar_float(agents.at[agent_index, "cash"], 0.0) + sale_value
            agents.at[agent_index, "cumulative_forced_sales"] = (
                scalar_float(agents.at[agent_index, "cumulative_forced_sales"], 0.0)
                + sale_value
            )

            assets.at[asset_idx, "Q_sell_j_t"] = scalar_float(assets.at[asset_idx, "Q_sell_j_t"], 0.0) + quantity_sold
            assets.at[asset_idx, "sell_order_quantity"] = scalar_float(assets.at[asset_idx, "sell_order_quantity"], 0.0) + quantity_sold
            assets.at[asset_idx, "aggregate_forced_sales"] = scalar_float(assets.at[asset_idx, "aggregate_forced_sales"], 0.0) + sale_value

            trade_rows.append({
                "Dates": date,
                "tick_id": state_row.get("abm_tick", state_row.get("tick_id", np.nan)),
                "agent_id": agent.get("agent_id"),
                "agent_class": agent.get("agent_class"),
                "strategy_type": agent.get("strategy_type"),
                "asset_id": asset_id,
                "asset_class": asset.get("asset_class"),
                "trade_type": "forced_sale",
                "quantity": quantity_sold,
                "price_before_impact": price,
                "trade_value_before_impact": sale_value,
                "Breach_i_t": breach,
                "perceived_crisis_probability": perceived_crisis,
                "actual_shortfall": actual_shortfall,
                "desired_sale_value": desired_sale_value,
            })

        # sale proceeds earmarked for leverage repair repay debt immediately;
        # liquidity proceeds remain as cash. this makes the action reduce the
        # shortfall that caused it instead of producing repeated liquidation.
        cash_after_sales = scalar_float(agents.at[agent_index, "cash"], 0.0)
        liabilities_after_sales = scalar_float(agents.at[agent_index, "liabilities"], 0.0)
        debt_payment = min(
            leverage_repayment,
            max(0.0, cash_after_sales - required_cash),
            liabilities_after_sales,
        )
        if debt_payment > 0.0:
            agents.at[agent_index, "cash"] = cash_after_sales - debt_payment
            agents.at[agent_index, "liabilities"] = liabilities_after_sales - debt_payment

    return agents, assets, trade_rows


def compute_portfolio_decision_speed(
    perceived_crisis_probability: float,
    risk_tolerance: float,
    recovery_indicator: float,
) -> tuple[float, float]:
    """Return the bounded adjustment speed and its recovery re-entry signal."""

    perceived = float(np.clip(perceived_crisis_probability, 0.0, 1.0))
    tolerance = float(np.clip(risk_tolerance, 0.0, 1.0))
    recovery = float(np.clip(recovery_indicator, 0.0, 1.0))
    base_decision_speed = 0.03 + 0.12 * abs(perceived - tolerance)
    reentry_signal = max(tolerance - perceived, 0.0) * recovery
    decision_speed = float(np.clip(
        base_decision_speed + ORDINARY_REENTRY_SENSITIVITY * reentry_signal,
        0.03,
        0.30,
    ))
    return decision_speed, reentry_signal


def select_gap_adjustment_speed(
    unscaled_portfolio_gap: float,
    base_decision_speed: float,
    recovery_decision_speed: float,
) -> float:
    """Accelerate recovery purchases without accelerating ordinary sales."""

    return (
        recovery_decision_speed
        if unscaled_portfolio_gap > 0.0
        else base_decision_speed
    )


def generate_agent_orders(
    agents: pd.DataFrame,
    assets: pd.DataFrame,
    state_row: pd.Series,
    date,
    forced_liquidation_intensity: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate heterogeneous voluntary and forced orders without settlement."""

    order_rows: list[dict] = []
    assets = assets.copy()
    assets["Q_sell_j_t"] = pd.to_numeric(
        assets.get("pending_default_price_impact_quantity", 0.0), errors="coerce"
    ).fillna(0.0)
    assets["sell_order_quantity"] = 0.0
    assets["buy_order_quantity"] = 0.0
    assets["aggregate_forced_sales"] = 0.0
    assets["stabilising_buy_order_quantity"] = 0.0
    assets["stabilising_buy_filled_quantity"] = 0.0
    assets["stabilising_sell_order_quantity"] = 0.0
    assets["stabilising_sell_filled_quantity"] = 0.0
    assets["external_buy_filled_quantity"] = 0.0
    assets["external_sell_filled_quantity"] = 0.0
    asset_index = {str(asset_id): idx for idx, asset_id in assets["asset_id"].items()}
    recovery_indicator = float(np.clip(
        scalar_float(state_row.get("threshold_recovery_indicator", 0.0), 0.0),
        0.0,
        1.0,
    ))

    for agent_idx, agent in agents.iterrows():
        eligible = (
            scalar_float(agent.get("ordinary_trading_eligible", 0), 0.0) >= 1
            and scalar_float(agent.get("ordinary_market_clearing_eligible", 0), 0.0) >= 1
            and scalar_float(agent.get("default_status", 0), 0.0) < 1
        )
        if not eligible:
            continue
        total_assets = max(scalar_float(agent.get("total_assets", 0.0), 0.0), TOLERANCE)
        equity = scalar_float(agent.get("equity", 0.0), 0.0)
        liabilities = max(scalar_float(agent.get("liabilities", 0.0), 0.0), 0.0)
        cash = max(scalar_float(agent.get("cash", 0.0), 0.0), 0.0)
        cash_buffer = max(scalar_float(agent.get("cash_required", 0.0), 0.0), 0.0)
        margin_due = max(scalar_float(agent.get("margin_call_due", 0.0), 0.0), 0.0)
        perceived = float(np.clip(scalar_float(agent.get("perceived_crisis_probability", 0.0), 0.0), 0.0, 1.0))
        risk_tolerance = float(np.clip(scalar_float(agent.get("risk_tolerance", 0.5), 0.5), 0.0, 1.0))
        max_leverage = max(scalar_float(agent.get("max_leverage", 1.0), 1.0), 1.0)
        leverage_repayment = min(
            max(0.0, total_assets - max_leverage * max(equity, 0.0)), liabilities
        )
        liquidity_shortfall = max(0.0, cash_buffer + margin_due - cash)
        liquidation_speed = float(np.clip(
            scalar_float(agent.get("liquidation_sensitivity", 0.25), 0.25)
            * float(np.clip(forced_liquidation_intensity, 0.25, 3.0))
            * (1.0 + 0.25 * perceived), 0.02, 0.75,
        ))
        forced_value_remaining = (leverage_repayment + liquidity_shortfall) * liquidation_speed

        free_quantities = {
            asset_id: get_free_asset_quantity(agents, agent_idx, asset_id)
            for asset_id in CANONICAL_ASSET_IDS
        }
        forced_sales: dict[str, float] = {asset_id: 0.0 for asset_id in CANONICAL_ASSET_IDS}
        strategy = str(agent.get("strategy_type", "constraint_driven"))
        priority_col = select_liquidation_priority_column(strategy)
        priority_assets = sorted(
            CANONICAL_ASSET_IDS,
            key=lambda asset_id: scalar_float(assets.at[asset_index[asset_id], priority_col], 3.0),
        )
        for asset_id in priority_assets:
            if forced_value_remaining <= TOLERANCE:
                break
            price = scalar_float(assets.at[asset_index[asset_id], "price"], 0.0)
            quantity = min(free_quantities[asset_id], forced_value_remaining / max(price, TOLERANCE))
            forced_sales[asset_id] = quantity
            free_quantities[asset_id] -= quantity
            forced_value_remaining -= quantity * price

        target_raw = pd.Series({
            asset_id: max(scalar_float(agent.get(f"target_weight_{asset_id}", 0.0), 0.0), 0.0)
            for asset_id in CANONICAL_ASSET_IDS
        })
        risky_scale = 0.20 + 0.80 * risk_tolerance * (1.0 - perceived)
        adjusted = target_raw.copy()
        for asset_id in CANONICAL_ASSET_IDS:
            adjusted[asset_id] *= (1.0 + perceived * (1.0 - risk_tolerance)) if asset_id == "safe_asset" else risky_scale
        if adjusted.sum() > 0:
            adjusted /= adjusted.sum()
        investable_value = sum(
            max(scalar_float(agent.get(get_asset_value_col(asset_id), 0.0), 0.0), 0.0)
            for asset_id in CANONICAL_ASSET_IDS
        ) + max(0.0, cash - cash_buffer - margin_due)
        decision_speed, reentry_signal = compute_portfolio_decision_speed(
            perceived, risk_tolerance, recovery_indicator
        )
        base_decision_speed = float(np.clip(
            0.03 + 0.12 * abs(perceived - risk_tolerance), 0.03, 0.20
        ))
        agents.at[agent_idx, "reentry_signal"] = reentry_signal
        agents.at[agent_idx, "portfolio_decision_speed"] = decision_speed
        buy_budget = max(0.0, cash - cash_buffer - margin_due)
        proposed_buys: list[tuple[str, float]] = []

        for asset_id in CANONICAL_ASSET_IDS:
            asset_idx = asset_index[asset_id]
            price = scalar_float(assets.at[asset_idx, "price"], 0.0)
            current_value = scalar_float(agent.get(get_asset_value_col(asset_id), 0.0), 0.0)
            desired_value = investable_value * adjusted[asset_id]
            unscaled_gap = desired_value - current_value
            gap_adjustment_speed = select_gap_adjustment_speed(
                unscaled_gap, base_decision_speed, decision_speed
            )
            voluntary_gap = unscaled_gap * gap_adjustment_speed
            voluntary_sell = min(
                free_quantities[asset_id], max(0.0, -voluntary_gap) / max(price, TOLERANCE)
            )
            sell_quantity = forced_sales[asset_id] + voluntary_sell
            if sell_quantity > TOLERANCE:
                order_rows.append({
                    "Dates": date,
                    "tick_id": state_row.get("abm_tick", state_row.get("tick_id", np.nan)),
                    "agent_id": agent["agent_id"], "asset_id": asset_id,
                    "side": "sell", "order_type": "forced_sale" if forced_sales[asset_id] > 0 else "voluntary_rebalance",
                    "requested_quantity": sell_quantity, "filled_quantity": 0.0,
                    "execution_price": np.nan, "cash_flow": 0.0,
                    "leverage_repayment_target": leverage_repayment,
                })
            buy_value = max(0.0, voluntary_gap)
            if str(agent.get("agent_group", "")) == "liquidity_provider":
                absorption = max(scalar_float(agent.get("price_impact_absorption_capacity", 0.25), 0.25), 0.0)
                buy_value = min(
                    buy_value + perceived * absorption * cash * adjusted[asset_id],
                    absorption * cash * adjusted[asset_id],
                )
            if buy_value > TOLERANCE:
                proposed_buys.append((asset_id, buy_value))

        proposed_total = sum(value for _, value in proposed_buys)
        buy_scale = min(1.0, buy_budget / max(proposed_total, TOLERANCE))
        for asset_id, value in proposed_buys:
            quantity = value * buy_scale / max(scalar_float(assets.at[asset_index[asset_id], "price"], 0.0), TOLERANCE)
            if quantity > TOLERANCE:
                order_rows.append({
                    "Dates": date,
                    "tick_id": state_row.get("abm_tick", state_row.get("tick_id", np.nan)),
                    "agent_id": agent["agent_id"], "asset_id": asset_id,
                    "side": "buy", "order_type": "voluntary_rebalance",
                    "requested_quantity": quantity, "filled_quantity": 0.0,
                    "execution_price": np.nan, "cash_flow": 0.0,
                    "leverage_repayment_target": leverage_repayment,
                })

    orders = pd.DataFrame(order_rows)
    if orders.empty:
        orders = pd.DataFrame(columns=[
            "Dates", "tick_id", "agent_id", "asset_id", "side", "order_type",
            "requested_quantity", "filled_quantity", "execution_price", "cash_flow",
            "leverage_repayment_target",
        ])
    for asset_id, asset_idx in asset_index.items():
        asset_orders = orders.loc[orders["asset_id"].eq(asset_id)]
        sell_quantity = asset_orders.loc[asset_orders["side"].eq("sell"), "requested_quantity"].sum()
        buy_quantity = asset_orders.loc[asset_orders["side"].eq("buy"), "requested_quantity"].sum()
        assets.at[asset_idx, "sell_order_quantity"] = sell_quantity
        assets.at[asset_idx, "Q_sell_j_t"] += sell_quantity
        assets.at[asset_idx, "buy_order_quantity"] = buy_quantity
        forced = asset_orders.loc[asset_orders["order_type"].eq("forced_sale"), "requested_quantity"].sum()
        assets.at[asset_idx, "aggregate_forced_sales"] = forced * scalar_float(assets.at[asset_idx, "price"], 0.0)
    return orders, assets


def settle_batch_orders(
    agents: pd.DataFrame,
    assets: pd.DataFrame,
    orders: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Settle matched orders at clearing prices and conserve cash and quantities."""

    agents = agents.copy()
    assets = assets.copy()
    orders = orders.copy()
    orders["settlement_counterparty"] = "batch_clearing_pool"
    cash_before = (
        pd.to_numeric(agents["cash"], errors="coerce").fillna(0.0).sum()
        + pd.to_numeric(assets["external_market_cash"], errors="coerce").fillna(0.0).sum()
        + pd.to_numeric(assets["remaining_stabilising_capacity_value"], errors="coerce").fillna(0.0).sum()
    )
    agent_index = {str(agent_id): idx for idx, agent_id in agents["agent_id"].items()}

    for asset_idx, asset in assets.iterrows():
        asset_id = str(asset["asset_id"])
        price = max(scalar_float(asset["price"], 0.0), TOLERANCE)
        selected = orders["asset_id"].eq(asset_id)
        sell_idx = orders.index[selected & orders["side"].eq("sell")].tolist()
        buy_idx = orders.index[selected & orders["side"].eq("buy")].tolist()

        sell_requested = sum(scalar_float(orders.at[i, "requested_quantity"], 0.0) for i in sell_idx)
        buy_requested = 0.0
        buy_groups: dict[str, list[int]] = {}
        for i in buy_idx:
            buy_groups.setdefault(str(orders.at[i, "agent_id"]), []).append(i)
        for agent_id, indexes in buy_groups.items():
            idx = agent_index[agent_id]
            affordable = max(scalar_float(agents.at[idx, "cash"], 0.0), 0.0) / price
            requested_total = sum(
                scalar_float(orders.at[i, "requested_quantity"], 0.0) for i in indexes
            )
            affordability_scale = min(1.0, affordable / max(requested_total, TOLERANCE))
            for i in indexes:
                requested = scalar_float(orders.at[i, "requested_quantity"], 0.0) * affordability_scale
                orders.at[i, "requested_quantity"] = requested
                buy_requested += requested

        stabilising_requested = min(
            scalar_float(asset.get("stabilising_buy_order_quantity", 0.0), 0.0),
            scalar_float(asset.get("remaining_stabilising_capacity_value", 0.0), 0.0) / price,
        )
        stabilising_sell_requested = min(
            scalar_float(asset.get("stabilising_sell_order_quantity", 0.0), 0.0),
            scalar_float(asset.get("stabilising_inventory_quantity", 0.0), 0.0),
        )
        external_inventory = max(scalar_float(asset.get("external_market_inventory_quantity", 0.0), 0.0), 0.0)
        external_cash = max(scalar_float(asset.get("external_market_cash", 0.0), 0.0), 0.0)
        preliminary_demand = buy_requested + stabilising_requested
        preliminary_supply = sell_requested + stabilising_sell_requested
        external_sell = min(max(0.0, preliminary_demand - preliminary_supply), external_inventory)
        external_buy = min(max(0.0, preliminary_supply - preliminary_demand), external_cash / price)
        total_supply = preliminary_supply + external_sell
        total_demand = buy_requested + stabilising_requested + external_buy
        matched = min(total_supply, total_demand)
        seller_scale = min(1.0, matched / max(total_supply, TOLERANCE))
        buyer_scale = min(1.0, matched / max(total_demand, TOLERANCE))

        for i in sell_idx:
            fill = scalar_float(orders.at[i, "requested_quantity"], 0.0) * seller_scale
            idx = agent_index[str(orders.at[i, "agent_id"])]
            quantity_col = get_asset_quantity_col(asset_id)
            agents.at[idx, quantity_col] = max(0.0, scalar_float(agents.at[idx, quantity_col], 0.0) - fill)
            agents.at[idx, "cash"] += fill * price
            orders.at[i, "filled_quantity"] = fill
            orders.at[i, "execution_price"] = price
            orders.at[i, "cash_flow"] = fill * price
            if str(orders.at[i, "order_type"]) == "forced_sale":
                agents.at[idx, "cumulative_forced_sales"] += fill * price

        for i in buy_idx:
            fill = scalar_float(orders.at[i, "requested_quantity"], 0.0) * buyer_scale
            idx = agent_index[str(orders.at[i, "agent_id"])]
            quantity_col = get_asset_quantity_col(asset_id)
            payment = min(fill * price, max(scalar_float(agents.at[idx, "cash"], 0.0), 0.0))
            fill = payment / price
            agents.at[idx, "cash"] -= payment
            agents.at[idx, quantity_col] += fill
            orders.at[i, "filled_quantity"] = fill
            orders.at[i, "execution_price"] = price
            orders.at[i, "cash_flow"] = -payment

        stabilising_fill = stabilising_requested * buyer_scale
        stabilising_payment = stabilising_fill * price
        stabilising_sell_fill = stabilising_sell_requested * seller_scale
        stabilising_sale_proceeds = stabilising_sell_fill * price
        external_buy_fill = external_buy * buyer_scale
        external_sell_fill = external_sell * seller_scale
        assets.at[asset_idx, "remaining_stabilising_capacity_value"] = max(
            0.0,
            scalar_float(asset.get("remaining_stabilising_capacity_value", 0.0), 0.0)
            - stabilising_payment
            + stabilising_sale_proceeds,
        )
        assets.at[asset_idx, "stabilising_inventory_quantity"] = max(
            0.0,
            scalar_float(asset.get("stabilising_inventory_quantity", 0.0), 0.0)
            + stabilising_fill
            - stabilising_sell_fill,
        )
        assets.at[asset_idx, "cumulative_stabilising_purchases_value"] += stabilising_payment
        assets.at[asset_idx, "external_market_cash"] = external_cash - external_buy_fill * price + external_sell_fill * price
        assets.at[asset_idx, "external_market_inventory_quantity"] = external_inventory + external_buy_fill - external_sell_fill
        assets.at[asset_idx, "cumulative_external_market_net_purchase_value"] += (
            external_buy_fill - external_sell_fill
        ) * price
        assets.at[asset_idx, "stabilising_buy_filled_quantity"] = stabilising_fill
        assets.at[asset_idx, "stabilising_sell_filled_quantity"] = stabilising_sell_fill
        assets.at[asset_idx, "external_buy_filled_quantity"] = external_buy_fill
        assets.at[asset_idx, "external_sell_filled_quantity"] = external_sell_fill
        assets.at[asset_idx, "pending_default_price_impact_quantity"] = 0.0

    cash_after = (
        pd.to_numeric(agents["cash"], errors="coerce").fillna(0.0).sum()
        + pd.to_numeric(assets["external_market_cash"], errors="coerce").fillna(0.0).sum()
        + pd.to_numeric(assets["remaining_stabilising_capacity_value"], errors="coerce").fillna(0.0).sum()
    )
    if not np.isclose(cash_before, cash_after, rtol=1e-10, atol=TOLERANCE):
        raise AssertionError(
            f"Market settlement did not conserve cash: before={cash_before}, after={cash_after}."
        )
    return agents, assets, orders


def apply_deleveraging_repayments(
    agents: pd.DataFrame,
    bilateral_network: pd.DataFrame,
    orders: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use settled forced-sale cash to repay specific liabilities and claims."""

    agents = agents.copy()
    network = bilateral_network.copy()
    if orders.empty:
        return agents, network
    forced = orders.loc[
        orders["order_type"].eq("forced_sale") & orders["filled_quantity"].gt(TOLERANCE)
    ]
    if forced.empty:
        return agents, network
    agent_index = {str(agent_id): idx for idx, agent_id in agents["agent_id"].items()}

    for agent_id, rows in forced.groupby(forced["agent_id"].astype(str)):
        idx = agent_index[agent_id]
        target = max(pd.to_numeric(rows["leverage_repayment_target"], errors="coerce").fillna(0.0).max(), 0.0)
        protected_cash = (
            scalar_float(agents.at[idx, "cash_required"], 0.0)
            + scalar_float(agents.at[idx, "margin_call_due"], 0.0)
        )
        available = max(0.0, scalar_float(agents.at[idx, "cash"], 0.0) - protected_cash)
        remaining = min(target, available)

        for component in ["wholesale_funding", "other_liabilities", "long_term_debt"]:
            payment = min(remaining, scalar_float(agents.at[idx, component], 0.0))
            agents.at[idx, component] -= payment
            agents.at[idx, "cash"] -= payment
            remaining -= payment
            if remaining <= TOLERANCE:
                break

        if remaining > TOLERANCE and not network.empty:
            borrower_edges = network.loc[
                network["borrower_agent_id"].astype(str).eq(agent_id)
                & pd.to_numeric(network["is_active"], errors="coerce").fillna(0).eq(1)
                & pd.to_numeric(network["exposure_value"], errors="coerce").fillna(0).gt(TOLERANCE)
            ]
            for edge_idx, edge in borrower_edges.sort_values("exposure_value").iterrows():
                if remaining <= TOLERANCE:
                    break
                exposure = scalar_float(edge["exposure_value"], 0.0)
                payment = min(remaining, exposure, scalar_float(agents.at[idx, "cash"], 0.0))
                if payment <= TOLERANCE:
                    continue
                lender_id = str(edge["lender_agent_id"])
                lender_idx = agent_index[lender_id]
                spec = NETWORK_LAYER_SPECS[str(edge["exposure_type"])]
                agents.at[idx, "cash"] -= payment
                agents.at[idx, spec["borrower_component"]] -= payment
                agents.at[lender_idx, spec["lender_component"]] -= payment
                agents.at[lender_idx, "cash"] += payment
                fraction = max(0.0, (exposure - payment) / max(exposure, TOLERANCE))
                network.at[edge_idx, "exposure_value"] = exposure - payment
                if str(edge["exposure_type"]) == "repo":
                    network.at[edge_idx, "collateral_quantity"] = scalar_float(edge.get("collateral_quantity", 0.0), 0.0) * fraction
                    network.at[edge_idx, "collateral_value"] = scalar_float(edge.get("collateral_value", 0.0), 0.0) * fraction
                if network.at[edge_idx, "exposure_value"] <= TOLERANCE:
                    network.at[edge_idx, "is_active"] = 0
                remaining -= payment

    agents["short_term_funding"] = (
        agents["repo_borrowing"] + agents["interbank_borrowing"] + agents["wholesale_funding"]
    )
    agents = synchronise_agent_encumbrance(agents, network)
    return agents, network


def build_trade_summary_rows(
    forced_sale_rows: list[dict],
    bilateral_loss_rows: list[dict],
    state_row: pd.Series,
    date,
) -> list[dict]:
    """
    Compact per-tick trade/event recording to avoid retaining millions of
    detailed trade dictionaries in memory.
    """

    tick_id = state_row.get("abm_tick", state_row.get("tick_id", np.nan))
    rows = []

    if forced_sale_rows:
        forced_sale_value = sum(
            scalar_float(row.get("trade_value_before_impact", 0.0), 0.0)
            for row in forced_sale_rows
        )
        forced_sale_quantity = sum(
            scalar_float(row.get("quantity", 0.0), 0.0)
            for row in forced_sale_rows
        )

        rows.append({
            "Dates": date,
            "tick_id": tick_id,
            "trade_type": "forced_sale_summary",
            "trade_count": len(forced_sale_rows),
            "quantity": forced_sale_quantity,
            "trade_value_before_impact": forced_sale_value,
            "direct_counterparty_loss": 0.0,
        })

    if bilateral_loss_rows:
        direct_loss = sum(
            scalar_float(row.get("direct_counterparty_loss", 0.0), 0.0)
            for row in bilateral_loss_rows
        )
        exposure_before_default = sum(
            scalar_float(row.get("exposure_value_before_default", 0.0), 0.0)
            for row in bilateral_loss_rows
        )
        recovered_value = sum(
            scalar_float(row.get("recovered_value", 0.0), 0.0)
            for row in bilateral_loss_rows
        )

        rows.append({
            "Dates": date,
            "tick_id": tick_id,
            "trade_type": "bilateral_default_loss_summary",
            "trade_count": len(bilateral_loss_rows),
            "quantity": 0.0,
            "trade_value_before_impact": 0.0,
            "direct_counterparty_loss": direct_loss,
            "exposure_value_before_default": exposure_before_default,
            "recovered_value": recovered_value,
        })

    return rows


def replenish_stabilising_capacity(assets: pd.DataFrame) -> pd.DataFrame:
    """Replenish depleted support cash and expose the exogenous flow explicitly."""

    assets = assets.copy()
    for asset_idx, asset in assets.iterrows():
        initial_capacity = scalar_float(
            asset.get("initial_stabilising_capacity_value", 0.0), 0.0
        )
        remaining_capacity = scalar_float(
            asset.get("remaining_stabilising_capacity_value", 0.0), 0.0
        )
        replenishment = STABILISING_CAPACITY_RECOVERY_RATE * max(
            initial_capacity - remaining_capacity, 0.0
        )
        replenished_capacity = remaining_capacity + replenishment
        if remaining_capacity <= initial_capacity:
            replenished_capacity = min(replenished_capacity, initial_capacity)
        assets.at[asset_idx, "remaining_stabilising_capacity_value"] = replenished_capacity
        assets.at[asset_idx, "stabilising_capacity_replenishment_value"] = replenishment
        assets.at[asset_idx, "cumulative_stabilising_capacity_replenishment_value"] = (
            scalar_float(
                asset.get("cumulative_stabilising_capacity_replenishment_value", 0.0),
                0.0,
            )
            + replenishment
        )
    return assets


def apply_reduced_form_stabilising_demand(
    assets: pd.DataFrame,
    state_row: pd.Series,
) -> pd.DataFrame:
    """
    Apply reduced-form stabilising demand where assets trade below initial price.
    """

    public_crisis_probability = extract_public_crisis_probability(state_row)
    demand_multiplier = scalar_float(
        state_row.get("target_fundamental_investor_demand_multiplier", 1.0),
        1.0,
    )

    for asset_idx, asset in assets.iterrows():
        price = scalar_float(asset.get("price", 100.0), 100.0)
        initial_price = scalar_float(asset.get("initial_price", price), price)
        fundamental_price = max(
            scalar_float(asset.get("fundamental_price", initial_price), initial_price),
            TOLERANCE,
        )
        price_discount = max(0.0, (initial_price - price) / max(initial_price, 1e-8))

        remaining_capacity_value = scalar_float(
            asset.get("remaining_stabilising_capacity_value", 0.0), 0.0
        )
        capacity_quantity = remaining_capacity_value / max(price, TOLERANCE)
        crisis_demand_multiplier = 0.25 + 0.75 * (1.0 - public_crisis_probability)
        quantity = (
            capacity_quantity
            * demand_multiplier
            * price_discount
            * crisis_demand_multiplier
        )
        depth = max(
            scalar_float(
                asset.get("Depth_j_t", asset.get("market_depth", 0.0)), 0.0
            ),
            TOLERANCE,
        )
        maximum_participation_quantity = STABILISING_PARTICIPATION_RATE * depth
        quantity = min(
            max(quantity, 0.0),
            capacity_quantity,
            maximum_participation_quantity,
        )

        premium = (price - fundamental_price) / fundamental_price
        stabilising_inventory_quantity = max(
            scalar_float(asset.get("stabilising_inventory_quantity", 0.0), 0.0),
            0.0,
        )
        stabilising_sell_quantity = (
            min(
                stabilising_inventory_quantity,
                STABILISING_INVENTORY_SALE_DEPTH_SHARE * depth,
            )
            if premium > STABILISING_INVENTORY_SALE_PREMIUM
            else 0.0
        )

        assets.at[asset_idx, "stabilising_buy_order_quantity"] = quantity
        assets.at[asset_idx, "stabilising_sell_order_quantity"] = stabilising_sell_quantity
        assets.at[asset_idx, "buy_order_quantity"] = (
            scalar_float(assets.at[asset_idx, "buy_order_quantity"], 0.0)
            + quantity
        )
        assets.at[asset_idx, "Q_sell_j_t"] = (
            scalar_float(assets.at[asset_idx, "Q_sell_j_t"], 0.0)
            + stabilising_sell_quantity
        )

    return assets


def get_connectedness_matrix_for_date(
    connectedness_lookup: pd.DataFrame | None,
    date,
    date_col: str = "Dates",
) -> pd.DataFrame:
    """
    Extract the exact effective-date connectedness matrix for the ABM tick.
    """

    if connectedness_lookup is None or connectedness_lookup.empty:
        return pd.DataFrame()

    if date_col not in connectedness_lookup.columns:
        return pd.DataFrame()

    current_date = pd.to_datetime(date, errors="coerce")
    if pd.isna(current_date):
        return pd.DataFrame()

    date_values = connectedness_lookup[date_col]
    return connectedness_lookup.loc[date_values.eq(current_date)].copy()


def compute_asset_spillover_shocks(
    assets: pd.DataFrame,
    connectedness_lookup: pd.DataFrame | None,
    date,
    date_col: str = "Dates",
    connectedness_scale: float = 1.0,
) -> pd.DataFrame:
    """
    Compute cross-asset spillover shocks using C_t.
    """

    assets = assets.copy()
    assets["Shock_spillover_j_t"] = 0.0

    c_t = get_connectedness_matrix_for_date(
        connectedness_lookup=connectedness_lookup,
        date=date,
        date_col=date_col,
    )

    if c_t.empty:
        assets["total_asset_shock_j_t"] = pd.to_numeric(assets["Shock_j_t"], errors="coerce").fillna(0.0)
        return assets

    transmitter_col = first_existing_column(c_t, ["transmitter", "from_node", "source", "shock_source"])
    receiver_col = first_existing_column(c_t, ["receiver", "to_node", "target", "shock_target"])
    value_col = "connectedness_weight" if "connectedness_weight" in c_t.columns else None

    if transmitter_col is None or receiver_col is None or value_col is None:
        raise ValueError(
            "Effective connectedness matrix requires receiver, transmitter and connectedness_weight."
        )

    shock_by_node = {}

    for _, asset in assets.iterrows():
        node = normalise_connectedness_node(asset.get("connectedness_node", asset.get("asset_class")))
        shock_by_node[node] = scalar_float(asset.get("Shock_j_t", 0.0), 0.0)

    if "receiver_key" not in c_t.columns or "transmitter_key" not in c_t.columns:
        c_t = c_t.assign(
            receiver_key=c_t[receiver_col].map(normalise_connectedness_node),
            transmitter_key=c_t[transmitter_col].map(normalise_connectedness_node),
        )

    for asset_idx, asset in assets.iterrows():
        asset_id = str(asset.get("asset_id", ""))
        receiver_key = normalise_connectedness_node(asset.get("connectedness_node", asset.get("asset_class")))
        rows = c_t.loc[c_t["receiver_key"] == receiver_key]

        spillover = 0.0

        for _, row in rows.iterrows():
            transmitter_key = row["transmitter_key"]

            if transmitter_key == receiver_key:
                continue

            c_value = scalar_float(row.get(value_col), np.nan)
            if not np.isfinite(c_value) or not 0.0 <= c_value <= 1.0:
                raise ValueError(
                    "connectedness_weight must be finite and expressed in declared 0-1 share units."
                )

            spillover += c_value * shock_by_node.get(transmitter_key, 0.0)

        spillover_sensitivity = ASSET_RETURN_CALIBRATION.get(asset_id, {}).get(
            "spillover_sensitivity", 0.35
        )
        assets.at[asset_idx, "Shock_spillover_j_t"] = np.clip(
            spillover * spillover_sensitivity * max(float(connectedness_scale), 0.0),
            -0.15,
            0.15,
        )

    assets["total_asset_shock_j_t"] = (
        pd.to_numeric(assets["Shock_j_t"], errors="coerce").fillna(0.0)
        + pd.to_numeric(assets["Shock_spillover_j_t"], errors="coerce").fillna(0.0)
    ).clip(-0.50, 0.25)

    return assets


def compute_fundamental_asset_return(
    asset: pd.Series,
    state_row: pd.Series,
) -> dict[str, float]:
    """Return decomposed crisis-entry, stress-drift and recovery components."""

    asset_id = str(asset.get("asset_id", ""))
    calibration = ASSET_RETURN_CALIBRATION.get(asset_id, {})
    node = str(asset.get("connectedness_node", asset.get("empirical_stress_category", "")))
    shock_indicator = float(np.clip(
        scalar_float(state_row.get(f"SHOCK_{node}", 0.0), 0.0), 0.0, 1.0
    ))
    secondary_node = str(asset.get("secondary_connectedness_node", "")).strip()
    if secondary_node and secondary_node.lower() != "nan":
        shock_indicator = max(
            shock_indicator,
            float(np.clip(scalar_float(state_row.get(f"SHOCK_{secondary_node}", 0.0), 0.0), 0.0, 1.0)),
        )
    recovery_indicator = float(np.clip(
        scalar_float(state_row.get("threshold_recovery_indicator", 0.0), 0.0), 0.0, 1.0
    ))
    previous_shock = float(np.clip(
        scalar_float(asset.get("previous_shock_indicator", 0.0), 0.0), 0.0, 1.0
    ))
    shock_entry = max(0.0, shock_indicator - previous_shock)
    current_price = scalar_float(asset.get("price", 100.0), 100.0)
    initial_price = max(scalar_float(asset.get("initial_price", 100.0), 100.0), 1e-8)
    fundamental_price = max(
        scalar_float(asset.get("fundamental_price", initial_price), initial_price), 1e-8
    )
    log_price_gap = float(np.clip(
        np.log(fundamental_price / max(current_price, 1e-8)), -0.50, 0.75
    ))

    crisis_entry_return = calibration.get("crisis_entry_return", -0.015) * shock_entry
    stressed_daily_return = calibration.get("stressed_daily_return", -0.00010) * shock_indicator
    shock_return = crisis_entry_return + stressed_daily_return
    mean_reversion = calibration.get("mean_reversion", 0.004) * log_price_gap
    recovery_return = (
        calibration.get("recovery_multiplier", 0.002)
        * recovery_indicator
        * max(log_price_gap, 0.0)
    )
    return {
        "fundamental_return": float(np.clip(
            shock_return + mean_reversion + recovery_return, -0.02, 0.02
        )),
        "shock_indicator": shock_indicator,
        "shock_entry_indicator": shock_entry,
        "crisis_entry_return": crisis_entry_return,
        "stressed_daily_return": stressed_daily_return,
        "mean_reversion_return": mean_reversion,
        "recovery_return": recovery_return,
        "fundamental_price_gap": log_price_gap,
    }


def apply_stochastic_asset_innovations(
    assets: pd.DataFrame,
    rng: np.random.Generator | None,
    return_scale: float = 1.0,
    depth_scale: float = 1.0,
) -> pd.DataFrame:
    """Apply small seeded runtime shocks without changing empirical targets."""

    assets = assets.copy()
    if rng is None or (return_scale == 0.0 and depth_scale == 0.0):
        assets["background_return_innovation"] = 0.0
        assets["stochastic_depth_multiplier"] = 1.0
        assets["log_stochastic_depth_multiplier"] = 0.0
        return assets

    common_shock = float(rng.standard_t(df=6))
    for asset_idx, asset in assets.iterrows():
        beta = 0.45
        common_volatility = 0.0006
        idiosyncratic_volatility = 0.0010
        idiosyncratic_shock = float(rng.standard_t(df=6))
        background_return = return_scale * (
            beta * common_volatility * common_shock
            + np.sqrt(1.0 - beta ** 2)
            * idiosyncratic_volatility
            * idiosyncratic_shock
        )

        previous_log_depth = scalar_float(
            asset.get("log_stochastic_depth_multiplier", 0.0), 0.0
        )
        log_depth = (
            0.85 * previous_log_depth
            + depth_scale * 0.02 * float(rng.normal())
        )
        depth_multiplier = float(np.clip(np.exp(log_depth), 0.50, 1.50))
        deterministic_depth = scalar_float(
            asset.get("deterministic_depth_j_t", asset.get("Depth_j_t", 0.0)), 0.0
        )
        depth = max(deterministic_depth * depth_multiplier, 1e-8)

        assets.at[asset_idx, "background_return_innovation"] = background_return
        assets.at[asset_idx, "common_return_innovation"] = common_shock
        assets.at[asset_idx, "idiosyncratic_return_innovation"] = idiosyncratic_shock
        assets.at[asset_idx, "log_stochastic_depth_multiplier"] = np.log(depth_multiplier)
        assets.at[asset_idx, "stochastic_depth_multiplier"] = depth_multiplier
        assets.at[asset_idx, "Depth_j_t"] = depth
        assets.at[asset_idx, "market_depth"] = depth

    return assets


def apply_price_impact(
    assets: pd.DataFrame,
    state_row: pd.Series,
    connectedness_lookup: pd.DataFrame | None,
    date,
    date_col: str = "Dates",
    connectedness_scale: float = 1.0,
    rng: np.random.Generator | None = None,
    stochastic_return_scale: float = 1.0,
    stochastic_depth_scale: float = 1.0,
) -> pd.DataFrame:
    """
    Apply reduced-form batch-clearing price impact.
    """

    assets = apply_reduced_form_stabilising_demand(assets, state_row)
    assets = apply_stochastic_asset_innovations(
        assets,
        rng=rng,
        return_scale=stochastic_return_scale,
        depth_scale=stochastic_depth_scale,
    )

    market_depth_support = scalar_float(state_row.get("target_policy_support_multiplier", 1.0), 1.0)
    # empirical depth is a target and has already entered realised depth_j_t
    # through stateful adjustment. applying it here would bypass that state.
    liquidity_provider_multiplier = 1.0

    for asset_idx, asset in assets.iterrows():
        asset_id = str(asset.get("asset_id", ""))
        calibration = ASSET_RETURN_CALIBRATION.get(asset_id, {})
        sell_quantity = scalar_float(asset.get("Q_sell_j_t", 0.0), 0.0)
        buy_quantity = scalar_float(asset.get("buy_order_quantity", 0.0), 0.0)
        order_imbalance = sell_quantity - buy_quantity

        depth = scalar_float(asset.get("Depth_j_t", asset.get("market_depth", 1000.0)), 1000.0)
        depth = max(depth * liquidity_provider_multiplier * market_depth_support, 1e-8)

        lambda_j_t = scalar_float(asset.get("lambda_j_t", asset.get("price_impact_parameter", 0.05)), 0.05)

        # q_sell and depth_j_t are both quantities, so their ratio is
        # dimensionless. depth affects impact only here; lambda is not divided
        # by depth again in the constraint update.
        sale_to_depth_ratio = order_imbalance / depth
        unclipped_price_impact_return = -lambda_j_t * sale_to_depth_ratio
        price_impact_return = unclipped_price_impact_return
        price_impact_return = float(np.clip(
            price_impact_return,
            calibration.get("lower_cap", -0.08),
            calibration.get("upper_cap", 0.06),
        ))

        assets.at[asset_idx, "aggregate_order_imbalance"] = order_imbalance
        assets.at[asset_idx, "sale_to_depth_ratio"] = sale_to_depth_ratio
        assets.at[asset_idx, "market_depth_ratio"] = depth / max(
            scalar_float(asset.get("base_market_depth", depth), depth), 1e-8
        )
        assets.at[asset_idx, "unclipped_price_impact_return"] = unclipped_price_impact_return
        assets.at[asset_idx, "direct_impact_cap_binding_flag"] = int(
            not np.isclose(price_impact_return, unclipped_price_impact_return)
        )
        assets.at[asset_idx, "price_impact_return"] = price_impact_return
        background_return = scalar_float(
            asset.get("background_return_innovation", 0.0), 0.0
        )
        assets.at[asset_idx, "Shock_j_t"] = price_impact_return + background_return

    assets = compute_asset_spillover_shocks(
        assets=assets,
        connectedness_lookup=connectedness_lookup,
        date=date,
        date_col=date_col,
        connectedness_scale=connectedness_scale,
    )

    for asset_idx, asset in assets.iterrows():
        asset_id = str(asset.get("asset_id", ""))
        calibration = ASSET_RETURN_CALIBRATION.get(asset_id, {})
        old_price = scalar_float(asset.get("price", 100.0), 100.0)
        annual_growth = calibration.get("annual_fundamental_growth", 0.04)
        daily_growth = (1.0 + annual_growth) ** (1.0 / 252.0) - 1.0
        previous_fundamental = max(
            scalar_float(
                asset.get("fundamental_price", asset.get("initial_price", 100.0)),
                100.0,
            ),
            1e-8,
        )
        new_fundamental = previous_fundamental * (1.0 + daily_growth)
        assets.at[asset_idx, "fundamental_price"] = new_fundamental
        asset["fundamental_price"] = new_fundamental

        components = compute_fundamental_asset_return(asset, state_row)
        fundamental_return = components["fundamental_return"]
        assets.at[asset_idx, "previous_shock_indicator"] = components["shock_indicator"]
        assets.at[asset_idx, "shock_indicator"] = components["shock_indicator"]
        for column in [
            "shock_entry_indicator",
            "crisis_entry_return",
            "stressed_daily_return",
            "mean_reversion_return",
            "recovery_return",
            "fundamental_price_gap",
        ]:
            assets.at[asset_idx, column] = components[column]
        direct_return = (
            scalar_float(asset.get("price_impact_return", 0.0), 0.0)
            + scalar_float(asset.get("background_return_innovation", 0.0), 0.0)
        )
        spillover_return = scalar_float(asset.get("Shock_spillover_j_t", 0.0), 0.0)
        liquidity_return = 0.0  # market depth already enters the direct-impact denominator.
        unclipped_total_return = (
            fundamental_return + direct_return + spillover_return + liquidity_return
        )
        total_return = float(np.clip(
            unclipped_total_return,
            calibration.get("lower_cap", -0.08),
            calibration.get("upper_cap", 0.06),
        ))
        new_price = max(0.01, old_price * (1.0 + total_return))

        assets.at[asset_idx, "fundamental_return"] = fundamental_return
        assets.at[asset_idx, "liquidity_impact_return"] = liquidity_return
        assets.at[asset_idx, "unclipped_total_return"] = unclipped_total_return
        assets.at[asset_idx, "extreme_return_flag"] = int(unclipped_total_return < -0.20)
        assets.at[asset_idx, "return_cap_binding_flag"] = int(
            not np.isclose(total_return, unclipped_total_return)
        )
        assets.at[asset_idx, "return_cap_adjustment"] = total_return - unclipped_total_return
        assets.at[asset_idx, "total_asset_shock_j_t"] = total_return
        assets.at[asset_idx, "price_return"] = total_return
        assets.at[asset_idx, "price"] = new_price
        assets.at[asset_idx, "P_j_t"] = new_price
        assets.at[asset_idx, "mark_to_market_loss"] = max(0.0, old_price - new_price) * scalar_float(
            asset.get("q_outstanding_j_t", 0.0),
            0.0,
        )

        # heavy selling damages the depth available to absorb the following
        # tick. the empirical constraint update then restores it only
        # gradually through the asymmetric adjustment rule above.
        net_sell_quantity = max(
            0.0,
            scalar_float(asset.get("Q_sell_j_t", 0.0), 0.0)
            - scalar_float(asset.get("buy_order_quantity", 0.0), 0.0),
        )
        outstanding = max(scalar_float(asset.get("q_outstanding_j_t", 0.0), 0.0), 1e-8)
        trading_depth_loss = float(np.clip(0.25 * net_sell_quantity / outstanding, 0.0, 0.10))
        current_depth = scalar_float(asset.get("Depth_j_t", 0.0), 0.0)
        assets.at[asset_idx, "Depth_j_t"] = max(current_depth * (1.0 - trading_depth_loss), 1e-8)
        assets.at[asset_idx, "market_depth"] = assets.at[asset_idx, "Depth_j_t"]

    return assets


def update_asset_loss_diagnostics(
    assets: pd.DataFrame,
    agents: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate agent-holding-based current-tick and cumulative MTM losses."""

    assets = assets.copy()
    for asset_idx, asset in assets.iterrows():
        quantity_col = get_asset_quantity_col(asset["asset_id"])
        current_holdings = pd.to_numeric(
            agents.get(quantity_col, pd.Series(0.0, index=agents.index)),
            errors="coerce",
        ).fillna(0.0).sum()
        initial_holdings = scalar_float(
            asset.get("initial_agent_holdings", current_holdings), current_holdings
        )
        current_price = scalar_float(asset.get("price", 0.0), 0.0)
        price_return = scalar_float(asset.get("price_return", 0.0), 0.0)
        previous_price = current_price / max(1.0 + price_return, 1e-8)
        initial_price = scalar_float(asset.get("initial_price", current_price), current_price)

        flow_loss = current_holdings * max(previous_price - current_price, 0.0)
        cumulative_loss = initial_holdings * max(initial_price - current_price, 0.0)
        assets.at[asset_idx, "current_tick_mark_to_market_loss"] = flow_loss
        assets.at[asset_idx, "cumulative_mark_to_market_loss"] = cumulative_loss
        # backward-compatible field now has explicit current-tick semantics.
        assets.at[asset_idx, "mark_to_market_loss"] = flow_loss

    return assets


def update_asset_constraints_for_tick(
    assets: pd.DataFrame,
    state_row: pd.Series,
    asset_class_lookup: pd.DataFrame | None = None,
    date_col: str = "Dates",
    initialise: bool = False,
) -> pd.DataFrame:
    """
    Update market depth, haircuts, margin requirements and price-impact
    parameters from the current mapped constraints.

    Asset-specific constraint lookup values are used where available. The
    system-wide multipliers are used as fallbacks.
    """

    date = state_row.get(date_col, state_row.get("Dates", np.nan))

    current_lookup = get_current_asset_class_lookup_for_date(
        asset_class_lookup=asset_class_lookup,
        date=date,
        date_col=date_col,
    )

    system_market_depth_multiplier = scalar_float(state_row.get("target_market_depth_multiplier", 1.0), 1.0)
    system_haircut_multiplier = scalar_float(state_row.get("target_collateral_haircut_multiplier", 1.0), 1.0)
    system_margin_multiplier = scalar_float(state_row.get("target_margin_requirement_multiplier", 1.0), 1.0)

    assets = assets.copy()

    for asset_idx, asset in assets.iterrows():
        asset_id = str(asset.get("asset_id", ""))

        market_depth_multiplier = system_market_depth_multiplier
        haircut_multiplier = system_haircut_multiplier
        margin_multiplier = system_margin_multiplier
        base_price_impact = scalar_float(
            asset.get("base_price_impact_parameter", asset.get("lambda_j_t", 0.05)), 0.05
        )

        if not current_lookup.empty and "asset_id" in current_lookup.columns:
            matched = current_lookup.loc[current_lookup["asset_id"].astype(str).eq(asset_id)]

            if not matched.empty:
                row = matched.iloc[0]

                market_depth_multiplier = scalar_float(
                    row.get("asset_target_market_depth_multiplier", market_depth_multiplier),
                    market_depth_multiplier,
                )
                haircut_multiplier = scalar_float(
                    row.get("asset_target_collateral_haircut_multiplier", haircut_multiplier),
                    haircut_multiplier,
                )
                margin_multiplier = scalar_float(
                    row.get("asset_target_margin_requirement_multiplier", margin_multiplier),
                    margin_multiplier,
                )
                base_price_impact = scalar_float(
                    row.get("price_impact_sensitivity", base_price_impact),
                    base_price_impact,
                )

        market_depth_multiplier = float(np.clip(market_depth_multiplier, 0.10, 1.0))
        is_safe_asset = str(asset.get("asset_id", "")) == "safe_asset" or "safe asset" in str(asset.get("asset_class", "")).lower()
        lower_asset_multiplier = 0.50 if is_safe_asset else 1.0
        haircut_multiplier = float(np.clip(haircut_multiplier, lower_asset_multiplier, 4.0))
        margin_multiplier = float(np.clip(margin_multiplier, lower_asset_multiplier, 4.0))

        base_depth = scalar_float(asset.get("base_market_depth", asset.get("Depth_j_t", 1000.0)), 1000.0)
        base_haircut = scalar_float(asset.get("base_collateral_haircut", asset.get("h_j_t", 0.05)), 0.05)
        base_margin = scalar_float(asset.get("base_margin_requirement", asset.get("m_j_t", 0.10)), 0.10)

        previous_depth_multiplier = float(np.clip(
            scalar_float(asset.get("Depth_j_t", base_depth), base_depth) / max(base_depth, 1e-8),
            0.10,
            1.0,
        ))
        previous_haircut_multiplier = max(
            lower_asset_multiplier,
            scalar_float(asset.get("h_j_t", base_haircut), base_haircut) / max(base_haircut, 1e-8),
        )
        previous_margin_multiplier = max(
            lower_asset_multiplier,
            scalar_float(asset.get("m_j_t", base_margin), base_margin) / max(base_margin, 1e-8),
        )

        if initialise:
            effective_depth_multiplier = market_depth_multiplier
            effective_haircut_multiplier = haircut_multiplier
            effective_margin_multiplier = margin_multiplier
        else:
            # constraints tighten faster than they relax. this introduces
            # economically interpretable adjustment speeds and recovery
            # hysteresis without suppressing renewed empirical stress.
            recovery = str(state_row.get("threshold_regime", "")).lower() == "recovery"
            easing_speed = 0.04 if recovery else 0.08
            effective_depth_multiplier = adjust_constraint_towards_target(
                previous_depth_multiplier, market_depth_multiplier,
                tightening_when_higher=False, easing_speed=easing_speed,
            )
            effective_haircut_multiplier = adjust_constraint_towards_target(
                previous_haircut_multiplier, haircut_multiplier,
                tightening_when_higher=True, easing_speed=easing_speed,
            )
            effective_margin_multiplier = adjust_constraint_towards_target(
                previous_margin_multiplier, margin_multiplier,
                tightening_when_higher=True, easing_speed=easing_speed,
            )

        effective_depth_multiplier = float(np.clip(effective_depth_multiplier, 0.10, 1.0))
        effective_haircut_multiplier = float(np.clip(effective_haircut_multiplier, lower_asset_multiplier, 4.0))
        effective_margin_multiplier = float(np.clip(effective_margin_multiplier, lower_asset_multiplier, 4.0))

        assets.at[asset_idx, "Depth_j_t"] = max(base_depth * effective_depth_multiplier, 1e-8)
        assets.at[asset_idx, "market_depth"] = assets.at[asset_idx, "Depth_j_t"]
        assets.at[asset_idx, "deterministic_depth_j_t"] = assets.at[asset_idx, "Depth_j_t"]

        assets.at[asset_idx, "h_j_t"] = float(np.clip(base_haircut * effective_haircut_multiplier, 0.0, 0.95))
        assets.at[asset_idx, "collateral_haircut"] = assets.at[asset_idx, "h_j_t"]

        assets.at[asset_idx, "m_j_t"] = float(np.clip(base_margin * effective_margin_multiplier, 0.0, 0.95))
        assets.at[asset_idx, "margin_requirement"] = assets.at[asset_idx, "m_j_t"]

        # do not amplify lambda by inverse depth: depth_j_t is already the
        # denominator in the price-impact equation, and doing both squares the
        # liquidity-stress effect.
        assets.at[asset_idx, "lambda_j_t"] = float(max(base_price_impact, 0.0))
        assets.at[asset_idx, "price_impact_parameter"] = assets.at[asset_idx, "lambda_j_t"]

    return assets


def check_agent_defaults(
    agents: pd.DataFrame,
    state_row: pd.Series,
    date,
    include_margin: bool = True,
    equity_buffer_sensitivity: float = 0.0,
) -> tuple[pd.DataFrame, list[dict]]:
    """
    Check solvency and liquidity defaults.
    """

    default_rows = []
    public_crisis_probability = extract_public_crisis_probability(state_row)

    for idx, agent in agents.iterrows():
        if scalar_float(agent.get("ordinary_default_eligible", 1), 1.0) < 1:
            continue
        if scalar_float(agent.get("default_status", 0), 0.0) >= 1:
            continue

        equity = scalar_float(agent.get("equity", 0.0), 0.0)
        cash = scalar_float(agent.get("cash", 0.0), 0.0)
        margin_call = scalar_float(agent.get("margin_call", 0.0), 0.0)
        funding_dependence = scalar_float(agent.get("funding_dependence", 0.5), 0.5)

        funding_shortfall = scalar_float(agent.get("funding_shortfall_i_t", 0.0), 0.0)
        unpaid_margin = scalar_float(agent.get("unpaid_margin_call", 0.0), 0.0)
        unpaid_funding_cost = scalar_float(agent.get("unpaid_funding_cost_i_t", 0.0), 0.0)
        total_assets = max(scalar_float(agent.get("total_assets", 0.0), 0.0), TOLERANCE)
        rollover_pressure = funding_shortfall / total_assets

        equity_buffer = float(np.clip(equity_buffer_sensitivity, 0.0, 0.05)) * total_assets
        solvency_default = int(equity <= equity_buffer)
        liquidity_default = int(
            funding_shortfall > TOLERANCE
            or (include_margin and unpaid_margin > TOLERANCE)
            or unpaid_funding_cost > TOLERANCE
        )
        default_status = max(solvency_default, liquidity_default)

        if default_status == 1:
            agents.at[idx, "default_status"] = 1
            agents.at[idx, "ordinary_trading_eligible"] = 0
            agents.at[idx, "ordinary_market_clearing_eligible"] = 0

            default_rows.append({
                "Dates": date,
                "tick_id": state_row.get("abm_tick", state_row.get("tick_id", np.nan)),
                "agent_id": agent.get("agent_id"),
                "agent_class": agent.get("agent_class"),
                "strategy_type": agent.get("strategy_type"),
                "Default_solvency_i_t": solvency_default,
                "Default_liquidity_i_t": liquidity_default,
                "Default_i_t": default_status,
                "equity": equity,
                "cash": cash,
                "margin_call": margin_call,
                "rollover_pressure": rollover_pressure,
            })

    return agents, default_rows


def propagate_default_cascade(
    agents: pd.DataFrame,
    assets: pd.DataFrame,
    bilateral_network: pd.DataFrame,
    initial_defaults: list[dict],
    state_row: pd.Series,
    date,
    repo_liquidation_discount: float = 0.10,
    equity_buffer_sensitivity: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict], list[dict]]:
    """Propagate newly generated bilateral defaults until no new default appears."""

    pending = list(initial_defaults)
    all_defaults = list(initial_defaults)
    all_losses: list[dict] = []
    processed: set[str] = set()
    cascade_round = 0
    while pending:
        cascade_round += 1
        if cascade_round > len(agents) + 1:
            raise RuntimeError("Default cascade did not converge.")
        current = [row for row in pending if str(row["agent_id"]) not in processed]
        if not current:
            break
        for row in current:
            row["cascade_round"] = cascade_round
            processed.add(str(row["agent_id"]))
        agents, bilateral_network, assets, losses = apply_bilateral_default_contagion(
            agents, bilateral_network, current, state_row, date, assets,
            repo_liquidation_discount=repo_liquidation_discount,
        )
        all_losses.extend(losses)
        recompute_balance_sheets(agents, assets)
        agents = compute_margin_calls(agents, assets)
        agents = settle_margin_calls(agents)
        recompute_balance_sheets(agents, assets)
        agents = check_constraint_breaches(agents)
        agents, detected = check_agent_defaults(
            agents, state_row, date,
            equity_buffer_sensitivity=equity_buffer_sensitivity,
        )
        pending = [row for row in detected if str(row["agent_id"]) not in processed]
        all_defaults.extend(pending)
    return agents, assets, bilateral_network, all_defaults, all_losses


def build_agent_history_rows(
    agents: pd.DataFrame,
    state_row: pd.Series,
    date,
) -> list[dict]:
    """
    Record agent-level state.
    """

    keep_cols = [
        "agent_id",
        "agent_class",
        "strategy_type",
        "cash",
        "total_assets",
        "liabilities",
        "equity",
        "leverage",
        "max_leverage",
        "cash_required",
        "posted_margin_cash",
        "required_margin_balance",
        "margin_call_due",
        "margin_call_paid",
        "unpaid_margin_call",
        "margin_call",
        "repo_borrowing",
        "interbank_borrowing",
        "wholesale_funding",
        "long_term_debt",
        "other_liabilities",
        "reverse_repo_assets",
        "interbank_loan_assets",
        "funding_repayment_requested_i_t",
        "funding_repayment_paid_i_t",
        "funding_shortfall_i_t",
        "Breach_lev_i_t",
        "Breach_cash_i_t",
        "Breach_margin_i_t",
        "Breach_i_t",
        "Loss_spillover_i_t",
        "perceived_crisis_probability",
        "reentry_signal",
        "portfolio_decision_speed",
        "private_stress_signal",
        "connectedness_exposure_weight",
        "exposure_weighted_directional_to",
        "exposure_weighted_directional_from",
        "exposure_weighted_counterparty_risk",
        "class_exposure_weighted_counterparty_risk",
        "cumulative_forced_sales",
        "cumulative_funding_costs",
        "cumulative_margin_calls",
        "default_status",
        "margin_call_status",
        "forced_sale_status",
    ]

    rows = []

    for _, agent in agents.iterrows():
        row = {
            "Dates": date,
            "tick_id": state_row.get("abm_tick", state_row.get("tick_id", np.nan)),
        }

        for col in keep_cols:
            row[col] = agent.get(col, np.nan)

        rows.append(row)

    return rows


def build_asset_history_rows(
    assets: pd.DataFrame,
    state_row: pd.Series,
    date,
    agents: pd.DataFrame | None = None,
) -> list[dict]:
    """
    Record asset-level state.
    """

    keep_cols = [
        "asset_id",
        "asset_class",
        "connectedness_node",
        "price",
        "initial_price",
        "P_j_t",
        "Depth_j_t",
        "base_market_depth",
        "m_j_t",
        "h_j_t",
        "lambda_j_t",
        "Q_sell_j_t",
        "buy_order_quantity",
        "aggregate_order_imbalance",
        "aggregate_forced_sales",
        "Shock_j_t",
        "Shock_spillover_j_t",
        "fundamental_price",
        "fundamental_price_gap",
        "fundamental_return",
        "shock_indicator",
        "previous_shock_indicator",
        "shock_entry_indicator",
        "crisis_entry_return",
        "stressed_daily_return",
        "mean_reversion_return",
        "recovery_return",
        "liquidity_impact_return",
        "unclipped_total_return",
        "extreme_return_flag",
        "unclipped_price_impact_return",
        "direct_impact_cap_binding_flag",
        "return_cap_binding_flag",
        "return_cap_adjustment",
        "sale_to_depth_ratio",
        "market_depth_ratio",
        "total_asset_shock_j_t",
        "price_return",
        "price_impact_return",
        "background_return_innovation",
        "common_return_innovation",
        "idiosyncratic_return_innovation",
        "stochastic_depth_multiplier",
        "deterministic_depth_j_t",
        "stabilising_buy_order_quantity",
        "stabilising_buy_filled_quantity",
        "stabilising_sell_order_quantity",
        "stabilising_sell_filled_quantity",
        "initial_stabilising_capacity_value",
        "remaining_stabilising_capacity_value",
        "stabilising_capacity_replenishment_value",
        "cumulative_stabilising_capacity_replenishment_value",
        "stabilising_inventory_quantity",
        "external_market_cash",
        "external_market_inventory_quantity",
        "external_buy_filled_quantity",
        "external_sell_filled_quantity",
        "pending_default_price_impact_quantity",
        "default_liquidation_sales",
        "current_tick_mark_to_market_loss",
        "cumulative_mark_to_market_loss",
        "mark_to_market_loss",
    ]

    rows = []

    for _, asset in assets.iterrows():
        row = {
            "Dates": date,
            "tick_id": state_row.get("abm_tick", state_row.get("tick_id", np.nan)),
        }

        for col in keep_cols:
            row[col] = asset.get(col, np.nan)

        if agents is not None:
            quantity_col = get_asset_quantity_col(asset["asset_id"])
            total_holdings = pd.to_numeric(
                agents.get(quantity_col, pd.Series(0.0, index=agents.index)),
                errors="coerce",
            ).fillna(0.0).sum()
            row["total_agent_holdings"] = total_holdings
            row["total_agent_holding_value"] = total_holdings * scalar_float(asset.get("price", 0.0), 0.0)
            initial_holdings = scalar_float(asset.get("initial_agent_holdings", total_holdings), total_holdings)
            row["initial_agent_holdings"] = initial_holdings
            row["remaining_holding_share"] = total_holdings / max(initial_holdings, 1e-12)

        rows.append(row)

    return rows


def build_system_history_row(
    agents: pd.DataFrame,
    assets: pd.DataFrame,
    state_row: pd.Series,
    date,
    new_defaults: int,
    bilateral_network: pd.DataFrame | None = None,
) -> dict:
    """
    Record system-level state.
    """

    aggregate_assets = pd.to_numeric(agents["total_assets"], errors="coerce").fillna(0.0).sum()
    aggregate_equity = pd.to_numeric(agents["equity"], errors="coerce").fillna(0.0).sum()
    aggregate_liabilities = pd.to_numeric(agents["liabilities"], errors="coerce").fillna(0.0).sum()
    aggregate_forced_sales = pd.to_numeric(assets["aggregate_forced_sales"], errors="coerce").fillna(0.0).sum()
    aggregate_margin_calls = pd.to_numeric(agents["margin_call"], errors="coerce").fillna(0.0).sum()
    default_count = int(pd.to_numeric(agents["default_status"], errors="coerce").fillna(0).sum())

    if bilateral_network is not None and not bilateral_network.empty:
        active_bilateral_edges = int(pd.to_numeric(bilateral_network.get("is_active", 1), errors="coerce").fillna(1).sum())
        aggregate_bilateral_exposure = pd.to_numeric(bilateral_network.get("exposure_value", 0.0), errors="coerce").fillna(0.0).sum()
        aggregate_direct_default_losses = pd.to_numeric(bilateral_network.get("cumulative_default_loss", 0.0), errors="coerce").fillna(0.0).sum()
        aggregate_bilateral_funding_withdrawal = pd.to_numeric(bilateral_network.get("funding_withdrawn_value", 0.0), errors="coerce").fillna(0.0).sum()
        cumulative_bilateral_funding_withdrawal = pd.to_numeric(bilateral_network.get("cumulative_funding_withdrawal", 0.0), errors="coerce").fillna(0.0).sum()
    else:
        active_bilateral_edges = 0
        aggregate_bilateral_exposure = 0.0
        aggregate_direct_default_losses = 0.0
        aggregate_bilateral_funding_withdrawal = 0.0
        cumulative_bilateral_funding_withdrawal = 0.0

    return {
        "Dates": date,
        "tick_id": state_row.get("abm_tick", state_row.get("tick_id", np.nan)),
        "threshold_regime": state_row.get("threshold_regime", np.nan),
        "abm_constraint_state": state_row.get("abm_constraint_state", np.nan),
        "public_crisis_probability": extract_public_crisis_probability(state_row),
        "constraint_intensity": state_row.get("constraint_intensity", np.nan),
        "total_connectedness_index": state_row.get("total_connectedness_index", np.nan),
        "aggregate_assets": aggregate_assets,
        "aggregate_liabilities": aggregate_liabilities,
        "aggregate_equity": aggregate_equity,
        "aggregate_leverage": aggregate_assets / aggregate_equity if aggregate_equity != 0 else np.nan,
        "aggregate_margin_calls": aggregate_margin_calls,
        "aggregate_posted_margin": pd.to_numeric(agents["posted_margin_cash"], errors="coerce").fillna(0.0).sum(),
        "aggregate_unpaid_margin": pd.to_numeric(agents["unpaid_margin_call"], errors="coerce").fillna(0.0).sum(),
        "aggregate_funding_shortfall": pd.to_numeric(agents["funding_shortfall_i_t"], errors="coerce").fillna(0.0).sum(),
        "aggregate_forced_sales": aggregate_forced_sales,
        "default_count": default_count,
        "new_defaults": new_defaults,
        "mean_perceived_crisis_probability": pd.to_numeric(
            agents["perceived_crisis_probability"],
            errors="coerce",
        ).fillna(0.0).mean(),
        "mean_leverage": pd.to_numeric(agents["leverage"], errors="coerce").replace([np.inf, -np.inf], np.nan).mean(),
        "maximum_price_impact": pd.to_numeric(assets["price_impact_return"], errors="coerce").fillna(0.0).min(),
        "maximum_spillover_shock": pd.to_numeric(assets["Shock_spillover_j_t"], errors="coerce").fillna(0.0).min(),
        "aggregate_mark_to_market_loss": pd.to_numeric(assets["mark_to_market_loss"], errors="coerce").fillna(0.0).sum(),
        "aggregate_cumulative_mark_to_market_loss": pd.to_numeric(
            assets.get("cumulative_mark_to_market_loss", 0.0), errors="coerce"
        ).fillna(0.0).sum(),
        "active_bilateral_edges": active_bilateral_edges,
        "aggregate_bilateral_exposure": aggregate_bilateral_exposure,
        "aggregate_direct_default_losses": aggregate_direct_default_losses,
        "aggregate_bilateral_funding_withdrawal": aggregate_bilateral_funding_withdrawal,
        "cumulative_bilateral_funding_withdrawal": cumulative_bilateral_funding_withdrawal,
        "remaining_stabilising_capacity": pd.to_numeric(assets["remaining_stabilising_capacity_value"], errors="coerce").fillna(0.0).sum(),
        "stabilising_capacity_replenishment": pd.to_numeric(
            assets["stabilising_capacity_replenishment_value"], errors="coerce"
        ).fillna(0.0).sum(),
        "stabilising_inventory": pd.to_numeric(
            assets["stabilising_inventory_quantity"], errors="coerce"
        ).fillna(0.0).sum(),
        "external_market_cash": pd.to_numeric(assets["external_market_cash"], errors="coerce").fillna(0.0).sum(),
        "external_market_inventory": pd.to_numeric(assets["external_market_inventory_quantity"], errors="coerce").fillna(0.0).sum(),
        "market_depth_deterioration": 1.0 - (
            pd.to_numeric(assets["Depth_j_t"], errors="coerce").fillna(0.0).sum()
            / pd.to_numeric(assets["base_market_depth"], errors="coerce").replace(0, np.nan).fillna(1.0).sum()
        ),
    }


def build_simulation_summary(
    system_history: pd.DataFrame,
    agent_history: pd.DataFrame,
    asset_history: pd.DataFrame,
    trade_history: pd.DataFrame,
    default_history: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create a compact simulation summary for validation and reporting.
    """

    rows = [
        {
            "metric": "simulation_ticks",
            "value": len(system_history),
            "description": "Number of simulated ABM ticks.",
        },
        {
            "metric": "total_trade_rows",
            "value": (
                pd.to_numeric(trade_history["trade_count"], errors="coerce").fillna(0.0).sum()
                if "trade_count" in trade_history.columns
                else len(trade_history)
            ),
            "description": "Number of recorded trade or counterparty-loss events.",
        },
        {
            "metric": "total_default_events",
            "value": len(default_history),
            "description": "Number of new default events.",
        },
        {
            "metric": "maximum_default_count",
            "value": system_history["default_count"].max() if "default_count" in system_history.columns and not system_history.empty else np.nan,
            "description": "Maximum cumulative default count.",
        },
        {
            "metric": "maximum_aggregate_forced_sales",
            "value": system_history["aggregate_forced_sales"].max() if "aggregate_forced_sales" in system_history.columns and not system_history.empty else np.nan,
            "description": "Largest aggregate forced-sales value in a single tick.",
        },
        {
            "metric": "worst_price_impact_return",
            "value": system_history["maximum_price_impact"].min() if "maximum_price_impact" in system_history.columns and not system_history.empty else np.nan,
            "description": "Most negative asset-level price-impact return.",
        },
        {
            "metric": "worst_spillover_shock",
            "value": system_history["maximum_spillover_shock"].min() if "maximum_spillover_shock" in system_history.columns and not system_history.empty else np.nan,
            "description": "Most negative connectedness spillover shock.",
        },
        {
            "metric": "maximum_market_depth_deterioration",
            "value": system_history["market_depth_deterioration"].max() if "market_depth_deterioration" in system_history.columns and not system_history.empty else np.nan,
            "description": "Largest market-depth deterioration.",
        },
        {
            "metric": "final_aggregate_equity",
            "value": system_history["aggregate_equity"].iloc[-1] if "aggregate_equity" in system_history.columns and not system_history.empty else np.nan,
            "description": "Aggregate equity at the final simulation tick.",
        },
        {
            "metric": "maximum_direct_bilateral_default_losses",
            "value": system_history["aggregate_direct_default_losses"].max() if "aggregate_direct_default_losses" in system_history.columns and not system_history.empty else np.nan,
            "description": "Maximum cumulative direct counterparty losses through the bilateral exposure network.",
        },
        {
            "metric": "maximum_bilateral_funding_withdrawal",
            "value": system_history["aggregate_bilateral_funding_withdrawal"].max() if "aggregate_bilateral_funding_withdrawal" in system_history.columns and not system_history.empty else np.nan,
            "description": "Largest bilateral funding withdrawal in a single tick.",
        },
    ]

    return pd.DataFrame(rows)


def build_balance_sheet_abm(
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
    date_col: str = "Dates",
    start_date: str | None = None,
    end_date: str | None = None,
    max_ticks: int | None = None,
    record_agent_frequency: int = 1,
    scenario_name: str = "baseline",
    scenario_type: str = "baseline",
    random_seed: int | None = 42,
    connectedness_scale: float = 1.0,
    stochastic_return_scale: float = 1.0,
    stochastic_depth_scale: float = 1.0,
    enable_bilateral_network: bool = True,
    record_detailed_events: bool = False,
    external_market_depth_multiple: float = 5.0,
    repo_liquidation_discount: float = 0.10,
    secured_funding_withdrawal_sensitivity: float = 1.0,
    target_leverage_adjustment_speed: float = 1.0,
    forced_liquidation_intensity: float = 1.0,
    equity_buffer_sensitivity: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Run the balance-sheet ABM for an optional historical date window.

    ``max_ticks`` is applied after the date filter, allowing a short run to be
    taken from a particular episode rather than from the start of the dataset.

    This implements the core cycle:
        observe state
        update beliefs
        update constraints
        revalue balance sheets
        check constraints
        trade or default
        update prices
        record outcomes
    """

    input_root = Path(input_root).expanduser()
    if not 0.0 <= repo_liquidation_discount < 1.0:
        raise ValueError("repo_liquidation_discount must be in [0, 1).")
    secured_funding_withdrawal_sensitivity = float(np.clip(secured_funding_withdrawal_sensitivity, 0.25, 3.0))
    target_leverage_adjustment_speed = float(np.clip(target_leverage_adjustment_speed, 0.25, 3.0))
    forced_liquidation_intensity = float(np.clip(forced_liquidation_intensity, 0.25, 3.0))
    equity_buffer_sensitivity = float(np.clip(equity_buffer_sensitivity, 0.0, 0.05))
    rng = np.random.default_rng(random_seed)

    master_state, agents, assets, connectedness_lookup, agent_class_lookup, asset_class_lookup, counterparty_lookup, bilateral_network = load_abm_simulation_inputs(
        input_root=input_root,
        date_col=date_col,
        require_bilateral_network=enable_bilateral_network,
    )

    if start_date is not None or end_date is not None:
        if date_col not in master_state.columns:
            raise KeyError(f"Cannot filter ABM dates because '{date_col}' is missing from the master state.")

        simulation_dates = pd.to_datetime(master_state[date_col], errors="coerce")
        date_mask = simulation_dates.notna()

        if start_date is not None:
            date_mask &= simulation_dates >= pd.Timestamp(start_date)
        if end_date is not None:
            date_mask &= simulation_dates <= pd.Timestamp(end_date)

        master_state = master_state.loc[date_mask].copy()

    if max_ticks is not None:
        if max_ticks <= 0:
            raise ValueError("max_ticks must be a positive integer or None.")
        master_state = master_state.head(max_ticks).copy()

    if master_state.empty:
        raise ValueError(
            "No ABM ticks remain after applying the requested date window "
            f"({start_date or 'start'} to {end_date or 'end'})."
        )

    simulation_dates = pd.to_datetime(master_state[date_col], errors="coerce")
    simulation_date_index = pd.Index(simulation_dates.dropna().unique())
    date_indexed_lookups = {
        "connectedness_lookup": connectedness_lookup,
        "agent_class_lookup": agent_class_lookup,
        "asset_class_lookup": asset_class_lookup,
        "counterparty_lookup": counterparty_lookup,
    }
    for lookup_name, lookup in date_indexed_lookups.items():
        if lookup is None or lookup.empty or date_col not in lookup.columns:
            continue
        lookup_dates = pd.to_datetime(lookup[date_col], errors="coerce")
        date_indexed_lookups[lookup_name] = lookup.loc[
            lookup_dates.isin(simulation_date_index)
        ].copy()
    connectedness_lookup = date_indexed_lookups["connectedness_lookup"]
    agent_class_lookup = date_indexed_lookups["agent_class_lookup"]
    asset_class_lookup = date_indexed_lookups["asset_class_lookup"]
    counterparty_lookup = date_indexed_lookups["counterparty_lookup"]
    gc.collect()

    periods_per_year = infer_periods_per_year(master_state, date_col)
    if periods_per_year != 252:
        raise ValueError(
            "This runtime is calibrated for daily trading ticks. Resample the empirical "
            "state to business-daily frequency or explicitly recalibrate adjustment speeds, "
            "maturity hazards and stochastic innovations."
        )
    assets = prepare_asset_state(assets, external_market_depth_multiple=external_market_depth_multiple)
    agents = prepare_agent_state(agents, assets)
    bilateral_network = prepare_bilateral_exposure_network(
        bilateral_network, agents, rng=rng, require_network=enable_bilateral_network
    )
    agents = synchronise_agent_encumbrance(agents, bilateral_network)

    first_state = master_state.iloc[0]
    assets = update_asset_constraints_for_tick(
        assets=assets,
        state_row=first_state,
        asset_class_lookup=asset_class_lookup,
        date_col=date_col,
        initialise=True,
    )
    agents = initialise_agents_under_first_state(
        agents, assets, first_state,
        agent_class_lookup=agent_class_lookup, date_col=date_col,
        edges=bilateral_network,
    )
    for asset_idx, asset in assets.iterrows():
        quantity_col = get_asset_quantity_col(asset["asset_id"])
        assets.at[asset_idx, "initial_agent_holdings"] = pd.to_numeric(
            agents.get(quantity_col, pd.Series(0.0, index=agents.index)),
            errors="coerce",
        ).fillna(0.0).sum()
    assert_abm_invariants(
        agents, assets, tick_label="initial state", bilateral_network=bilateral_network
    )

    agent_history_rows = []
    asset_history_rows = []
    system_history_rows = []
    trade_rows = []
    default_rows = []
    portfolio_overlap_rows = []
    total_ticks = len(master_state)
    simulation_start_time = time.perf_counter()
    bilateral_history_path = input_root / ABM_BILATERAL_EXPOSURE_HISTORY_FILE.name
    bilateral_history_path.unlink(missing_ok=True)
    bilateral_history_fields = ["Dates", "tick_id", *BILATERAL_EXPOSURE_HISTORY_COLUMNS]

    with bilateral_history_path.open("w", newline="", encoding="utf-8") as bilateral_history_handle:
        bilateral_history_writer = csv.DictWriter(
            bilateral_history_handle,
            fieldnames=bilateral_history_fields,
        )
        bilateral_history_writer.writeheader()

        for tick_number, (_, state_row) in enumerate(master_state.iterrows()):
            tick_start_time = time.perf_counter()
            date = state_row[date_col]
            assets = replenish_stabilising_capacity(assets)
            agents["margin_call_paid"] = 0.0
            agents["unpaid_margin_call"] = 0.0
            agents["funding_shortfall_i_t"] = 0.0
            agents["unpaid_funding_cost_i_t"] = 0.0

            assets = update_asset_constraints_for_tick(
                assets=assets,
                state_row=state_row,
                asset_class_lookup=asset_class_lookup,
                date_col=date_col,
            )
            agents = update_agent_beliefs(agents, assets, state_row)
            agents = update_agent_constraints(
                agents, state_row,
                agent_class_lookup=agent_class_lookup, date_col=date_col,
                target_leverage_adjustment_speed=target_leverage_adjustment_speed,
            )
            agents, bilateral_network = apply_bilateral_funding_rollover_pressure(
                agents=agents,
                bilateral_network=bilateral_network,
                state_row=state_row,
                rng=rng,
                connectedness_lookup=counterparty_lookup,
                date_col=date_col,
                secured_funding_withdrawal_sensitivity=secured_funding_withdrawal_sensitivity,
            )
            agents = apply_funding_costs(agents, state_row, periods_per_year=periods_per_year)
            recompute_balance_sheets(agents, assets)
            agents = compute_margin_calls(agents, assets)
            agents = check_constraint_breaches(agents)
            agents, pretrade_defaults = check_agent_defaults(
                agents, state_row, date, include_margin=False,
                equity_buffer_sensitivity=equity_buffer_sensitivity,
            )
            pretrade_loss_rows: list[dict] = []
            if pretrade_defaults:
                agents, assets, bilateral_network, pretrade_defaults, pretrade_loss_rows = propagate_default_cascade(
                    agents, assets, bilateral_network, pretrade_defaults, state_row, date,
                    repo_liquidation_discount=repo_liquidation_discount,
                    equity_buffer_sensitivity=equity_buffer_sensitivity,
                )

            tick_orders, assets = generate_agent_orders(
                agents, assets, state_row, date,
                forced_liquidation_intensity=forced_liquidation_intensity,
            )

            assets = apply_price_impact(
                assets=assets,
                state_row=state_row,
                connectedness_lookup=connectedness_lookup,
                date=date,
                date_col=date_col,
                connectedness_scale=connectedness_scale,
                rng=rng,
                stochastic_return_scale=stochastic_return_scale,
                stochastic_depth_scale=stochastic_depth_scale,
            )

            agents, assets, tick_orders = settle_batch_orders(agents, assets, tick_orders)
            agents, bilateral_network = apply_deleveraging_repayments(
                agents, bilateral_network, tick_orders
            )
            agents = settle_margin_calls(agents)

            assets = update_asset_loss_diagnostics(assets, agents)

            agents = compute_agent_spillover_losses(agents, assets)

            old_equity = pd.to_numeric(agents["equity"], errors="coerce").fillna(0.0)
            recompute_balance_sheets(agents, assets)
            new_equity = pd.to_numeric(agents["equity"], errors="coerce").fillna(0.0)

            agents["cumulative_contagion_losses"] = (
                pd.to_numeric(agents.get("cumulative_contagion_losses", 0.0), errors="coerce").fillna(0.0)
                + (old_equity - new_equity).clip(lower=0.0)
            )

            agents = compute_margin_calls(agents, assets)
            agents = settle_margin_calls(agents)
            recompute_balance_sheets(agents, assets)
            agents = check_constraint_breaches(agents)
            agents, tick_default_rows = check_agent_defaults(
                agents, state_row, date,
                equity_buffer_sensitivity=equity_buffer_sensitivity,
            )
            tick_default_rows = pretrade_defaults + tick_default_rows
            tick_bilateral_loss_rows = list(pretrade_loss_rows)
            posttrade_defaults = [
                row for row in tick_default_rows
                if str(row["agent_id"]) not in {str(r["agent_id"]) for r in pretrade_defaults}
            ]
            if posttrade_defaults:
                agents, assets, bilateral_network, propagated_defaults, propagated_losses = propagate_default_cascade(
                    agents, assets, bilateral_network, posttrade_defaults, state_row, date,
                    repo_liquidation_discount=repo_liquidation_discount,
                    equity_buffer_sensitivity=equity_buffer_sensitivity,
                )
                known = {str(row["agent_id"]) for row in tick_default_rows}
                tick_default_rows.extend(
                    row for row in propagated_defaults if str(row["agent_id"]) not in known
                )
                tick_bilateral_loss_rows.extend(propagated_losses)

            assert_abm_invariants(
                agents, assets, tick_label=date, bilateral_network=bilateral_network
            )

            filled_orders = tick_orders.loc[tick_orders["filled_quantity"].gt(TOLERANCE)].copy()
            if record_detailed_events:
                detailed = filled_orders.rename(columns={
                    "order_type": "trade_type", "filled_quantity": "quantity"
                })
                trade_rows.extend(detailed.to_dict("records"))
            elif not filled_orders.empty:
                for order_type, rows in filled_orders.groupby("order_type"):
                    trade_rows.append({
                        "Dates": date,
                        "tick_id": state_row.get("abm_tick", state_row.get("tick_id", np.nan)),
                        "trade_type": f"{order_type}_summary",
                        "trade_count": len(rows),
                        "quantity": rows["filled_quantity"].sum(),
                        "trade_value": (rows["filled_quantity"] * rows["execution_price"]).sum(),
                    })
            trade_rows.extend(build_trade_summary_rows(
                forced_sale_rows=[], bilateral_loss_rows=tick_bilateral_loss_rows,
                state_row=state_row, date=date,
            ))
            default_rows.extend(tick_default_rows)

            if record_agent_frequency <= 1 or tick_number % record_agent_frequency == 0:
                agent_history_rows.extend(build_agent_history_rows(agents, state_row, date))

            asset_history_rows.extend(build_asset_history_rows(assets, state_row, date, agents=agents))

            if tick_number % max(record_agent_frequency, 1) == 0:
                portfolio_overlap_rows.append(build_portfolio_overlap_summary_row(
                    agents=agents,
                    date=date,
                    tick_id=state_row.get("abm_tick", state_row.get("tick_id", np.nan)),
                ))

                bilateral_exposure_rows = build_bilateral_exposure_history_rows(
                    bilateral_network=bilateral_network,
                    state_row=state_row,
                    date=date,
                )
                if bilateral_exposure_rows:
                    bilateral_history_writer.writerows(bilateral_exposure_rows)

            tick_system_row = build_system_history_row(
                agents=agents,
                assets=assets,
                state_row=state_row,
                date=date,
                new_defaults=len(tick_default_rows),
                bilateral_network=bilateral_network,
            )
            system_history_rows.append(tick_system_row)

            tick_elapsed = time.perf_counter() - tick_start_time
            total_elapsed = time.perf_counter() - simulation_start_time
            completed_ticks = tick_number + 1
            average_tick_elapsed = total_elapsed / max(completed_ticks, 1)
            eta_seconds = average_tick_elapsed * max(total_ticks - completed_ticks, 0)
            event_trade_count = len(filled_orders) + len(tick_bilateral_loss_rows)
            event_new_defaults = len(tick_default_rows)
            event_default_count = int(scalar_float(tick_system_row.get("default_count", 0), 0))
            event_forced_sales = scalar_float(tick_system_row.get("aggregate_forced_sales", 0.0), 0.0)
            event_price_impact = scalar_float(tick_system_row.get("maximum_price_impact", 0.0), 0.0)
            event_spillover = scalar_float(tick_system_row.get("maximum_spillover_shock", 0.0), 0.0)
            date_label = pd.to_datetime(date, errors="coerce")

            if pd.notna(date_label):
                date_label = date_label.strftime("%Y-%m-%d")
            else:
                date_label = str(date)

            print(
                "ABM tick "
                f"{completed_ticks}/{total_ticks} | "
                f"date={date_label} | "
                f"tick={format_tick_duration(tick_elapsed)} | "
                f"avg={format_tick_duration(average_tick_elapsed)} | "
                f"elapsed={format_duration(total_elapsed)} | "
                f"eta={format_duration(eta_seconds)} | "
                f"trades={event_trade_count} | "
                f"new_defaults={event_new_defaults} | "
                f"defaults={event_default_count} | "
                f"forced_sales={event_forced_sales:.2f} | "
                f"price_impact={event_price_impact:.4f} | "
                f"spillover={event_spillover:.4f}"
            )

    agent_history = pd.DataFrame(agent_history_rows)
    asset_history = pd.DataFrame(asset_history_rows)
    system_history = pd.DataFrame(system_history_rows)
    trade_history = pd.DataFrame(trade_rows)
    default_history = pd.DataFrame(default_rows)
    portfolio_overlap_network = pd.DataFrame(portfolio_overlap_rows)

    scenario_metadata = build_scenario_metadata(
        scenario_name=scenario_name,
        scenario_type=scenario_type,
        random_seed=random_seed,
        max_ticks=max_ticks,
        record_agent_frequency=record_agent_frequency,
        master_state=master_state,
    )
    scenario_metadata = pd.concat(
        [scenario_metadata, pd.DataFrame([
            {"field": "connectedness_scale", "value": connectedness_scale},
            {"field": "stochastic_return_scale", "value": stochastic_return_scale},
            {"field": "stochastic_depth_scale", "value": stochastic_depth_scale},
            {"field": "asset_innovation_distribution", "value": "seeded_student_t_df_6"},
            {"field": "depth_innovation_process", "value": "bounded_log_ar1_rho_0.85_sigma_0.02"},
            {"field": "periods_per_year", "value": periods_per_year},
            {"field": "enable_bilateral_network", "value": enable_bilateral_network},
            {"field": "record_detailed_events", "value": record_detailed_events},
            {"field": "external_market_depth_multiple", "value": external_market_depth_multiple},
            {"field": "repo_liquidation_discount", "value": repo_liquidation_discount},
            {"field": "settlement_convention", "value": "orders_then_price_then_cash_and_quantity_settlement"},
            {"field": "rollover_convention", "value": "seeded_maturity_specific_bernoulli"},
        ])],
        ignore_index=True,
    )

    simulation_summary = build_simulation_summary(
        system_history=system_history,
        agent_history=agent_history,
        asset_history=asset_history,
        trade_history=trade_history,
        default_history=default_history,
    )

    write_csv_chunked(agent_history, input_root / ABM_AGENT_STATE_HISTORY_FILE.name)
    write_csv_chunked(asset_history, input_root / ABM_ASSET_STATE_HISTORY_FILE.name)
    write_csv_chunked(system_history, input_root / ABM_SYSTEM_STATE_HISTORY_FILE.name)
    write_csv_chunked(trade_history, input_root / ABM_TRADE_HISTORY_FILE.name)
    write_csv_chunked(default_history, input_root / ABM_DEFAULT_HISTORY_FILE.name)
    write_csv_chunked(simulation_summary, input_root / ABM_SIMULATION_SUMMARY_FILE.name)
    write_csv_chunked(portfolio_overlap_network, input_root / ABM_PORTFOLIO_OVERLAP_SUMMARY_FILE.name)
    write_csv_chunked(scenario_metadata, input_root / ABM_SCENARIO_METADATA_FILE.name)

    print(f"Saved ABM agent history: {input_root / ABM_AGENT_STATE_HISTORY_FILE.name}")
    print(f"Saved ABM asset history: {input_root / ABM_ASSET_STATE_HISTORY_FILE.name}")
    print(f"Saved ABM system history: {input_root / ABM_SYSTEM_STATE_HISTORY_FILE.name}")
    print(f"Saved ABM trade history: {input_root / ABM_TRADE_HISTORY_FILE.name}")
    print(f"Saved ABM default history: {input_root / ABM_DEFAULT_HISTORY_FILE.name}")
    print(f"Saved ABM simulation summary: {input_root / ABM_SIMULATION_SUMMARY_FILE.name}")
    print(f"Saved ABM portfolio overlap summary: {input_root / ABM_PORTFOLIO_OVERLAP_SUMMARY_FILE.name}")
    print(f"Saved ABM bilateral exposure history: {input_root / ABM_BILATERAL_EXPOSURE_HISTORY_FILE.name}")
    print(f"Saved ABM scenario metadata: {input_root / ABM_SCENARIO_METADATA_FILE.name}")
    print("\nABM simulation summary:")
    print(simulation_summary)

    return (agent_history, asset_history, system_history, trade_history, default_history, simulation_summary,)

if __name__ == "__main__":
    build_balance_sheet_abm(
        input_root=DEFAULT_OUTPUT_ROOT,
        start_date=None,
        end_date=None,
        max_ticks=None,
        record_agent_frequency=1,
        scenario_name="baseline",
        scenario_type="baseline",
        random_seed=42,
    )
