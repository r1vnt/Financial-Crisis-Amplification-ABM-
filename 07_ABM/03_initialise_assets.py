from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib import import_module
from pathlib import Path
import gc

import numpy as np
import pandas as pd


try:
    core_fsi_inputs_module = import_module("03_funding_stress_index.01_get_FSI_core_inputs")
except ModuleNotFoundError:
    core_fsi_inputs_module = import_module("funding_stress_index.01_get_FSI_core_inputs")

DEFAULT_OUTPUT_ROOT = core_fsi_inputs_module.DEFAULT_OUTPUT_ROOT

ABM_MASTER_STATE_PANEL_FILE = DEFAULT_OUTPUT_ROOT / "40_abm_master_state_panel.csv"
ABM_ASSET_CLASS_LOOKUP_FILE = DEFAULT_OUTPUT_ROOT / "40_abm_asset_class_constraint_lookup.csv"
CONNECTEDNESS_MATRIX_LOOKUP_FILE = DEFAULT_OUTPUT_ROOT / "40_abm_connectedness_matrix_lookup.csv"
INITIAL_AGENT_BALANCE_SHEETS_FILE = DEFAULT_OUTPUT_ROOT / "42_initial_agent_balance_sheets.csv"
REDUCED_FORM_MECHANISMS_FILE = DEFAULT_OUTPUT_ROOT / "42_reduced_form_mechanisms.csv"

INITIAL_ASSET_MARKET_STATE_FILE = DEFAULT_OUTPUT_ROOT / "44_initial_asset_market_state.csv"
ASSET_PARAMETER_MANIFEST_FILE = DEFAULT_OUTPUT_ROOT / "45_asset_parameter_manifest.csv"
ASSET_INITIALISATION_SUMMARY_FILE = DEFAULT_OUTPUT_ROOT / "45_asset_initialisation_summary.csv"
ASSET_INITIALISATION_VALIDATION_FILE = DEFAULT_OUTPUT_ROOT / "45_asset_initialisation_validation.csv"

CONNECTEDNESS_WEIGHT_UNITS = "share_0_1"


BASE_TURNOVER_RATES = {
    "credit_sensitive_asset": 0.05,
    "financial_sector_equity_asset": 0.10,
    "real_estate_collateral_sensitive_asset": 0.02,
    "broad_risky_asset": 0.10,
    "safe_asset": 0.08,
    "liquidity_sensitive_etf_market_dislocation_asset": 0.15,
}


@dataclass(frozen=True)
class AssetSpecification:
    """Identifier mapping and liquidation ordering; economics come from file 40."""

    asset_id: str
    empirical_stress_category: str
    connectedness_node: str
    sale_priority_liquid_first: int
    sale_priority_loss_first: int
    sale_priority_margin_first: int
    sale_priority_collateral_first: int


ASSET_SPECIFICATIONS = [
    AssetSpecification("credit_sensitive_asset", "credit_spread_cds_stress", "credit_spread_cds_stress", 2, 3, 2, 2),
    AssetSpecification("financial_sector_equity_asset", "financial_sector_equity_stress", "financial_sector_equity_stress", 3, 1, 1, 4),
    AssetSpecification("real_estate_collateral_sensitive_asset", "collateral_sensitive_stress", "collateral_sensitive_stress", 5, 4, 3, 1),
    AssetSpecification("broad_risky_asset", "volatility_uncertainty", "volatility_uncertainty", 1, 2, 4, 3),
    AssetSpecification("safe_asset", "safe_asset_demand_flight_to_quality", "safe_asset_demand_flight_to_quality", 0, 5, 5, 5),
    AssetSpecification("liquidity_sensitive_etf_market_dislocation_asset", "market_liquidity_etf_dislocation", "market_liquidity_etf_dislocation", 4, 0, 0, 0),
]
CANONICAL_ASSET_IDS = [spec.asset_id for spec in ASSET_SPECIFICATIONS]


def read_csv_resilient(input_path: str | Path) -> pd.DataFrame:
    input_path = Path(input_path)
    gc.collect()
    try:
        return pd.read_csv(input_path, engine="pyarrow")
    except Exception:
        return pd.read_csv(input_path)


def write_csv_chunked(df: pd.DataFrame, output_path: str | Path, chunksize: int = 250) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, chunksize=chunksize)


def normalise_node(value: object) -> str:
    node = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    return node[3:] if node.startswith("dc_") else node


def load_required_csv(path: Path, name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required {name} not found: {path}")
    frame = read_csv_resilient(path)
    if frame.empty:
        raise ValueError(f"Required {name} is empty: {path}")
    print(f"Loaded {name}: {path}")
    return frame


def load_asset_initialisation_inputs(
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
    date_col: str = "Dates",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Load the validated ABM contracts used by asset initialisation."""

    root = Path(input_root).expanduser()
    master = load_required_csv(root / ABM_MASTER_STATE_PANEL_FILE.name, "ABM master state")
    asset_lookup = load_required_csv(root / ABM_ASSET_CLASS_LOOKUP_FILE.name, "validated asset lookup")
    agents = load_required_csv(root / INITIAL_AGENT_BALANCE_SHEETS_FILE.name, "initial agent balance sheets")
    mechanisms = load_required_csv(root / REDUCED_FORM_MECHANISMS_FILE.name, "reduced-form mechanisms")

    for name, frame, column in [
        ("master state", master, date_col),
        ("asset lookup", asset_lookup, date_col),
        ("agent balance sheets", agents, "initial_date"),
        ("reduced-form mechanisms", mechanisms, "initial_date"),
    ]:
        if column not in frame.columns:
            raise ValueError(f"{name} must contain {column!r}.")
        frame[column] = pd.to_datetime(frame[column], errors="coerce")
        if frame[column].isna().any():
            raise ValueError(f"{name} contains missing or invalid dates.")

    connectedness_path = root / CONNECTEDNESS_MATRIX_LOOKUP_FILE.name
    connectedness = None
    if connectedness_path.exists():
        connectedness = read_csv_resilient(connectedness_path)
        if not connectedness.empty:
            if date_col not in connectedness.columns:
                raise ValueError(f"Connectedness lookup must contain {date_col!r}.")
            connectedness[date_col] = pd.to_datetime(connectedness[date_col], errors="coerce")
            if connectedness[date_col].isna().any():
                raise ValueError("Connectedness lookup contains invalid dates.")
            print(f"Loaded connectedness lookup: {connectedness_path}")
        else:
            connectedness = None

    return master, asset_lookup, agents, mechanisms, connectedness


def get_synchronised_initial_inputs(
    master: pd.DataFrame,
    asset_lookup: pd.DataFrame,
    agents: pd.DataFrame,
    mechanisms: pd.DataFrame,
    connectedness: pd.DataFrame | None,
    date_col: str = "Dates",
) -> tuple[pd.Timestamp, pd.Series, pd.DataFrame, pd.DataFrame | None]:
    """Enforce one exact initial date across agents, master state and lookups."""

    agent_dates = pd.DatetimeIndex(agents["initial_date"].dropna().unique())
    if len(agent_dates) != 1:
        raise ValueError(f"Agent balance sheets must have one initial_date; found {len(agent_dates)}.")
    initial_date = pd.Timestamp(agent_dates[0])

    mechanism_dates = pd.DatetimeIndex(mechanisms["initial_date"].dropna().unique())
    if len(mechanism_dates) != 1 or pd.Timestamp(mechanism_dates[0]) != initial_date:
        raise ValueError("Reduced-form mechanism date does not match agent initial_date.")

    master_rows = master.loc[master[date_col].eq(initial_date)]
    if len(master_rows) != 1:
        raise ValueError(f"Master state must contain exactly one row on {initial_date.date()}.")
    initial_state = master_rows.iloc[0]

    lookup = asset_lookup.loc[asset_lookup[date_col].eq(initial_date)].copy()
    if lookup.empty:
        raise ValueError(f"No exact-date asset targets on {initial_date.date()}; future fallback is forbidden.")

    matrix_available_value = pd.to_numeric(
        initial_state.get("abm_connectedness_matrix_lookup_available", 0), errors="coerce"
    )
    matrix_available = int(matrix_available_value) if pd.notna(matrix_available_value) else 0
    exact_connectedness = None
    if connectedness is not None:
        exact_connectedness = connectedness.loc[connectedness[date_col].eq(initial_date)].copy()
        if exact_connectedness.empty:
            exact_connectedness = None
    if matrix_available and exact_connectedness is None:
        raise ValueError("Master state marks connectedness available but no exact-date matrix exists.")
    if not matrix_available:
        exact_connectedness = None

    return initial_date, initial_state, lookup, exact_connectedness


def infer_stress_signal(initial_state: pd.Series, category: str) -> float:
    value = pd.to_numeric(initial_state.get(f"S_{category}", np.nan), errors="coerce")
    return float(value) if pd.notna(value) and np.isfinite(value) else 0.0


def connectedness_diagnostics(matrix: pd.DataFrame | None, node: str) -> tuple[float, int]:
    """Sum exact-date incoming weights without treating them as probabilities."""

    if matrix is None or matrix.empty:
        return 0.0, 0
    required = {"receiver", "transmitter", "connectedness_weight"}
    if not required.issubset(matrix.columns):
        raise ValueError(f"Connectedness lookup missing: {sorted(required.difference(matrix.columns))}")
    receiver = matrix["receiver"].map(normalise_node)
    rows = matrix.loc[receiver.eq(normalise_node(node))]
    if rows.empty:
        return 0.0, 0
    weights = pd.to_numeric(rows["connectedness_weight"], errors="coerce")
    if weights.isna().any() or not np.isfinite(weights).all() or not weights.between(0, 1).all():
        raise ValueError("connectedness_weight must be finite and bounded in declared 0-1 share units.")
    return float(weights.sum()), 1


def build_initial_asset_market_state(
    master_state: pd.DataFrame,
    asset_lookup: pd.DataFrame,
    agents: pd.DataFrame,
    mechanisms: pd.DataFrame,
    connectedness_lookup: pd.DataFrame | None = None,
    date_col: str = "Dates",
) -> pd.DataFrame:
    initial_date, initial_state, lookup, matrix = get_synchronised_initial_inputs(
        master_state, asset_lookup, agents, mechanisms, connectedness_lookup, date_col
    )

    if set(lookup["asset_id"]) != set(CANONICAL_ASSET_IDS) or lookup["asset_id"].duplicated().any():
        raise ValueError("Exact-date asset lookup must contain each canonical asset_id exactly once.")
    lookup = lookup.set_index("asset_id")

    quantities = pd.Series({
        asset_id: pd.to_numeric(agents[f"quantity_{asset_id}"], errors="coerce").sum()
        for asset_id in CANONICAL_ASSET_IDS
    })
    total_quantity = float(quantities.sum())
    if not np.isfinite(quantities).all() or quantities.le(0).any() or total_quantity <= 0:
        raise ValueError("Agent holdings must give every asset a positive finite outstanding quantity.")
    liquidity_agents = agents.loc[
        agents["agent_group"].eq("liquidity_provider")
        & agents["is_active_trading_agent"].eq(1)
    ]
    fundamental = mechanisms.loc[
        mechanisms["agent_group"].eq("fundamental_investor")
        & mechanisms["mechanism_type"].eq("reduced_form_stabilising_demand_channel")
    ]
    if len(fundamental) != 1:
        raise ValueError("Exactly one fundamental-investor reduced-form mechanism row is required.")
    if "effective_capacity" not in fundamental.columns:
        raise ValueError("Fundamental-investor mechanism must contain effective_capacity.")

    rows = []
    for spec in ASSET_SPECIFICATIONS:
        source = lookup.loc[spec.asset_id]
        q_outstanding = float(quantities[spec.asset_id])
        baseline_turnover_rate = BASE_TURNOVER_RATES[spec.asset_id]
        relative_depth_index = float(source["base_market_depth"])
        depth_multiplier = float(source["asset_target_market_depth_multiplier"])
        base_quantity_depth = q_outstanding * baseline_turnover_rate * relative_depth_index
        depth = base_quantity_depth * depth_multiplier
        incoming_strength, connectedness_available = connectedness_diagnostics(matrix, spec.connectedness_node)

        price = float(source["base_price"])
        margin = float(source["asset_target_margin_requirement"])
        haircut = float(source["asset_target_collateral_haircut"])
        # depth varies over time; lambda remains the upstream base sensitivity
        # so liquidity is not counted in both numerator sensitivity and depth.
        price_impact = float(source["price_impact_sensitivity"])

        target_weight_col = f"target_weight_{spec.asset_id}"
        if target_weight_col not in liquidity_agents.columns:
            raise ValueError(f"Liquidity providers missing {target_weight_col}.")
        liquidity_capacity_value = float((
            pd.to_numeric(liquidity_agents["cash"], errors="coerce").fillna(0.0)
            * pd.to_numeric(
                liquidity_agents["price_impact_absorption_capacity"], errors="coerce"
            ).fillna(0.0)
            * pd.to_numeric(liquidity_agents[target_weight_col], errors="coerce").fillna(0.0)
        ).sum())

        mechanism_capacity_col = f"capacity_value_{spec.asset_id}"
        if mechanism_capacity_col not in fundamental.columns:
            raise ValueError(f"Fundamental-investor mechanism missing {mechanism_capacity_col}.")
        stabilising_capacity_value = float(pd.to_numeric(
            fundamental[mechanism_capacity_col], errors="coerce"
        ).iloc[0])

        rows.append({
            date_col: initial_date,
            "initial_tick": initial_state.get("abm_tick", initial_state.get("tick_id")),
            "asset_id": spec.asset_id,
            "asset_class": source["asset_class"],
            "asset_group": source.get("asset_group", np.nan),
            "empirical_stress_category": spec.empirical_stress_category,
            "connectedness_node": source.get("connectedness_node", spec.connectedness_node),
            "secondary_connectedness_node": source.get("secondary_connectedness_node", np.nan),
            "target_effective_date": source.get("target_effective_date", initial_date),
            "empirical_information_date": source.get("empirical_information_date", pd.NaT),
            "P_j_t": price,
            "Depth_j_t": depth,
            "m_j_t": margin,
            "h_j_t": haircut,
            "lambda_j_t": price_impact,
            "S_k_t": infer_stress_signal(initial_state, spec.empirical_stress_category),
            "incoming_connectedness_strength": incoming_strength,
            "connectedness_available_indicator": connectedness_available,
            "connectedness_weight_units": CONNECTEDNESS_WEIGHT_UNITS,
            "price": price,
            "initial_price": price,
            "base_price": price,
            "market_depth": depth,
            "initial_market_depth": depth,
            "base_market_depth": base_quantity_depth,
            "relative_depth_index_j": relative_depth_index,
            "baseline_turnover_rate_j": baseline_turnover_rate,
            "turnover_rate_calibration_status": "provisional_sensitivity_parameter",
            "market_depth_multiplier": depth_multiplier,
            "margin_requirement": margin,
            "base_margin_requirement": float(source["base_margin_requirement"]),
            "margin_requirement_multiplier": float(source["asset_target_margin_requirement_multiplier"]),
            "collateral_haircut": haircut,
            "base_collateral_haircut": float(source["base_collateral_haircut"]),
            "collateral_haircut_multiplier": float(source["asset_target_collateral_haircut_multiplier"]),
            "price_impact_parameter": price_impact,
            "base_price_impact_parameter": float(source["price_impact_sensitivity"]),
            "q_outstanding_j_t": q_outstanding,
            "liquidity_provider_capacity_value": liquidity_capacity_value,
            "liquidity_provider_capacity_quantity": liquidity_capacity_value / price,
            "liquidity_capacity_source": "active_liquidity_provider_agents",
            "stabilising_demand_capacity_value": stabilising_capacity_value,
            "stabilising_demand_capacity_quantity": stabilising_capacity_value / price,
            "stabilising_demand_source": "fundamental_investor_reduced_form_mechanism",
            **{key: value for key, value in asdict(spec).items() if key.startswith("sale_priority_")},
            "buy_order_quantity": 0.0,
            "sell_order_quantity": 0.0,
            "Q_sell_j_t": 0.0,
            "aggregate_order_imbalance": 0.0,
            "aggregate_forced_sales": 0.0,
            "default_liquidation_sales": 0.0,
            "Shock_j_t": 0.0,
            "Shock_spillover_j_t": 0.0,
            "total_asset_shock_j_t": 0.0,
            "price_return": 0.0,
            "price_impact_return": 0.0,
            "mark_to_market_loss": 0.0,
            "last_updated_tick": initial_state.get("abm_tick", initial_state.get("tick_id")),
        })
    return pd.DataFrame(rows)


def validate_initial_asset_market_state(
    assets: pd.DataFrame,
    agents: pd.DataFrame,
    mechanisms: pd.DataFrame,
    initial_date: pd.Timestamp,
    date_col: str = "Dates",
) -> pd.DataFrame:
    checks = []

    def add(check: str, passed: bool, value, message: str) -> None:
        checks.append({"check": check, "status": "pass" if passed else "fail", "value": value, "message": message})

    ids = set(assets["asset_id"])
    add("exactly_six_canonical_asset_ids", len(assets) == 6 and ids == set(CANONICAL_ASSET_IDS), len(assets), "All six canonical asset identifiers are present.")
    add("unique_asset_ids", not assets["asset_id"].duplicated().any(), int(assets["asset_id"].duplicated().sum()), "Asset identifiers are unique.")
    dates = pd.to_datetime(assets[date_col], errors="coerce")
    add("exact_initial_date_alignment", dates.notna().all() and dates.eq(initial_date).all(), str(initial_date.date()), "Every asset uses the agent initial date.")
    target_dates = pd.to_datetime(assets["target_effective_date"], errors="coerce")
    add("no_future_target_dates", target_dates.notna().all() and target_dates.le(initial_date).all(), str(target_dates.max()), "No future asset target is used.")

    for col in ["P_j_t", "Depth_j_t", "q_outstanding_j_t", "lambda_j_t"]:
        values = pd.to_numeric(assets[col], errors="coerce")
        add(f"positive_finite_{col}", values.notna().all() and np.isfinite(values).all() and values.gt(0).all(), float(values.min()), f"{col} is positive and finite.")
    for col in ["m_j_t", "h_j_t"]:
        values = pd.to_numeric(assets[col], errors="coerce")
        add(f"bounds_{col}", values.notna().all() and np.isfinite(values).all() and values.between(0, 1).all(), int((~values.between(0, 1)).sum()), f"{col} lies in [0, 1].")
    add(
        "price_impact_uses_base_sensitivity",
        np.allclose(assets["lambda_j_t"], assets["base_price_impact_parameter"]),
        float((assets["lambda_j_t"] - assets["base_price_impact_parameter"]).abs().max()),
        "Lambda is the upstream base sensitivity; all liquidity variation enters through depth.",
    )

    expected_quantities = pd.Series({
        asset_id: pd.to_numeric(agents[f"quantity_{asset_id}"], errors="coerce").sum()
        for asset_id in CANONICAL_ASSET_IDS
    })
    actual_quantities = assets.set_index("asset_id")["q_outstanding_j_t"].reindex(CANONICAL_ASSET_IDS)
    add("agent_quantities_equal_outstanding_supply", np.allclose(expected_quantities.reindex(CANONICAL_ASSET_IDS), actual_quantities, rtol=1e-10, atol=1e-10), float((expected_quantities.reindex(CANONICAL_ASSET_IDS) - actual_quantities).abs().max()), "Outstanding quantities equal summed agent holdings.")
    expected_depth = (
        assets["q_outstanding_j_t"]
        * assets["baseline_turnover_rate_j"]
        * assets["relative_depth_index_j"]
        * assets["market_depth_multiplier"]
    )
    add("quantity_depth_formula", np.allclose(assets["Depth_j_t"], expected_depth, rtol=1e-10, atol=1e-10), float((assets["Depth_j_t"] - expected_depth).abs().max()), "Depth equals outstanding quantity times provisional turnover, relative depth and the target multiplier.")
    expected_turnover = assets["asset_id"].map(BASE_TURNOVER_RATES)
    add("provisional_turnover_calibration", np.allclose(assets["baseline_turnover_rate_j"], expected_turnover), float((assets["baseline_turnover_rate_j"] - expected_turnover).abs().max()), "Turnover rates match the declared provisional sensitivity calibration.")
    add("connectedness_units_declared", assets["connectedness_weight_units"].eq(CONNECTEDNESS_WEIGHT_UNITS).all(), CONNECTEDNESS_WEIGHT_UNITS, "Connectedness uses explicit 0-1 share units.")
    add("liquidity_capacity_source", assets["liquidity_capacity_source"].eq("active_liquidity_provider_agents").all(), True, "Liquidity absorption comes only from active liquidity providers.")
    add("stabilising_demand_source", assets["stabilising_demand_source"].eq("fundamental_investor_reduced_form_mechanism").all(), True, "Stabilising demand comes only from the fundamental-investor mechanism.")
    liquidity_agents = agents.loc[
        agents["agent_group"].eq("liquidity_provider")
        & agents["is_active_trading_agent"].eq(1)
    ]
    expected_liquidity_values = pd.Series({
        asset_id: (
            pd.to_numeric(liquidity_agents["cash"], errors="coerce").fillna(0.0)
            * pd.to_numeric(liquidity_agents["price_impact_absorption_capacity"], errors="coerce").fillna(0.0)
            * pd.to_numeric(liquidity_agents[f"target_weight_{asset_id}"], errors="coerce").fillna(0.0)
        ).sum()
        for asset_id in CANONICAL_ASSET_IDS
    })
    actual_liquidity_values = assets.set_index("asset_id")["liquidity_provider_capacity_value"].reindex(CANONICAL_ASSET_IDS)
    add("liquidity_capacity_reconciles", np.allclose(actual_liquidity_values, expected_liquidity_values), float((actual_liquidity_values - expected_liquidity_values).abs().max()), "Asset capacities reconcile to liquidity-provider target weights.")
    fundamental = mechanisms.loc[
        mechanisms["agent_group"].eq("fundamental_investor")
        & mechanisms["mechanism_type"].eq("reduced_form_stabilising_demand_channel")
    ]
    expected_stabilising_values = pd.Series({
        asset_id: pd.to_numeric(fundamental[f"capacity_value_{asset_id}"], errors="coerce").iloc[0]
        for asset_id in CANONICAL_ASSET_IDS
    })
    actual_stabilising_values = assets.set_index("asset_id")["stabilising_demand_capacity_value"].reindex(CANONICAL_ASSET_IDS)
    add("stabilising_capacity_reconciles", len(fundamental) == 1 and np.allclose(actual_stabilising_values, expected_stabilising_values), float((actual_stabilising_values - expected_stabilising_values).abs().max()), "Asset demand capacity reconciles by asset to the fundamental-investor mechanism.")
    fundamental_effective_capacity = float(
        pd.to_numeric(fundamental["effective_capacity"], errors="coerce").iloc[0]
    )
    allocated_fundamental_capacity = sum(
        float(pd.to_numeric(
            fundamental[f"capacity_value_{asset_id}"], errors="coerce"
        ).iloc[0])
        for asset_id in CANONICAL_ASSET_IDS
    )
    add(
        "fundamental_capacity_fully_allocated",
        np.isclose(
            allocated_fundamental_capacity,
            fundamental_effective_capacity,
            rtol=1e-10,
            atol=1e-10,
        ),
        allocated_fundamental_capacity - fundamental_effective_capacity,
        "Per-asset stabilising capacities sum to effective fundamental-investor capacity.",
    )

    for prefix in ["liquidity_provider_capacity", "stabilising_demand_capacity"]:
        expected_quantity = assets[f"{prefix}_value"] / assets["price"]
        add(f"{prefix}_units_reconcile", np.allclose(assets[f"{prefix}_quantity"], expected_quantity), float((assets[f"{prefix}_quantity"] - expected_quantity).abs().max()), f"{prefix} quantity equals value divided by price.")

    numeric = assets.select_dtypes(include=[np.number]).copy()
    numeric = numeric.drop(columns=["empirical_information_date"], errors="ignore")
    add(
        "all_numeric_values_finite",
        numeric.empty or (not numeric.isna().any().any() and np.isfinite(numeric.to_numpy()).all()),
        int(numeric.isna().sum().sum()),
        "All numeric asset-state values are finite.",
    )
    return pd.DataFrame(checks)


def build_asset_parameter_manifest(assets: pd.DataFrame) -> pd.DataFrame:
    descriptions = {
        "Depth_j_t": "Quantity depth: agent-held supply times provisional turnover, upstream relative depth and the target depth multiplier.",
        "q_outstanding_j_t": "Total quantity held by initialised agents for this canonical asset.",
        "incoming_connectedness_strength": "Sum of exact-date incoming stress-category connectedness weights; not a probability.",
        "connectedness_available_indicator": "One only when the exact-date lagged stress-category matrix is available.",
        "liquidity_provider_capacity_value": "Monetary absorption capacity allocated using active liquidity-provider target weights.",
        "liquidity_provider_capacity_quantity": "Liquidity-provider capacity value divided by the initial asset price.",
        "stabilising_demand_capacity_value": "Monetary demand capacity allocated by the fundamental-investor mechanism.",
        "stabilising_demand_capacity_quantity": "Fundamental demand capacity value divided by the initial asset price.",
        "baseline_turnover_rate_j": "Provisional per-tick turnover calibration for sensitivity analysis; not an empirical estimate.",
        "relative_depth_index_j": "Upstream relative market-depth index from the validated asset lookup.",
    }
    return pd.DataFrame([
        {
            "column": col,
            "role": "identifier" if col in {"asset_id", "asset_class", "asset_group"} else "asset_state_or_parameter",
            "missing_share": assets[col].isna().mean(),
            "description": descriptions.get(col, "Asset initialisation state or runtime field."),
        }
        for col in assets.columns
    ])


def build_asset_initialisation_summary(assets: pd.DataFrame, date_col: str = "Dates") -> pd.DataFrame:
    return pd.DataFrame([
        {"metric": "assets", "value": len(assets), "description": "Canonical assets initialised."},
        {"metric": "initial_date", "value": assets[date_col].iloc[0], "description": "Date shared with initial agent balance sheets."},
        {"metric": "outstanding_quantity", "value": assets["q_outstanding_j_t"].sum(), "description": "Total agent-held asset quantity."},
        {"metric": "market_depth", "value": assets["Depth_j_t"].sum(), "description": "Total initial quantity depth."},
        {"metric": "connected_assets", "value": assets["connectedness_available_indicator"].sum(), "description": "Assets with an exact-date connectedness matrix."},
        {"metric": "liquidity_provider_capacity_value", "value": assets["liquidity_provider_capacity_value"].sum(), "description": "Monetary capacity sourced from active liquidity providers."},
        {"metric": "liquidity_provider_capacity_quantity", "value": assets["liquidity_provider_capacity_quantity"].sum(), "description": "Quantity capacity of active liquidity providers."},
        {"metric": "stabilising_demand_capacity_value", "value": assets["stabilising_demand_capacity_value"].sum(), "description": "Monetary capacity sourced from the fundamental-investor mechanism."},
        {"metric": "stabilising_demand_capacity_quantity", "value": assets["stabilising_demand_capacity_quantity"].sum(), "description": "Quantity capacity of the fundamental-investor mechanism."},
    ])


def initialise_assets(input_root: str | Path = DEFAULT_OUTPUT_ROOT,date_col: str = "Dates",) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    root = Path(input_root).expanduser()
    master, lookup, agents, mechanisms, connectedness = load_asset_initialisation_inputs(root, date_col)
    initial_date = pd.Timestamp(pd.DatetimeIndex(agents["initial_date"].unique())[0])
    assets = build_initial_asset_market_state(master, lookup, agents, mechanisms, connectedness, date_col)
    validation = validate_initial_asset_market_state(assets, agents, mechanisms, initial_date, date_col)
    failures = validation.loc[validation["status"].eq("fail")]
    if not failures.empty:
        raise ValueError("Asset initialisation validation failed:\n" + failures[["check", "message"]].to_string(index=False))

    manifest = build_asset_parameter_manifest(assets)
    summary = build_asset_initialisation_summary(assets, date_col)
    write_csv_chunked(assets, root / INITIAL_ASSET_MARKET_STATE_FILE.name)
    write_csv_chunked(manifest, root / ASSET_PARAMETER_MANIFEST_FILE.name)
    write_csv_chunked(summary, root / ASSET_INITIALISATION_SUMMARY_FILE.name)
    write_csv_chunked(validation, root / ASSET_INITIALISATION_VALIDATION_FILE.name)

    print(f"Saved initial asset market state: {root / INITIAL_ASSET_MARKET_STATE_FILE.name}")
    print(f"Saved asset parameter manifest: {root / ASSET_PARAMETER_MANIFEST_FILE.name}")
    print(f"Saved asset initialisation summary: {root / ASSET_INITIALISATION_SUMMARY_FILE.name}")
    print(f"Saved asset initialisation validation: {root / ASSET_INITIALISATION_VALIDATION_FILE.name}")
    print("\nAsset initialisation validation:")
    print(validation["status"].value_counts())
    return assets, manifest, summary


if __name__ == "__main__":
    initialise_assets(input_root=DEFAULT_OUTPUT_ROOT)
