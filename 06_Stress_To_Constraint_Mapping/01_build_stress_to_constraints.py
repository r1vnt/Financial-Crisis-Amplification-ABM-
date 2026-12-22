from pathlib import Path
from importlib import import_module
import gc

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from importlib import import_module
from pathlib import Path
import types

core_fsi_inputs_module = import_module("03_funding_stress_index.01_get_FSI_core_inputs")
DEFAULT_OUTPUT_ROOT = core_fsi_inputs_module.DEFAULT_OUTPUT_ROOT
PROJECT_DIR = core_fsi_inputs_module.PROJECT_DIR

# file output targets
REGIME_OUTPUT_FILE = DEFAULT_OUTPUT_ROOT / "19_regime_detection_outputs.csv"
CATEGORY_SUBINDICES_FILE = DEFAULT_OUTPUT_ROOT / "09_funding_stress_category_subindices.csv"
CONNECTEDNESS_INPUT_PANEL_FILE = DEFAULT_OUTPUT_ROOT / "25_connectedness_input_panel.csv"
TOTAL_CONNECTEDNESS_FILE = DEFAULT_OUTPUT_ROOT / "26_total_connectedness_index.csv"
ABM_NODE_RISK_WEIGHTS_FILE = DEFAULT_OUTPUT_ROOT / "33_connectedness_abm_node_risk_weights.csv"
ABM_PAIRWISE_RISK_LIMITS_FILE = DEFAULT_OUTPUT_ROOT / "34_connectedness_abm_pairwise_risk_limits.csv"

STRESS_CONSTRAINT_PANEL_FILE = DEFAULT_OUTPUT_ROOT / "35_stress_constraint_panel.csv"
AGENT_CLASS_CONSTRAINT_PANEL_FILE = DEFAULT_OUTPUT_ROOT / "36_agent_class_constraint_panel.csv"
ASSET_CLASS_CONSTRAINT_PANEL_FILE = DEFAULT_OUTPUT_ROOT / "37_asset_class_constraint_panel.csv"
COUNTERPARTY_CONSTRAINT_PANEL_FILE = DEFAULT_OUTPUT_ROOT / "38_counterparty_constraint_panel.csv"
CONSTRAINT_MAPPING_SUMMARY_FILE = DEFAULT_OUTPUT_ROOT / "39_constraint_mapping_summary.csv"

STRESS_CONSTRAINT_GRAPH_FILE = PROJECT_DIR / "02_figures" / "24_stress_constraint_multipliers.png"
AGENT_CLASS_CONSTRAINT_GRAPH_FILE = PROJECT_DIR / "02_figures" / "25_agent_class_constraints.png"
COUNTERPARTY_CONSTRAINT_GRAPH_FILE = PROJECT_DIR / "02_figures" / "26_counterparty_constraints.png"

REGIME_SEVERITY_MAP: dict[str, float] = {
    "normal": 0.00, 
    "stressed": 0.45, 
    "crisis": 1.00, 
    "recovery": 0.55,
}

# timing convention:
#   observe markets during tick t
#   -> estimate the empirical state at the end of t
#   -> set constraint targets effective on tick t+1.
# the mapping therefore lags every empirical conditioning variable by one
# ordered abm tick. dates and tick identifiers themselves are not shifted.
EMPIRICAL_CONDITIONING_COLUMNS: frozenset[str] = frozenset({
    "FundSI_std",
    "threshold_regime",
    "threshold_crisis_indicator",
    "threshold_recovery_indicator",
    "threshold_crisis_probability",
    "threshold_crisis_score",
    "hmm_regime",
    "hmm_crisis_indicator",
    "hmm_crisis_probability",
    "hmm_available_indicator",
    "abm_warmup_indicator",
    "connectedness_valid_indicator",
    "any_abm_shock_indicator",
    "total_connectedness_index",
    "tci_velocity_3d",
    "tci_velocity_5d",
    "tci_velocity_score_3d",
    "tci_velocity_score_5d",
    "tci_velocity_trigger_3d",
    "tci_velocity_trigger_5d",
    "tci_level_trigger",
    "systemic_contagion_trigger",
    "contagion_velocity",
})

# continuous empirical states may contain isolated data gaps. carry the last
# observation for at most five ordered abm ticks (roughly one trading week).
# shock flags are never carried because they represent dated events.
CONTINUOUS_FILL_LIMIT_TICKS: int = 5

ACTIVE_AGENT_CLASSES: list[dict[str, str | float]] = [
    {
        "agent_class": "Commercial Bank",
        "agent_group": "leveraged_financial_institution",
        "mechanism_type": "active_balance_sheet_agent",
        "funding_sensitivity": 1.10,
        "haircut_sensitivity": 1.05,
        "leverage_sensitivity": 1.10,
        "margin_sensitivity": 0.95,
        "cash_buffer_sensitivity": 1.05,
    },
    {
        "agent_class": "Shadow Bank",
        "agent_group": "leveraged_financial_institution",
        "mechanism_type": "active_balance_sheet_agent",
        "funding_sensitivity": 1.25,
        "haircut_sensitivity": 1.20,
        "leverage_sensitivity": 1.25,
        "margin_sensitivity": 1.10,
        "cash_buffer_sensitivity": 1.15,
    },
    {
        "agent_class": "Broker-Dealer",
        "agent_group": "leveraged_financial_institution",
        "mechanism_type": "active_balance_sheet_agent",
        "funding_sensitivity": 1.20,
        "haircut_sensitivity": 1.15,
        "leverage_sensitivity": 1.20,
        "margin_sensitivity": 1.15,
        "cash_buffer_sensitivity": 1.10,
    },
    {
        "agent_class": "Insurer",
        "agent_group": "leveraged_financial_institution",
        "mechanism_type": "active_balance_sheet_agent",
        "funding_sensitivity": 0.70,
        "haircut_sensitivity": 0.70,
        "leverage_sensitivity": 0.70,
        "margin_sensitivity": 0.75,
        "cash_buffer_sensitivity": 0.80,
    },
    {
        "agent_class": "Investment Fund",
        "agent_group": "investment_fund",
        "mechanism_type": "active_portfolio_agent",
        "funding_sensitivity": 0.90,
        "haircut_sensitivity": 0.85,
        "leverage_sensitivity": 0.80,
        "margin_sensitivity": 1.20,
        "cash_buffer_sensitivity": 1.20,
    },
    {
        "agent_class": "Liquidity Provider",
        "agent_group": "liquidity_provider",
        "mechanism_type": "active_market_absorption_agent",
        "funding_sensitivity": 0.85,
        "haircut_sensitivity": 0.75,
        "leverage_sensitivity": 0.75,
        "margin_sensitivity": 0.85,
        "cash_buffer_sensitivity": 1.00,
    },
]

REDUCED_FORM_AGENT_CLASSES: list[dict[str, str | float]] = [
    {
        "agent_class": "Funding Provider",
        "agent_group": "funding_provider",
        "mechanism_type": "reduced_form_funding_channel",
        "funding_sensitivity": 1.20,
        "haircut_sensitivity": 1.15,
        "leverage_sensitivity": 1.00,
        "margin_sensitivity": 1.00,
        "cash_buffer_sensitivity": 1.00,
    },
    {
        "agent_class": "Policy Authority",
        "agent_group": "policy_authority",
        "mechanism_type": "reduced_form_counterfactual_channel",
        "funding_sensitivity": 0.00,
        "haircut_sensitivity": 0.00,
        "leverage_sensitivity": 0.00,
        "margin_sensitivity": 0.00,
        "cash_buffer_sensitivity": 0.00,
    },
    {
        "agent_class": "Fundamental Investor",
        "agent_group": "fundamental_investor",
        "mechanism_type": "reduced_form_stabilising_demand_channel",
        "funding_sensitivity": 0.40,
        "haircut_sensitivity": 0.35,
        "leverage_sensitivity": 0.35,
        "margin_sensitivity": 0.40,
        "cash_buffer_sensitivity": 0.70,
    },
]

IMPLEMENTED_AGENT_CLASSES = ACTIVE_AGENT_CLASSES + REDUCED_FORM_AGENT_CLASSES

ABM_ASSET_CLASS_SPECS: list[dict[str, str | float | int]] = [
    {
        "asset_id": "credit_sensitive_asset",
        "asset_class": "Credit-Sensitive Asset",
        "asset_group": "credit_sensitive",
        "empirical_sub_index_column": "S_credit_spread_cds_stress",
        "connectedness_node": "credit_spread_cds_stress",
        "base_price": 100.0,
        "base_market_depth": 1.00,
        "base_margin_requirement": 0.08,
        "base_collateral_haircut": 0.10,
        "market_depth_sensitivity": 0.90,
        "haircut_sensitivity": 0.90,
        "margin_sensitivity": 0.95,
        "price_impact_sensitivity": 1.00,
        "stabilising_demand_eligibility": 1,
    },
    {
        "asset_id": "financial_sector_equity_asset",
        "asset_class": "Financial-Sector Equity Asset",
        "asset_group": "financial_sector_equity",
        "empirical_sub_index_column": "S_financial_sector_equity_stress",
        "connectedness_node": "financial_sector_equity_stress",
        "base_price": 100.0,
        "base_market_depth": 0.85,
        "base_margin_requirement": 0.12,
        "base_collateral_haircut": 0.20,
        "market_depth_sensitivity": 1.10,
        "haircut_sensitivity": 0.80,
        "margin_sensitivity": 1.05,
        "price_impact_sensitivity": 1.20,
        "stabilising_demand_eligibility": 0,
    },
    {
        "asset_id": "real_estate_collateral_sensitive_asset",
        "asset_class": "Real Estate / Collateral-Sensitive Asset",
        "asset_group": "collateral_sensitive",
        "empirical_sub_index_column": "S_collateral_sensitive_stress",
        "connectedness_node": "collateral_sensitive_stress",
        "base_price": 100.0,
        "base_market_depth": 0.75,
        "base_margin_requirement": 0.10,
        "base_collateral_haircut": 0.18,
        "market_depth_sensitivity": 1.20,
        "haircut_sensitivity": 1.20,
        "margin_sensitivity": 1.10,
        "price_impact_sensitivity": 1.25,
        "stabilising_demand_eligibility": 0,
    },
    {
        "asset_id": "broad_risky_asset",
        "asset_class": "Broad Risky Asset",
        "asset_group": "broad_risky",
        "empirical_sub_index_column": "S_volatility_uncertainty",
        "connectedness_node": "volatility_uncertainty",
        "base_price": 100.0,
        "base_market_depth": 1.10,
        "base_margin_requirement": 0.10,
        "base_collateral_haircut": 0.15,
        "market_depth_sensitivity": 1.00,
        "haircut_sensitivity": 0.85,
        "margin_sensitivity": 1.00,
        "price_impact_sensitivity": 1.05,
        "stabilising_demand_eligibility": 1,
    },
    {
        "asset_id": "safe_asset",
        "asset_class": "Safe Asset",
        "asset_group": "safe_asset",
        "empirical_sub_index_column": "S_safe_asset_demand_flight_to_quality",
        "connectedness_node": "safe_asset_demand_flight_to_quality",
        "base_price": 100.0,
        "base_market_depth": 1.50,
        "base_margin_requirement": 0.03,
        "base_collateral_haircut": 0.03,
        "market_depth_sensitivity": 0.45,
        "haircut_sensitivity": 0.35,
        "margin_sensitivity": 0.40,
        "price_impact_sensitivity": 0.45,
        "stabilising_demand_eligibility": 1,
    },
    {
        "asset_id": "liquidity_sensitive_etf_market_dislocation_asset",
        "asset_class": "Liquidity-Sensitive ETF / Market-Dislocation Asset",
        "asset_group": "liquidity_sensitive_etf",
        "empirical_sub_index_column": "S_market_liquidity_etf_dislocation",
        "connectedness_node": "market_liquidity_etf_dislocation",
        "base_price": 100.0,
        "base_market_depth": 0.65,
        "base_margin_requirement": 0.12,
        "base_collateral_haircut": 0.22,
        "market_depth_sensitivity": 1.35,
        "haircut_sensitivity": 1.05,
        "margin_sensitivity": 1.20,
        "price_impact_sensitivity": 1.40,
        "stabilising_demand_eligibility": 0,
    },
]


import pyarrow

def write_csv_chunked(df: pd.DataFrame, output_path: str | Path, chunksize: int = 250) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_path = output_path.with_suffix(".parquet")
    df.to_parquet(parquet_path, engine="pyarrow", index=False)

import pyarrow.parquet as pq

def load_csv_if_exists(path: str | Path, date_col: str = "Dates") -> pd.DataFrame | None:
    path = Path(path)
    
    parquet_path = path.with_suffix(".parquet")
    target_path = parquet_path if parquet_path.exists() else path
    
    if not target_path.exists():
        print(f"Optional input not found: {path}")
        return None
    if target_path.suffix == ".parquet":
        df = pq.read_table(target_path).to_pandas()
    else:
        df = pd.read_csv(target_path)

    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col]).sort_values(date_col).copy(deep=False)

    print(f"Loaded input: {target_path}")
    return df

from joblib import Parallel, delayed

def load_constraint_inputs(input_root: str | Path = DEFAULT_OUTPUT_ROOT, date_col: str = "Dates") -> dict[str, pd.DataFrame]:
    input_root = Path(input_root).expanduser()

    file_keys = {
        "regime_outputs": REGIME_OUTPUT_FILE.name,
        "category_subindices": CATEGORY_SUBINDICES_FILE.name,
        "connectedness_input_panel": CONNECTEDNESS_INPUT_PANEL_FILE.name,
        "total_connectedness": TOTAL_CONNECTEDNESS_FILE.name,
        "node_risk_weights": ABM_NODE_RISK_WEIGHTS_FILE.name,
        "pairwise_risk_limits": ABM_PAIRWISE_RISK_LIMITS_FILE.name,
    }

    # load all inputs concurrently using parallel threads
    loaded_results = Parallel(n_jobs=min(len(file_keys), 6))(
        delayed(load_csv_if_exists)(input_root / filename, date_col)
        for filename in file_keys.values()
    )

    inputs = dict(zip(file_keys.keys(), loaded_results))

    missing = [filename for key, filename in file_keys.items() if inputs[key] is None]
    if missing:
        raise FileNotFoundError(
            "Final constraint mapping requires the complete empirical specification. "
            f"Missing: {', '.join(missing)}. Run regimes and connectedness first."
        )

    connectedness_panel = inputs["connectedness_input_panel"]
    if "connectedness_valid_indicator" not in connectedness_panel.columns:
        raise ValueError(
            f"{CONNECTEDNESS_INPUT_PANEL_FILE.name} must contain connectedness_valid_indicator "
            "so warm-up observations can be neutralised explicitly."
        )

    return inputs

import numpy as np

def clip_numeric(values: pd.Series, lower: float, upper: float) -> pd.Series:
    arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    return pd.Series(np.clip(arr, lower, upper), index=values.index)


import numpy as np

def get_numeric_signal(
    state_panel: pd.DataFrame,
    column: str,
    lower: float = 0.0,
    upper: float = 1.0,
    default: float = 0.0,
) -> pd.Series:
    if column in state_panel.columns:
        arr = (
            pd.to_numeric(state_panel[column], errors="coerce")
            .to_numpy(dtype=float, copy=True)
        )

        np.nan_to_num(
            arr,
            copy=False,
            nan=default,
            posinf=upper,
            neginf=lower,
        )

        np.clip(arr, lower, upper, out=arr)

        return pd.Series(
            arr,
            index=state_panel.index,
            name=column,
            dtype=float,
        )

    return pd.Series(
        default,
        index=state_panel.index,
        name=column,
        dtype=float,
    )


import numpy as np

def get_continuous_signal(
    state_panel: pd.DataFrame,
    column: str,
    lower: float,
    upper: float,
    default: float = 0.0,
    fill_limit: int = CONTINUOUS_FILL_LIMIT_TICKS,
) -> pd.Series:

    if column not in state_panel.columns:
        return pd.Series(default, index=state_panel.index, dtype=float)

    # convert directly to a numpy array via clip_numeric logic
    arr = clip_numeric(state_panel[column], lower, upper).to_numpy(dtype=float)
    
    # fast path: use pandas optimized ffill on the pre-clipped array series
    series = pd.Series(arr, index=state_panel.index, copy=False)
    return series.ffill(limit=fill_limit).fillna(default)

import numpy as np

def lag_empirical_conditioning_one_tick(
    state_panel: pd.DataFrame,
    date_col: str = "Dates",
) -> pd.DataFrame:
    """Make end-of-t empirical information effective only on ABM tick t+1."""

    output = state_panel.sort_values(date_col).reset_index(drop=True).copy(deep=False)
    
    output["target_effective_date"] = output[date_col]
    output["empirical_information_date"] = output[date_col].shift(1)
    output["empirical_information_lag_ticks"] = 1

    conditioning_columns = [
        col for col in output.columns
        if col in EMPIRICAL_CONDITIONING_COLUMNS
        or col.startswith("S_")
        or col.startswith("SHOCK_")
    ]

    if conditioning_columns:
        # shift all conditioning columns simultaneously via fast numpy operations
        shifted_arr = output[conditioning_columns].to_numpy(dtype=object)
        shifted_arr[1:] = shifted_arr[:-1]
        shifted_arr[0] = np.nan
        output[conditioning_columns] = shifted_arr

    # neutral state for the first tick
    numeric_neutral_columns = [
        col for col in conditioning_columns
        if col not in {"threshold_regime", "hmm_regime"}
    ]
    
    if numeric_neutral_columns:
        output.loc[0, numeric_neutral_columns] = 0.0
    if "threshold_regime" in output.columns:
        output.loc[0, "threshold_regime"] = "normal"
    if "hmm_regime" in output.columns:
        output.loc[0, "hmm_regime"] = "unavailable"

    return output

import numpy as np

def shift_long_form_effective_dates_one_tick(
    frame: pd.DataFrame | None,
    target_dates: pd.Series,
    date_col: str = "Dates",
) -> pd.DataFrame | None:
    """Move long-form end-of-t connectedness rows to their t+1 effective date."""

    if frame is None or frame.empty:
        return frame

    # extract unique sorted target dates as a numpy datetime64 array for fast binary search
    ordered_dates = pd.to_datetime(target_dates, errors="coerce").dropna().drop_duplicates().sort_values().to_numpy()
    if len(ordered_dates) < 2:
        return None

    output = frame.copy(deep=False)
    info_dates = pd.to_datetime(output[date_col], errors="coerce").to_numpy()
    output["empirical_information_date"] = info_dates

    # find the insertion index of each info_date in the ordered_dates array
    indices = np.searchsorted(ordered_dates, info_dates, side="right")
    
    # map valid next dates using vectorized array indexing (-1 for out of bounds)
    valid_mask = (indices > 0) & (indices < len(ordered_dates)) & (ordered_dates[indices - 1] == info_dates)
    
    shifted_dates = np.full(len(output), np.datetime64("NaT"), dtype="datetime64[ns]")
    if np.any(valid_mask):
        shifted_dates[valid_mask] = ordered_dates[indices[valid_mask]]

    output[date_col] = shifted_dates
    output["target_effective_date"] = shifted_dates
    output["empirical_information_lag_ticks"] = 1
    
    return output.loc[output[date_col].notna()].copy(deep=False)

from functools import reduce

def build_base_constraint_state_panel(
    regime_outputs: pd.DataFrame, 
    category_subindices: pd.DataFrame | None = None, 
    connectedness_input_panel: pd.DataFrame | None = None, 
    total_connectedness: pd.DataFrame | None = None, 
    date_col: str = "Dates",
) -> pd.DataFrame:
    
    state_panel = regime_outputs.copy(deep=False)
    state_panel[date_col] = pd.to_datetime(state_panel[date_col], errors="coerce")
    state_panel = state_panel.dropna(subset=[date_col]).sort_values(date_col).copy(deep=False)

    frames_to_merge = []

    if category_subindices is not None:
        category_cols = [col for col in category_subindices.columns if col.startswith("S_")]
        if category_cols:
            frames_to_merge.append(category_subindices[[date_col] + category_cols])

    if connectedness_input_panel is not None:
        base_cols = [
            date_col, "tick_id", "is_synthetic_tick", 
            "calendar_days_since_previous_tick", "abm_warmup_indicator", 
            "connectedness_valid_indicator", "any_abm_shock_indicator"
        ]
        shock_cols = [col for col in connectedness_input_panel.columns if col.startswith("SHOCK_")]
        keep_cols = [col for col in base_cols + shock_cols if col in connectedness_input_panel.columns]
        frames_to_merge.append(connectedness_input_panel[keep_cols])

    if total_connectedness is not None:
        conn_cols = [
            date_col,
            "total_connectedness_index",
            "tci_velocity_3d",
            "tci_velocity_5d",
            "tci_velocity_score_3d",
            "tci_velocity_score_5d",
            "tci_velocity_trigger_3d",
            "tci_velocity_trigger_5d",
            "tci_level_trigger",
            "systemic_contagion_trigger",
            "contagion_velocity",
        ]
        keep_cols = [col for col in conn_cols if col in total_connectedness.columns]
        frames_to_merge.append(total_connectedness[keep_cols])

    # merge all valid frames efficiently in sequence
    if frames_to_merge:
        state_panel = reduce(
            lambda left, right: left.merge(right, on=date_col, how="left", copy=False), 
            frames_to_merge, 
            state_panel
        )

    output = lag_empirical_conditioning_one_tick(state_panel, date_col=date_col)

    if "connectedness_valid_indicator" in output.columns:
        tci_available = (
            pd.to_numeric(output["total_connectedness_index"], errors="coerce").notna()
            if "total_connectedness_index" in output.columns
            else pd.Series(False, index=output.index)
        )
        output["connectedness_valid_indicator"] = (
            pd.to_numeric(output["connectedness_valid_indicator"], errors="coerce")
            .fillna(0)
            .eq(1)
            & tci_available
        ).astype(int)

    return output

def compute_regime_severity(state_panel: pd.DataFrame) -> pd.Series:
    if "threshold_regime" not in state_panel.columns:
        return pd.Series(0.0, index=state_panel.index, dtype=float)
    regimes = state_panel["threshold_regime"]
    if not isinstance(regimes.dtype, pd.CategoricalDtype):
        regimes = regimes.astype("category")
        
    return regimes.map(REGIME_SEVERITY_MAP).fillna(0.0).astype(float)


def compute_stress_intensity_score(state_panel: pd.DataFrame) -> pd.Series:
    if "FundSI_std" in state_panel.columns:
        fundsi_arr = get_continuous_signal(state_panel, "FundSI_std", 0, 4).to_numpy(dtype=float) / 4.0
    else:
        fundsi_arr = np.zeros(len(state_panel), dtype=float)

    prob_arr = get_public_crisis_probability(state_panel).to_numpy(dtype=float)
    
    # combined single-pass vectorized calculation via numpy
    combined = 0.55 * fundsi_arr + 0.45 * prob_arr
    np.clip(combined, 0.0, 1.0, out=combined)
    
    return pd.Series(combined, index=state_panel.index, copy=False)


import numpy as np

def compute_connectedness_amplifier(state_panel: pd.DataFrame) -> pd.Series:
    n = len(state_panel)
    
    # extract and process tci
    if "total_connectedness_index" in state_panel.columns:
        tci_raw = pd.to_numeric(state_panel["total_connectedness_index"], errors="coerce")
        tci_arr = tci_raw.to_numpy(dtype=float) / 100.0
        np.clip(tci_arr, 0.0, 1.0, out=tci_arr)
        tci_valid_mask = ~np.isnan(tci_raw.to_numpy(dtype=float))
    else:
        tci_arr = np.zeros(n, dtype=float)
        tci_valid_mask = np.zeros(n, dtype=bool)

    # extract and process velocity
    if "tci_velocity_score_5d" in state_panel.columns:
        velocity_arr = get_continuous_signal(state_panel, "tci_velocity_score_5d", 0, 2).to_numpy(dtype=float) / 2.0
    else:
        velocity_arr = np.zeros(n, dtype=float)

    # combined amplifier calculation
    amplifier_arr = 1.0 + 0.55 * tci_arr + 0.25 * velocity_arr
    np.clip(amplifier_arr, 1.0, 1.8, out=amplifier_arr)

    # validity mask check
    if "connectedness_valid_indicator" in state_panel.columns:
        valid_ind = get_numeric_signal(state_panel, "connectedness_valid_indicator").to_numpy(dtype=float) == 1.0
    else:
        valid_ind = np.zeros(n, dtype=bool)

    final_mask = valid_ind & tci_valid_mask
    
    # where mask is false, fallback to 1.0
    amplifier_arr[~final_mask] = 1.0

    return pd.Series(amplifier_arr, index=state_panel.index, copy=False)


import numpy as np

def compute_constraint_intensity(state_panel: pd.DataFrame) -> pd.Series:
    intensity_arr = compute_stress_intensity_score(state_panel).to_numpy(dtype=float)
    amplifier_arr = compute_connectedness_amplifier(state_panel).to_numpy(dtype=float)
    
    result_arr = intensity_arr * amplifier_arr
    np.clip(result_arr, 0.0, 1.5, out=result_arr)
    
    return pd.Series(result_arr, index=state_panel.index, copy=False)


def get_category_stress_score(state_panel: pd.DataFrame, column: str) -> pd.Series:

    if column not in state_panel.columns:
        return pd.Series(0.0, index=state_panel.index, dtype=float)

    arr = get_continuous_signal(
        state_panel,
        column,
        0.0,
        4.0,
    ).to_numpy(dtype=float, copy=True)

    arr /= 4.0
    return pd.Series(arr, index=state_panel.index, copy=False)

def build_funding_cost_constraint(state_panel: pd.DataFrame) -> pd.Series:
    intensity_arr = compute_constraint_intensity(state_panel).to_numpy(dtype=float)
    funding_stress_arr = get_category_stress_score(state_panel, "S_funding_interbank_repo_stress").to_numpy(dtype=float)
    shock_arr = get_numeric_signal(state_panel, "SHOCK_funding_interbank_repo_stress").to_numpy(dtype=float)

    result_arr = 1.0 + 0.65 * intensity_arr + 0.35 * funding_stress_arr + 0.25 * shock_arr
    np.clip(result_arr, 1.0, 3.0, out=result_arr)

    return pd.Series(result_arr, index=state_panel.index, copy=False)

def build_collateral_haircut_constraint(state_panel: pd.DataFrame) -> pd.Series:
    intensity_arr = compute_constraint_intensity(state_panel).to_numpy(dtype=float)
    collateral_stress_arr = get_category_stress_score(state_panel, "S_collateral_sensitive_stress").to_numpy(dtype=float)
    shock_arr = get_numeric_signal(state_panel, "SHOCK_collateral_sensitive_stress").to_numpy(dtype=float)

    result_arr = 1.0 + 0.60 * intensity_arr + 0.30 * collateral_stress_arr + 0.20 * shock_arr
    np.clip(result_arr, 1.0, 3.0, out=result_arr)

    return pd.Series(result_arr, index=state_panel.index, copy=False)


def build_leverage_limit_constraint(state_panel: pd.DataFrame) -> pd.Series:
    intensity_arr = compute_constraint_intensity(state_panel).to_numpy(dtype=float)
    
    result_arr = 1.0 - 0.45 * intensity_arr
    np.clip(result_arr, 0.25, 1.0, out=result_arr)
    
    return pd.Series(result_arr, index=state_panel.index, copy=False)

def build_margin_requirement_constraint(state_panel: pd.DataFrame) -> pd.Series:
    intensity_arr = compute_constraint_intensity(state_panel).to_numpy(dtype=float)
    volatility_stress_arr = get_category_stress_score(state_panel, "S_volatility_uncertainty").to_numpy(dtype=float)
    volatility_shock_arr = get_numeric_signal(state_panel, "SHOCK_volatility_uncertainty").to_numpy(dtype=float)
    result_arr = 1.0 + 0.65 * intensity_arr + 0.35 * volatility_stress_arr + 0.20 * volatility_shock_arr
    np.clip(result_arr, 1.0, 3.0, out=result_arr)

    return pd.Series(result_arr, index=state_panel.index, copy=False)

def build_market_depth_constraint(state_panel: pd.DataFrame) -> pd.Series:
    intensity_arr = compute_constraint_intensity(state_panel).to_numpy(dtype=float)
    liquidity_stress_arr = get_category_stress_score(state_panel, "S_market_liquidity_etf_dislocation").to_numpy(dtype=float)
    liquidity_shock_arr = get_numeric_signal(state_panel, "SHOCK_market_liquidity_etf_dislocation").to_numpy(dtype=float)

    result_arr = 1.0 - 0.40 * intensity_arr - 0.25 * liquidity_stress_arr - 0.15 * liquidity_shock_arr
    np.clip(result_arr, 0.15, 1.0, out=result_arr)

    return pd.Series(result_arr, index=state_panel.index, copy=False)


def build_liquidity_hoarding_pressure(state_panel: pd.DataFrame) -> pd.Series:
    """Continuous system pressure; agent-specific hoarding remains endogenous."""
    intensity_arr = compute_constraint_intensity(state_panel).to_numpy(dtype=float)
    funding_shock_arr = get_numeric_signal(state_panel, "SHOCK_funding_interbank_repo_stress").to_numpy(dtype=float)
    liquidity_shock_arr = get_numeric_signal(state_panel, "SHOCK_market_liquidity_etf_dislocation").to_numpy(dtype=float)

    result_arr = 0.70 * intensity_arr + 0.15 * funding_shock_arr + 0.15 * liquidity_shock_arr
    np.clip(result_arr, 0.0, 1.0, out=result_arr)

    return pd.Series(result_arr, index=state_panel.index, copy=False)


def build_forced_sale_pressure_score(state_panel: pd.DataFrame) -> pd.Series:
    """Diagnostic pressure only; actual sales require an agent-level breach."""
    leverage_arr = build_leverage_limit_constraint(state_panel).to_numpy(dtype=float)
    margin_arr = build_margin_requirement_constraint(state_panel).to_numpy(dtype=float)

    result_arr = (1.0 - leverage_arr) + (margin_arr - 1.0)
    np.clip(result_arr, 0.0, 1.0, out=result_arr)

    return pd.Series(result_arr, index=state_panel.index, copy=False)

import polars as pl

def build_mean_channel_lending_capacity_multiplier(
    node_risk_weights: pd.DataFrame | None,
    state_panel: pd.DataFrame,
    date_col: str = "Dates",
) -> pd.Series:
    if node_risk_weights is None or node_risk_weights.empty:
        return pd.Series(1.0, index=state_panel.index, dtype=float)

    if "lending_limit_multiplier" not in node_risk_weights.columns:
        return pd.Series(1.0, index=state_panel.index, dtype=float)

    # convert pandas frames to polars for ultra-fast vectorized grouping and joins
    pl_local = pl.from_pandas(node_risk_weights)
    pl_state = pl.from_pandas(state_panel[[date_col]])

    pl_local = pl_local.with_columns(
        (pl.col(date_col).str.to_datetime(strict=False) if pl_local.schema[date_col] == pl.Utf8 else pl.col(date_col).cast(pl.Datetime)).alias(date_col)
    )
    pl_state = pl_state.with_columns(
        (pl.col(date_col).str.to_datetime(strict=False) if pl_state.schema[date_col] == pl.Utf8 else pl.col(date_col).cast(pl.Datetime)).alias(date_col)
    )

    if "counterparty_risk_weight" in pl_local.columns:
        pl_local = pl_local.with_columns([
            pl.col("counterparty_risk_weight").cast(pl.Float64, strict=False).clip(lower_bound=0.01).fill_null(0.01).alias("_risk_weight"),
            pl.col("lending_limit_multiplier").cast(pl.Float64, strict=False).alias("_lending")
        ]).with_columns(
            (pl.col("_lending") * pl.col("_risk_weight")).alias("_weighted_capacity")
        )
        
        grouped_pl = pl_local.group_by(date_col).agg([
            pl.col("_weighted_capacity").sum(),
            pl.col("_risk_weight").sum()
        ]).with_columns(
            (pl.col("_weighted_capacity") / pl.col("_risk_weight").clip(lower_bound=1e-12))
            .alias("mean_channel_lending_capacity_multiplier")
        ).select([date_col, "mean_channel_lending_capacity_multiplier"])
    else:
        grouped_pl = pl_local.group_by(date_col).agg(
            pl.col("lending_limit_multiplier").mean().alias("mean_channel_lending_capacity_multiplier")
        )

    # fast left join via polars
    merged_pl = pl_state.join(grouped_pl, on=date_col, how="left")
    multiplier_s = merged_pl.to_pandas()["mean_channel_lending_capacity_multiplier"]

    multiplier = (
        clip_numeric(multiplier_s, 0.10, 1.0)
        .ffill(limit=CONTINUOUS_FILL_LIMIT_TICKS)
        .fillna(1.0)
    )
    
    tci_available = (
        pd.to_numeric(state_panel["total_connectedness_index"], errors="coerce").notna()
        if "total_connectedness_index" in state_panel.columns
        else pd.Series(False, index=state_panel.index)
    )
    valid = (
        get_numeric_signal(state_panel, "connectedness_valid_indicator").eq(1.0)
        & tci_available
    )
    return multiplier.where(valid, 1.0)

import numpy as np

def apply_all_system_constraints(
    state_panel: pd.DataFrame,
    node_risk_weights: pd.DataFrame | None = None,
    date_col: str = "Dates",
) -> pd.DataFrame:
    output = state_panel.copy(deep=False)

    # compute foundational shared signals once
    stress_intensity = compute_stress_intensity_score(output)
    conn_amplifier = compute_connectedness_amplifier(output)
    constraint_intensity = stress_intensity * conn_amplifier # fast inline pre-computation
    constraint_intensity = constraint_intensity.clip(lower=0.0, upper=1.5)
    output["stress_intensity_score"] = stress_intensity
    output["connectedness_amplifier"] = conn_amplifier
    output["constraint_intensity"] = constraint_intensity
    output["public_crisis_probability"] = get_public_crisis_probability(output)

    output["target_funding_cost_multiplier"] = build_funding_cost_constraint(output)
    output["target_collateral_haircut_multiplier"] = build_collateral_haircut_constraint(output)
    output["target_leverage_limit_multiplier"] = build_leverage_limit_constraint(output)
    output["target_margin_requirement_multiplier"] = build_margin_requirement_constraint(output)
    output["target_market_depth_multiplier"] = build_market_depth_constraint(output)
    output["target_cash_buffer_requirement_multiplier"] = build_cash_buffer_requirement_constraint(output)
    output["mean_channel_lending_capacity_multiplier"] = build_mean_channel_lending_capacity_multiplier(node_risk_weights, output, date_col)

    output["target_funding_provider_rollover_multiplier"] = build_funding_rollover_constraint(output)
    output["target_liquidity_provider_market_depth_multiplier"] = output["target_market_depth_multiplier"]
    output["target_policy_support_multiplier"] = build_policy_support_multiplier(output)
    output["target_fundamental_investor_demand_multiplier"] = build_fundamental_investor_demand_constraint(output)

    output["liquidity_hoarding_pressure"] = build_liquidity_hoarding_pressure(output)
    output["forced_sale_pressure_score"] = build_forced_sale_pressure_score(output)

    return output

import numpy as np

def get_public_crisis_probability(state_panel: pd.DataFrame) -> pd.Series:
    """Return the aggregate FundSI HMM probability observed by ABM agents."""
    n = len(state_panel)
    
    if "threshold_crisis_probability" in state_panel.columns:
        fallback_arr = get_continuous_signal(state_panel, "threshold_crisis_probability", 0.0, 1.0).to_numpy(dtype=float)
    else:
        fallback_arr = np.zeros(n, dtype=float)

    if "hmm_crisis_probability" not in state_panel.columns:
        return pd.Series(fallback_arr, index=state_panel.index, copy=False)

    hmm_s = clip_numeric(state_panel["hmm_crisis_probability"], 0, 1).ffill(limit=CONTINUOUS_FILL_LIMIT_TICKS)
    hmm_arr = hmm_s.to_numpy(dtype=float)

    if "hmm_available_indicator" in state_panel.columns:
        avail_arr = clip_numeric(state_panel["hmm_available_indicator"], 0, 1).fillna(0).to_numpy(dtype=float) > 0.5
        hmm_arr = np.where(avail_arr, hmm_arr, fallback_arr)

    hmm_arr = np.where(np.isnan(hmm_arr), fallback_arr, hmm_arr)
    np.clip(hmm_arr, 0.0, 1.0, out=hmm_arr)

    return pd.Series(hmm_arr, index=state_panel.index, copy=False)

import numpy as np

def build_cash_buffer_requirement_constraint(state_panel: pd.DataFrame) -> pd.Series:
    """Cash-buffer target driven by aggregate, funding and liquidity stress."""
    intensity_arr = compute_constraint_intensity(state_panel).to_numpy(dtype=float)
    funding_stress_arr = get_category_stress_score(state_panel, "S_funding_interbank_repo_stress").to_numpy(dtype=float)
    liquidity_stress_arr = get_category_stress_score(state_panel, "S_market_liquidity_etf_dislocation").to_numpy(dtype=float)

    result_arr = 1.0 + 0.65 * intensity_arr + 0.20 * funding_stress_arr + 0.15 * liquidity_stress_arr
    np.clip(result_arr, 1.0, 3.0, out=result_arr)

    return pd.Series(result_arr, index=state_panel.index, copy=False)

import numpy as np

def build_funding_rollover_constraint(state_panel: pd.DataFrame) -> pd.Series:
    """Reduced-form funding-provider rollover capacity."""

    intensity_arr = compute_constraint_intensity(state_panel).to_numpy(dtype=float)
    funding_stress_arr = get_category_stress_score(state_panel, "S_funding_interbank_repo_stress").to_numpy(dtype=float)
    funding_shock_arr = get_numeric_signal(state_panel, "SHOCK_funding_interbank_repo_stress").to_numpy(dtype=float)

    result_arr = 1.0 - 0.35 * intensity_arr - 0.25 * funding_stress_arr - 0.15 * funding_shock_arr
    np.clip(result_arr, 0.10, 1.0, out=result_arr)

    return pd.Series(result_arr, index=state_panel.index, copy=False)

import numpy as np

def build_policy_support_multiplier(state_panel: pd.DataFrame) -> pd.Series:
    """Policy-support channel driven by the deceleration of crisis intensity.

    A discrete post-hoc "recovery" regime label cannot represent support that
    arrives while a crisis is still classified as active (e.g. central-bank
    interventions launched mid-crisis rather than after it). This channel
    instead responds to how fast the empirical crisis probability is falling
    while still elevated: a generic, event-agnostic proxy for effective
    policy support that carries no event-specific constants and is computed
    identically for every calibration or validation event. Its effect on the
    simulation is scaled by a calibrated strength parameter in the CUDA
    runner, so it has zero impact unless that parameter finds support for it
    in the GFC calibration target.
    """
    crisis_probability = get_public_crisis_probability(state_panel)

    # smooth over a short window to avoid reacting to single-day noise in the
    # underlying stress index, then measure the drop over the following week.
    smoothed = crisis_probability.rolling(window=5, min_periods=1).mean()
    deceleration = (-smoothed.diff(5)).clip(lower=0.0)

    # only credit support while stress remains meaningfully elevated --
    # deceleration from an already-calm baseline carries no signal.
    elevated_gate = (crisis_probability > 0.20).astype(float)
    gated = (deceleration * elevated_gate / 0.20).clip(upper=1.0)

    arr = (1.0 + gated).to_numpy(dtype=float)
    return pd.Series(arr, index=state_panel.index, copy=False)

def build_fundamental_investor_demand_constraint(state_panel: pd.DataFrame) -> pd.Series:
    """Reduced-form stabilising-demand capacity from fundamental investors."""

    intensity_arr = compute_constraint_intensity(state_panel).to_numpy(dtype=float)
    market_depth_arr = build_market_depth_constraint(state_panel).to_numpy(dtype=float)
    crisis_prob_arr = get_public_crisis_probability(state_panel).to_numpy(dtype=float)

    result_arr = 1.0 + 0.35 * intensity_arr + 0.25 * (1.0 - market_depth_arr) - 0.30 * crisis_prob_arr
    np.clip(result_arr, 0.25, 1.75, out=result_arr)

    return pd.Series(result_arr, index=state_panel.index, copy=False)

from functools import lru_cache

@lru_cache(maxsize=256)
def normalise_agent_class_name(value: str) -> str:
    """Map broad connectedness labels to implemented ABM agent classes."""
    if not isinstance(value, str):
        value = str(value)
        
    text_value = value.strip().lower().replace("_", "-")

    mapping = {
        "commercial bank": "Commercial Bank",
        "bank": "Commercial Bank",
        "banks": "Commercial Bank",
        "shadow bank": "Shadow Bank",
        "shadow banking": "Shadow Bank",
        "broker dealer": "Broker-Dealer",
        "broker-dealer": "Broker-Dealer",
        "dealer": "Broker-Dealer",
        "insurer": "Insurer",
        "insurance": "Insurer",
        "asset manager": "Investment Fund",
        "investment fund": "Investment Fund",
        "fund": "Investment Fund",
        "liquidity provider": "Liquidity Provider",
        "market maker": "Liquidity Provider",
        "funding provider": "Funding Provider",
        "policy authority": "Policy Authority",
        "central bank": "Policy Authority",
        "fundamental investor": "Fundamental Investor",
        "stabilising investor": "Fundamental Investor",
        "all agents": "All Agents",
    }

    return mapping.get(text_value, value.strip())

import numpy as np
import pandas as pd
from itertools import product

def build_agent_class_constraint_panel(
    node_risk_weights: pd.DataFrame | None,
    system_constraint_panel: pd.DataFrame,
    date_col: str = "Dates",
) -> pd.DataFrame:
    """Build implemented agent-class constraints for active and reduced-form agents."""

    timing_cols = [
        date_col,
        "tick_id",
        "empirical_information_date",
        "target_effective_date",
        "empirical_information_lag_ticks",
    ]
    existing_timing_cols = [col for col in timing_cols if col in system_constraint_panel.columns]
    system_dates = system_constraint_panel[existing_timing_cols].drop_duplicates(subset=[date_col])

    if system_dates.empty:
        return pd.DataFrame()

    # fast cartesian product expansion via numpy/itertools instead of iterrows
    specs = IMPLEMENTED_AGENT_CLASSES
    num_dates = len(system_dates)
    num_specs = len(specs)

    # repeat state rows and spec dicts efficiently
    base_data = {col: np.repeat(system_dates[col].to_numpy(), num_specs) for col in existing_timing_cols}
    if "tick_id" not in base_data:
        base_data["tick_id"] = np.full(num_dates * num_specs, np.nan)
    if "empirical_information_date" not in base_data:
        base_data["empirical_information_date"] = pd.array([pd.NaT] * (num_dates * num_specs))
    if "target_effective_date" not in base_data:
        base_data["target_effective_date"] = np.repeat(system_dates[date_col].to_numpy(), num_specs)
    if "empirical_information_lag_ticks" not in base_data:
        base_data["empirical_information_lag_ticks"] = np.ones(num_dates * num_specs, dtype=int)

    # unpack spec keys
    spec_keys = specs[0].keys()
    for key in spec_keys:
        base_data[key] = np.tile([s[key] for s in specs], num_dates)

    base_data["constraint_intensity_method"] = "deferred_to_abm_actual_exposures"
    base = pd.DataFrame(base_data)

    system_cols = [
        date_col,
        "target_funding_cost_multiplier",
        "target_collateral_haircut_multiplier",
        "target_leverage_limit_multiplier",
        "target_margin_requirement_multiplier",
        "target_market_depth_multiplier",
        "target_cash_buffer_requirement_multiplier",
        "mean_channel_lending_capacity_multiplier",
        "target_funding_provider_rollover_multiplier",
        "target_liquidity_provider_market_depth_multiplier",
        "target_policy_support_multiplier",
        "target_fundamental_investor_demand_multiplier",
        "liquidity_hoarding_pressure",
        "forced_sale_pressure_score",
        "public_crisis_probability",
        "constraint_intensity",
    ]
    system_cols = [col for col in system_cols if col in system_constraint_panel.columns]

    output = base.merge(system_constraint_panel[system_cols], on=date_col, how="left")

    output["agent_channel_lending_capacity_multiplier"] = 1.0
    if node_risk_weights is not None and not node_risk_weights.empty:
        channel = node_risk_weights.copy()
        channel[date_col] = pd.to_datetime(channel[date_col], errors="coerce")
        channel["_risk_weight"] = pd.to_numeric(
            channel.get("counterparty_risk_weight", 1.0), errors="coerce"
        ).fillna(0.01).clip(lower=0.01)
        channel["_capacity"] = pd.to_numeric(
            channel.get("lending_limit_multiplier", 1.0), errors="coerce"
        ).fillna(1.0).clip(0.10, 1.0)
        
        channel["_agent_class"] = channel["agent_class"].fillna("").astype(str).str.split(";")
        channel = channel.explode("_agent_class")
        channel["_agent_class"] = channel["_agent_class"].str.strip().map(normalise_agent_class_name)
        
        leveraged_classes = [
            "Commercial Bank", "Shadow Bank", "Broker-Dealer",
            "Insurer", "Investment Fund",
        ]
        broad = channel["_agent_class"].eq("All Leveraged Agents")
        if broad.any():
            expanded = pd.concat(
                [
                    channel.loc[broad].assign(_agent_class=agent_class)
                    for agent_class in leveraged_classes
                ],
                ignore_index=True,
            )
            channel = pd.concat([channel.loc[~broad], expanded], ignore_index=True)
            
        channel["_weighted_capacity"] = channel["_capacity"] * channel["_risk_weight"]
        class_capacity = channel.groupby(
            [date_col, "_agent_class"], as_index=False
        ).agg(
            _weighted_capacity=("_weighted_capacity", "sum"),
            _risk_weight=("_risk_weight", "sum"),
        )
        class_capacity["agent_channel_lending_capacity_multiplier"] = (
            class_capacity["_weighted_capacity"]
            / class_capacity["_risk_weight"].clip(lower=1e-12)
        )
        output = output.drop(
            columns=["agent_channel_lending_capacity_multiplier"]
        ).merge(
            class_capacity[
                [
                    date_col,
                    "_agent_class",
                    "agent_channel_lending_capacity_multiplier",
                ]
            ],
            left_on=[date_col, "agent_class"],
            right_on=[date_col, "_agent_class"],
            how="left",
        ).drop(columns="_agent_class")
        output["agent_channel_lending_capacity_multiplier"] = (
            output["agent_channel_lending_capacity_multiplier"]
            .fillna(1.0)
            .clip(0.10, 1.0)
        )

    # fast numpy-backed vectorised updates for final sensitivity bounds
    pressure = output["constraint_intensity"].fillna(0).to_numpy(dtype=float)

    def compute_agent_multiplier(sens_col, target_col, lower, upper, is_subtraction=False):
        sens = output.get(sens_col, pd.Series(0.0, index=output.index)).to_numpy(dtype=float)
        target = output.get(target_col, pd.Series(1.0, index=output.index)).to_numpy(dtype=float)
        if is_subtraction:
            res = 1.0 - sens * (1.0 - target)
        else:
            res = 1.0 + sens * (target - 1.0)
        return np.clip(res, lower, upper)

    output["agent_target_funding_cost_multiplier"] = compute_agent_multiplier("funding_sensitivity", "target_funding_cost_multiplier", 1.0, 4.0)
    output["agent_target_collateral_haircut_multiplier"] = compute_agent_multiplier("haircut_sensitivity", "target_collateral_haircut_multiplier", 1.0, 4.0)
    output["agent_target_leverage_limit_multiplier"] = compute_agent_multiplier("leverage_sensitivity", "target_leverage_limit_multiplier", 0.10, 1.0, is_subtraction=True)
    output["agent_target_margin_requirement_multiplier"] = compute_agent_multiplier("margin_sensitivity", "target_margin_requirement_multiplier", 1.0, 4.0)
    output["agent_target_cash_buffer_requirement_multiplier"] = compute_agent_multiplier("cash_buffer_sensitivity", "target_cash_buffer_requirement_multiplier", 1.0, 4.0)

    output["agent_public_stress_signal_proxy"] = np.clip(pressure, 0.0, 1.5)

    pressure_score = (
        (output["agent_target_funding_cost_multiplier"] - 1.0) +
        (output["agent_target_collateral_haircut_multiplier"] - 1.0) +
        (output["agent_target_margin_requirement_multiplier"] - 1.0) +
        (1.0 - output["agent_target_leverage_limit_multiplier"])
    ).to_numpy(dtype=float)
    
    pressure_score = np.clip(
    np.asarray(pressure_score, dtype=float),
    0.0,
    5.0,
    )   
    output["agent_constraint_pressure_proxy"] = pressure_score

    return output

import numpy as np
import pandas as pd

def build_asset_class_constraint_panel(
    system_constraint_panel: pd.DataFrame,
    date_col: str = "Dates",
) -> pd.DataFrame:
    """Build six representative ABM asset-class constraints."""
    if system_constraint_panel.empty:
        return pd.DataFrame()

    num_states = len(system_constraint_panel)
    assets = ABM_ASSET_CLASS_SPECS
    num_assets = len(assets)

    # repeat state data for each asset spec via numpy broadcasting
    dates_arr = np.repeat(system_constraint_panel[date_col].to_numpy(), num_assets)
    tick_id_arr = np.repeat(system_constraint_panel.get("tick_id", pd.Series(np.nan, index=system_constraint_panel.index)).to_numpy(), num_assets)
    forced_sale_arr = np.repeat(system_constraint_panel.get("forced_sale_pressure_score", pd.Series(0.0, index=system_constraint_panel.index)).to_numpy(), num_assets)
    info_date_arr = np.repeat(system_constraint_panel.get("empirical_information_date", pd.Series(pd.NaT, index=system_constraint_panel.index)).to_numpy(), num_assets)
    target_date_arr = np.repeat(system_constraint_panel.get("target_effective_date", system_constraint_panel[date_col]).to_numpy(), num_assets)
    lag_arr = np.repeat(system_constraint_panel.get("empirical_information_lag_ticks", pd.Series(1, index=system_constraint_panel.index)).to_numpy(), num_assets)
    
    target_depth_m_state = np.repeat(system_constraint_panel["target_market_depth_multiplier"].to_numpy(dtype=float), num_assets)
    target_haircut_m_state = np.repeat(system_constraint_panel["target_collateral_haircut_multiplier"].to_numpy(dtype=float), num_assets)
    target_margin_m_state = np.repeat(system_constraint_panel["target_margin_requirement_multiplier"].to_numpy(dtype=float), num_assets)

    # tile asset specs across all states
    asset_ids = np.tile([a["asset_id"] for a in assets], num_states)
    asset_classes = np.tile([a["asset_class"] for a in assets], num_states)
    asset_groups = np.tile([a["asset_group"] for a in assets], num_states)
    stress_cols = np.tile([a["empirical_sub_index_column"] for a in assets], num_states)
    connectedness_nodes = np.tile([a["connectedness_node"] for a in assets], num_states)
    base_prices = np.tile([a["base_price"] for a in assets], num_states)
    base_depths = np.tile([a["base_market_depth"] for a in assets], num_states)
    base_margins = np.tile([a["base_margin_requirement"] for a in assets], num_states)
    base_haircuts = np.tile([a["base_collateral_haircut"] for a in assets], num_states)
    depth_sens = np.tile([a["market_depth_sensitivity"] for a in assets], num_states)
    haircut_sens = np.tile([a["haircut_sensitivity"] for a in assets], num_states)
    margin_sens = np.tile([a["margin_sensitivity"] for a in assets], num_states)
    price_impact_sens = np.tile([a["price_impact_sensitivity"] for a in assets], num_states)
    stabilising_elig = np.tile([a["stabilising_demand_eligibility"] for a in assets], num_states)

    # extract stress signals from system panel columns efficiently
    stress_signals = np.empty(num_states * num_assets, dtype=float)
    for i, col in enumerate(stress_cols):
        state_idx = i // num_assets
        val = system_constraint_panel.iloc[state_idx].get(col, system_constraint_panel.iloc[state_idx].get("constraint_intensity", 0.0))
        stress_signals[i] = val

    # handle credit sensitive asset specific override
    credit_mask = (asset_ids == "credit_sensitive_asset")
    if credit_mask.any():
        credit_loss_stress = system_constraint_panel.get("S_credit_index_loss_stress", pd.Series(np.nan, index=system_constraint_panel.index)).to_numpy(dtype=float)
        credit_loss_stress_tile = np.tile(credit_loss_stress, num_assets)
        stress_signals[credit_mask] = np.maximum(stress_signals[credit_mask], credit_loss_stress_tile[credit_mask])

    stress_signals = np.nan_to_num(stress_signals, nan=0.0)
    asset_stress_scores = np.clip(np.maximum(stress_signals, 0.0) / 4.0, 0.0, 1.0)

    depth_multiplier = 1.0 - depth_sens * (1.0 - target_depth_m_state) - 0.10 * asset_stress_scores
    haircut_multiplier = 1.0 + haircut_sens * (target_haircut_m_state - 1.0) + 0.10 * asset_stress_scores
    margin_multiplier = 1.0 + margin_sens * (target_margin_m_state - 1.0) + 0.10 * asset_stress_scores

    # handle safe asset override
    safe_mask = (asset_ids == "safe_asset")
    if safe_mask.any():
        flight_score_s = get_category_stress_score(system_constraint_panel, "S_safe_asset_demand_flight_to_quality")
        flight_score_arr = np.tile(flight_score_s.to_numpy(dtype=float), num_assets)
        depth_multiplier[safe_mask] = 1.0
        haircut_multiplier[safe_mask] = 1.0 - 0.25 * flight_score_arr[safe_mask]
        margin_multiplier[safe_mask] = 1.0 - 0.10 * flight_score_arr[safe_mask]

    np.clip(depth_multiplier, 0.10, 1.0, out=depth_multiplier)
    np.clip(haircut_multiplier, 0.50, 4.0, out=haircut_multiplier)
    np.clip(margin_multiplier, 0.50, 4.0, out=margin_multiplier)

    effective_market_depth = base_depths * depth_multiplier
    effective_haircut = base_haircuts * haircut_multiplier
    effective_margin = base_margins * margin_multiplier

    # secondary metadata columns
    sec_sub_col = np.where(asset_ids == "credit_sensitive_asset", "S_credit_index_loss_stress", None)
    sec_node = np.where(asset_ids == "credit_sensitive_asset", "credit_index_loss_stress", None)

    output = pd.DataFrame({
        date_col: dates_arr,
        "tick_id": tick_id_arr,
        "asset_id": asset_ids,
        "asset_class": asset_classes,
        "asset_group": asset_groups,
        "empirical_sub_index_column": stress_cols,
        "connectedness_node": connectedness_nodes,
        "secondary_empirical_sub_index_column": sec_sub_col,
        "secondary_connectedness_node": sec_node,
        "asset_stress_signal": stress_signals,
        "asset_stress_score": asset_stress_scores,
        "base_price": base_prices,
        "base_market_depth": base_depths,
        "base_margin_requirement": base_margins,
        "base_collateral_haircut": base_haircuts,
        "asset_target_market_depth_multiplier": depth_multiplier,
        "asset_target_collateral_haircut_multiplier": haircut_multiplier,
        "asset_target_margin_requirement_multiplier": margin_multiplier,
        "asset_target_market_depth": effective_market_depth,
        "asset_target_collateral_haircut": effective_haircut,
        "asset_target_margin_requirement": effective_margin,
        "price_impact_sensitivity": price_impact_sens,
        "asset_target_price_impact_parameter": price_impact_sens / np.maximum(effective_market_depth, 0.10),
        "stabilising_demand_eligibility": stabilising_elig,
        "forced_sale_pressure_score": forced_sale_arr,
        "empirical_information_date": info_date_arr,
        "target_effective_date": target_date_arr,
        "empirical_information_lag_ticks": lag_arr,
    })

    # final boundary clips
    output["asset_target_market_depth"] = output["asset_target_market_depth"].clip(0.05, np.inf)
    output["asset_target_collateral_haircut"] = output["asset_target_collateral_haircut"].clip(0.00, 0.95)
    output["asset_target_margin_requirement"] = output["asset_target_margin_requirement"].clip(0.00, 1.00)

    return output

import numpy as np
import pandas as pd

def build_counterparty_constraint_panel(
    pairwise_risk_limits: pd.DataFrame | None,
    date_col: str = "Dates",
) -> pd.DataFrame:
    if pairwise_risk_limits is None or pairwise_risk_limits.empty:
        return pd.DataFrame()

    output = pairwise_risk_limits.copy(deep=False)
    output[date_col] = pd.to_datetime(output[date_col], errors="coerce")

    if "connectedness_channel_multiplier" not in output.columns:
        risk = pd.to_numeric(output.get("pairwise_risk_weight", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
        mult = 1.0 + risk
        np.clip(mult, 1.0, 2.0, out=mult)
        output["connectedness_channel_multiplier"] = mult

    output["requires_bilateral_exposure"] = 1
    
    if "counterparty_exposure_limit_multiplier" in output.columns:
        output.drop(columns=["counterparty_exposure_limit_multiplier"], inplace=True)

    return output


def build_constraint_mapping_summary(
    system_constraint_panel: pd.DataFrame,
    agent_class_constraint_panel: pd.DataFrame,
    asset_class_constraint_panel: pd.DataFrame,
    counterparty_constraint_panel: pd.DataFrame,
    date_col: str = "Dates",
) -> pd.DataFrame:
    
    def get_bounds(df):
        if df.empty or date_col not in df.columns:
            return np.nan, np.nan
        s = df[date_col]
        return s.min(), s.max()

    sys_min, sys_max = get_bounds(system_constraint_panel)
    agent_min, agent_max = get_bounds(agent_class_constraint_panel)
    asset_min, asset_max = get_bounds(asset_class_constraint_panel)
    cp_min, cp_max = get_bounds(counterparty_constraint_panel)

    rows = [
        ["system_constraint_panel", STRESS_CONSTRAINT_PANEL_FILE.name, len(system_constraint_panel), sys_min, sys_max, "System-level constraint targets and diagnostic pressures."],
        ["agent_class_constraint_panel", AGENT_CLASS_CONSTRAINT_PANEL_FILE.name, len(agent_class_constraint_panel), agent_min, agent_max, "Agent-class constraint targets; realised agent state is updated inside the ABM."],
        ["asset_class_constraint_panel", ASSET_CLASS_CONSTRAINT_PANEL_FILE.name, len(asset_class_constraint_panel), asset_min, asset_max, "Asset-class depth, margin, haircut and price-impact targets; realised asset state is updated inside the ABM."],
        ["counterparty_constraint_panel", COUNTERPARTY_CONSTRAINT_PANEL_FILE.name, len(counterparty_constraint_panel), cp_min, cp_max, "Empirical category-channel multipliers applied to actual bilateral ABM exposures."],
    ]
    
    return pd.DataFrame(rows, columns=["output", "file", "rows", "start_date", "end_date", "description"])

import concurrent.futures

def build_stress_to_constraints(
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
    date_col: str = "Dates",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    input_root = Path(input_root).expanduser()
    inputs = load_constraint_inputs(input_root=input_root, date_col=date_col)

    state_panel = build_base_constraint_state_panel(
        regime_outputs=inputs["regime_outputs"],
        category_subindices=inputs["category_subindices"],
        connectedness_input_panel=inputs["connectedness_input_panel"],
        total_connectedness=inputs["total_connectedness"],
        date_col=date_col,
    )

    lagged_node_risk_weights = shift_long_form_effective_dates_one_tick(
        inputs["node_risk_weights"], state_panel[date_col], date_col=date_col,
    )
    lagged_pairwise_risk_limits = shift_long_form_effective_dates_one_tick(
        inputs["pairwise_risk_limits"], state_panel[date_col], date_col=date_col,
    )

    system_constraint_panel = apply_all_system_constraints(
        state_panel=state_panel,
        node_risk_weights=lagged_node_risk_weights,
        date_col=date_col,
    )

    agent_class_constraint_panel = build_agent_class_constraint_panel(lagged_node_risk_weights, system_constraint_panel, date_col)
    asset_class_constraint_panel = build_asset_class_constraint_panel(system_constraint_panel, date_col)
    counterparty_constraint_panel = build_counterparty_constraint_panel(lagged_pairwise_risk_limits, date_col)

    summary = build_constraint_mapping_summary(
        system_constraint_panel,
        agent_class_constraint_panel,
        asset_class_constraint_panel,
        counterparty_constraint_panel,
        date_col,
    )

    gc.collect()

    # define parallel tasks for disk writes and figure generation
    def write_csvs():
        write_csv_chunked(system_constraint_panel, input_root / STRESS_CONSTRAINT_PANEL_FILE.name)
        write_csv_chunked(agent_class_constraint_panel, input_root / AGENT_CLASS_CONSTRAINT_PANEL_FILE.name)
        write_csv_chunked(asset_class_constraint_panel, input_root / ASSET_CLASS_CONSTRAINT_PANEL_FILE.name)
        write_csv_chunked(counterparty_constraint_panel, input_root / COUNTERPARTY_CONSTRAINT_PANEL_FILE.name)
        write_csv_chunked(summary, input_root / CONSTRAINT_MAPPING_SUMMARY_FILE.name)

    def generate_plots():
        plot_stress_constraint_outputs(system_constraint_panel, STRESS_CONSTRAINT_GRAPH_FILE, date_col)
        plot_agent_class_constraints(agent_class_constraint_panel, AGENT_CLASS_CONSTRAINT_GRAPH_FILE, date_col)
        plot_counterparty_constraints(counterparty_constraint_panel, COUNTERPARTY_CONSTRAINT_GRAPH_FILE, date_col)

    # execute i/o and plotting concurrently using a thread pool
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        future_io = executor.submit(write_csvs)
        future_plots = executor.submit(generate_plots)
        concurrent.futures.wait([future_io, future_plots])

    print(f"Saved stress constraint panel: {input_root / STRESS_CONSTRAINT_PANEL_FILE.name}")
    print(f"Saved agent-class constraint panel: {input_root / AGENT_CLASS_CONSTRAINT_PANEL_FILE.name}")
    print(f"Saved asset-class constraint panel: {input_root / ASSET_CLASS_CONSTRAINT_PANEL_FILE.name}")
    print(f"Saved counterparty constraint panel: {input_root / COUNTERPARTY_CONSTRAINT_PANEL_FILE.name}")
    print(f"Saved constraint mapping summary: {input_root / CONSTRAINT_MAPPING_SUMMARY_FILE.name}")
    print("\nConstraint mapping summary:")
    print(summary)

    return (
        system_constraint_panel,
        agent_class_constraint_panel,
        asset_class_constraint_panel,
        counterparty_constraint_panel,
        summary,
    )

import matplotlib
matplotlib.use("Agg")  # prevent gui backend overhead in headless environments
import matplotlib.pyplot as plt
import numpy as np

def plot_stress_constraint_outputs(
    system_constraint_panel: pd.DataFrame,
    output_path: str | Path = STRESS_CONSTRAINT_GRAPH_FILE,
    date_col: str = "Dates",
    smoothing_window: int = 30,
) -> None:
    """Plot core system-level constraint targets."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_df = system_constraint_panel.copy(deep=False)
    dates = pd.to_datetime(plot_df[date_col], errors="coerce")
    valid_mask = dates.notna()
    
    if not valid_mask.any():
        return

    plot_df = plot_df.loc[valid_mask].sort_values(date_col)
    dates_arr = plot_df[date_col].to_numpy()

    upward_constraints = [
        "target_funding_cost_multiplier",
        "target_collateral_haircut_multiplier",
        "target_margin_requirement_multiplier",
        "target_cash_buffer_requirement_multiplier",
    ]
    downward_constraints = [
        "target_leverage_limit_multiplier",
        "target_market_depth_multiplier",
        "mean_channel_lending_capacity_multiplier",
    ]
    trigger_cols = [
        "liquidity_hoarding_pressure",
        "forced_sale_pressure_score",
    ]

    upward_constraints = [c for c in upward_constraints if c in plot_df.columns]
    downward_constraints = [c for c in downward_constraints if c in plot_df.columns]
    trigger_cols = [c for c in trigger_cols if c in plot_df.columns]

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(13, 12),
        sharex=True,
        gridspec_kw={"height_ratios": [0.9, 1.2, 1.2, 0.7]},
    )

    ax_inputs, ax_up, ax_down, ax_triggers = axes

    # panel a: inputs
    for col, label, colour in (
        ("threshold_crisis_probability", "Threshold crisis score (ABM input)", "#1F77B4"),
        ("hmm_crisis_probability", "HMM crisis probability (ABM input)", "#8B1E3F"),
    ):
        if col in plot_df.columns:
            vals = pd.to_numeric(plot_df[col], errors="coerce").to_numpy()
            ax_inputs.plot(dates_arr, vals, linewidth=1.15, label=label, color=colour)
            
    ax_inputs.set_title("Panel A. Lagged Crisis-Confidence Inputs")
    ax_inputs.set_ylabel("Probability / score")
    ax_inputs.set_ylim(0, 1)
    ax_inputs.legend(loc="upper left", frameon=False, fontsize=8)

    # panel b: upward constraints
    for col in upward_constraints:
        vals = pd.to_numeric(plot_df[col], errors="coerce")
        smoothed = vals.rolling(window=smoothing_window, min_periods=1).mean().to_numpy()
        ax_up.plot(dates_arr, smoothed, linewidth=1.2, label=col.replace("_", " ").title())

    ax_up.axhline(1.0, linestyle="--", linewidth=0.8, color="black", alpha=0.7)
    ax_up.set_title("Panel B. Tightening Constraint Targets")
    ax_up.set_ylabel("Multiplier")
    ax_up.legend(loc="upper left", ncol=2, frameon=False, fontsize=8)

    # panel c: downward constraints
    for col in downward_constraints:
        vals = pd.to_numeric(plot_df[col], errors="coerce")
        smoothed = vals.rolling(window=smoothing_window, min_periods=1).mean().to_numpy()
        ax_down.plot(dates_arr, smoothed, linewidth=1.2, label=col.replace("_", " ").title())

    ax_down.axhline(1.0, linestyle="--", linewidth=0.8, color="black", alpha=0.7)
    ax_down.set_title("Panel C. Balance-Sheet Capacity and Market-Liquidity Targets")
    ax_down.set_ylabel("Multiplier")
    ax_down.legend(loc="lower left", ncol=2, frameon=False, fontsize=8)

    # panel d: triggers
    trigger_smoothing_window = max(60, smoothing_window)
    for col in trigger_cols:
        vals = pd.to_numeric(plot_df[col], errors="coerce")
        trigger_smoothed = vals.rolling(window=trigger_smoothing_window, min_periods=1).mean().to_numpy()
        ax_triggers.plot(dates_arr, trigger_smoothed, linewidth=1.2, label=col.replace("_", " ").title())

    ax_triggers.set_title("Panel D. System Constraint Pressures (Behaviour Remains Agent-Level)")
    ax_triggers.set_xlabel("Date")
    ax_triggers.set_ylabel("Pressure")
    ax_triggers.set_ylim(-0.05, 1.05)
    ax_triggers.legend(loc="upper left", ncol=2, frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
import matplotlib
matplotlib.use("Agg")  # prevent gui backend overhead in headless environments
import matplotlib.pyplot as plt

import matplotlib
matplotlib.use("Agg")  # prevent gui backend overhead in headless environments
import matplotlib.pyplot as plt

def plot_agent_class_constraints(
    panel: pd.DataFrame,
    output_path: str | Path = AGENT_CLASS_CONSTRAINT_GRAPH_FILE,
    date_col: str = "Dates",
) -> None:
    if panel is None or panel.empty:
        return

    plot_df = panel.copy(deep=False)
    plot_df[date_col] = pd.to_datetime(plot_df[date_col], errors="coerce")
    plot_df = plot_df.dropna(subset=[date_col])

    if plot_df.empty:
        return

    measures = [
        ("agent_target_leverage_limit_multiplier", "Leverage-limit multiplier"),
        ("agent_channel_lending_capacity_multiplier", "Lending-capacity multiplier by agent class"),
    ]

    figure, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

    for axis, (column, title) in zip(axes, measures):
        if column not in plot_df.columns or "agent_class" not in plot_df.columns:
            continue
            
        # fast pivot table aggregation followed by vectorized rolling mean
        pivoted = plot_df.pivot_table(index=date_col, columns="agent_class", values=column, aggfunc="mean").sort_index()
        smoothed = pivoted.rolling(30, min_periods=1).mean()
        
        smoothed.plot(ax=axis, linewidth=1.2)
        axis.set_title(title)
        axis.set_ylabel("Multiplier")
        axis.grid(alpha=0.25)
        axis.legend(frameon=False, fontsize=8, ncol=2)

    axes[-1].set_xlabel("Date")
    figure.suptitle("Agent-class stress constraints")
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

import matplotlib
matplotlib.use("Agg")  # prevent gui backend overhead in headless environments
import matplotlib.pyplot as plt
import polars as pl

def plot_counterparty_constraints(
    panel: pd.DataFrame,
    output_path: str | Path = COUNTERPARTY_CONSTRAINT_GRAPH_FILE,
    date_col: str = "Dates",
) -> None:
    if panel is None or panel.empty:
        return

    # use polars for ultra-fast group-by aggregations and quantile computations
    pl_df = pl.from_pandas(panel)
    pl_df = pl_df.with_columns(
        pl.col(date_col).str.to_datetime(strict=False).alias(date_col)
    ).filter(pl.col(date_col).is_not_null())

    if pl_df.is_empty():
        return

    daily_pl = pl_df.group_by(date_col).agg([
        pl.col("pairwise_risk_weight").mean().alias("mean_pairwise_risk_weight"),
        pl.col("pairwise_risk_weight").quantile(0.95).alias("upper_pairwise_risk_weight"),
        pl.col("toxic_link_flag").mean().alias("toxic_link_share"),
        pl.col("connectedness_channel_multiplier").mean().alias("mean_channel_multiplier"),
    ]).sort(date_col)

    daily = daily_pl.to_pandas().set_index(date_col)
    daily = daily.rolling(30, min_periods=1).mean()

    figure, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

    axes[0].plot(daily.index, daily["mean_pairwise_risk_weight"], label="Mean risk weight")
    axes[0].plot(daily.index, daily["upper_pairwise_risk_weight"], label="95th percentile")
    axes[0].set_ylabel("Pairwise risk weight")
    axes[0].legend(frameon=False)
    
    axes[1].plot(daily.index, daily["toxic_link_share"], label="Toxic-link share")
    axes[1].plot(daily.index, daily["mean_channel_multiplier"] - 1.0, label="Mean channel multiplier minus one")
    axes[1].set_ylabel("Network constraint")
    axes[1].set_xlabel("Date")
    axes[1].legend(frameon=False)

    for axis in axes:
        axis.grid(alpha=0.25)
        
    figure.suptitle("Counterparty and connectedness constraints")
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    print(f"Generated PNG: {output_path.resolve()}")

if __name__ == "__main__":
    build_stress_to_constraints(input_root=DEFAULT_OUTPUT_ROOT)
