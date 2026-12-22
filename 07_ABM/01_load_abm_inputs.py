from pathlib import Path
from importlib import import_module
from datetime import datetime, timezone
import gc
import numpy as np
import pandas as pd

try:
    core_fsi_inputs_module = import_module("03_funding_stress_index.01_get_FSI_core_inputs")
except ModuleNotFoundError:
    core_fsi_inputs_module = import_module("funding_stress_index.01_get_FSI_core_inputs")

DEFAULT_OUTPUT_ROOT = core_fsi_inputs_module.DEFAULT_OUTPUT_ROOT

STRESS_CONSTRAINT_PANEL_FILE = DEFAULT_OUTPUT_ROOT / "35_stress_constraint_panel.csv"
AGENT_CLASS_CONSTRAINT_PANEL_FILE = DEFAULT_OUTPUT_ROOT / "36_agent_class_constraint_panel.csv"
ASSET_CLASS_CONSTRAINT_PANEL_FILE = DEFAULT_OUTPUT_ROOT / "37_asset_class_constraint_panel.csv"
COUNTERPARTY_CONSTRAINT_PANEL_FILE = DEFAULT_OUTPUT_ROOT / "38_counterparty_constraint_panel.csv"

CONNECTEDNESS_INPUT_PANEL_FILE = DEFAULT_OUTPUT_ROOT / "25_connectedness_input_panel.csv"
PAIRWISE_CONNECTEDNESS_FILE = DEFAULT_OUTPUT_ROOT / "30_pairwise_connectedness_matrices.csv"
TOTAL_CONNECTEDNESS_FILE = DEFAULT_OUTPUT_ROOT / "26_total_connectedness_index.csv"

ABM_MASTER_STATE_PANEL_FILE = DEFAULT_OUTPUT_ROOT / "40_abm_master_state_panel.csv"
ABM_PUBLIC_STATE_PANEL_FILE = DEFAULT_OUTPUT_ROOT / "40_abm_public_state_panel.csv"
ABM_AGENT_CLASS_LOOKUP_FILE = DEFAULT_OUTPUT_ROOT / "40_abm_agent_class_constraint_lookup.csv"
ABM_ASSET_CLASS_LOOKUP_FILE = DEFAULT_OUTPUT_ROOT / "40_abm_asset_class_constraint_lookup.csv"
ABM_COUNTERPARTY_LOOKUP_FILE = DEFAULT_OUTPUT_ROOT / "40_abm_counterparty_constraint_lookup.csv"
ABM_CONNECTEDNESS_MATRIX_LOOKUP_FILE = DEFAULT_OUTPUT_ROOT / "40_abm_connectedness_matrix_lookup.csv"
ABM_INPUT_VALIDATION_SUMMARY_FILE = DEFAULT_OUTPUT_ROOT / "41_abm_input_validation_summary.csv"
ABM_INPUT_MANIFEST_FILE = DEFAULT_OUTPUT_ROOT / "41_abm_input_manifest.csv"
ABM_LOOKUP_MANIFEST_FILE = DEFAULT_OUTPUT_ROOT / "41_abm_lookup_manifest.csv"

# non-core continuous public information may bridge an isolated data gap, but
# never for more than one trading week. core constraint targets are not filled.
PUBLIC_SIGNAL_FILL_LIMIT_TICKS = 5
PAIRWISE_CONNECTEDNESS_INPUT_UNIT = "percent_of_forecast_error_variance"


SYSTEM_REQUIRED_COLUMNS = [
    "target_funding_cost_multiplier",
    "target_collateral_haircut_multiplier",
    "target_leverage_limit_multiplier",
    "target_margin_requirement_multiplier",
    "target_market_depth_multiplier",
    "target_cash_buffer_requirement_multiplier",
    "mean_channel_lending_capacity_multiplier",
    "target_funding_provider_rollover_multiplier",
    "target_policy_support_multiplier",
    "target_fundamental_investor_demand_multiplier",
    "liquidity_hoarding_pressure",
    "forced_sale_pressure_score",
]

PUBLIC_STATE_PRIORITY_COLUMNS = [
    "FundSI_std",
    "threshold_regime",
    "threshold_crisis_indicator",
    "threshold_recovery_indicator",
    "threshold_crisis_probability",
    "hmm_regime",
    "hmm_crisis_indicator",
    "hmm_crisis_probability",
    "hmm_available_indicator",
    "total_connectedness_index",
    "tci_velocity_3d",
    "tci_velocity_5d",
    "systemic_contagion_trigger",
    "contagion_velocity",
    "stress_intensity_score",
    "connectedness_amplifier",
    "constraint_intensity",
    "connectedness_valid_indicator",
    "abm_warmup_indicator",
    "any_abm_shock_indicator",
]

EXPECTED_ACTIVE_AGENT_GROUPS = [
    "leveraged_financial_institution",
    "investment_fund",
    "liquidity_provider",
]

EXPECTED_REDUCED_FORM_MECHANISMS = [
    "funding_provider",
    "policy_authority",
    "fundamental_investor",
]

EXPECTED_AGENT_CLASSES = [
    "Commercial Bank",
    "Shadow Bank",
    "Broker-Dealer",
    "Insurer",
    "Investment Fund",
    "Liquidity Provider",
    "Funding Provider",
    "Policy Authority",
    "Fundamental Investor",
]

EXPECTED_ASSET_CLASSES = [
    "Credit-Sensitive Asset",
    "Financial-Sector Equity Asset",
    "Real Estate / Collateral-Sensitive Asset",
    "Broad Risky Asset",
    "Safe Asset",
    "Liquidity-Sensitive ETF / Market-Dislocation Asset",
]

ASSET_CLASS_ALIASES = {
    "Credit assets": "Credit-Sensitive Asset",
    "Financial equities": "Financial-Sector Equity Asset",
    "Collateral-sensitive assets": "Real Estate / Collateral-Sensitive Asset",
    "Funding-sensitive assets": "Broad Risky Asset",
    "Safe assets": "Safe Asset",
    "Liquidity-sensitive ETF / market-dislocation asset": "Liquidity-Sensitive ETF / Market-Dislocation Asset",
    "Liquidity-sensitive ETF asset": "Liquidity-Sensitive ETF / Market-Dislocation Asset",
}

def make_run_id(prefix: str = "abm_input") -> str:

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{timestamp}"


def read_csv_resilient(input_path: str | Path) -> pd.DataFrame:

    input_path = Path(input_path)
    gc.collect()

    if input_path.suffix.lower() == ".parquet":
        return pd.read_parquet(input_path)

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


def write_csv_chunked(df: pd.DataFrame, output_path: str | Path, chunksize: int = 250) -> None:
    """Write CSV output in chunks to avoid large string-formatting allocations."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, chunksize=chunksize)


def load_required_csv(input_root: str | Path, filename: str, date_col: str = "Dates") -> pd.DataFrame:
    """Load a required ABM input CSV (preferring a newer .parquet sibling if present)."""

    path = Path(input_root).expanduser() / filename
    parquet_path = path.with_suffix(".parquet")
    if parquet_path.exists():
        path = parquet_path

    if not path.exists():
        raise FileNotFoundError(f"Required ABM input file not found: {path}")

    df = read_csv_resilient(path)

    if date_col not in df.columns:
        raise ValueError(f"Required date column '{date_col}' missing from {path}")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    if df[date_col].isna().any():
        raise ValueError(f"Required input contains missing or invalid dates: {path}")
    df = df.sort_values(date_col)

    print(f"Loaded required ABM input: {path}")

    return df


def load_optional_csv(input_root: str | Path, filename: str, date_col: str = "Dates") -> pd.DataFrame | None:
    """Load an optional ABM input CSV if it is available (preferring a newer .parquet sibling)."""

    path = Path(input_root).expanduser() / filename
    parquet_path = path.with_suffix(".parquet")
    if parquet_path.exists():
        path = parquet_path

    if not path.exists():
        print(f"Optional ABM input not found: {path}")
        return None

    df = read_csv_resilient(path)

    if date_col not in df.columns:
        print(f"Optional ABM input ignored because date column is missing: {path}")
        return None

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df[df[date_col].notna()].copy()
    df = df.sort_values(date_col)

    print(f"Loaded optional ABM input: {path}")

    return df


def load_abm_constraint_inputs(
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
    date_col: str = "Dates",
) -> dict[str, pd.DataFrame | None]:
    """Load all empirical and constraint inputs required by the ABM input layer."""

    input_root = Path(input_root).expanduser()

    return {
        "system_constraints": load_required_csv(input_root, STRESS_CONSTRAINT_PANEL_FILE.name, date_col),
        "agent_class_constraints": load_required_csv(input_root, AGENT_CLASS_CONSTRAINT_PANEL_FILE.name, date_col),
        "asset_class_constraints": load_required_csv(input_root, ASSET_CLASS_CONSTRAINT_PANEL_FILE.name, date_col),
        "counterparty_constraints": load_required_csv(input_root, COUNTERPARTY_CONSTRAINT_PANEL_FILE.name, date_col),
        "connectedness_input_panel": load_required_csv(input_root, CONNECTEDNESS_INPUT_PANEL_FILE.name, date_col),
        "pairwise_connectedness": load_required_csv(input_root, PAIRWISE_CONNECTEDNESS_FILE.name, date_col),
        "total_connectedness": load_required_csv(input_root, TOTAL_CONNECTEDNESS_FILE.name, date_col),
    }


def validate_required_columns(df: pd.DataFrame, required_columns: list[str], dataset_name: str) -> pd.DataFrame:
    """Validate that required columns are present."""

    rows = []

    for col in required_columns:
        present = col in df.columns
        rows.append({
            "dataset": dataset_name,
            "check": f"required_column_{col}",
            "status": "pass" if present else "fail",
            "value": present,
            "message": "Column present." if present else f"Missing required column: {col}",
        })

    return pd.DataFrame(rows)


def validate_date_continuity(
    df: pd.DataFrame,
    dataset_name: str,
    date_col: str = "Dates",
    expected_frequency: str = "B",
) -> pd.DataFrame:
    """Validate duplicate dates and business-day continuity."""

    rows = []

    if date_col not in df.columns:
        return pd.DataFrame([{
            "dataset": dataset_name,
            "check": "date_column_presence",
            "status": "fail",
            "value": False,
            "message": f"Missing date column: {date_col}",
        }])

    dates = pd.to_datetime(df[date_col], errors="coerce").dropna().sort_values()

    duplicate_count = int(dates.duplicated().sum())
    rows.append({
        "dataset": dataset_name,
        "check": "duplicate_dates",
        "status": "pass" if duplicate_count == 0 else "warning",
        "value": duplicate_count,
        "message": "No duplicate dates." if duplicate_count == 0 else "Duplicate dates found.",
    })

    if dates.empty:
        rows.append({
            "dataset": dataset_name,
            "check": "date_continuity",
            "status": "fail",
            "value": np.nan,
            "message": "No valid dates found.",
        })
        return pd.DataFrame(rows)

    expected_dates = pd.date_range(start=dates.min(), end=dates.max(), freq=expected_frequency)
    missing_dates = expected_dates.difference(pd.Index(dates.unique()))

    rows.extend([
        {
            "dataset": dataset_name,
            "check": "missing_business_day_ticks",
            "status": "pass" if len(missing_dates) == 0 else "warning",
            "value": len(missing_dates),
            "message": "Missing business-day ticks may reflect market holidays or gaps.",
        },
        {
            "dataset": dataset_name,
            "check": "start_date",
            "status": "info",
            "value": dates.min(),
            "message": "First available date.",
        },
        {
            "dataset": dataset_name,
            "check": "end_date",
            "status": "info",
            "value": dates.max(),
            "message": "Last available date.",
        },
        {
            "dataset": dataset_name,
            "check": "observations",
            "status": "info",
            "value": len(dates),
            "message": "Number of dated observations.",
        },
    ])

    return pd.DataFrame(rows)


def validate_missing_values(df: pd.DataFrame, dataset_name: str, columns: list[str]) -> pd.DataFrame:
    """Validate missingness in selected columns."""

    rows = []

    for col in columns:
        if col not in df.columns:
            continue

        missing_share = df[col].isna().mean()
        rows.append({
            "dataset": dataset_name,
            "check": f"missing_share_{col}",
            "status": "pass" if missing_share == 0 else "warning",
            "value": missing_share,
            "message": f"Missing share for {col}.",
        })

    return pd.DataFrame(rows)


def validate_bounds(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Validate broad numerical bounds for ABM multipliers and triggers."""

    bound_rules = {
        "target_funding_cost_multiplier": (1.0, 5.0),
        "target_collateral_haircut_multiplier": (1.0, 5.0),
        "target_margin_requirement_multiplier": (1.0, 5.0),
        "target_leverage_limit_multiplier": (0.0, 1.0),
        "target_market_depth_multiplier": (0.0, 1.0),
        "target_cash_buffer_requirement_multiplier": (1.0, 5.0),
        "mean_channel_lending_capacity_multiplier": (0.0, 1.0),
        "liquidity_hoarding_pressure": (0.0, 1.0),
        "forced_sale_pressure_score": (0.0, 1.0),
    }

    rows = []

    for col, (lower, upper) in bound_rules.items():
        if col not in df.columns:
            continue

        values = pd.to_numeric(df[col], errors="coerce")
        outside_count = int((values.lt(lower) | values.gt(upper)).fillna(False).sum())

        rows.append({
            "dataset": dataset_name,
            "check": f"bounds_{col}",
            "status": "pass" if outside_count == 0 else "warning",
            "value": outside_count,
            "message": f"Values outside expected range [{lower}, {upper}] for {col}.",
        })

    return pd.DataFrame(rows)


def clean_system_constraints(system_constraints: pd.DataFrame, date_col: str = "Dates") -> pd.DataFrame:
    """Validate the complete system target panel without repairing core data."""

    output = system_constraints.copy()
    if date_col not in output.columns:
        raise ValueError(f"System constraints must contain '{date_col}'.")

    output[date_col] = pd.to_datetime(output[date_col], errors="coerce")
    if output[date_col].isna().any():
        raise ValueError("System constraints contain missing or invalid dates.")
    if output[date_col].duplicated().any():
        duplicates = output.loc[output[date_col].duplicated(keep=False), date_col].dt.strftime("%Y-%m-%d").unique().tolist()
        raise ValueError(f"Duplicate system constraint dates: {duplicates[:10]}")

    if "tick_id" not in output.columns:
        raise ValueError("System constraints must contain 'tick_id'.")
    tick_values = pd.to_numeric(output["tick_id"], errors="coerce")
    if tick_values.isna().any() or not np.isfinite(tick_values).all():
        raise ValueError("System constraint tick_id contains missing or non-finite values.")
    if not np.equal(tick_values, np.floor(tick_values)).all():
        raise ValueError("System constraint tick_id must contain integers.")

    output["tick_id"] = tick_values.astype(int)
    output = output.sort_values(date_col).reset_index(drop=True)
    if output["tick_id"].duplicated().any():
        duplicates = output.loc[output["tick_id"].duplicated(keep=False), "tick_id"].unique().tolist()
        raise ValueError(f"Duplicate system constraint tick_id values: {duplicates[:10]}")
    tick_differences = output["tick_id"].diff().dropna()
    if not tick_differences.eq(1).all():
        raise ValueError(
            "System constraint tick_id must be strictly increasing, consecutive, "
            "and aligned with sorted dates."
        )

    missing_columns = [col for col in SYSTEM_REQUIRED_COLUMNS if col not in output.columns]
    if missing_columns:
        raise ValueError(f"Missing core ABM target columns: {missing_columns}")

    output[SYSTEM_REQUIRED_COLUMNS] = output[SYSTEM_REQUIRED_COLUMNS].apply(
        pd.to_numeric,
        errors="coerce",
    )
    nonfinite = ~np.isfinite(output[SYSTEM_REQUIRED_COLUMNS])
    missing = output[SYSTEM_REQUIRED_COLUMNS].isna().any() | nonfinite.any()
    if missing.any():
        raise ValueError(
            f"Missing or non-finite core ABM targets: {missing[missing].index.tolist()}"
        )

    if "connectedness_valid_indicator" not in output.columns:
        raise ValueError("System constraints must contain connectedness_valid_indicator.")
    connectedness_valid = pd.to_numeric(
        output["connectedness_valid_indicator"], errors="coerce"
    )
    if connectedness_valid.isna().any() or not np.isfinite(connectedness_valid).all():
        raise ValueError("connectedness_valid_indicator must be complete and finite.")
    if not connectedness_valid.isin([0, 1]).all():
        raise ValueError("connectedness_valid_indicator must be binary.")
    output["connectedness_valid_indicator"] = connectedness_valid.astype(int)

    if "calendar_days_since_previous_tick" not in output.columns:
        output["calendar_days_since_previous_tick"] = output[date_col].diff().dt.days.fillna(0).astype(int)

    event_columns = [
        "threshold_crisis_indicator",
        "threshold_recovery_indicator",
        "hmm_crisis_indicator",
        "systemic_contagion_trigger",
        "any_abm_shock_indicator",
        "abm_warmup_indicator",
    ]

    for col in event_columns:
        if col in output.columns:
            output[col] = pd.to_numeric(output[col], errors="coerce").fillna(0.0)

    continuous_public_columns = [
        "FundSI_std",
        "threshold_crisis_probability",
        "hmm_crisis_probability",
        "total_connectedness_index",
        "tci_velocity_3d",
        "tci_velocity_5d",
        "tci_velocity_score_3d",
        "tci_velocity_score_5d",
        "contagion_velocity",
        "connectedness_amplifier",
        "stress_intensity_score",
        "constraint_intensity",
    ]
    for col in continuous_public_columns:
        if col in output.columns:
            output[col] = pd.to_numeric(output[col], errors="coerce").ffill(
                limit=PUBLIC_SIGNAL_FILL_LIMIT_TICKS
            )

    if "threshold_regime" in output.columns:
        output["threshold_regime"] = output["threshold_regime"].ffill(
            limit=PUBLIC_SIGNAL_FILL_LIMIT_TICKS
        ).fillna("unknown")
    if "hmm_regime" in output.columns:
        output["hmm_regime"] = output["hmm_regime"].ffill(
            limit=PUBLIC_SIGNAL_FILL_LIMIT_TICKS
        ).fillna("unavailable")

    return output


def build_public_state_panel(
    system_constraints: pd.DataFrame,
    connectedness_input_panel: pd.DataFrame | None = None,
    total_connectedness: pd.DataFrame | None = None,
    date_col: str = "Dates",
) -> pd.DataFrame:
    """
    Build the public empirical state panel observed by agents.

    The implementation states that agents observe FundSI, crisis probability,
    total connectedness, the connectedness matrix and category stress signals.
    This function creates the time-indexed public-state feed excluding the full
    pairwise matrix, which is stored separately as a lookup table.
    """

    base_cols = [
        date_col, "tick_id", "empirical_information_date",
        "target_effective_date", "empirical_information_lag_ticks",
    ]
    category_stress_cols = [
        col for col in system_constraints.columns if col.startswith("S_")
    ]
    available_base_cols = [
        col for col in base_cols + PUBLIC_STATE_PRIORITY_COLUMNS + category_stress_cols
        if col in system_constraints.columns
    ]

    public_state = system_constraints[available_base_cols].copy()
    public_state[date_col] = pd.to_datetime(public_state[date_col], errors="coerce")

    if connectedness_input_panel is not None and not connectedness_input_panel.empty:
        connectedness_input_panel = connectedness_input_panel.copy()
        connectedness_input_panel[date_col] = pd.to_datetime(connectedness_input_panel[date_col], errors="coerce")

        stress_cols = [
            col for col in connectedness_input_panel.columns
            if col.startswith("LEVEL_")
            or col.startswith("DELTA_")
            or col.startswith("DC_")
            or col.startswith("SHOCK_")
        ]

        keep_cols = [date_col] + stress_cols
        keep_cols = [col for col in keep_cols if col in connectedness_input_panel.columns]

        # connectedness inputs dated t are end-of-t estimates. shift their
        # public feed so agents first observe them on tick t+1.
        connectedness_input_panel = connectedness_input_panel.sort_values(date_col)
        connectedness_input_panel[stress_cols] = connectedness_input_panel[stress_cols].shift(1)
        if len(connectedness_input_panel):
            connectedness_input_panel.loc[connectedness_input_panel.index[0], stress_cols] = 0.0

        public_state = public_state.merge(
            connectedness_input_panel[keep_cols],
            on=date_col,
            how="left",
        )

    if total_connectedness is not None and not total_connectedness.empty:
        total_connectedness = total_connectedness.copy()
        total_connectedness[date_col] = pd.to_datetime(total_connectedness[date_col], errors="coerce")

        keep_cols = [
            date_col,
            "total_connectedness_index",
            "tci_velocity_3d",
            "tci_velocity_5d",
            "tci_velocity_trigger_3d",
            "tci_velocity_trigger_5d",
            "systemic_contagion_trigger",
            "contagion_velocity",
        ]
        keep_cols = [col for col in keep_cols if col in total_connectedness.columns]

        duplicate_cols = [col for col in keep_cols if col != date_col and col in public_state.columns]
        total_connectedness_local = total_connectedness[keep_cols].drop(columns=duplicate_cols, errors="ignore")

        value_cols = [col for col in total_connectedness_local.columns if col != date_col]
        total_connectedness_local = total_connectedness_local.sort_values(date_col)
        total_connectedness_local[value_cols] = total_connectedness_local[value_cols].shift(1)
        if len(total_connectedness_local):
            total_connectedness_local.loc[total_connectedness_local.index[0], value_cols] = 0.0

        if len(total_connectedness_local.columns) > 1:
            public_state = public_state.merge(
                total_connectedness_local,
                on=date_col,
                how="left",
            )

    if "threshold_crisis_probability" in public_state.columns:
        threshold_probability = pd.to_numeric(
            public_state["threshold_crisis_probability"], errors="coerce"
        ).fillna(0).clip(lower=0, upper=1)
    else:
        threshold_probability = pd.Series(0.0, index=public_state.index)

    if "hmm_crisis_probability" in public_state.columns:
        hmm_probability = pd.to_numeric(
            public_state["hmm_crisis_probability"], errors="coerce"
        ).clip(lower=0, upper=1)
        if "hmm_available_indicator" in public_state.columns:
            hmm_available = pd.to_numeric(
                public_state["hmm_available_indicator"], errors="coerce"
            ).fillna(0).astype(bool)
            hmm_probability = hmm_probability.where(hmm_available)
        public_state["public_crisis_probability"] = hmm_probability.fillna(threshold_probability)
    else:
        public_state["public_crisis_probability"] = threshold_probability

    public_state = public_state.sort_values(date_col)
    shock_cols = [col for col in public_state.columns if col.startswith("SHOCK_")]
    trigger_cols = [
        col for col in public_state.columns
        if col.endswith("_indicator") or col.endswith("_trigger")
    ]
    event_cols = list(dict.fromkeys(shock_cols + trigger_cols))
    for col in event_cols:
        public_state[col] = pd.to_numeric(public_state[col], errors="coerce").fillna(0.0)

    no_carry_cols = {
        date_col,
        "tick_id",
        "empirical_information_date",
        "target_effective_date",
        "empirical_information_lag_ticks",
        *event_cols,
    }
    bounded_cols = [col for col in public_state.columns if col not in no_carry_cols]
    public_state[bounded_cols] = public_state[bounded_cols].ffill(
        limit=PUBLIC_SIGNAL_FILL_LIMIT_TICKS
    )

    return public_state


def standardise_asset_class_name(value: object) -> str:
    """Map only explicit aliases to the six canonical implementation classes."""

    value_str = str(value).strip()

    if value_str in EXPECTED_ASSET_CLASSES:
        return value_str

    if value_str in ASSET_CLASS_ALIASES:
        return ASSET_CLASS_ALIASES[value_str]

    raise ValueError(
        f"Unknown asset class label: {value_str!r}. "
        "Use a canonical class name or an explicit ASSET_CLASS_ALIASES entry."
    )


def normalise_asset_class_constraints(
    asset_class_constraints: pd.DataFrame | None,
    system_constraints: pd.DataFrame,
    date_col: str = "Dates",
) -> pd.DataFrame | None:
    """Validate and canonicalise the six required asset classes without synthesis."""

    if asset_class_constraints is None or asset_class_constraints.empty:
        raise ValueError("Asset-class constraints are empty; all six classes are required.")

    df = asset_class_constraints.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    if "asset_class" not in df.columns:
        raise ValueError("Asset-class constraints must contain an 'asset_class' column.")

    df["asset_class"] = df["asset_class"].map(standardise_asset_class_name)

    existing = set(df["asset_class"].dropna().astype(str).unique())
    missing_asset_classes = [asset for asset in EXPECTED_ASSET_CLASSES if asset not in existing]

    if missing_asset_classes:
        raise ValueError(f"Missing required asset classes: {missing_asset_classes}")

    missing_by_date = {
        date_value: [asset for asset in EXPECTED_ASSET_CLASSES if asset not in set(group["asset_class"])]
        for date_value, group in df.groupby(date_col, dropna=False)
        if set(group["asset_class"]) != set(EXPECTED_ASSET_CLASSES)
    }
    if missing_by_date:
        first_date, missing = next(iter(missing_by_date.items()))
        raise ValueError(
            f"Missing required asset classes on {first_date}: {missing}. "
            f"Affected dates: {len(missing_by_date)}"
        )

    return df.sort_values([date_col, "asset_class"])


def summarise_agent_class_constraints(agent_class_constraints: pd.DataFrame | None, date_col: str = "Dates") -> pd.DataFrame | None:
    """Collapse agent-class constraints into date-level diagnostics."""

    if agent_class_constraints is None or agent_class_constraints.empty:
        return None

    df = agent_class_constraints.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    candidate_columns = {
        "agent_target_funding_cost_multiplier": "mean",
        "agent_target_leverage_limit_multiplier": "min",
    }

    aggregation = {col: method for col, method in candidate_columns.items() if col in df.columns}

    if not aggregation:
        return None

    output = df.groupby(date_col, as_index=False).agg(aggregation)

    return output.rename(columns={
        "agent_target_funding_cost_multiplier": "mean_agent_target_funding_cost_multiplier",
        "agent_target_leverage_limit_multiplier": "min_agent_target_leverage_limit_multiplier",
    })


def summarise_asset_class_constraints(asset_class_constraints: pd.DataFrame | None, date_col: str = "Dates") -> pd.DataFrame | None:
    """Collapse asset-class constraints into date-level diagnostics."""

    if asset_class_constraints is None or asset_class_constraints.empty:
        return None

    df = asset_class_constraints.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    candidate_columns = {
        "asset_target_market_depth_multiplier": "min",
        "asset_target_collateral_haircut_multiplier": "max",
        "asset_target_margin_requirement_multiplier": "max",
        "forced_sale_pressure_score": "max",
    }

    aggregation = {col: method for col, method in candidate_columns.items() if col in df.columns}

    if not aggregation:
        return None

    output = df.groupby(date_col, as_index=False).agg(aggregation)

    return output.rename(columns={
        "asset_target_market_depth_multiplier": "min_asset_target_market_depth_multiplier",
        "asset_target_collateral_haircut_multiplier": "max_asset_target_collateral_haircut_multiplier",
        "asset_target_margin_requirement_multiplier": "max_asset_target_margin_requirement_multiplier",
        "forced_sale_pressure_score": "max_asset_forced_sale_pressure",
    })


def summarise_counterparty_constraints(counterparty_constraints: pd.DataFrame | None, date_col: str = "Dates") -> pd.DataFrame | None:
    """Collapse pairwise counterparty constraints into date-level diagnostics."""

    if counterparty_constraints is None or counterparty_constraints.empty:
        return None

    df = counterparty_constraints.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    candidate_columns = {
        "toxic_link_flag": "mean",
        "pairwise_risk_weight": "mean",
        "connectedness_channel_multiplier": "mean",
    }

    aggregation = {col: method for col, method in candidate_columns.items() if col in df.columns}

    if not aggregation:
        return None

    output = df.groupby(date_col, as_index=False).agg(aggregation)

    return output.rename(columns={
        "toxic_link_flag": "mean_toxic_link_share",
        "pairwise_risk_weight": "mean_pairwise_risk_weight",
        "connectedness_channel_multiplier": "mean_connectedness_channel_multiplier",
    })


def clean_pairwise_connectedness(
    pairwise_connectedness: pd.DataFrame | None,
    date_col: str = "Dates",
    target_dates: pd.Series | None = None,
) -> pd.DataFrame | None:


    if pairwise_connectedness is None or pairwise_connectedness.empty:
        raise ValueError("Pairwise connectedness input is empty.")

    df = pairwise_connectedness.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df[df[date_col].notna()].copy()

    if target_dates is not None:
        ordered_dates = (
            pd.Series(pd.to_datetime(target_dates, errors="coerce"))
            .dropna().drop_duplicates().sort_values()
        )
        next_date = dict(zip(ordered_dates.iloc[:-1], ordered_dates.iloc[1:]))
        df["empirical_information_date"] = df[date_col]
        df[date_col] = df["empirical_information_date"].map(next_date)
        df["target_effective_date"] = df[date_col]
        df["empirical_information_lag_ticks"] = 1
        df = df[df[date_col].notna()].copy()

    required = {"receiver", "transmitter", "connectedness"}
    if not required.issubset(df.columns):
        raise ValueError(
            "Pairwise connectedness lookup missing required columns: "
            f"{sorted(required.difference(df.columns))}"
        )

    df["connectedness"] = pd.to_numeric(df["connectedness"], errors="coerce")
    if df["connectedness"].isna().any() or not np.isfinite(df["connectedness"]).all():
        raise ValueError("Pairwise connectedness contains missing or non-finite values.")
    if not df["connectedness"].between(0.0, 100.0).all():
        raise ValueError(
            "Pairwise connectedness must be in percentage-point units on [0, 100] "
            "before division by 100."
        )
    self_links = df["receiver"].astype(str).eq(df["transmitter"].astype(str))
    if self_links.any():
        raise ValueError(
            f"Pairwise category network contains {int(self_links.sum())} unintended self-links."
        )
    if df.duplicated([date_col, "receiver", "transmitter"]).any():
        raise ValueError("Pairwise category network contains duplicate date/receiver/transmitter keys.")

    df["connectedness_weight"] = (df["connectedness"] / 100.0).clip(lower=0.0, upper=1.0)
    df["connectedness_input_unit"] = PAIRWISE_CONNECTEDNESS_INPUT_UNIT
    df["connectedness_weight_unit"] = "proportion"
    df["is_self_link"] = 0

    return df.sort_values([date_col, "receiver", "transmitter"])


def build_abm_master_state_panel(
    system_constraints: pd.DataFrame,
    agent_class_constraints: pd.DataFrame | None = None,
    asset_class_constraints: pd.DataFrame | None = None,
    counterparty_constraints: pd.DataFrame | None = None,
    connectedness_input_panel: pd.DataFrame | None = None,
    total_connectedness: pd.DataFrame | None = None,
    date_col: str = "Dates",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the master ABM state panel and the public empirical state panel."""

    master = clean_system_constraints(system_constraints, date_col=date_col)

    public_state_panel = build_public_state_panel(
        system_constraints=master,
        connectedness_input_panel=connectedness_input_panel,
        total_connectedness=total_connectedness,
        date_col=date_col,
    )

    summaries = [
        summarise_agent_class_constraints(agent_class_constraints, date_col=date_col),
        summarise_asset_class_constraints(asset_class_constraints, date_col=date_col),
        summarise_counterparty_constraints(counterparty_constraints, date_col=date_col),
    ]

    for summary_df in summaries:
        if summary_df is None or summary_df.empty:
            continue

        master = master.merge(summary_df, on=date_col, how="left")

    public_summary_cols = [
        col for col in [
            date_col,
            "public_crisis_probability",
            "total_connectedness_index",
            "tci_velocity_5d",
            "systemic_contagion_trigger",
        ]
        if col in public_state_panel.columns and col not in master.columns
    ]

    if len(public_summary_cols) > 1:
        master = master.merge(public_state_panel[public_summary_cols], on=date_col, how="left")

    master = master.sort_values(date_col)
    master["abm_tick"] = pd.to_numeric(master["tick_id"], errors="coerce").astype(int)

    if "forced_sale_pressure_score" in master.columns and "liquidity_hoarding_pressure" in master.columns:
        master["abm_any_behavioural_pressure"] = pd.concat([
            pd.to_numeric(master["forced_sale_pressure_score"], errors="coerce"),
            pd.to_numeric(master["liquidity_hoarding_pressure"], errors="coerce"),
        ], axis=1).max(axis=1).fillna(0.0)

    if "constraint_intensity" in master.columns:
        master["abm_constraint_state"] = pd.cut(
            pd.to_numeric(master["constraint_intensity"], errors="coerce").fillna(0),
            bins=[-np.inf, 0.25, 0.60, 0.90, np.inf],
            labels=["low", "moderate", "high", "severe"],
        ).astype(str)
    else:
        master["abm_constraint_state"] = "unknown"

    public_signal_columns = [
        col for col in PUBLIC_STATE_PRIORITY_COLUMNS
        if col in public_state_panel.columns
        and col not in {"connectedness_valid_indicator", "abm_warmup_indicator"}
    ]
    if public_signal_columns:
        usable_public_rows = public_state_panel[public_signal_columns].notna().any(axis=1)
    else:
        usable_public_rows = pd.Series(False, index=public_state_panel.index)
    if "empirical_information_date" in public_state_panel.columns:
        usable_public_rows &= pd.to_datetime(
            public_state_panel["empirical_information_date"], errors="coerce"
        ).notna()
    public_dates = set(
        public_state_panel.loc[usable_public_rows, date_col].dropna().unique()
    )
    master["abm_public_state_available"] = master[date_col].isin(public_dates).astype("int8")
    master["abm_connectedness_matrix_lookup_available"] = 0

    return master, public_state_panel


def apply_lookup_availability_flags(
    master_state_panel: pd.DataFrame,
    public_state_panel: pd.DataFrame,
    connectedness_matrix_lookup: pd.DataFrame | None,
    date_col: str = "Dates",
) -> pd.DataFrame:
    """Set lookup availability from exact effective-date coverage per tick."""

    master = master_state_panel.copy()
    master_dates = pd.to_datetime(master[date_col], errors="coerce")

    if public_state_panel is None or public_state_panel.empty or date_col not in public_state_panel.columns:
        public_dates: set = set()
    else:
        public_dates = set(
            pd.to_datetime(public_state_panel[date_col], errors="coerce")
            .dropna().unique()
        )
        if "abm_public_state_available" in master.columns:
            internally_available_dates = set(
                master.loc[
                    pd.to_numeric(master["abm_public_state_available"], errors="coerce").fillna(0).eq(1),
                    date_col,
                ].dropna().unique()
            )
            public_dates &= internally_available_dates

    if connectedness_matrix_lookup is None or connectedness_matrix_lookup.empty or date_col not in connectedness_matrix_lookup.columns:
        matrix_dates: set = set()
    else:
        matrix_dates = set(
            pd.to_datetime(connectedness_matrix_lookup[date_col], errors="coerce")
            .dropna().unique()
        )

    master["abm_public_state_available"] = master_dates.isin(public_dates).astype("int8")
    master["abm_connectedness_matrix_lookup_available"] = master_dates.isin(matrix_dates).astype("int8")
    return master


def build_abm_input_manifest(master_state_panel: pd.DataFrame, date_col: str = "Dates") -> pd.DataFrame:
    """Build a manifest describing master-state-panel columns."""

    descriptions = {
        "abm_tick": "Sequential ABM tick identifier.",
        "empirical_information_date": "End-of-day empirical source date t used for this row's targets.",
        "target_effective_date": "ABM date t+1 on which the lagged empirical targets become effective.",
        "empirical_information_lag_ticks": "Number of ordered ABM ticks between empirical estimation and target use.",
        "target_funding_cost_multiplier": "Mapped funding-cost target; realised agent values adjust statefully.",
        "target_collateral_haircut_multiplier": "Mapped haircut target; realised asset values adjust statefully.",
        "target_leverage_limit_multiplier": "Mapped leverage-capacity target; realised agent limits adjust statefully.",
        "target_margin_requirement_multiplier": "Mapped margin target; realised asset margins adjust statefully.",
        "target_market_depth_multiplier": "Mapped depth target; realised asset depth adjusts statefully.",
        "target_cash_buffer_requirement_multiplier": "Mapped cash-buffer target; realised agent requirements adjust statefully.",
        "mean_channel_lending_capacity_multiplier": "Diagnostic mean channel lending-capacity target; actual limits are calculated on bilateral agent exposures.",
        "target_funding_provider_rollover_multiplier": "Mapped funding-provider rollover target.",
        "target_policy_support_multiplier": "Mapped policy-support target.",
        "target_fundamental_investor_demand_multiplier": "Mapped fundamental-investor demand target.",
        "liquidity_hoarding_pressure": "Diagnostic liquidity pressure; agent behaviour remains heterogeneous.",
        "forced_sale_pressure_score": "Diagnostic sale pressure; actual sales require balance-sheet breaches.",
        "abm_any_behavioural_pressure": "Maximum mapped behavioural pressure; not a trading decision.",
        "abm_constraint_state": "Discretised constraint state based on constraint intensity.",
        "public_crisis_probability": "Public crisis probability used in agent belief updating.",
        "abm_public_state_available": "One if public empirical state variables are available.",
        "abm_connectedness_matrix_lookup_available": "One if the lagged stress-category C_t lookup is available for channel propagation.",
    }

    rows = []

    for col in master_state_panel.columns:
        if col == date_col:
            role = "time_index"
        elif col in SYSTEM_REQUIRED_COLUMNS:
            role = "core_constraint"
        elif col in ["public_crisis_probability", "FundSI_std", "total_connectedness_index"]:
            role = "public_empirical_state"
        elif col.startswith("mean_") or col.startswith("min_") or col.startswith("max_"):
            role = "aggregated_lookup_diagnostic"
        elif col.startswith("abm_"):
            role = "abm_control"
        else:
            role = "state_variable"

        rows.append({
            "column": col,
            "role": role,
            "missing_share": master_state_panel[col].isna().mean(),
            "description": descriptions.get(col, "ABM state or diagnostic variable."),
        })

    return pd.DataFrame(rows)


def build_abm_lookup_manifest(
    agent_class_constraints: pd.DataFrame | None,
    asset_class_constraints: pd.DataFrame | None,
    counterparty_constraints: pd.DataFrame | None,
    pairwise_connectedness: pd.DataFrame | None,
) -> pd.DataFrame:
    """Build a manifest for detailed ABM lookup tables."""

    lookup_specs = [
        {
            "lookup": "agent_class_constraints",
            "file": ABM_AGENT_CLASS_LOOKUP_FILE.name,
            "rows": 0 if agent_class_constraints is None else len(agent_class_constraints),
            "purpose": "Agent-class constraint multipliers for heterogeneous institution responses.",
            "timing": "Already effective at ABM tick t+1; not shifted by this loader.",
        },
        {
            "lookup": "asset_class_constraints",
            "file": ABM_ASSET_CLASS_LOOKUP_FILE.name,
            "rows": 0 if asset_class_constraints is None else len(asset_class_constraints),
            "purpose": "Asset-class market depth, haircut and margin requirement inputs.",
            "timing": "Already effective at ABM tick t+1; not shifted by this loader.",
        },
        {
            "lookup": "counterparty_constraints",
            "file": ABM_COUNTERPARTY_LOOKUP_FILE.name,
            "rows": 0 if counterparty_constraints is None else len(counterparty_constraints),
            "purpose": "Category-channel connectedness multipliers applied to actual bilateral ABM exposures.",
            "timing": "Already effective at ABM tick t+1; not shifted by this loader.",
        },
        {
            "lookup": "connectedness_matrix",
            "file": ABM_CONNECTEDNESS_MATRIX_LOOKUP_FILE.name,
            "rows": 0 if pairwise_connectedness is None else len(pairwise_connectedness),
            "purpose": "Stress-category C_t network mapped by the simulator onto relevant asset and bilateral exposure channels; it is not inherently an asset-to-asset or agent-to-agent network.",
            "timing": "Raw end-of-t file 30 shifted exactly once to ABM tick t+1 by this loader.",
        },
    ]

    return pd.DataFrame(lookup_specs)


def validate_keyed_lookup(
    df: pd.DataFrame | None,
    dataset_name: str,
    key_columns: list[str],
    master_dates: set,
    required_identifiers: set | None = None,
    identifier_column: str | None = None,
    numeric_bounds: dict[str, tuple[float, float]] | None = None,
    date_col: str = "Dates",
) -> pd.DataFrame:
    """Validate keys, calendar coverage, identifiers, finiteness and bounds."""

    rows: list[dict] = []

    def add(check: str, passed: bool, value, message: str) -> None:
        rows.append({
            "dataset": dataset_name,
            "check": check,
            "status": "pass" if passed else "fail",
            "value": value,
            "message": message,
        })

    if df is None or df.empty:
        add("nonempty", False, 0, "Lookup is empty.")
        return pd.DataFrame(rows)

    missing_keys = [col for col in key_columns if col not in df.columns]
    add("key_columns", not missing_keys, ", ".join(missing_keys), "All key columns present." if not missing_keys else f"Missing key columns: {missing_keys}")
    if missing_keys:
        return pd.DataFrame(rows)

    null_keys = int(df[key_columns].isna().any(axis=1).sum())
    add("null_keys", null_keys == 0, null_keys, "No null lookup keys." if null_keys == 0 else "Null lookup keys found.")
    duplicate_keys = int(df.duplicated(key_columns).sum())
    add("unique_keys", duplicate_keys == 0, duplicate_keys, "Lookup keys are unique." if duplicate_keys == 0 else "Duplicate lookup keys found.")

    lookup_dates = set(pd.to_datetime(df[date_col], errors="coerce").dropna().unique())
    uncovered_dates = lookup_dates.difference(master_dates)
    add(
        "dates_within_master_calendar",
        not uncovered_dates,
        len(uncovered_dates),
        "All lookup dates are covered by the master calendar." if not uncovered_dates else f"Lookup dates outside master calendar: {sorted(uncovered_dates)[:5]}",
    )

    if required_identifiers is not None and identifier_column is not None:
        actual = set(df[identifier_column].dropna().astype(str).unique()) if identifier_column in df.columns else set()
        missing_identifiers = required_identifiers.difference(actual)
        unexpected_identifiers = actual.difference(required_identifiers)
        add("required_identifiers", not missing_identifiers, sorted(missing_identifiers), "All required identifiers are present." if not missing_identifiers else f"Missing identifiers: {sorted(missing_identifiers)}")
        add("unexpected_identifiers", not unexpected_identifiers, sorted(unexpected_identifiers), "No unexpected identifiers." if not unexpected_identifiers else f"Unexpected identifiers: {sorted(unexpected_identifiers)}")

        if identifier_column in df.columns:
            identifiers_by_date = df.groupby(date_col)[identifier_column].agg(lambda values: set(values.astype(str)))
            incomplete_dates = identifiers_by_date[identifiers_by_date != required_identifiers]
            add(
                "complete_identifiers_per_date",
                incomplete_dates.empty,
                len(incomplete_dates),
                "Every date contains the complete identifier set." if incomplete_dates.empty else "Some dates do not contain exactly the required identifier set.",
            )

    for col, (lower, upper) in (numeric_bounds or {}).items():
        if col not in df.columns:
            add(f"numeric_column_{col}", False, False, f"Missing numeric column: {col}")
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        finite = values.notna() & np.isfinite(values)
        invalid_count = int((~finite).sum())
        add(f"finite_{col}", invalid_count == 0, invalid_count, f"{col} is finite." if invalid_count == 0 else f"{col} contains missing or non-finite values.")
        outside_count = int((finite & ~values.between(lower, upper)).sum())
        add(f"bounds_{col}", outside_count == 0, outside_count, f"{col} lies within [{lower}, {upper}]." if outside_count == 0 else f"{col} has values outside [{lower}, {upper}].")

    return pd.DataFrame(rows)


def validate_lookup_integrity(
    inputs: dict[str, pd.DataFrame | None],
    master_state_panel: pd.DataFrame,
    asset_class_lookup: pd.DataFrame,
    connectedness_matrix_lookup: pd.DataFrame,
    date_col: str = "Dates",
) -> list[pd.DataFrame]:
    """Validate actual ABM lookup identifiers and economic input contracts."""

    master_dates = set(pd.to_datetime(master_state_panel[date_col], errors="coerce").dropna().unique())
    valid_connectedness_dates = set(
        pd.to_datetime(
            master_state_panel.loc[
                pd.to_numeric(master_state_panel["connectedness_valid_indicator"], errors="coerce").eq(1),
                date_col,
            ],
            errors="coerce",
        ).dropna().unique()
    )
    frames = [
        validate_keyed_lookup(
            master_state_panel,
            "system_constraints",
            [date_col],
            master_dates,
            numeric_bounds={
                "target_funding_cost_multiplier": (1.0, 5.0),
                "target_collateral_haircut_multiplier": (1.0, 5.0),
                "target_leverage_limit_multiplier": (0.0, 1.0),
                "target_margin_requirement_multiplier": (1.0, 5.0),
                "target_market_depth_multiplier": (0.0, 1.0),
                "target_cash_buffer_requirement_multiplier": (1.0, 5.0),
                "mean_channel_lending_capacity_multiplier": (0.0, 1.0),
                "target_funding_provider_rollover_multiplier": (0.10, 1.0),
                "target_policy_support_multiplier": (0.0, 5.0),
                "target_fundamental_investor_demand_multiplier": (0.25, 1.75),
                "liquidity_hoarding_pressure": (0.0, 1.0),
                "forced_sale_pressure_score": (0.0, 1.0),
            },
            date_col=date_col,
        ),
        validate_keyed_lookup(
            inputs["agent_class_constraints"],
            "agent_class_constraints",
            [date_col, "agent_class"],
            master_dates,
            required_identifiers=set(EXPECTED_AGENT_CLASSES),
            identifier_column="agent_class",
            numeric_bounds={
                "agent_target_funding_cost_multiplier": (1.0, 4.0),
                "agent_target_collateral_haircut_multiplier": (1.0, 4.0),
                "agent_target_leverage_limit_multiplier": (0.0, 1.0),
                "agent_target_margin_requirement_multiplier": (1.0, 4.0),
                "agent_target_cash_buffer_requirement_multiplier": (1.0, 4.0),
            },
            date_col=date_col,
        ),
        validate_keyed_lookup(
            asset_class_lookup,
            "asset_class_constraints",
            [date_col, "asset_id"],
            master_dates,
            required_identifiers=set(EXPECTED_ASSET_CLASSES),
            identifier_column="asset_class",
            numeric_bounds={
                "asset_target_market_depth_multiplier": (0.1, 1.0),
                "asset_target_collateral_haircut_multiplier": (0.5, 4.0),
                "asset_target_margin_requirement_multiplier": (0.5, 4.0),
                "asset_target_collateral_haircut": (0.0, 0.95),
                "asset_target_margin_requirement": (0.0, 1.0),
            },
            date_col=date_col,
        ),
        validate_keyed_lookup(
            inputs["counterparty_constraints"],
            "counterparty_constraints",
            [date_col, "receiver", "transmitter"],
            master_dates,
            numeric_bounds={
                "connectedness": (0.0, 100.0),
                "pairwise_risk_weight": (0.0, 1.0),
                "connectedness_channel_multiplier": (1.0, 2.0),
                "toxic_link_flag": (0.0, 1.0),
                "requires_bilateral_exposure": (1.0, 1.0),
            },
            date_col=date_col,
        ),
        validate_keyed_lookup(
            connectedness_matrix_lookup,
            "connectedness_matrix_lookup",
            [date_col, "receiver", "transmitter"],
            master_dates,
            numeric_bounds={
                "connectedness": (0.0, 100.0),
                "connectedness_weight": (0.0, 1.0),
                "is_self_link": (0.0, 0.0),
            },
            date_col=date_col,
        ),
    ]

    for dataset_name, df in [
        ("counterparty_constraints", inputs["counterparty_constraints"]),
        ("connectedness_matrix_lookup", connectedness_matrix_lookup),
    ]:
        self_links = int(df["receiver"].astype(str).eq(df["transmitter"].astype(str)).sum())
        frames.append(pd.DataFrame([{
            "dataset": dataset_name,
            "check": "no_self_links",
            "status": "pass" if self_links == 0 else "fail",
            "value": self_links,
            "message": "No category self-links enter propagation." if self_links == 0 else "Unintended category self-links found.",
        }]))

    coverage_specs = [
        ("agent_class_constraints", inputs["agent_class_constraints"], master_dates),
        ("asset_class_constraints", asset_class_lookup, master_dates),
        ("counterparty_constraints", inputs["counterparty_constraints"], valid_connectedness_dates),
        ("connectedness_matrix_lookup", connectedness_matrix_lookup, valid_connectedness_dates),
    ]
    for dataset_name, df, required_dates in coverage_specs:
        lookup_dates = set(pd.to_datetime(df[date_col], errors="coerce").dropna().unique())
        missing_dates = required_dates.difference(lookup_dates)
        frames.append(pd.DataFrame([{
            "dataset": dataset_name,
            "check": "complete_required_date_coverage",
            "status": "pass" if not missing_dates else "fail",
            "value": len(missing_dates),
            "message": "All required effective dates are covered." if not missing_dates else f"Missing required effective dates: {sorted(missing_dates)[:5]}",
        }]))

    counterparty = inputs["counterparty_constraints"]
    counterparty_risk = pd.to_numeric(counterparty["pairwise_risk_weight"], errors="coerce")
    counterparty_connectedness = pd.to_numeric(counterparty["connectedness"], errors="coerce")
    counterparty_multiplier = pd.to_numeric(counterparty["connectedness_channel_multiplier"], errors="coerce")
    risk_scale_error = (counterparty_risk - counterparty_connectedness / 100.0).abs()
    multiplier_error = (counterparty_multiplier - (1.0 + counterparty_risk)).abs()
    frames.extend([
        pd.DataFrame([{
            "dataset": "counterparty_constraints",
            "check": "connectedness_percent_to_risk_weight",
            "status": "pass" if risk_scale_error.le(1e-10).all() else "fail",
            "value": float(risk_scale_error.max()),
            "message": "pairwise_risk_weight equals connectedness / 100." if risk_scale_error.le(1e-10).all() else "Counterparty connectedness units do not match percentage-point scaling.",
        }]),
        pd.DataFrame([{
            "dataset": "counterparty_constraints",
            "check": "risk_weight_to_channel_multiplier",
            "status": "pass" if multiplier_error.le(1e-10).all() else "fail",
            "value": float(multiplier_error.max()),
            "message": "connectedness_channel_multiplier equals 1 + pairwise_risk_weight." if multiplier_error.le(1e-10).all() else "Channel multiplier is inconsistent with the pairwise risk weight.",
        }]),
    ])

    raw_scale_error = (
        pd.to_numeric(connectedness_matrix_lookup["connectedness_weight"], errors="coerce")
        - pd.to_numeric(connectedness_matrix_lookup["connectedness"], errors="coerce") / 100.0
    ).abs()
    declared_units = connectedness_matrix_lookup["connectedness_input_unit"].eq(
        PAIRWISE_CONNECTEDNESS_INPUT_UNIT
    )
    frames.extend([
        pd.DataFrame([{
            "dataset": "connectedness_matrix_lookup",
            "check": "connectedness_percent_to_weight",
            "status": "pass" if raw_scale_error.le(1e-10).all() else "fail",
            "value": float(raw_scale_error.max()),
            "message": "connectedness_weight equals raw connectedness / 100." if raw_scale_error.le(1e-10).all() else "Raw connectedness units do not support division by 100.",
        }]),
        pd.DataFrame([{
            "dataset": "connectedness_matrix_lookup",
            "check": "declared_connectedness_units",
            "status": "pass" if declared_units.all() else "fail",
            "value": int((~declared_units).sum()),
            "message": f"Raw C_t is declared as {PAIRWISE_CONNECTEDNESS_INPUT_UNIT}." if declared_units.all() else "Raw C_t unit declaration is missing or inconsistent.",
        }]),
    ])

    return frames


def validate_effective_timing_contract(
    frame: pd.DataFrame,
    dataset_name: str,
    ordered_master_dates: pd.Series,
    date_col: str = "Dates",
) -> pd.DataFrame:
    """Enforce the one-tick causal timing metadata used by files 35--38."""

    required = [
        date_col,
        "empirical_information_date",
        "target_effective_date",
        "empirical_information_lag_ticks",
    ]
    missing_columns = [col for col in required if col not in frame.columns]
    if missing_columns:
        return pd.DataFrame([{
            "dataset": dataset_name,
            "check": "timing_columns",
            "status": "fail",
            "value": ", ".join(missing_columns),
            "message": f"Missing timing columns: {missing_columns}",
        }])

    local = frame[required].copy()
    for col in [date_col, "empirical_information_date", "target_effective_date"]:
        local[col] = pd.to_datetime(local[col], errors="coerce")
    master_dates = pd.Series(pd.to_datetime(ordered_master_dates, errors="coerce")).dropna().drop_duplicates().sort_values()
    previous_date = dict(zip(master_dates.iloc[1:], master_dates.iloc[:-1]))
    expected_information = local[date_col].map(previous_date)
    effective_matches = local["target_effective_date"].eq(local[date_col])
    lag_values = pd.to_numeric(local["empirical_information_lag_ticks"], errors="coerce")
    lag_matches = lag_values.eq(1)
    information_matches = local["empirical_information_date"].eq(expected_information)
    first_master_date = master_dates.iloc[0] if len(master_dates) else pd.NaT
    first_rows = local[date_col].eq(first_master_date)
    information_matches = information_matches | (
        first_rows & local["empirical_information_date"].isna()
    )

    timing_nunique = (
        local.groupby(date_col, dropna=False)[
            ["empirical_information_date", "target_effective_date", "empirical_information_lag_ticks"]
        ].nunique(dropna=False)
    )
    inconsistent_dates = int(timing_nunique.gt(1).any(axis=1).sum())

    checks = [
        ("target_effective_date_equals_date", int((~effective_matches).sum()), "target_effective_date equals Dates."),
        ("one_tick_information_lag", int((~lag_matches).sum()), "empirical_information_lag_ticks equals one."),
        ("empirical_information_is_previous_tick", int((~information_matches).sum()), "empirical_information_date equals the previous ordered ABM date."),
        ("consistent_timing_metadata_per_date", inconsistent_dates, "All long-form rows on an effective date share identical timing metadata."),
    ]
    return pd.DataFrame([{
        "dataset": dataset_name,
        "check": check,
        "status": "pass" if failures == 0 else "fail",
        "value": failures,
        "message": message if failures == 0 else f"{message} Violations: {failures}",
    } for check, failures, message in checks])


def validate_expected_asset_classes(asset_class_constraints: pd.DataFrame | None) -> pd.DataFrame:
    """Validate that the six implementation asset classes are available."""

    rows = []

    if asset_class_constraints is None or asset_class_constraints.empty or "asset_class" not in asset_class_constraints.columns:
        for asset_class in EXPECTED_ASSET_CLASSES:
            rows.append({
                "dataset": "asset_class_constraints",
                "check": f"expected_asset_class_{asset_class}",
                "status": "warning",
                "value": False,
                "message": "Asset-class lookup missing or unavailable.",
            })
        return pd.DataFrame(rows)

    available = set(asset_class_constraints["asset_class"].dropna().astype(str).unique())

    for asset_class in EXPECTED_ASSET_CLASSES:
        present = asset_class in available
        rows.append({
            "dataset": "asset_class_constraints",
            "check": f"expected_asset_class_{asset_class}",
            "status": "pass" if present else "warning",
            "value": present,
            "message": "Expected asset class available." if present else "Expected asset class missing; input construction must fail.",
        })

    return pd.DataFrame(rows)


def build_abm_input_validation_summary( inputs: dict[str, pd.DataFrame | None],master_state_panel: pd.DataFrame, asset_class_lookup: pd.DataFrame | None,pairwise_connectedness_lookup: pd.DataFrame | None,date_col: str = "Dates", ) -> pd.DataFrame:

    frames = [
        validate_required_columns(inputs["system_constraints"], SYSTEM_REQUIRED_COLUMNS, "system_constraints"),
        validate_date_continuity(inputs["system_constraints"], "system_constraints", date_col=date_col),
        validate_missing_values(inputs["system_constraints"], "system_constraints", SYSTEM_REQUIRED_COLUMNS),
        validate_bounds(inputs["system_constraints"], "system_constraints"),
        validate_expected_asset_classes(asset_class_lookup),
    ]
    frames.extend(validate_lookup_integrity(
        inputs=inputs,
        master_state_panel=master_state_panel,
        asset_class_lookup=asset_class_lookup,
        connectedness_matrix_lookup=pairwise_connectedness_lookup,
        date_col=date_col,
    ))
    ordered_master_dates = master_state_panel[date_col]
    for dataset_name, frame in [
        ("system_constraints", inputs["system_constraints"]),
        ("agent_class_constraints", inputs["agent_class_constraints"]),
        ("asset_class_constraints", asset_class_lookup),
        ("counterparty_constraints", inputs["counterparty_constraints"]),
    ]:
        frames.append(validate_effective_timing_contract(
            frame=frame,
            dataset_name=dataset_name,
            ordered_master_dates=ordered_master_dates,
            date_col=date_col,
        ))

    for name in [
        "agent_class_constraints",
        "asset_class_constraints",
        "counterparty_constraints",
        "connectedness_input_panel",
        "pairwise_connectedness",
        "total_connectedness",
    ]:
        df = inputs.get(name)

        if df is None:
            frames.append(pd.DataFrame([{
                "dataset": name,
                "check": "file_presence",
                "status": "fail",
                "value": False,
                "message": "Required final-specification input was not available.",
            }]))
            continue

        frames.append(pd.DataFrame([{
            "dataset": name,
            "check": "file_presence",
            "status": "pass",
            "value": True,
            "message": "Required final-specification input loaded successfully.",
        }]))

        if name in ["connectedness_input_panel", "total_connectedness"]:
            frames.append(validate_date_continuity(df, name, date_col=date_col))

    frames.append(pd.DataFrame([
        {
            "dataset": "abm_master_state_panel",
            "check": "rows",
            "status": "pass" if len(master_state_panel) > 0 else "fail",
            "value": len(master_state_panel),
            "message": "Number of ABM master ticks.",
        },
        {
            "dataset": "abm_master_state_panel",
            "check": "mean_behavioural_pressure",
            "status": "info",
            "value": master_state_panel["abm_any_behavioural_pressure"].mean() if "abm_any_behavioural_pressure" in master_state_panel.columns else np.nan,
            "message": "Mean mapped pressure; actual behaviour is determined from agent balance-sheet breaches.",
        },
        {
            "dataset": "abm_connectedness_matrix_lookup",
            "check": "rows",
            "status": "pass" if pairwise_connectedness_lookup is not None and len(pairwise_connectedness_lookup) > 0 else "warning",
            "value": 0 if pairwise_connectedness_lookup is None else len(pairwise_connectedness_lookup),
            "message": "Rows available for the lagged stress-category C_t channel-propagation lookup.",
        },
    ]))

    return pd.concat(frames, ignore_index=True)


def write_lookup_if_available(df: pd.DataFrame | None, output_path: str | Path) -> None:
    if df is None:
        df = pd.DataFrame()
    write_csv_chunked(df, output_path)

def enforce_validation_success(validation_summary: pd.DataFrame) -> None:
    failures = validation_summary[validation_summary["status"].eq("fail")]
    if not failures.empty:
        raise ValueError("ABM input validation failed:\n" + failures[["dataset", "check", "message"]].to_string(index=False))

def load_abm_inputs(input_root: str | Path = DEFAULT_OUTPUT_ROOT,date_col: str = "Dates",) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    input_root = Path(input_root).expanduser()
    run_id = make_run_id()

    inputs = load_abm_constraint_inputs(input_root=input_root, date_col=date_col)

    system_constraints = clean_system_constraints(inputs["system_constraints"], date_col=date_col)

    asset_class_lookup = normalise_asset_class_constraints(asset_class_constraints=inputs["asset_class_constraints"], system_constraints=system_constraints, date_col=date_col,)

    connectedness_matrix_lookup = clean_pairwise_connectedness(pairwise_connectedness=inputs["pairwise_connectedness"],date_col=date_col,target_dates=system_constraints[date_col],)

    master_state_panel, public_state_panel = build_abm_master_state_panel(system_constraints=system_constraints,agent_class_constraints=inputs["agent_class_constraints"], asset_class_constraints=asset_class_lookup,
        counterparty_constraints=inputs["counterparty_constraints"],connectedness_input_panel=inputs["connectedness_input_panel"],total_connectedness=inputs["total_connectedness"], date_col=date_col,)

    master_state_panel = apply_lookup_availability_flags( master_state_panel=master_state_panel, public_state_panel=public_state_panel, connectedness_matrix_lookup=connectedness_matrix_lookup, date_col=date_col,)

    master_state_panel["abm_input_run_id"] = run_id
    public_state_panel["abm_input_run_id"] = run_id

    validation_summary = build_abm_input_validation_summary(inputs=inputs, master_state_panel=master_state_panel, asset_class_lookup=asset_class_lookup, pairwise_connectedness_lookup=connectedness_matrix_lookup, date_col=date_col,)

    validation_summary["abm_input_run_id"] = run_id

    enforce_validation_success(validation_summary)

    manifest = build_abm_input_manifest(master_state_panel, date_col=date_col)
    manifest["abm_input_run_id"] = run_id

    lookup_manifest = build_abm_lookup_manifest( agent_class_constraints=inputs["agent_class_constraints"], asset_class_constraints=asset_class_lookup, counterparty_constraints=inputs["counterparty_constraints"], pairwise_connectedness=connectedness_matrix_lookup,)
    lookup_manifest["abm_input_run_id"] = run_id

    master_path = input_root / ABM_MASTER_STATE_PANEL_FILE.name
    public_state_path = input_root / ABM_PUBLIC_STATE_PANEL_FILE.name
    agent_lookup_path = input_root / ABM_AGENT_CLASS_LOOKUP_FILE.name
    asset_lookup_path = input_root / ABM_ASSET_CLASS_LOOKUP_FILE.name
    counterparty_lookup_path = input_root / ABM_COUNTERPARTY_LOOKUP_FILE.name
    connectedness_lookup_path = input_root / ABM_CONNECTEDNESS_MATRIX_LOOKUP_FILE.name
    validation_path = input_root / ABM_INPUT_VALIDATION_SUMMARY_FILE.name
    manifest_path = input_root / ABM_INPUT_MANIFEST_FILE.name
    lookup_manifest_path = input_root / ABM_LOOKUP_MANIFEST_FILE.name

    gc.collect()
    write_csv_chunked(master_state_panel, master_path)
    write_csv_chunked(public_state_panel, public_state_path)
    write_lookup_if_available(inputs["agent_class_constraints"], agent_lookup_path)
    write_lookup_if_available(asset_class_lookup, asset_lookup_path)
    write_lookup_if_available(inputs["counterparty_constraints"], counterparty_lookup_path)
    write_lookup_if_available(connectedness_matrix_lookup, connectedness_lookup_path)
    write_csv_chunked(validation_summary, validation_path)
    write_csv_chunked(manifest, manifest_path)
    write_csv_chunked(lookup_manifest, lookup_manifest_path)

    print(f"Saved ABM master state panel: {master_path}")
    print(f"Saved ABM public state panel: {public_state_path}")
    print(f"Saved ABM agent-class lookup: {agent_lookup_path}")
    print(f"Saved ABM asset-class lookup: {asset_lookup_path}")
    print(f"Saved ABM counterparty lookup: {counterparty_lookup_path}")
    print(f"Saved ABM connectedness matrix lookup: {connectedness_lookup_path}")
    print(f"Saved ABM input validation summary: {validation_path}")
    print(f"Saved ABM input manifest: {manifest_path}")
    print(f"Saved ABM lookup manifest: {lookup_manifest_path}")

    print("\nABM input validation status counts:")
    print(validation_summary["status"].value_counts(dropna=False))

    preview_cols = [
        date_col,
        "abm_tick",
        "threshold_regime",
        "abm_constraint_state",
        "public_crisis_probability",
        "target_funding_cost_multiplier",
        "target_leverage_limit_multiplier",
        "target_market_depth_multiplier",
        "liquidity_hoarding_pressure",
        "forced_sale_pressure_score",
    ]
    preview_cols = [col for col in preview_cols if col in master_state_panel.columns]

    print("\nABM master state panel preview:")
    print(master_state_panel[preview_cols].head())

    return master_state_panel, validation_summary, manifest


if __name__ == "__main__":
    load_abm_inputs(input_root=DEFAULT_OUTPUT_ROOT)
