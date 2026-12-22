from pathlib import Path
from importlib import import_module
from datetime import datetime, timezone
import gc
import hashlib
import json
import re
import shutil
import traceback

import numpy as np
import pandas as pd


core_fsi_inputs_module = import_module("03_funding_stress_index.01_get_FSI_core_inputs")
DEFAULT_OUTPUT_ROOT = core_fsi_inputs_module.DEFAULT_OUTPUT_ROOT
PROJECT_DIR = core_fsi_inputs_module.PROJECT_DIR


ABM_MASTER_STATE_PANEL_FILE = DEFAULT_OUTPUT_ROOT / "40_abm_master_state_panel.csv"
ABM_PUBLIC_STATE_PANEL_FILE = DEFAULT_OUTPUT_ROOT / "40_abm_public_state_panel.csv"
ABM_AGENT_CLASS_LOOKUP_FILE = DEFAULT_OUTPUT_ROOT / "40_abm_agent_class_constraint_lookup.csv"
ABM_ASSET_CLASS_LOOKUP_FILE = DEFAULT_OUTPUT_ROOT / "40_abm_asset_class_constraint_lookup.csv"
ABM_COUNTERPARTY_LOOKUP_FILE = DEFAULT_OUTPUT_ROOT / "40_abm_counterparty_constraint_lookup.csv"
ABM_CONNECTEDNESS_LOOKUP_FILE = DEFAULT_OUTPUT_ROOT / "40_abm_connectedness_matrix_lookup.csv"

INITIAL_AGENT_BALANCE_SHEETS_FILE = DEFAULT_OUTPUT_ROOT / "42_initial_agent_balance_sheets.csv"
INITIAL_ASSET_MARKET_STATE_FILE = DEFAULT_OUTPUT_ROOT / "44_initial_asset_market_state.csv"
BILATERAL_EXPOSURE_NETWORK_FILE = DEFAULT_OUTPUT_ROOT / "45_agent_bilateral_exposure_network.csv"
BILATERAL_EXPOSURE_VALIDATION_FILE = DEFAULT_OUTPUT_ROOT / "45_agent_bilateral_exposure_validation.csv"

EXPERIMENT_INDEX_FILE = DEFAULT_OUTPUT_ROOT / "54_abm_experiment_index.csv"
EXPERIMENT_RAW_METRICS_FILE = DEFAULT_OUTPUT_ROOT / "54_abm_experiment_raw_metrics.csv"
EXPERIMENT_COMPARISON_FILE = DEFAULT_OUTPUT_ROOT / "55_abm_experiment_comparison.csv"
EXPERIMENT_METRIC_MATRIX_FILE = DEFAULT_OUTPUT_ROOT / "55_abm_experiment_metric_matrix.csv"

EXPERIMENT_INPUT_FILES = [
    ABM_MASTER_STATE_PANEL_FILE.name,
    ABM_PUBLIC_STATE_PANEL_FILE.name,
    ABM_AGENT_CLASS_LOOKUP_FILE.name,
    ABM_ASSET_CLASS_LOOKUP_FILE.name,
    ABM_COUNTERPARTY_LOOKUP_FILE.name,
    ABM_CONNECTEDNESS_LOOKUP_FILE.name,
    INITIAL_AGENT_BALANCE_SHEETS_FILE.name,
    INITIAL_ASSET_MARKET_STATE_FILE.name,
    BILATERAL_EXPOSURE_NETWORK_FILE.name,
    BILATERAL_EXPOSURE_VALIDATION_FILE.name,
]

RUNTIME_OVERRIDE_KEYS = {
    "connectedness_scale",
    "stochastic_return_scale",
    "stochastic_depth_scale",
    "enable_bilateral_network",
    "record_detailed_events",
    "external_market_depth_multiple",
    "repo_liquidation_discount",
}

ORDINARY_AGENT_GROUPS = {
    "leveraged_financial_institution",
    "investment_fund",
}

METRIC_DIRECTIONS = {
    "final_default_count": "lower",
    "total_new_defaults": "lower",
    "maximum_defaults_in_one_tick": "lower",
    "maximum_default_cascade_round": "lower",
    "total_submitted_forced_sale_value": "lower",
    "total_executed_forced_sale_value": "lower",
    "maximum_submitted_forced_sale_value": "lower",
    "largest_asset_opening_to_trough_drawdown": "lower",
    "largest_asset_peak_to_trough_drawdown": "lower",
    "maximum_aggregate_unpaid_margin": "lower",
    "maximum_aggregate_funding_shortfall": "lower",
    "total_bilateral_funding_shortfall": "lower",
    "total_realised_bilateral_default_loss": "lower",
    "final_cumulative_direct_bilateral_default_loss": "lower",
    "aggregate_equity_loss_from_first_recorded_tick": "lower",
    "final_aggregate_equity": "higher",
    "minimum_aggregate_equity": "higher",
    "maximum_aggregate_leverage": "lower",
    "maximum_agent_leverage": "lower",
    "maximum_constraint_breach": "lower",
    "maximum_agent_spillover_loss": "lower",
    "total_agent_spillover_losses": "lower",
    "maximum_individual_cash_buffer_shortfall": "lower",
    "total_agent_tick_cash_buffer_shortfall": "lower",
    "maximum_individual_unpaid_margin": "lower",
    "total_agent_tick_unpaid_margin": "lower",
    "maximum_individual_funding_shortfall": "lower",
    "total_agent_tick_funding_shortfall": "lower",
    "maximum_mark_to_market_loss": "lower",
    "maximum_market_depth_deterioration": "lower",
    "worst_price_impact_return": "higher",
    "worst_spillover_shock": "higher",
    "margin_payment_rate": "higher",
    "forced_sale_value_fill_rate": "higher",
    "final_remaining_stabilising_capacity": "higher",
}

ABM_FIGURE_FILES = [
    "27_abm_system_outputs.png",
    "28_abm_asset_price_paths.png",
    "29_abm_asset_stress_and_spillovers.png",
    "30_abm_agent_balance_sheet_outputs.png",
    "31_abm_default_and_forced_sale_outputs.png",
    "32_abm_portfolio_overlap_network_summary.png",
    "33_abm_evaluation_metrics.png",
]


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


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_.")
    if not slug or slug in {".", ".."}:
        raise ValueError(f"Unsafe or empty experiment identifier: {value!r}")
    return slug


def prepare_fresh_run_directory(
    experiment_root: str | Path,
    run_id: str,
) -> Path:
    """Create a unique run directory and refuse to reuse stale state."""

    root = Path(experiment_root).expanduser().resolve()
    run_root = (root / "runs" / safe_slug(run_id)).resolve()
    if root not in run_root.parents:
        raise ValueError(f"Run directory escaped experiment root: {run_root}")
    if run_root.exists():
        raise FileExistsError(
            f"Run directory already exists and will not be reused: {run_root}. "
            "Choose a new batch_id or remove the completed run explicitly."
        )
    run_root.mkdir(parents=True, exist_ok=False)
    return run_root


def validate_required_experiment_inputs(root: str | Path) -> None:
    root = Path(root).expanduser()
    missing = [filename for filename in EXPERIMENT_INPUT_FILES if not (root / filename).exists()]
    if missing:
        raise FileNotFoundError(
            f"Experiment input bundle is incomplete in {root}:\n- " + "\n- ".join(missing)
        )

    validation = read_csv_resilient(root / BILATERAL_EXPOSURE_VALIDATION_FILE.name)
    if "status" not in validation.columns or not validation["status"].astype(str).str.lower().eq("pass").all():
        raise ValueError("Bilateral exposure validation is missing or contains failed checks.")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_input_fingerprints(root: str | Path) -> dict[str, str]:
    root = Path(root).expanduser()
    return {
        filename: file_sha256(root / filename)
        for filename in EXPERIMENT_INPUT_FILES
        if (root / filename).exists()
    }


def ordinary_agent_mask(agents: pd.DataFrame) -> pd.Series:
    if "agent_group" not in agents.columns:
        raise ValueError("Agent table is missing agent_group; specialist agents cannot be protected.")
    active = pd.to_numeric(
        agents.get("is_active_trading_agent", pd.Series(1, index=agents.index)),
        errors="coerce",
    ).fillna(0).eq(1)
    return active & agents["agent_group"].astype(str).isin(ORDINARY_AGENT_GROUPS)


def append_experiment_metadata(
    scenario_root: str | Path,
    run_id: str,
    scenario_name: str,
    scenario_type: str,
    transformation: str,
    parameters: dict,
    runtime_overrides: dict,
    random_seed: int,
    replicate_id: int,
    input_fingerprints: dict[str, str],
) -> None:
    """Persist experiment configuration in the runtime metadata before evaluation."""

    metadata_path = Path(scenario_root) / "51_abm_scenario_metadata.csv"
    metadata = read_csv_resilient(metadata_path) if metadata_path.exists() else pd.DataFrame(columns=["field", "value"])
    rows = [
        {"field": "run_id", "value": run_id},
        {"field": "scenario_name", "value": scenario_name},
        {"field": "scenario_type", "value": scenario_type},
        {"field": "experiment_transformation", "value": transformation},
        {"field": "random_seed", "value": random_seed},
        {"field": "replicate_id", "value": replicate_id},
    ]
    rows.extend(
        {"field": f"experiment_parameter.{key}", "value": json.dumps(value) if isinstance(value, (dict, list)) else value}
        for key, value in sorted(parameters.items())
    )
    rows.extend(
        {"field": f"runtime_override.{key}", "value": value}
        for key, value in sorted(runtime_overrides.items())
    )
    rows.extend(
        {"field": f"input_sha256.{filename}", "value": digest}
        for filename, digest in sorted(input_fingerprints.items())
    )
    additions = pd.DataFrame(rows)
    if not metadata.empty and "field" in metadata.columns:
        metadata = metadata[~metadata["field"].astype(str).isin(additions["field"].astype(str))]
    write_csv_chunked(pd.concat([metadata, additions], ignore_index=True), metadata_path)


def validate_transformed_scenario_inputs(root: str | Path) -> None:
    """Validate transformed dates, balances and parameter bounds before simulation."""

    root = Path(root).expanduser()
    master = read_csv_resilient(root / ABM_MASTER_STATE_PANEL_FILE.name)
    if "Dates" not in master.columns:
        raise ValueError("Transformed master state is missing Dates.")
    dates = pd.to_datetime(master["Dates"], errors="coerce")
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError("Transformed master state must contain one valid row per date.")

    tables_and_bounds = [
        (master, {
            "target_funding_cost_multiplier": (0.10, 5.00),
            "target_collateral_haircut_multiplier": (0.10, 5.00),
            "target_leverage_limit_multiplier": (0.05, 2.00),
            "target_margin_requirement_multiplier": (0.10, 5.00),
            "target_market_depth_multiplier": (0.05, 3.00),
        }),
        (read_csv_resilient(root / ABM_AGENT_CLASS_LOOKUP_FILE.name), {
            "agent_target_funding_cost_multiplier": (0.10, 5.00),
            "agent_target_collateral_haircut_multiplier": (0.50, 4.00),
            "agent_target_leverage_limit_multiplier": (0.05, 2.00),
            "agent_target_margin_requirement_multiplier": (0.50, 4.00),
            "agent_target_cash_buffer_requirement_multiplier": (0.10, 5.00),
        }),
        (read_csv_resilient(root / ABM_ASSET_CLASS_LOOKUP_FILE.name), {
            "asset_target_market_depth_multiplier": (0.10, 1.00),
            "asset_target_collateral_haircut_multiplier": (0.50, 4.00),
            "asset_target_margin_requirement_multiplier": (0.50, 4.00),
        }),
    ]
    for table, bounds in tables_and_bounds:
        for column, (lower, upper) in bounds.items():
            if column not in table.columns:
                continue
            values = pd.to_numeric(table[column], errors="coerce")
            if values.isna().any() or not np.isfinite(values).all():
                raise ValueError(f"Transformed column {column} contains non-finite values.")
            if not values.between(lower, upper).all():
                raise ValueError(
                    f"Transformed column {column} is outside [{lower}, {upper}]."
                )

    agents = read_csv_resilient(root / INITIAL_AGENT_BALANCE_SHEETS_FILE.name)
    if not ordinary_agent_mask(agents).any():
        raise ValueError("Transformed scenario has no ordinary active agents.")
    for column in ["cash", "total_assets", "liabilities", "equity"]:
        if column in agents.columns:
            values = pd.to_numeric(agents[column], errors="coerce")
            if values.isna().any() or not np.isfinite(values).all() or values.lt(0).any():
                raise ValueError(f"Transformed agent column {column} must be finite and non-negative.")


def copy_experiment_inputs(
    source_root: str | Path,
    scenario_root: str | Path,
) -> list[str]:
    """
    Copy baseline ABM inputs into an isolated scenario folder.
    """

    source_root = Path(source_root).expanduser()
    scenario_root = Path(scenario_root).expanduser()
    scenario_root.mkdir(parents=True, exist_ok=True)

    copied = []

    for filename in EXPERIMENT_INPUT_FILES:
        src = source_root / filename
        dst = scenario_root / filename

        if src.exists():
            shutil.copy2(src, dst)
            copied.append(filename)

    validate_required_experiment_inputs(scenario_root)

    return copied


def copy_experiment_figures(
    scenario_root: str | Path,
    run_id: str,
) -> list[str]:
    """
    Preserve scenario-specific ABM figures under the central figure root.
    """

    scenario_root = Path(scenario_root).expanduser()
    figure_root = (
        PROJECT_DIR / "02_figures" / "experiments" / safe_slug(scenario_root.name)
    )
    figure_root.mkdir(parents=True, exist_ok=True)

    copied = []

    source_figure_root = PROJECT_DIR / "02_figures" / safe_slug(run_id)

    for filename in ABM_FIGURE_FILES:
        src = source_figure_root / filename
        dst = figure_root / filename

        if src.exists():
            shutil.copy2(src, dst)
            copied.append(filename)
            print(f"Copied PNG: {dst.resolve()}")

    missing = sorted(set(ABM_FIGURE_FILES).difference(copied))
    if missing:
        raise FileNotFoundError(
            f"Evaluation did not produce all expected figures in {source_figure_root}: "
            + ", ".join(missing)
        )

    return copied


def set_columns_if_present(
    df: pd.DataFrame,
    columns: list[str],
    value,
) -> pd.DataFrame:
    """
    Set selected columns to a value if they exist.
    """

    output = df.copy()

    for col in columns:
        if col in output.columns:
            output[col] = value

    return output


def scale_columns_if_present(
    df: pd.DataFrame,
    columns: list[str],
    multiplier: float,
    lower: float | None = None,
    upper: float | None = None,
) -> pd.DataFrame:
    """
    Multiply selected numeric columns if they exist.
    """

    output = df.copy()

    for col in columns:
        if col not in output.columns:
            continue

        values = pd.to_numeric(output[col], errors="coerce") * multiplier

        if lower is not None or upper is not None:
            values = values.clip(lower=lower, upper=upper)

        output[col] = values

    return output


def neutralise_connectedness(
    scenario_root: str | Path,
) -> None:
    """
    Build the ABM-without-connectedness benchmark.

    The empirical stress path remains active, but C_t, TCI_t and connectedness
    contagion channels are suppressed.
    """

    scenario_root = Path(scenario_root).expanduser()

    master_path = scenario_root / ABM_MASTER_STATE_PANEL_FILE.name
    conn_path = scenario_root / ABM_CONNECTEDNESS_LOOKUP_FILE.name
    counterparty_path = scenario_root / ABM_COUNTERPARTY_LOOKUP_FILE.name

    if master_path.exists():
        master = read_csv_resilient(master_path)

        zero_cols = [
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
            "connectedness_amplifier",
            "connectedness_valid_indicator",
            "mean_agent_counterparty_risk_weight",
            "mean_agent_lending_limit_multiplier",
            "mean_agent_toxic_counterparty_share",
            "mean_agent_net_transmitter_severity",
            "mean_toxic_link_share",
            "mean_pairwise_risk_weight",
        ]

        one_cols = [
            "mean_channel_lending_capacity_multiplier",
            "mean_connectedness_channel_multiplier",
            "min_agent_target_leverage_limit_multiplier",
        ]

        master = set_columns_if_present(master, zero_cols, 0.0)
        master = set_columns_if_present(master, one_cols, 1.0)

        write_csv_chunked(master, master_path)

    if conn_path.exists():
        conn = read_csv_resilient(conn_path)

        for col in ["connectedness", "pairwise_connectedness", "value", "c_ij_t"]:
            if col in conn.columns:
                conn[col] = 0.0

        write_csv_chunked(conn, conn_path)

    if counterparty_path.exists():
        counterparty = read_csv_resilient(counterparty_path)
        zero_cols = ["pairwise_risk_weight", "toxic_link_flag", "connectedness"]
        one_cols = ["connectedness_channel_multiplier", "channel_lending_capacity_multiplier"]
        counterparty = set_columns_if_present(counterparty, zero_cols, 0.0)
        counterparty = set_columns_if_present(counterparty, one_cols, 1.0)
        write_csv_chunked(counterparty, counterparty_path)


def neutralise_empirical_conditioning(
    scenario_root: str | Path,
) -> None:
    """
    Build the ABM-without-empirical-conditioning benchmark.

    This replaces time-varying empirical stress inputs with fixed neutral
    values while retaining the agent simulation structure.
    """

    scenario_root = Path(scenario_root).expanduser()

    master_path = scenario_root / ABM_MASTER_STATE_PANEL_FILE.name

    if not master_path.exists():
        return

    master = read_csv_resilient(master_path)

    one_cols = [
        "target_funding_cost_multiplier",
        "target_collateral_haircut_multiplier",
        "target_leverage_limit_multiplier",
        "target_margin_requirement_multiplier",
        "target_market_depth_multiplier",
        "mean_channel_lending_capacity_multiplier",
        "target_cash_buffer_requirement_multiplier",
        "target_policy_support_multiplier",
        "target_funding_provider_rollover_multiplier",
        "target_liquidity_provider_market_depth_multiplier",
        "target_fundamental_investor_demand_multiplier",
    ]

    zero_cols = [
        "FundSI_std",
        "public_crisis_probability",
        "threshold_crisis_probability",
        "hmm_crisis_probability",
        "threshold_crisis_indicator",
        "hmm_crisis_indicator",
        "threshold_recovery_indicator",
        "stress_intensity_score",
        "constraint_intensity",
        "liquidity_hoarding_pressure",
        "forced_sale_pressure_score",
        "abm_any_behavioural_pressure",
        "total_connectedness_index",
        "tci_velocity_3d",
        "tci_velocity_5d",
        "systemic_contagion_trigger",
        "any_abm_shock_indicator",
    ]

    zero_cols.extend([col for col in master.columns if col.startswith("S_")])
    zero_cols.extend([col for col in master.columns if col.startswith("SHOCK_")])

    master = set_columns_if_present(master, one_cols, 1.0)
    master = set_columns_if_present(master, zero_cols, 0.0)

    if "threshold_regime" in master.columns:
        master["threshold_regime"] = "normal"

    if "hmm_regime" in master.columns:
        master["hmm_regime"] = "normal"

    if "abm_constraint_state" in master.columns:
        master["abm_constraint_state"] = "low"

    write_csv_chunked(master, master_path)

    agent_lookup_path = scenario_root / ABM_AGENT_CLASS_LOOKUP_FILE.name
    if agent_lookup_path.exists():
        lookup = read_csv_resilient(agent_lookup_path)
        lookup = set_columns_if_present(
            lookup,
            [
                "agent_target_funding_cost_multiplier",
                "agent_target_collateral_haircut_multiplier",
                "agent_target_leverage_limit_multiplier",
                "agent_target_margin_requirement_multiplier",
                "agent_target_cash_buffer_requirement_multiplier",
            ],
            1.0,
        )
        zero_cols = [
            col for col in lookup.columns
            if any(token in col.lower() for token in ["counterparty_risk", "toxic", "transmitter", "receiver"])
        ]
        lookup = set_columns_if_present(lookup, zero_cols, 0.0)
        write_csv_chunked(lookup, agent_lookup_path)

    asset_lookup_path = scenario_root / ABM_ASSET_CLASS_LOOKUP_FILE.name
    if asset_lookup_path.exists():
        lookup = read_csv_resilient(asset_lookup_path)
        lookup = set_columns_if_present(
            lookup,
            [
                "asset_target_market_depth_multiplier",
                "asset_target_collateral_haircut_multiplier",
                "asset_target_margin_requirement_multiplier",
            ],
            1.0,
        )
        write_csv_chunked(lookup, asset_lookup_path)

    neutralise_connectedness(scenario_root)


def homogenise_agent_behaviour(
    scenario_root: str | Path,
) -> None:
    """
    Build the ABM-without-behavioural-heterogeneity benchmark.

    Structural balance sheets, funding mixes and network positions remain
    heterogeneous. Specialist agents are not modified.
    """

    scenario_root = Path(scenario_root).expanduser()

    agents_path = scenario_root / INITIAL_AGENT_BALANCE_SHEETS_FILE.name

    if not agents_path.exists():
        return

    agents = read_csv_resilient(agents_path)
    ordinary = ordinary_agent_mask(agents)

    homogeneous_values = {
        "strategy_type": "constraint_driven",
        "funding_dependence": 0.50,
        "liquidity_buffer_target": 0.07,
        "base_liquidity_buffer_target": 0.07,
        "risk_tolerance": 0.50,
        "liquidation_sensitivity": 0.25,
        "public_signal_weight": 0.65,
        "private_signal_weight": 0.35,
        "base_funding_cost": 0.03,
    }

    for col, value in homogeneous_values.items():
        if col in agents.columns:
            agents.loc[ordinary, col] = value

    if "target_leverage" in agents.columns:
        agents.loc[ordinary, "target_leverage"] = 4.0

    write_csv_chunked(agents, agents_path)


def apply_funding_cost_counterfactual(
    scenario_root: str | Path,
    multiplier: float,
) -> None:
    """
    Apply a funding-cost counterfactual.
    """

    scenario_root = Path(scenario_root).expanduser()
    master_path = scenario_root / ABM_MASTER_STATE_PANEL_FILE.name
    agent_lookup_path = scenario_root / ABM_AGENT_CLASS_LOOKUP_FILE.name

    if not master_path.exists():
        return

    master = read_csv_resilient(master_path)
    master = scale_columns_if_present(
        master,
        ["target_funding_cost_multiplier"],
        multiplier,
        lower=0.10,
        upper=5.00,
    )
    write_csv_chunked(master, master_path)

    if agent_lookup_path.exists():
        lookup = read_csv_resilient(agent_lookup_path)
        lookup = scale_columns_if_present(
            lookup,
            ["agent_target_funding_cost_multiplier"],
            multiplier,
            lower=0.10,
            upper=5.00,
        )
        write_csv_chunked(lookup, agent_lookup_path)


def apply_haircut_counterfactual(
    scenario_root: str | Path,
    multiplier: float,
) -> None:
    """
    Apply a collateral-haircut counterfactual.
    """

    scenario_root = Path(scenario_root).expanduser()
    master_path = scenario_root / ABM_MASTER_STATE_PANEL_FILE.name
    asset_path = scenario_root / ABM_ASSET_CLASS_LOOKUP_FILE.name

    if master_path.exists():
        master = read_csv_resilient(master_path)
        master = scale_columns_if_present(
            master,
            ["target_collateral_haircut_multiplier"],
            multiplier,
            lower=0.10,
            upper=5.00,
        )
        write_csv_chunked(master, master_path)

    if asset_path.exists():
        assets = read_csv_resilient(asset_path)
        assets = scale_columns_if_present(
            assets,
            ["asset_target_collateral_haircut_multiplier", "asset_target_collateral_haircut"],
            multiplier,
            lower=0.00,
            upper=5.00,
        )
        write_csv_chunked(assets, asset_path)


def apply_margin_counterfactual(
    scenario_root: str | Path,
    multiplier: float,
) -> None:
    """
    Apply a margin-requirement counterfactual.
    """

    scenario_root = Path(scenario_root).expanduser()
    master_path = scenario_root / ABM_MASTER_STATE_PANEL_FILE.name
    asset_path = scenario_root / ABM_ASSET_CLASS_LOOKUP_FILE.name

    if master_path.exists():
        master = read_csv_resilient(master_path)
        master = scale_columns_if_present(
            master,
            ["target_margin_requirement_multiplier"],
            multiplier,
            lower=0.10,
            upper=5.00,
        )
        write_csv_chunked(master, master_path)

    if asset_path.exists():
        assets = read_csv_resilient(asset_path)
        assets = scale_columns_if_present(
            assets,
            ["asset_target_margin_requirement_multiplier", "asset_target_margin_requirement"],
            multiplier,
            lower=0.00,
            upper=5.00,
        )
        write_csv_chunked(assets, asset_path)


def apply_market_depth_counterfactual(
    scenario_root: str | Path,
    multiplier: float,
) -> None:
    """
    Apply a market-depth counterfactual.
    """

    scenario_root = Path(scenario_root).expanduser()
    master_path = scenario_root / ABM_MASTER_STATE_PANEL_FILE.name
    asset_path = scenario_root / ABM_ASSET_CLASS_LOOKUP_FILE.name

    if master_path.exists():
        master = read_csv_resilient(master_path)
        master = scale_columns_if_present(
            master,
            ["target_market_depth_multiplier"],
            multiplier,
            lower=0.05,
            upper=1.00,
        )
        master = scale_columns_if_present(
            master,
            ["target_liquidity_provider_market_depth_multiplier"],
            multiplier,
            lower=0.05,
            upper=3.00,
        )
        write_csv_chunked(master, master_path)

    if asset_path.exists():
        assets = read_csv_resilient(asset_path)
        assets = scale_columns_if_present(
            assets,
            ["asset_target_market_depth_multiplier", "asset_target_market_depth"],
            multiplier,
            lower=0.05,
            upper=1.00,
        )
        write_csv_chunked(assets, asset_path)


def apply_leverage_cap_counterfactual(
    scenario_root: str | Path,
    multiplier: float,
) -> None:
    """
    Apply a leverage-cap counterfactual without changing opening balance sheets.
    """

    scenario_root = Path(scenario_root).expanduser()
    master_path = scenario_root / ABM_MASTER_STATE_PANEL_FILE.name
    agent_lookup_path = scenario_root / ABM_AGENT_CLASS_LOOKUP_FILE.name

    if master_path.exists():
        master = read_csv_resilient(master_path)
        master = scale_columns_if_present(
            master,
            ["target_leverage_limit_multiplier"],
            multiplier,
            lower=0.05,
            upper=2.00,
        )
        write_csv_chunked(master, master_path)

    if agent_lookup_path.exists():
        lookup = read_csv_resilient(agent_lookup_path)
        lookup = scale_columns_if_present(
            lookup,
            ["agent_target_leverage_limit_multiplier"],
            multiplier,
            lower=0.05,
            upper=2.00,
        )
        write_csv_chunked(lookup, agent_lookup_path)


def apply_initial_recapitalisation_counterfactual(
    scenario_root: str | Path,
    leverage_multiplier: float,
) -> None:
    """Lower opening leverage through an explicit external equity/cash injection."""

    if not 0.0 < leverage_multiplier < 1.0:
        raise ValueError("leverage_multiplier must be strictly between zero and one.")

    agents_path = Path(scenario_root).expanduser() / INITIAL_AGENT_BALANCE_SHEETS_FILE.name
    agents = read_csv_resilient(agents_path)
    ordinary = ordinary_agent_mask(agents)
    assets = pd.to_numeric(agents.loc[ordinary, "total_assets"], errors="coerce")
    equity = pd.to_numeric(agents.loc[ordinary, "equity"], errors="coerce")
    opening_leverage = assets / equity.replace(0.0, np.nan)
    target_leverage = (opening_leverage * leverage_multiplier).clip(lower=1.01)
    injection = ((assets - target_leverage * equity) / (target_leverage - 1.0)).clip(lower=0.0)

    if injection.isna().any() or not np.isfinite(injection).all():
        raise ValueError("Could not calculate finite recapitalisation amounts.")

    agents.loc[ordinary, "cash"] = (
        pd.to_numeric(agents.loc[ordinary, "cash"], errors="coerce") + injection
    )
    agents.loc[ordinary, "total_assets"] = assets + injection
    agents.loc[ordinary, "equity"] = equity + injection
    agents.loc[ordinary, "leverage"] = (
        agents.loc[ordinary, "total_assets"] / agents.loc[ordinary, "equity"]
    )
    agents.loc[ordinary, "counterfactual_external_equity_injection"] = injection
    write_csv_chunked(agents, agents_path)


def apply_behaviour_counterfactual(
    scenario_root: str | Path,
    strategy_type: str,
    liquidation_sensitivity_multiplier: float = 1.0,
) -> None:
    """
    Apply a behavioural counterfactual by changing strategy composition and
    liquidation sensitivity.
    """

    scenario_root = Path(scenario_root).expanduser()
    agents_path = scenario_root / INITIAL_AGENT_BALANCE_SHEETS_FILE.name

    if not agents_path.exists():
        return

    agents = read_csv_resilient(agents_path)
    ordinary = ordinary_agent_mask(agents)

    if "strategy_type" in agents.columns:
        agents.loc[ordinary, "strategy_type"] = strategy_type

    if "liquidation_sensitivity" in agents.columns:
        values = (
            pd.to_numeric(agents.loc[ordinary, "liquidation_sensitivity"], errors="coerce")
            * liquidation_sensitivity_multiplier
        ).clip(lower=0.01, upper=2.00)
        agents.loc[ordinary, "liquidation_sensitivity"] = values

    write_csv_chunked(agents, agents_path)


def apply_scenario_transformation(
    scenario_root: str | Path,
    transformation: str,
    scenario_parameters: dict | None = None,
) -> None:
    """
    Apply the requested benchmark, robustness or counterfactual transformation.
    """

    scenario_parameters = scenario_parameters or {}
    scenario_root = Path(scenario_root).expanduser()

    allowed_parameters = {
        "baseline": set(),
        "no_connectedness": set(),
        "no_empirical_conditioning": set(),
        "no_behavioural_heterogeneity": set(),
        "funding_cost": {"funding_cost_multiplier"},
        "haircut": {"haircut_multiplier"},
        "margin": {"margin_multiplier"},
        "market_depth": {"market_depth_multiplier"},
        "leverage_cap": {"leverage_multiplier"},
        "initial_recapitalisation": {"leverage_multiplier"},
        "behaviour": {"strategy_type", "liquidation_sensitivity_multiplier"},
    }
    if transformation not in allowed_parameters:
        raise ValueError(f"Unknown scenario transformation: {transformation}")
    unexpected = set(scenario_parameters).difference(allowed_parameters[transformation])
    if unexpected:
        raise ValueError(
            f"Unexpected parameters for {transformation}: {sorted(unexpected)}"
        )

    if transformation == "baseline":
        return

    if transformation == "no_connectedness":
        neutralise_connectedness(scenario_root)
        return

    if transformation == "no_empirical_conditioning":
        neutralise_empirical_conditioning(scenario_root)
        return

    if transformation == "no_behavioural_heterogeneity":
        homogenise_agent_behaviour(scenario_root)
        return

    if transformation == "funding_cost":
        apply_funding_cost_counterfactual(
            scenario_root,
            multiplier=float(scenario_parameters.get("funding_cost_multiplier", 0.75)),
        )
        return

    if transformation == "haircut":
        apply_haircut_counterfactual(
            scenario_root,
            multiplier=float(scenario_parameters.get("haircut_multiplier", 0.75)),
        )
        return

    if transformation == "margin":
        apply_margin_counterfactual(
            scenario_root,
            multiplier=float(scenario_parameters.get("margin_multiplier", 0.75)),
        )
        return

    if transformation == "market_depth":
        apply_market_depth_counterfactual(
            scenario_root,
            multiplier=float(scenario_parameters.get("market_depth_multiplier", 1.25)),
        )
        return

    if transformation == "leverage_cap":
        apply_leverage_cap_counterfactual(
            scenario_root,
            multiplier=float(scenario_parameters.get("leverage_multiplier", 0.85)),
        )
        return

    if transformation == "initial_recapitalisation":
        apply_initial_recapitalisation_counterfactual(
            scenario_root,
            leverage_multiplier=float(scenario_parameters.get("leverage_multiplier", 0.85)),
        )
        return

    if transformation == "behaviour":
        apply_behaviour_counterfactual(
            scenario_root,
            strategy_type=str(scenario_parameters.get("strategy_type", "conservative")),
            liquidation_sensitivity_multiplier=float(scenario_parameters.get("liquidation_sensitivity_multiplier", 1.25)),
        )
        return


def default_experiment_specifications() -> list[dict]:
    """
    Default experiment set aligned with the dissertation implementation.

    The first three are benchmarks. The others are simple counterfactuals.
    """

    return [
        {
            "scenario_name": "baseline",
            "scenario_type": "baseline",
            "transformation": "baseline",
            "parameters": {},
            "runtime_overrides": {},
        },
        {
            "scenario_name": "benchmark_no_connectedness",
            "scenario_type": "benchmark",
            "transformation": "no_connectedness",
            "parameters": {},
            "runtime_overrides": {"connectedness_scale": 0.0},
        },
        {
            "scenario_name": "benchmark_no_empirical_conditioning",
            "scenario_type": "benchmark",
            "transformation": "no_empirical_conditioning",
            "parameters": {},
            "runtime_overrides": {"connectedness_scale": 0.0},
        },
        {
            "scenario_name": "benchmark_no_behavioural_heterogeneity",
            "scenario_type": "benchmark",
            "transformation": "no_behavioural_heterogeneity",
            "parameters": {},
            "runtime_overrides": {},
        },
        {
            "scenario_name": "counterfactual_funding_cost_relief",
            "scenario_type": "counterfactual",
            "transformation": "funding_cost",
            "parameters": {
                "funding_cost_multiplier": 0.75,
            },
            "runtime_overrides": {},
        },
        {
            "scenario_name": "counterfactual_haircut_relief",
            "scenario_type": "counterfactual",
            "transformation": "haircut",
            "parameters": {
                "haircut_multiplier": 0.75,
            },
            "runtime_overrides": {},
        },
        {
            "scenario_name": "counterfactual_margin_relief",
            "scenario_type": "counterfactual",
            "transformation": "margin",
            "parameters": {
                "margin_multiplier": 0.75,
            },
            "runtime_overrides": {},
        },
        {
            "scenario_name": "counterfactual_market_depth_support",
            "scenario_type": "counterfactual",
            "transformation": "market_depth",
            "parameters": {
                "market_depth_multiplier": 1.25,
            },
            "runtime_overrides": {},
        },
        {
            "scenario_name": "counterfactual_precrisis_recapitalisation",
            "scenario_type": "counterfactual",
            "transformation": "initial_recapitalisation",
            "parameters": {
                "leverage_multiplier": 0.85,
            },
            "runtime_overrides": {},
        },
        {
            "scenario_name": "counterfactual_conservative_behaviour",
            "scenario_type": "counterfactual",
            "transformation": "behaviour",
            "parameters": {
                "strategy_type": "conservative",
                "liquidation_sensitivity_multiplier": 1.20,
            },
            "runtime_overrides": {},
        },
    ]


def run_single_abm_experiment(
    source_root: str | Path,
    experiment_root: str | Path,
    run_id: str,
    scenario_name: str,
    scenario_type: str,
    transformation: str,
    scenario_parameters: dict | None = None,
    runtime_overrides: dict | None = None,
    max_ticks: int | None = None,
    record_agent_frequency: int = 1,
    random_seed: int = 42,
    replicate_id: int = 0,
) -> dict:
    """
    Run one baseline, benchmark, robustness or counterfactual experiment.
    """

    build_balance_sheet_module = import_module("07_ABM.05_build_balance_sheet")
    plot_abm_outputs_module = import_module("07_ABM.06_plot_abm_outputs")
    bilateral_module = import_module("07_ABM.04_initialise_bilateral_exposure_network")
    build_balance_sheet_abm = build_balance_sheet_module.build_balance_sheet_abm
    plot_abm_outputs = plot_abm_outputs_module.plot_abm_outputs

    source_root = Path(source_root).expanduser()
    experiment_root = Path(experiment_root).expanduser()
    scenario_parameters = scenario_parameters or {}
    runtime_overrides = runtime_overrides or {}
    unknown_runtime_keys = set(runtime_overrides).difference(RUNTIME_OVERRIDE_KEYS)
    if unknown_runtime_keys:
        raise ValueError(f"Unsupported runtime overrides: {sorted(unknown_runtime_keys)}")
    validate_required_experiment_inputs(source_root)
    scenario_root = prepare_fresh_run_directory(experiment_root, run_id)

    copied_files = copy_experiment_inputs(
        source_root=source_root,
        scenario_root=scenario_root,
    )

    apply_scenario_transformation(
        scenario_root=scenario_root,
        transformation=transformation,
        scenario_parameters=scenario_parameters,
    )

    validate_transformed_scenario_inputs(scenario_root)

    # re-run network validation against the transformed agent table. this
    # catches future transformations that accidentally alter bilateral totals.
    agents, _ = bilateral_module.load_initialisation_inputs(scenario_root)
    network = read_csv_resilient(scenario_root / BILATERAL_EXPOSURE_NETWORK_FILE.name)
    network_validation = bilateral_module.validate_bilateral_exposure_network(agents, network)
    write_csv_chunked(network_validation, scenario_root / BILATERAL_EXPOSURE_VALIDATION_FILE.name)
    if not network_validation["status"].astype(str).str.lower().eq("pass").all():
        failures = network_validation.loc[
            ~network_validation["status"].astype(str).str.lower().eq("pass")
        ]
        raise ValueError(
            "Transformed scenario invalidated the bilateral network:\n"
            + failures[["check", "message"]].to_string(index=False)
        )

    validate_required_experiment_inputs(scenario_root)
    input_fingerprints = build_input_fingerprints(scenario_root)

    runtime_kwargs = {
        "input_root": scenario_root,
        "max_ticks": max_ticks,
        "record_agent_frequency": record_agent_frequency,
        "scenario_name": scenario_name,
        "scenario_type": scenario_type,
        "random_seed": random_seed,
    }
    runtime_kwargs.update(runtime_overrides)
    build_balance_sheet_abm(**runtime_kwargs)

    append_experiment_metadata(
        scenario_root=scenario_root,
        run_id=run_id,
        scenario_name=scenario_name,
        scenario_type=scenario_type,
        transformation=transformation,
        parameters=scenario_parameters,
        runtime_overrides=runtime_overrides,
        random_seed=random_seed,
        replicate_id=replicate_id,
        input_fingerprints=input_fingerprints,
    )

    evaluation_summary, output_manifest, run_metadata = plot_abm_outputs(
        input_root=scenario_root,
        smoothing_window=15,
        scenario_name=scenario_name,
        scenario_type=scenario_type,
        run_id=run_id,
    )

    copied_figures = copy_experiment_figures(scenario_root, run_id=run_id)

    comparison_rows = []

    for _, row in evaluation_summary.iterrows():
        comparison_rows.append({
            "scenario_name": scenario_name,
            "scenario_type": scenario_type,
            "transformation": transformation,
            "run_id": run_id,
            "random_seed": random_seed,
            "replicate_id": replicate_id,
            "metric": row.get("metric"),
            "value": row.get("value"),
            "category": row.get("category", np.nan),
            "source": row.get("source", np.nan),
            "metric_status": row.get("status", "available"),
            "preferred_direction": METRIC_DIRECTIONS.get(str(row.get("metric")), "descriptive"),
            "description": row.get("description", np.nan),
            "scenario_root": str(scenario_root),
        })

    return {
        "scenario_name": scenario_name,
        "scenario_type": scenario_type,
        "transformation": transformation,
        "run_id": run_id,
        "random_seed": random_seed,
        "replicate_id": replicate_id,
        "scenario_root": str(scenario_root),
        "copied_files": "; ".join(copied_files),
        "copied_figures": "; ".join(copied_figures),
        "input_fingerprints": json.dumps(input_fingerprints, sort_keys=True),
        "metrics": comparison_rows,
    }


def build_experiment_comparison(
    comparison: pd.DataFrame,
    baseline_name: str = "baseline",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build long and wide experiment comparison tables.
    """

    if comparison.empty:
        return comparison, pd.DataFrame()

    required = {"scenario_name", "metric", "random_seed", "replicate_id", "value"}
    missing = sorted(required.difference(comparison.columns))
    if missing:
        raise ValueError(f"Experiment comparison is missing pairing columns: {missing}")

    local = comparison.copy()
    local["value_numeric"] = pd.to_numeric(local["value"], errors="coerce")
    if "metric_status" in local.columns:
        local.loc[~local["metric_status"].astype(str).eq("available"), "value_numeric"] = np.nan

    pair_keys = ["metric", "random_seed", "replicate_id"]
    baseline = local[local["scenario_name"] == baseline_name][pair_keys + ["value_numeric"]].copy()
    if baseline.empty:
        raise ValueError(f"No baseline scenario named {baseline_name!r} is available for pairing.")
    duplicates = baseline.duplicated(pair_keys, keep=False)
    if duplicates.any():
        raise ValueError(
            "Baseline has duplicate metric/seed/replicate observations:\n"
            + baseline.loc[duplicates, pair_keys].to_string(index=False)
        )
    baseline = baseline.rename(
        columns={"value_numeric": "baseline_value"}
    )

    local = local.merge(baseline, on=pair_keys, how="left", validate="many_to_one")
    local["delta_vs_baseline"] = local["value_numeric"] - local["baseline_value"]

    local["pct_delta_vs_baseline"] = np.where(
        local["baseline_value"].replace(0, np.nan).notna(),
        local["delta_vs_baseline"] / local["baseline_value"].replace(0, np.nan),
        np.nan,
    )

    direction = local.get(
        "preferred_direction", pd.Series("descriptive", index=local.index)
    ).astype(str)
    local["improvement_vs_baseline"] = np.select(
        [direction.eq("lower"), direction.eq("higher")],
        [-local["delta_vs_baseline"], local["delta_vs_baseline"]],
        default=np.nan,
    )
    local["normalised_improvement_vs_baseline"] = np.where(
        local["baseline_value"].abs().gt(0),
        local["improvement_vs_baseline"] / local["baseline_value"].abs(),
        np.nan,
    )

    counterfactual = local[local["scenario_name"].ne(baseline_name)].copy()
    grouped = counterfactual.groupby(["scenario_name", "metric"], dropna=False)
    statistics = grouped["delta_vs_baseline"].agg(
        paired_observations="count",
        mean_delta_vs_baseline="mean",
        median_delta_vs_baseline="median",
        std_delta_vs_baseline="std",
    ).reset_index()
    quantiles = grouped["delta_vs_baseline"].quantile([0.05, 0.95]).unstack().reset_index()
    quantiles = quantiles.rename(columns={0.05: "q05_delta_vs_baseline", 0.95: "q95_delta_vs_baseline"})
    statistics = statistics.merge(quantiles, on=["scenario_name", "metric"], how="left")
    expected = baseline.groupby("metric", as_index=False)["baseline_value"].count().rename(
        columns={"baseline_value": "expected_paired_observations"}
    )
    statistics = statistics.merge(expected, on="metric", how="left")
    statistics["complete_pairing"] = (
        statistics["paired_observations"] == statistics["expected_paired_observations"]
    )
    statistics["ci95_low_delta_vs_baseline"] = (
        statistics["mean_delta_vs_baseline"]
        - 1.96 * statistics["std_delta_vs_baseline"]
        / np.sqrt(statistics["paired_observations"].clip(lower=1))
    )
    statistics["ci95_high_delta_vs_baseline"] = (
        statistics["mean_delta_vs_baseline"]
        + 1.96 * statistics["std_delta_vs_baseline"]
        / np.sqrt(statistics["paired_observations"].clip(lower=1))
    )
    local = local.merge(statistics, on=["scenario_name", "metric"], how="left")

    matrix = local.pivot_table(
        index="metric",
        columns="scenario_name",
        values="value_numeric",
        aggfunc="mean",
    ).reset_index()

    return local, matrix


def run_abm_experiments(
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
    experiment_root: str | Path | None = None,
    experiment_specs: list[dict] | None = None,
    max_ticks: int | None = 500,
    record_agent_frequency: int = 1,
    random_seed: int | None = None,
    random_seeds: list[int] | tuple[int, ...] | None = None,
    replicates: int = 1,
    batch_id: str | None = None,
    fail_fast: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Run baseline, benchmark and counterfactual ABM experiments.

    Outputs:
        54_abm_experiment_index.csv
        54_abm_experiment_raw_metrics.csv
        55_abm_experiment_comparison.csv
        55_abm_experiment_metric_matrix.csv

    Each paired run gets a fresh immutable folder under:
        input_root / "abm_experiments" / "runs" / run_id
    """

    input_root = Path(input_root).expanduser()

    if experiment_root is None:
        experiment_root = input_root / "abm_experiments"
    else:
        experiment_root = Path(experiment_root).expanduser()

    experiment_root.mkdir(parents=True, exist_ok=True)

    specs = experiment_specs or default_experiment_specifications()
    if not specs:
        raise ValueError("At least one experiment specification is required.")
    scenario_names = [str(spec.get("scenario_name", "")) for spec in specs]
    if len(set(scenario_names)) != len(scenario_names):
        raise ValueError("Scenario names must be unique within an experiment batch.")
    for name in scenario_names:
        safe_slug(name)
    baseline_specs = [spec for spec in specs if spec.get("scenario_type") == "baseline"]
    if len(baseline_specs) != 1 or baseline_specs[0].get("scenario_name") != "baseline":
        raise ValueError("Exactly one scenario_type='baseline' specification named 'baseline' is required.")

    if random_seeds is None:
        seeds = [int(random_seed)] if random_seed is not None else [42, 43, 44, 45, 46]
    else:
        seeds = [int(seed) for seed in random_seeds]
        if random_seed is not None:
            raise ValueError("Pass random_seed or random_seeds, not both.")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("random_seeds must be a non-empty collection of unique integers.")
    if replicates < 1:
        raise ValueError("replicates must be at least one.")
    if batch_id is None:
        batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    batch_id = safe_slug(batch_id)

    index_rows = []
    comparison_rows = []

    for seed in seeds:
        for replicate_id in range(replicates):
            effective_seed = int(seed) + replicate_id * 1_000_003
            for spec in specs:
                scenario_name = str(spec["scenario_name"])
                scenario_type = str(spec.get("scenario_type", "scenario"))
                transformation = str(spec.get("transformation", "baseline"))
                parameters = dict(spec.get("parameters", {}))
                runtime_overrides = dict(spec.get("runtime_overrides", {}))
                unknown_runtime_keys = set(runtime_overrides).difference(RUNTIME_OVERRIDE_KEYS)
                if unknown_runtime_keys:
                    raise ValueError(
                        f"Scenario {scenario_name} has unsupported runtime overrides: "
                        f"{sorted(unknown_runtime_keys)}"
                    )
                run_id = safe_slug(
                    f"{batch_id}_{scenario_name}_seed_{effective_seed}_replicate_{replicate_id:03d}"
                )
                started_at = utc_now()
                print(
                    f"\nRunning ABM experiment: {scenario_name} "
                    f"(seed={effective_seed}, replicate={replicate_id})"
                )

                try:
                    result = run_single_abm_experiment(
                        source_root=input_root,
                        experiment_root=experiment_root,
                        run_id=run_id,
                        scenario_name=scenario_name,
                        scenario_type=scenario_type,
                        transformation=transformation,
                        scenario_parameters=parameters,
                        runtime_overrides=runtime_overrides,
                        max_ticks=max_ticks,
                        record_agent_frequency=record_agent_frequency,
                        random_seed=effective_seed,
                        replicate_id=replicate_id,
                    )
                    index_rows.append({
                        "batch_id": batch_id,
                        "run_id": run_id,
                        "scenario_name": scenario_name,
                        "scenario_type": scenario_type,
                        "transformation": transformation,
                        "scenario_root": result["scenario_root"],
                        "parameters": json.dumps(parameters, sort_keys=True),
                        "runtime_overrides": json.dumps(runtime_overrides, sort_keys=True),
                        "copied_files": result["copied_files"],
                        "copied_figures": result["copied_figures"],
                        "input_fingerprints": result["input_fingerprints"],
                        "max_ticks": max_ticks,
                        "record_agent_frequency": record_agent_frequency,
                        "base_random_seed": seed,
                        "random_seed": effective_seed,
                        "replicate_id": replicate_id,
                        "status": "completed",
                        "error_type": np.nan,
                        "error_message": np.nan,
                        "started_at": started_at,
                        "completed_at": utc_now(),
                    })
                    comparison_rows.extend(result["metrics"])
                except Exception as error:
                    expected_root = experiment_root / "runs" / safe_slug(run_id)
                    index_rows.append({
                        "batch_id": batch_id,
                        "run_id": run_id,
                        "scenario_name": scenario_name,
                        "scenario_type": scenario_type,
                        "transformation": transformation,
                        "scenario_root": str(expected_root),
                        "parameters": json.dumps(parameters, sort_keys=True),
                        "runtime_overrides": json.dumps(runtime_overrides, sort_keys=True),
                        "copied_files": np.nan,
                        "copied_figures": np.nan,
                        "input_fingerprints": np.nan,
                        "max_ticks": max_ticks,
                        "record_agent_frequency": record_agent_frequency,
                        "base_random_seed": seed,
                        "random_seed": effective_seed,
                        "replicate_id": replicate_id,
                        "status": "failed",
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                        "error_traceback": traceback.format_exc(),
                        "started_at": started_at,
                        "completed_at": utc_now(),
                    })
                    print(f"Experiment failed: {scenario_name}, seed={effective_seed}: {error}")
                    if fail_fast:
                        write_csv_chunked(pd.DataFrame(index_rows), input_root / EXPERIMENT_INDEX_FILE.name)
                        write_csv_chunked(pd.DataFrame(comparison_rows), input_root / EXPERIMENT_RAW_METRICS_FILE.name)
                        raise

                write_csv_chunked(pd.DataFrame(index_rows), input_root / EXPERIMENT_INDEX_FILE.name)
                write_csv_chunked(pd.DataFrame(comparison_rows), input_root / EXPERIMENT_RAW_METRICS_FILE.name)

    experiment_index = pd.DataFrame(index_rows)
    raw_comparison = pd.DataFrame(comparison_rows)

    completed_baselines = experiment_index.loc[
        experiment_index["scenario_name"].eq("baseline")
        & experiment_index["status"].eq("completed")
    ]
    expected_pairs = len(seeds) * replicates
    if len(completed_baselines) != expected_pairs:
        print(
            "Paired comparisons were not produced because one or more baseline runs failed."
        )
        experiment_comparison = raw_comparison.copy()
        metric_matrix = pd.DataFrame()
    else:
        experiment_comparison, metric_matrix = build_experiment_comparison(raw_comparison)

    write_csv_chunked(experiment_index, input_root / EXPERIMENT_INDEX_FILE.name)
    write_csv_chunked(raw_comparison, input_root / EXPERIMENT_RAW_METRICS_FILE.name)
    write_csv_chunked(experiment_comparison, input_root / EXPERIMENT_COMPARISON_FILE.name)
    write_csv_chunked(metric_matrix, input_root / EXPERIMENT_METRIC_MATRIX_FILE.name)

    print(f"\nSaved ABM experiment index: {input_root / EXPERIMENT_INDEX_FILE.name}")
    print(f"Saved ABM raw experiment metrics: {input_root / EXPERIMENT_RAW_METRICS_FILE.name}")
    print(f"Saved ABM experiment comparison: {input_root / EXPERIMENT_COMPARISON_FILE.name}")
    print(f"Saved ABM experiment metric matrix: {input_root / EXPERIMENT_METRIC_MATRIX_FILE.name}")

    return experiment_index, experiment_comparison, metric_matrix


if __name__ == "__main__":
    run_abm_experiments(
        input_root=DEFAULT_OUTPUT_ROOT,
        max_ticks=500,
        record_agent_frequency=1,
        random_seeds=[42, 43, 44, 45, 46],
        replicates=1,
        fail_fast=False,
    )
