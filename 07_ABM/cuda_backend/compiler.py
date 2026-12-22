"""Compile validated pandas/CSV ABM inputs into contiguous float64 tensors."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from importlib import import_module

import numpy as np
import pandas as pd
import torch

from .schema import (
    AGENT_SOURCE_COLUMNS, ASSET_SOURCE_COLUMNS, CONSTRAINT_COLUMNS,
    EXPOSURE_SOURCE_COLUMNS, AgentFeature, AssetFeature, ExposureFeature,
)

REQUIRED = {
    "conditions": "40_abm_master_state_panel.csv",
    "agent_constraints": "40_abm_agent_class_constraint_lookup.csv",
    "asset_constraints": "40_abm_asset_class_constraint_lookup.csv",
    "connectedness": "40_abm_connectedness_matrix_lookup.csv",
    "agents": "42_initial_agent_balance_sheets.csv",
    "assets": "44_initial_asset_market_state.csv",
    "exposures": "45_agent_bilateral_exposure_network.csv",
    "validation": "45_agent_bilateral_exposure_validation.csv",
}

REGIME_LABELS = ("calm", "buildup", "crisis", "recovery")
REGIME_CODES = {
    "normal": 0,
    "calm": 0,
    "stressed": 1,
    "stress": 1,
    "buildup": 1,
    "build-up": 1,
    "crisis": 2,
    "acute": 2,
    "recovery": 3,
}


def _compile_regime_signals(
    conditions: pd.DataFrame,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode the causally detected market stage for the CUDA simulation.

    The upstream regime detector supplies the persistent four-state label.
    Older input panels are supported by reconstructing the same hierarchy from
    the recovery/crisis indicators and the public crisis probability.
    """
    probability_source = next(
        (
            conditions[column]
            for column in (
                "threshold_crisis_probability",
                "public_crisis_probability",
                "hmm_crisis_probability",
            )
            if column in conditions
        ),
        pd.Series(0.0, index=conditions.index),
    )
    probability = pd.to_numeric(
        probability_source, errors="coerce"
    ).fillna(0.0).clip(0.0, 1.0)

    if "threshold_regime" in conditions:
        labels = (
            conditions["threshold_regime"].fillna("").astype(str)
            .str.strip().str.lower()
        )
    else:
        labels = pd.Series("", index=conditions.index, dtype="object")
    codes = labels.map(REGIME_CODES)

    crisis = pd.to_numeric(
        conditions.get(
            "threshold_crisis_indicator",
            pd.Series(0.0, index=conditions.index),
        ),
        errors="coerce",
    ).fillna(0.0).gt(0.0)
    recovery = pd.to_numeric(
        conditions.get(
            "threshold_recovery_indicator",
            pd.Series(0.0, index=conditions.index),
        ),
        errors="coerce",
    ).fillna(0.0).gt(0.0)
    inferred = pd.Series(
        np.select(
            [
                recovery.to_numpy(),
                crisis.to_numpy() | probability.ge(0.75).to_numpy(),
                probability.ge(0.10).to_numpy(),
            ],
            [3, 2, 1],
            default=0,
        ),
        index=conditions.index,
        dtype="int64",
    )
    codes = codes.fillna(inferred).astype("int64").clip(0, 3)

    # confidence expresses how strongly the observed data support the current
    # state.  it is intentionally continuous so build-up and recovery do not
    # create one-tick discontinuities in agent behaviour.
    confidence = probability.copy()
    confidence.loc[codes.eq(0)] = 1.0 - probability.loc[codes.eq(0)]
    confidence.loc[codes.eq(2)] = probability.loc[codes.eq(2)].clip(lower=0.50)
    confidence.loc[codes.eq(3)] = probability.loc[codes.eq(3)]

    ages = np.zeros(len(codes), dtype=np.int64)
    transitions = np.zeros(len(codes), dtype=np.bool_)
    previous = None
    age = 0
    for position, code in enumerate(codes.to_numpy(dtype=np.int64)):
        if previous is None or code != previous:
            age = 0
            transitions[position] = position > 0
        else:
            age += 1
        ages[position] = age
        previous = code

    return (
        torch.tensor(codes.to_numpy(copy=True), dtype=torch.int64),
        torch.tensor(confidence.to_numpy(copy=True), dtype=torch.float64),
        torch.tensor(ages, dtype=torch.int64),
        torch.tensor(transitions, dtype=torch.bool),
    )


def _numeric_frame(df: pd.DataFrame) -> tuple[torch.Tensor, dict[str, int]]:
    numeric = df.select_dtypes(include="number").copy()
    numeric = numeric.replace([float("inf"), float("-inf")], pd.NA).fillna(0.0)
    return torch.tensor(numeric.to_numpy(dtype="float64"), dtype=torch.float64), {
        name: i for i, name in enumerate(numeric.columns)
    }


def _hot_tensor(df: pd.DataFrame, mapping: dict, width: int) -> torch.Tensor:
    out = torch.zeros((len(df), width), dtype=torch.float64)
    for feature, column in mapping.items():
        if column in df:
            out[:, int(feature)] = torch.tensor(
                pd.to_numeric(df[column], errors="coerce").fillna(0.0).to_numpy(copy=True),
                dtype=torch.float64,
            )
    return out


def _channel_capacity_tensor(
    conditions: pd.DataFrame,
    edges: pd.DataFrame,
    node_risk: pd.DataFrame,
) -> torch.Tensor:
    """Dated lender-class/funding-layer capacity for each bilateral edge."""
    dates = pd.to_datetime(conditions["Dates"], errors="coerce")
    if node_risk.empty:
        return torch.ones((len(conditions), len(edges)), dtype=torch.float64)
    local = node_risk.copy()
    local["Dates"] = pd.to_datetime(local["Dates"], errors="coerce")
    local["lending_limit_multiplier"] = pd.to_numeric(
        local["lending_limit_multiplier"], errors="coerce"
    ).clip(0.10, 1.0)
    risk_source = (
        local["counterparty_risk_weight"]
        if "counterparty_risk_weight" in local
        else pd.Series(1.0, index=local.index)
    )
    local["counterparty_risk_weight"] = pd.to_numeric(
        risk_source, errors="coerce"
    ).fillna(0.01).clip(lower=0.01)
    classes = local.get("agent_class", pd.Series("", index=local.index)).fillna("").astype(str)
    class_aliases = {
        "asset manager": "investment fund",
        "fund": "investment fund",
        "central bank": "policy authority",
        "leveraged investor": "investment fund",
    }
    leveraged_classes = {
        "commercial bank", "shadow bank", "broker-dealer",
        "insurer", "investment fund",
    }
    mapping = local.get("constraint_mapping", pd.Series("", index=local.index)).fillna("").astype(str)
    capacity = torch.ones((len(conditions), len(edges)), dtype=torch.float64)
    for edge_index, edge in edges.reset_index(drop=True).iterrows():
        lender_class = str(edge.get("lender_agent_class", "")).strip().lower()
        exposure_type = str(edge.get("exposure_type", "")).strip().lower()
        class_match = classes.str.lower().str.split(";").apply(
            lambda values: (
                lender_class
                in {
                    class_aliases.get(value.strip(), value.strip())
                    for value in values
                }
                or (
                    lender_class in leveraged_classes
                    and "all leveraged agents"
                    in {value.strip() for value in values}
                )
            )
        )
        channel_pattern = (
            r"borrowing_capacity|collateral|funding"
            if exposure_type == "repo"
            else r"funding|leverage_limit|cash_buffer"
        )
        channel_match = mapping.str.lower().str.contains(
            channel_pattern, regex=True, na=False
        )
        selected = local.loc[class_match & channel_match].copy()
        if selected.empty:
            selected = local.loc[class_match].copy()
        if selected.empty:
            continue
        selected["_weighted"] = (
            selected["lending_limit_multiplier"]
            * selected["counterparty_risk_weight"]
        )
        grouped = selected.groupby("Dates", as_index=True).agg(
            weighted=("_weighted", "sum"),
            weight=("counterparty_risk_weight", "sum"),
        )
        daily = (grouped["weighted"] / grouped["weight"].clip(lower=1e-12)).reindex(dates)
        daily = daily.ffill(limit=5).fillna(1.0).clip(0.10, 1.0)
        capacity[:, edge_index] = torch.tensor(
            daily.to_numpy(dtype="float64"), dtype=torch.float64
        )
    return capacity


def _category_map(values: pd.Series) -> dict[str, int]:
    return {value: i for i, value in enumerate(sorted(values.astype(str).unique()))}


def compile_market_window(
    input_root: str | Path,
    output_path: str | Path,
    *,
    start_date: str | None = None,
    ticks: int = 10,
    random_seed: int = 2026,
    initialise_first_state: bool = True,
) -> dict[str, Any]:
    root, output = Path(input_root), Path(output_path)
    frames = {key: pd.read_csv(root / filename) for key, filename in REQUIRED.items()}
    node_risk_path = root / "33_connectedness_abm_node_risk_weights.csv"
    frames["node_risk"] = (
        pd.read_csv(node_risk_path) if node_risk_path.exists() else pd.DataFrame()
    )
    failed = frames["validation"].loc[frames["validation"]["status"].astype(str).str.lower() != "pass"]
    if not failed.empty:
        raise ValueError(f"Bilateral input validation failed: {failed['check'].tolist()}")

    conditions = frames["conditions"].copy()
    conditions["Dates"] = pd.to_datetime(conditions["Dates"])
    if start_date is not None:
        conditions = conditions.loc[conditions["Dates"] >= pd.Timestamp(start_date)]
    conditions = conditions.sort_values("Dates").head(ticks).reset_index(drop=True)
    if conditions.empty:
        raise ValueError("The requested historical market window is empty.")
    dates = conditions["Dates"].dt.strftime("%Y-%m-%d").tolist()

    # the cpu engine's prepare_agent_state contract excludes reduced-form and
    # inactive mechanism rows from the ordinary balance-sheet simulation.
    all_agents = frames["agents"]
    active = pd.to_numeric(all_agents["is_active_trading_agent"], errors="coerce").fillna(0).eq(1)
    validated_agents = all_agents.loc[active].reset_index(drop=True)
    validated_assets, validated_edges = frames["assets"], frames["exposures"]
    cpu = import_module("07_ABM.05_build_balance_sheet")
    assets = cpu.prepare_asset_state(validated_assets)
    agents = cpu.prepare_agent_state(all_agents, assets)
    rng = np.random.default_rng(random_seed)
    edges = cpu.prepare_bilateral_exposure_network(
        validated_edges, agents, rng=rng, require_network=True
    )
    agents = cpu.synchronise_agent_encumbrance(agents, edges)
    agent_lookup = frames["agent_constraints"].copy()
    asset_lookup = frames["asset_constraints"].copy()
    for lookup in (agent_lookup, asset_lookup):
        lookup["Dates"] = pd.to_datetime(lookup["Dates"], errors="coerce")
    agent_lookup["agent_class_key"] = agent_lookup["agent_class"].map(cpu.normalise_name)
    asset_lookup["asset_class_key"] = asset_lookup["asset_class"].map(cpu.normalise_name)
    if initialise_first_state:
        first_state = conditions.iloc[0]
        assets = cpu.update_asset_constraints_for_tick(
            assets, first_state, asset_class_lookup=asset_lookup, initialise=True
        )
        agents = cpu.initialise_agents_under_first_state(
            agents, assets, first_state, agent_class_lookup=agent_lookup, edges=edges
        )
    agent_ids = agents["agent_id"].astype(str).tolist()
    asset_ids = assets["asset_id"].astype(str).tolist()
    agent_index = {v: i for i, v in enumerate(agent_ids)}
    asset_index = {v: i for i, v in enumerate(asset_ids)}
    class_index = _category_map(agents["agent_class"])

    holdings = torch.stack([
        torch.tensor(pd.to_numeric(agents.get(f"q_{asset_id}", agents.get(f"quantity_{asset_id}", 0.0)), errors="coerce").fillna(0.0).to_numpy(copy=True), dtype=torch.float64)
        for asset_id in asset_ids
    ], dim=1)
    encumbered = torch.stack([
        torch.tensor(pd.to_numeric(agents.get(f"encumbered_quantity_{asset_id}", 0.0), errors="coerce").fillna(0.0).to_numpy(copy=True), dtype=torch.float64)
        for asset_id in asset_ids
    ], dim=1)

    edge_tensor = _hot_tensor(edges, EXPOSURE_SOURCE_COLUMNS, len(ExposureFeature))
    lender = torch.tensor([agent_index[str(v)] for v in edges["lender_agent_id"]], dtype=torch.int64)
    borrower = torch.tensor([agent_index[str(v)] for v in edges["borrower_agent_id"]], dtype=torch.int64)
    collateral_asset = torch.tensor([asset_index.get(str(v), -1) for v in edges["collateral_asset_id"]], dtype=torch.int64)
    exposure_types = _category_map(edges["exposure_type"])
    channel_capacity = _channel_capacity_tensor(
        conditions, edges, frames["node_risk"]
    )

    condition_tensor = torch.zeros((len(conditions), len(CONSTRAINT_COLUMNS)), dtype=torch.float64)
    for i, col in enumerate(CONSTRAINT_COLUMNS):
        if col in conditions:
            condition_tensor[:, i] = torch.tensor(pd.to_numeric(conditions[col], errors="coerce").fillna(0.0).to_numpy(copy=True), dtype=torch.float64)

    agent_constraint_columns = [
        "agent_target_funding_cost_multiplier",
        "agent_target_collateral_haircut_multiplier",
        "agent_target_leverage_limit_multiplier",
        "agent_target_margin_requirement_multiplier",
        "agent_target_cash_buffer_requirement_multiplier",
    ]
    agent_constraint = torch.empty((len(conditions), len(agents), len(agent_constraint_columns)), dtype=torch.float64)
    agent_liquidity_hoarding_pressure = torch.zeros(
        (len(conditions), len(agents)), dtype=torch.float64
    )
    asset_constraint_columns = [
        "asset_target_market_depth_multiplier",
        "asset_target_collateral_haircut_multiplier",
        "asset_target_margin_requirement_multiplier",
        "price_impact_sensitivity",
    ]
    asset_constraint = torch.empty((len(conditions), len(assets), len(asset_constraint_columns)), dtype=torch.float64)
    asset_forced_sale_pressure = torch.zeros(
        (len(conditions), len(assets)), dtype=torch.float64
    )
    for tick, row in conditions.iterrows():
        date = row["Dates"]
        current_agents = agent_lookup.loc[agent_lookup["Dates"].eq(date)].drop_duplicates("agent_class_key", keep="last").set_index("agent_class_key")
        for i, agent_class in enumerate(agents["agent_class"].map(cpu.normalise_name)):
            defaults = [row[CONSTRAINT_COLUMNS[0]], row[CONSTRAINT_COLUMNS[1]], row[CONSTRAINT_COLUMNS[2]], row[CONSTRAINT_COLUMNS[3]], row[CONSTRAINT_COLUMNS[5]]]
            matched = current_agents.loc[agent_class] if agent_class in current_agents.index else None
            agent_constraint[tick, i] = torch.tensor([
                float(pd.to_numeric(matched.get(col, default) if matched is not None else default, errors="coerce"))
                for col, default in zip(agent_constraint_columns, defaults)
            ], dtype=torch.float64)
            raw_hoarding = (
                matched.get("liquidity_hoarding_pressure", row.get("liquidity_hoarding_pressure", 0.0))
                if matched is not None
                else row.get("liquidity_hoarding_pressure", 0.0)
            )
            agent_liquidity_hoarding_pressure[tick, i] = float(
                np.clip(pd.to_numeric(raw_hoarding, errors="coerce"), 0.0, 1.0)
            )
        current_assets = asset_lookup.loc[asset_lookup["Dates"].eq(date)].drop_duplicates("asset_id", keep="last").set_index("asset_id")
        for j, asset_id in enumerate(asset_ids):
            default_price_impact = float(assets.iloc[j]["base_price_impact_parameter"])
            defaults = [row[CONSTRAINT_COLUMNS[4]], row[CONSTRAINT_COLUMNS[1]], row[CONSTRAINT_COLUMNS[3]], default_price_impact]
            matched = current_assets.loc[asset_id] if asset_id in current_assets.index else None
            asset_constraint[tick, j] = torch.tensor([
                float(pd.to_numeric(matched.get(col, default) if matched is not None else default, errors="coerce"))
                for col, default in zip(asset_constraint_columns, defaults)
            ], dtype=torch.float64)
            raw_forced_sale_pressure = (
                matched.get("forced_sale_pressure_score", row.get("forced_sale_pressure_score", 0.0))
                if matched is not None
                else row.get("forced_sale_pressure_score", 0.0)
            )
            numeric_forced_sale_pressure = pd.to_numeric(
                raw_forced_sale_pressure, errors="coerce"
            )
            asset_forced_sale_pressure[tick, j] = (
                float(np.clip(numeric_forced_sale_pressure, 0.0, 1.0))
                if pd.notna(numeric_forced_sale_pressure)
                else 0.0
            )

    source_tensors, feature_indexes = {}, {}
    for name, frame in frames.items():
        if name == "validation":
            continue
        source_tensors[name], feature_indexes[name] = _numeric_frame(frame)

    agent_hot = _hot_tensor(agents, AGENT_SOURCE_COLUMNS, len(AgentFeature))
    if "long_term_debt" not in agents and "debt" in agents:
        debt = pd.to_numeric(agents["debt"], errors="coerce").fillna(0.0)
        agent_hot[:, AgentFeature.LONG_TERM_DEBT] = torch.tensor(debt.to_numpy(copy=True), dtype=torch.float64)
    if "base_max_leverage" not in agents:
        agent_hot[:, AgentFeature.BASE_MAX_LEVERAGE] = agent_hot[:, AgentFeature.MAX_LEVERAGE]
    if "base_liquidity_buffer_target" not in agents:
        agent_hot[:, AgentFeature.BASE_LIQUIDITY_BUFFER_TARGET] = torch.tensor(pd.to_numeric(agents["liquidity_buffer_target"], errors="coerce").fillna(0.05).to_numpy(copy=True), dtype=torch.float64)
    if "base_funding_cost" not in agents:
        agent_hot[:, AgentFeature.BASE_FUNDING_COST] = 0.03
    if "current_funding_cost_rate" not in agents:
        agent_hot[:, AgentFeature.CURRENT_FUNDING_COST_RATE] = 0.03
    asset_hot = _hot_tensor(assets, ASSET_SOURCE_COLUMNS, len(AssetFeature))
    outside = (asset_hot[:, AssetFeature.OUTSTANDING_QUANTITY] - holdings.sum(dim=0)).clamp_min(0.0)
    if "external_market_inventory_quantity" not in assets:
        asset_hot[:, AssetFeature.EXTERNAL_INVENTORY] = outside

    target_weights = torch.tensor(
        agents[[f"target_weight_{asset_id}" for asset_id in asset_ids]].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(copy=True),
        dtype=torch.float64,
    )
    priority_order = []
    for _, agent in agents.iterrows():
        priority_col = cpu.select_liquidation_priority_column(str(agent["strategy_type"]))
        priority_order.append(sorted(range(len(asset_ids)), key=lambda j: float(assets.iloc[j][priority_col])))
    asset_nodes = [cpu.normalise_connectedness_node(v) for v in assets["connectedness_node"]]
    connectedness = frames["connectedness"].copy()
    connectedness["Dates"] = pd.to_datetime(connectedness["Dates"], errors="coerce")
    connectedness_matrix = torch.zeros((len(conditions), len(assets), len(assets)), dtype=torch.float64)
    for tick, row in conditions.iterrows():
        current = connectedness.loc[connectedness["Dates"].eq(row["Dates"])]
        for _, link in current.iterrows():
            receiver = cpu.normalise_connectedness_node(link["receiver"])
            transmitter = cpu.normalise_connectedness_node(link["transmitter"])
            if receiver in asset_nodes and transmitter in asset_nodes and receiver != transmitter:
                connectedness_matrix[tick, asset_nodes.index(receiver), asset_nodes.index(transmitter)] = float(link["connectedness_weight"])
    shock_indicator = torch.zeros((len(conditions), len(assets)), dtype=torch.float64)
    for tick, row in conditions.iterrows():
        for j, asset in assets.iterrows():
            primary = float(np.clip(pd.to_numeric(row.get(f"SHOCK_{asset['connectedness_node']}", 0.0), errors="coerce"), 0, 1))
            secondary_node = str(asset.get("secondary_connectedness_node", "")).strip()
            secondary = float(np.clip(pd.to_numeric(row.get(f"SHOCK_{secondary_node}", 0.0), errors="coerce"), 0, 1)) if secondary_node and secondary_node.lower() != "nan" else 0.0
            shock_indicator[tick, j] = max(primary, secondary)
    calibration = cpu.ASSET_RETURN_CALIBRATION
    calibration_tensor = torch.tensor([[
        calibration[a][key]
        for key in (
            "crisis_entry_return",
            "stressed_daily_return",
            "mean_reversion",
            "recovery_multiplier",
            "annual_fundamental_growth",
            "spillover_sensitivity",
            "lower_cap",
            "upper_cap",
        )
    ] for a in asset_ids], dtype=torch.float64)
    (
        regime_stage,
        regime_confidence,
        regime_age,
        regime_transition,
    ) = _compile_regime_signals(conditions)
    crisis_indicator = regime_stage.eq(2)
    recovery_regime = regime_stage.eq(3)
    recovery_indicator = torch.maximum(
        torch.tensor(
            pd.to_numeric(
                conditions.get(
                    "threshold_recovery_indicator",
                    pd.Series(0.0, index=conditions.index),
                ),
                errors="coerce",
            ).fillna(0.0).clip(0.0, 1.0).to_numpy(copy=True),
            dtype=torch.float64,
        ),
        recovery_regime.to(torch.float64),
    )
    time_step_days = torch.tensor(
        pd.to_numeric(
            conditions.get(
                "calendar_days_since_previous_tick",
                pd.Series(1.0, index=conditions.index),
            ),
            errors="coerce",
        ).fillna(1.0).clip(1.0, 10.0).to_numpy(copy=True),
        dtype=torch.float64,
    )

    compiled: dict[str, Any] = {
        "version": 1,
        "initialise_first_state": bool(initialise_first_state),
        "dtype": "float64",
        "dates": dates,
        "agent_ids": agent_ids,
        "asset_ids": asset_ids,
        "edge_ids": edges["edge_id"].astype(str).tolist(),
        "category_indexes": {
            "agent_class": class_index,
            "asset_class": _category_map(assets["asset_class"]),
            "exposure_type": exposure_types,
        },
        "feature_indexes": feature_indexes,
        "agent_class_index": torch.tensor([class_index[str(v)] for v in agents["agent_class"]], dtype=torch.int64),
        "agent": agent_hot.unsqueeze(0),
        "asset": asset_hot.unsqueeze(0),
        "holdings": holdings.unsqueeze(0),
        "encumbered": encumbered.unsqueeze(0),
        "exposure": edge_tensor.unsqueeze(0),
        "lender_index": lender,
        "borrower_index": borrower,
        "collateral_asset_index": collateral_asset,
        "exposure_type_index": torch.tensor([exposure_types[str(v)] for v in edges["exposure_type"]], dtype=torch.int64),
        "channel_lending_capacity": channel_capacity,
        "initial_collateral_quantity": torch.tensor(
            pd.to_numeric(edges["collateral_quantity"], errors="coerce")
            .fillna(0.0).to_numpy(copy=True),
            dtype=torch.float64,
        ),
        "condition": condition_tensor,
        # systemic default eligibility is deliberately distinct from the
        # smoothed public crisis probability. the latter can rise during a
        # moderate warning episode and remains a behavioural signal; only the
        # empirically classified crisis regime may unlock buffer/liquidity
        # defaults and their network cascade.
        "crisis_indicator": crisis_indicator,
        "crisis_gate_schema_v1": True,
        "regime_stage": regime_stage,
        "regime_confidence": regime_confidence,
        "regime_age": regime_age,
        "regime_transition": regime_transition,
        "regime_labels": list(REGIME_LABELS),
        "regime_schema_v1": True,
        "calm_brownian_schema_v1": True,
        "time_step_days": time_step_days,
        "agent_constraint": agent_constraint,
        "agent_liquidity_hoarding_pressure": agent_liquidity_hoarding_pressure,
        "asset_forced_sale_pressure": asset_forced_sale_pressure,
        "repo_haircut_binding_v1": True,
        "channel_capacity_mapping_v2": True,
        "credit_loss_reserve_schema_v1": True,
        "asset_constraint": asset_constraint,
        "recovery_regime": recovery_regime,
        "rollover_multiplier": torch.tensor(pd.to_numeric(conditions["target_funding_provider_rollover_multiplier"], errors="coerce").fillna(1.0).to_numpy(copy=True), dtype=torch.float64),
        "rollover_uniform_pool": torch.tensor(rng.random(max(4096, ticks * len(edges))), dtype=torch.float64),
        "safe_asset_mask": torch.tensor([asset_id == "safe_asset" for asset_id in asset_ids], dtype=torch.bool),
        "liquidity_strategy": torch.tensor(agents["strategy_type"].astype(str).str.lower().str.contains("liquidity").to_numpy(), dtype=torch.bool),
        "conservative_strategy": torch.tensor(agents["strategy_type"].astype(str).str.lower().str.contains("conservative").to_numpy(), dtype=torch.bool),
        "risk_tolerance": torch.tensor(pd.to_numeric(agents["risk_tolerance"], errors="coerce").fillna(0.5).to_numpy(copy=True), dtype=torch.float64),
        "liquidation_sensitivity": torch.tensor(pd.to_numeric(agents["liquidation_sensitivity"], errors="coerce").fillna(0.25).to_numpy(copy=True), dtype=torch.float64),
        "target_weights": target_weights,
        "liquidity_provider": torch.tensor(agents["agent_group"].astype(str).eq("liquidity_provider").to_numpy(), dtype=torch.bool),
        "price_absorption": torch.tensor(pd.to_numeric(agents["price_impact_absorption_capacity"], errors="coerce").fillna(0.25).to_numpy(copy=True), dtype=torch.float64),
        "priority_order": torch.tensor(priority_order, dtype=torch.int64),
        "connectedness_matrix": connectedness_matrix,
        "asset_shock_indicator": shock_indicator,
        "asset_return_calibration": calibration_tensor,
        "recovery_indicator": recovery_indicator,
        "policy_support_multiplier": torch.tensor(pd.to_numeric(conditions["target_policy_support_multiplier"], errors="coerce").fillna(1.0).to_numpy(copy=True), dtype=torch.float64),
        "fundamental_demand_multiplier": torch.tensor(pd.to_numeric(conditions["target_fundamental_investor_demand_multiplier"], errors="coerce").fillna(1.0).to_numpy(copy=True), dtype=torch.float64),
        "source_numeric": source_tensors,
        "source_totals": {
            "cash": float(pd.to_numeric(agents["cash"]).sum()),
            "total_assets": float(pd.to_numeric(agents["total_assets"]).sum()),
            "liabilities": float(pd.to_numeric(agents["liabilities"]).sum()),
            "equity": float(pd.to_numeric(agents["equity"]).sum()),
            "holdings_quantity": float(holdings.sum()),
            "exposure_value": float(pd.to_numeric(edges["exposure_value"]).sum()),
        },
        "validated_input_totals": {
            "cash": float(pd.to_numeric(validated_agents["cash"]).sum()),
            "total_assets": float(pd.to_numeric(validated_agents["total_assets"]).sum()),
            "liabilities": float(pd.to_numeric(validated_agents["liabilities"]).sum()),
            "equity": float(pd.to_numeric(validated_agents["equity"]).sum()),
            "exposure_value": float(pd.to_numeric(validated_edges["exposure_value"]).sum()),
        },
        "random_seed": int(random_seed),
    }
    verify_compiled_totals(compiled)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(compiled, output)
    return compiled


def verify_compiled_totals(compiled: dict[str, Any], atol: float = 1e-8) -> dict[str, float]:
    agent, exposure = compiled["agent"][0], compiled["exposure"][0]
    actual = {
        "cash": float(agent[:, AgentFeature.CASH].sum()),
        "total_assets": float(agent[:, AgentFeature.TOTAL_ASSETS].sum()),
        "liabilities": float(agent[:, AgentFeature.LIABILITIES].sum()),
        "equity": float(agent[:, AgentFeature.EQUITY].sum()),
        "holdings_quantity": float(compiled["holdings"].sum()),
        "exposure_value": float(exposure[:, ExposureFeature.VALUE].sum()),
    }
    for key, expected in compiled["source_totals"].items():
        if abs(actual[key] - expected) > atol * max(1.0, abs(expected)):
            raise AssertionError(f"Compiled total mismatch for {key}: {actual[key]} != {expected}")
    return actual
