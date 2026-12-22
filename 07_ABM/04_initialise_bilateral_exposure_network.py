from __future__ import annotations

from collections import deque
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

INITIAL_AGENT_BALANCE_SHEETS_FILE = DEFAULT_OUTPUT_ROOT / "42_initial_agent_balance_sheets.csv"
INITIAL_ASSET_MARKET_STATE_FILE = DEFAULT_OUTPUT_ROOT / "44_initial_asset_market_state.csv"
BILATERAL_EXPOSURE_NETWORK_FILE = DEFAULT_OUTPUT_ROOT / "45_agent_bilateral_exposure_network.csv"
BILATERAL_EXPOSURE_MANIFEST_FILE = DEFAULT_OUTPUT_ROOT / "45_agent_bilateral_exposure_manifest.csv"
BILATERAL_EXPOSURE_SUMMARY_FILE = DEFAULT_OUTPUT_ROOT / "45_agent_bilateral_exposure_summary.csv"
BILATERAL_EXPOSURE_VALIDATION_FILE = DEFAULT_OUTPUT_ROOT / "45_agent_bilateral_exposure_validation.csv"

CANONICAL_ASSET_IDS = ["credit_sensitive_asset", "financial_sector_equity_asset", "real_estate_collateral_sensitive_asset", "broad_risky_asset", "safe_asset", "liquidity_sensitive_etf_market_dislocation_asset",]
REPO_COLLATERAL_PRIORITY = ["safe_asset", "credit_sensitive_asset", "broad_risky_asset", "real_estate_collateral_sensitive_asset", "financial_sector_equity_asset", "liquidity_sensitive_etf_market_dislocation_asset",]
TOLERANCE = 1e-8


def read_csv_resilient(input_path: str | Path) -> pd.DataFrame:
    input_path = Path(input_path)
    gc.collect()
    try:
        return pd.read_csv(input_path, engine="pyarrow")
    except Exception:
        return pd.read_csv(input_path)


def write_csv_chunked(df: pd.DataFrame, output_path: str | Path, chunksize: int = 500) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, chunksize=chunksize)


def load_initialisation_inputs(
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(input_root).expanduser()
    agent_path = root / INITIAL_AGENT_BALANCE_SHEETS_FILE.name
    asset_path = root / INITIAL_ASSET_MARKET_STATE_FILE.name
    if not agent_path.exists():
        raise FileNotFoundError(f"Required initial agent balance sheets not found: {agent_path}")
    if not asset_path.exists():
        raise FileNotFoundError(f"Required initial asset state not found: {asset_path}")

    agents = read_csv_resilient(agent_path)
    assets = read_csv_resilient(asset_path)
    required_agents = {
        "agent_id", "agent_class", "agent_group", "repo_borrowing",
        "interbank_borrowing", "repo_lending_capacity",
        "interbank_lending_capacity", "reverse_repo_assets",
        "interbank_loan_assets", "is_active_trading_agent",
    }
    missing = sorted(required_agents.difference(agents.columns))
    if missing:
        raise ValueError(f"Agent table missing required columns: {missing}")
    required_assets = {"asset_id", "price", "h_j_t"}
    missing_assets = sorted(required_assets.difference(assets.columns))
    if missing_assets:
        raise ValueError(f"Asset table missing required columns: {missing_assets}")
    if agents["agent_id"].isna().any() or agents["agent_id"].duplicated().any():
        raise ValueError("Agent IDs must be complete and unique.")
    if set(assets["asset_id"]) != set(CANONICAL_ASSET_IDS) or assets["asset_id"].duplicated().any():
        raise ValueError("Asset state must contain each canonical asset ID exactly once.")
    prices = pd.to_numeric(assets["price"], errors="coerce")
    haircuts = pd.to_numeric(assets["h_j_t"], errors="coerce")
    if prices.isna().any() or not np.isfinite(prices).all() or prices.le(0).any():
        raise ValueError("Asset prices must be finite and strictly positive.")
    if (
        haircuts.isna().any()
        or not np.isfinite(haircuts).all()
        or haircuts.lt(0).any()
        or haircuts.ge(1).any()
    ):
        raise ValueError("Repo haircuts must be finite and in [0, 1).")

    numeric_agent_cols = [
        "repo_borrowing", "interbank_borrowing", "repo_lending_capacity",
        "interbank_lending_capacity", "reverse_repo_assets", "interbank_loan_assets",
    ]
    agents[numeric_agent_cols] = agents[numeric_agent_cols].apply(pd.to_numeric, errors="coerce")
    if agents[numeric_agent_cols].isna().any().any() or not np.isfinite(agents[numeric_agent_cols]).all().all():
        raise ValueError("Bilateral funding and capacity fields must be complete and finite.")
    if agents[numeric_agent_cols].lt(0).any().any():
        raise ValueError("Bilateral funding and capacity fields cannot be negative.")

    print(f"Loaded initial agent balance sheets: {agent_path}")
    print(f"Loaded initial asset market state: {asset_path}")
    return agents, assets


def _max_flow_allocation(
    lender_capacity: pd.Series,
    borrower_need: pd.Series,
    rng: np.random.Generator,
) -> dict[tuple[str, str], float]:
    """Solve exact lender-to-borrower allocation with no self-links."""

    lender_capacity = lender_capacity[lender_capacity.gt(TOLERANCE)].astype(float)
    borrower_need = borrower_need[borrower_need.gt(TOLERANCE)].astype(float)
    total_capacity = float(lender_capacity.sum())
    total_need = float(borrower_need.sum())
    if not np.isclose(total_capacity, total_need, rtol=1e-10, atol=TOLERANCE):
        raise ValueError(
            "Lender assets and borrower liabilities differ before allocation: "
            f"need={total_need}, capacity={total_capacity}."
        )
    if total_need <= TOLERANCE:
        return {}

    source, sink = "__source__", "__sink__"
    residual: dict[tuple[str, str], float] = {}
    adjacency: dict[str, list[str]] = {}

    def add_edge(u: str, v: str, capacity: float) -> None:
        residual[(u, v)] = float(capacity)
        residual[(v, u)] = 0.0
        adjacency.setdefault(u, []).append(v)
        adjacency.setdefault(v, []).append(u)

    lenders = lender_capacity.index.astype(str).tolist()
    borrowers = borrower_need.index.astype(str).tolist()
    rng.shuffle(lenders)
    rng.shuffle(borrowers)
    for lender in lenders:
        add_edge(source, f"L:{lender}", lender_capacity[lender])
    for borrower in borrowers:
        add_edge(f"B:{borrower}", sink, borrower_need[borrower])
    link_capacity: dict[tuple[str, str], float] = {}
    for lender in lenders:
        permitted = [borrower for borrower in borrowers if borrower != lender]
        rng.shuffle(permitted)
        for borrower in permitted:
            capacity = min(lender_capacity[lender], borrower_need[borrower])
            add_edge(f"L:{lender}", f"B:{borrower}", capacity)
            link_capacity[(lender, borrower)] = capacity

    flow = 0.0
    while flow + TOLERANCE < total_need:
        parent = {source: None}
        queue = deque([source])
        while queue and sink not in parent:
            u = queue.popleft()
            neighbours = adjacency.get(u, []).copy()
            rng.shuffle(neighbours)
            for v in neighbours:
                if v not in parent and residual.get((u, v), 0.0) > TOLERANCE:
                    parent[v] = u
                    queue.append(v)
                    if v == sink:
                        break
        if sink not in parent:
            raise ValueError(
                "Exact bilateral allocation is infeasible under no-self-lending constraints: "
                f"allocated={flow}, required={total_need}."
            )
        path_capacity = np.inf
        v = sink
        while parent[v] is not None:
            u = parent[v]
            path_capacity = min(path_capacity, residual[(u, v)])
            v = u
        v = sink
        while parent[v] is not None:
            u = parent[v]
            residual[(u, v)] -= path_capacity
            residual[(v, u)] += path_capacity
            v = u
        flow += path_capacity

    allocation = {}
    for (lender, borrower), capacity in link_capacity.items():
        used = capacity - residual[(f"L:{lender}", f"B:{borrower}")]
        if used > TOLERANCE:
            allocation[(lender, borrower)] = float(used)
    return allocation


def _repo_collateral_tranches(
    agents: pd.DataFrame,
    assets: pd.DataFrame,
) -> dict[str, list[dict[str, float | str]]]:
    """Reserve borrower collateral without rehypothecation."""

    asset_state = assets.set_index("asset_id")
    tranches: dict[str, list[dict[str, float | str]]] = {}
    for _, borrower in agents.iterrows():
        borrower_id = str(borrower["agent_id"])
        remaining_need = float(borrower["repo_borrowing"])
        borrower_tranches = []
        for asset_id in REPO_COLLATERAL_PRIORITY:
            if remaining_need <= TOLERANCE:
                break
            price = float(asset_state.at[asset_id, "price"])
            haircut = float(asset_state.at[asset_id, "h_j_t"])
            quantity = float(pd.to_numeric(
                borrower.get(f"quantity_{asset_id}", 0.0), errors="coerce"
            ))
            collateral_value_available = max(quantity * price, 0.0)
            exposure_supported = collateral_value_available * (1.0 - haircut)
            exposure = min(remaining_need, exposure_supported)
            if exposure <= TOLERANCE:
                continue
            collateral_value = exposure / (1.0 - haircut)
            borrower_tranches.append({
                "exposure_remaining": exposure,
                "collateral_asset_id": asset_id,
                "collateral_value_per_exposure": 1.0 / (1.0 - haircut),
                "initial_collateral_price": price,
                "haircut": haircut,
                "collateral_quantity_per_exposure": 1.0 / ((1.0 - haircut) * price),
            })
            remaining_need -= exposure
        if remaining_need > TOLERANCE:
            raise ValueError(
                f"Insufficient unencumbered collateral for borrower {borrower_id}: "
                f"shortfall={remaining_need}."
            )
        tranches[borrower_id] = borrower_tranches
    return tranches


def _maturity_terms(exposure_type: str, rng: np.random.Generator) -> tuple[str, float, float]:
    if exposure_type == "repo":
        maturity = str(rng.choice(["overnight", "one_week", "one_month"], p=[0.50, 0.35, 0.15]))
    else:
        maturity = str(rng.choice(["overnight", "one_week", "one_month", "three_month"], p=[0.35, 0.30, 0.25, 0.10]))
    terms = {
        "overnight": (0.92, 0.55),
        "one_week": (0.88, 0.45),
        "one_month": (0.82, 0.35),
        "three_month": (0.76, 0.25),
    }
    return maturity, *terms[maturity]


def build_bilateral_exposure_network(
    agents: pd.DataFrame,
    assets: pd.DataFrame,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Allocate exact repo and interbank balance-sheet amounts to counterparties."""

    active = agents.loc[pd.to_numeric(
        agents["is_active_trading_agent"], errors="coerce"
    ).eq(1)].copy()
    if active.empty:
        raise ValueError("No active agents are available for the bilateral network.")
    active = active.set_index(active["agent_id"].astype(str), drop=False)
    rng = np.random.default_rng(random_seed)
    collateral = _repo_collateral_tranches(active.reset_index(drop=True), assets)
    rows = []
    edge_counter = 1

    layer_specs = [
        ("repo", "repo_borrowing", "repo_lending_capacity", "reverse_repo_assets"),
        ("unsecured_interbank", "interbank_borrowing", "interbank_lending_capacity", "interbank_loan_assets"),
    ]
    for exposure_type, borrowing_col, capacity_col, lender_asset_col in layer_specs:
        needs = pd.to_numeric(active[borrowing_col], errors="coerce")
        capacities = pd.to_numeric(active[capacity_col], errors="coerce")
        lender_assets = pd.to_numeric(active[lender_asset_col], errors="coerce")
        if (lender_assets > capacities + TOLERANCE).any():
            raise ValueError(f"{exposure_type} lender assets exceed lending capacity.")
        allocation = _max_flow_allocation(lender_assets, needs, rng)

        for (lender_id, borrower_id), allocated_value in allocation.items():
            pieces = []
            if exposure_type == "repo":
                remaining = allocated_value
                borrower_tranches = collateral[borrower_id]
                for tranche in borrower_tranches:
                    available = float(tranche["exposure_remaining"])
                    piece = min(remaining, available)
                    if piece <= TOLERANCE:
                        continue
                    tranche["exposure_remaining"] = available - piece
                    pieces.append((piece, tranche))
                    remaining -= piece
                    if remaining <= TOLERANCE:
                        break
                if remaining > TOLERANCE:
                    raise ValueError(f"Collateral allocation residual for borrower {borrower_id}: {remaining}")
            else:
                pieces = [(allocated_value, None)]

            for exposure_value, tranche in pieces:
                lender = active.loc[lender_id]
                borrower = active.loc[borrower_id]
                maturity, rollover_probability, rollover_sensitivity = _maturity_terms(exposure_type, rng)
                if exposure_type == "repo":
                    haircut = float(tranche["haircut"])
                    collateral_value = exposure_value / (1.0 - haircut)
                    collateral_asset_id = str(tranche["collateral_asset_id"])
                    collateral_price = float(tranche["initial_collateral_price"])
                    collateral_quantity = collateral_value / collateral_price
                    recovery_rate = 0.75
                    potential_default_loss = 0.0
                else:
                    haircut = 0.0
                    collateral_value = 0.0
                    collateral_asset_id = "none"
                    collateral_price = 0.0
                    collateral_quantity = 0.0
                    recovery_rate = 0.35
                loss_given_default = 1.0 - recovery_rate
                if exposure_type == "repo":
                    potential_default_loss = 0.0
                else:
                    potential_default_loss = exposure_value * loss_given_default
                rows.append({
                    "edge_id": f"E{edge_counter:06d}",
                    "funding_layer": exposure_type,
                    "lender_agent_id": lender_id,
                    "borrower_agent_id": borrower_id,
                    "lender_agent_class": lender["agent_class"],
                    "borrower_agent_class": borrower["agent_class"],
                    "exposure_type": exposure_type,
                    "exposure_value": exposure_value,
                    "initial_exposure_value": exposure_value,
                    "lender_asset_type": lender_asset_col,
                    "borrower_liability_type": borrowing_col,
                    "recovery_rate": recovery_rate,
                    "loss_given_default": loss_given_default,
                    "haircut": haircut,
                    "collateral_asset_id": collateral_asset_id,
                    "collateral_quantity": collateral_quantity,
                    "initial_collateral_price": collateral_price,
                    "collateral_value": collateral_value,
                    "rehypothecation_allowed": 0,
                    "potential_default_loss_at_initialisation": potential_default_loss,
                    "net_loss_exposure": potential_default_loss,
                    "maturity_bucket": maturity,
                    "base_rollover_probability": rollover_probability,
                    "rollover_sensitivity_to_crisis": rollover_sensitivity,
                    "lender_capacity_share": exposure_value / max(float(capacities[lender_id]), TOLERANCE),
                    "borrower_funding_share": exposure_value / max(float(needs[borrower_id]), TOLERANCE),
                    "is_active": 1,
                    "default_loss_realised": 0,
                    "funding_withdrawn_value": 0.0,
                    "cumulative_default_loss": 0.0,
                    "cumulative_funding_withdrawal": 0.0,
                })
                edge_counter += 1
    return pd.DataFrame(rows)


def validate_bilateral_exposure_network(
    agents: pd.DataFrame,
    network: pd.DataFrame,
) -> pd.DataFrame:
    """Enforce borrower, lender, collateral and identifier accounting."""

    checks = []
    def add(check: str, passed: bool, value, message: str) -> None:
        checks.append({"check": check, "status": "pass" if passed else "fail", "value": value, "message": message})

    active = agents.loc[pd.to_numeric(agents["is_active_trading_agent"], errors="coerce").eq(1)].copy()
    active_ids = set(active["agent_id"].astype(str))
    all_ids = set(agents["agent_id"].astype(str))
    reduced_ids = all_ids.difference(active_ids)
    add("unique_edge_ids", not network["edge_id"].duplicated().any(), int(network["edge_id"].duplicated().sum()), "Edge IDs are unique.")
    add("no_self_loops", network["lender_agent_id"].astype(str).ne(network["borrower_agent_id"].astype(str)).all(), int(network["lender_agent_id"].astype(str).eq(network["borrower_agent_id"].astype(str)).sum()), "No agent lends to itself.")
    referenced = set(network["lender_agent_id"].astype(str)) | set(network["borrower_agent_id"].astype(str))
    add("all_agents_exist", referenced.issubset(all_ids), len(referenced.difference(all_ids)), "Every network node exists in the agent table.")
    add("reduced_form_agents_excluded", referenced.isdisjoint(reduced_ids), len(referenced.intersection(reduced_ids)), "Reduced-form mechanisms are not ordinary network nodes.")
    values = pd.to_numeric(network["exposure_value"], errors="coerce")
    add("positive_finite_exposures", values.notna().all() and np.isfinite(values).all() and values.gt(0).all(), int((~values.gt(0)).sum()), "Exposure values are finite and positive.")
    expected_layers = set()
    if pd.to_numeric(active["repo_borrowing"], errors="coerce").sum() > TOLERANCE:
        expected_layers.add("repo")
    if pd.to_numeric(active["interbank_borrowing"], errors="coerce").sum() > TOLERANCE:
        expected_layers.add("unsecured_interbank")
    actual_layers = set(network["exposure_type"])
    add("funding_layers_exact", actual_layers == expected_layers, "; ".join(sorted(actual_layers)), "Network layers match positive initialized liabilities.")

    for exposure_type, borrowing_col, capacity_col, lender_asset_col in [
        ("repo", "repo_borrowing", "repo_lending_capacity", "reverse_repo_assets"),
        ("unsecured_interbank", "interbank_borrowing", "interbank_lending_capacity", "interbank_loan_assets"),
    ]:
        layer = network.loc[network["exposure_type"].eq(exposure_type)]
        borrower_actual = layer.groupby("borrower_agent_id")["exposure_value"].sum().reindex(active["agent_id"].astype(str), fill_value=0.0)
        borrower_required = active.set_index(active["agent_id"].astype(str))[borrowing_col]
        borrower_residual = (borrower_actual - borrower_required).abs()
        add(f"exact_{exposure_type}_borrower_funding", np.allclose(borrower_actual, borrower_required, rtol=1e-10, atol=TOLERANCE), float(borrower_residual.max()), f"{exposure_type} edges equal each borrower's initialized liability.")
        lender_actual = layer.groupby("lender_agent_id")["exposure_value"].sum().reindex(active["agent_id"].astype(str), fill_value=0.0)
        lender_capacity = active.set_index(active["agent_id"].astype(str))[capacity_col]
        lender_assets = active.set_index(active["agent_id"].astype(str))[lender_asset_col]
        add(f"{exposure_type}_within_lender_capacity", (lender_actual <= lender_capacity + TOLERANCE).all(), float((lender_actual - lender_capacity).clip(lower=0).max()), f"{exposure_type} exposures do not exceed type-specific lender capacity.")
        add(f"{exposure_type}_lender_assets_reconcile", np.allclose(lender_actual, lender_assets, rtol=1e-10, atol=TOLERANCE), float((lender_actual - lender_assets).abs().max()), f"{exposure_type} network claims equal lender-side assets.")
        add(f"{exposure_type}_layer_balances", np.isclose(lender_actual.sum(), borrower_required.sum(), rtol=1e-10, atol=TOLERANCE), float(lender_actual.sum() - borrower_required.sum()), f"{exposure_type} lender assets equal borrower liabilities.")

    repo = network.loc[network["exposure_type"].eq("repo")]
    collateral_ids_valid = set(repo["collateral_asset_id"]).issubset(CANONICAL_ASSET_IDS)
    add("canonical_repo_collateral_ids", collateral_ids_valid, bool(collateral_ids_valid), "Every repo collateral ID is canonical.")
    collateral_formula = repo["exposure_value"] / (1.0 - repo["haircut"])
    add("repo_collateral_haircut_formula", np.allclose(repo["collateral_value"], collateral_formula, rtol=1e-10, atol=TOLERANCE), float((repo["collateral_value"] - collateral_formula).abs().max()), "Repo collateral value equals exposure divided by one minus haircut.")
    pledged = repo.groupby(["borrower_agent_id", "collateral_asset_id"])["collateral_quantity"].sum()
    max_excess = 0.0
    for (borrower_id, asset_id), quantity in pledged.items():
        available = float(active.set_index(active["agent_id"].astype(str)).at[borrower_id, f"quantity_{asset_id}"])
        max_excess = max(max_excess, quantity - available)
    add("collateral_not_over_pledged", max_excess <= TOLERANCE, max_excess, "Pledged collateral does not exceed borrower holdings without rehypothecation.")
    add("rehypothecation_disabled", repo["rehypothecation_allowed"].eq(0).all(), int(repo["rehypothecation_allowed"].ne(0).sum()), "Repo collateral cannot be rehypothecated at initialization.")
    interbank = network.loc[network["exposure_type"].eq("unsecured_interbank")]
    add("interbank_is_unsecured", interbank["collateral_value"].eq(0).all() and interbank["collateral_asset_id"].eq("none").all(), int(interbank["collateral_value"].ne(0).sum()), "Interbank exposures carry no collateral.")
    return pd.DataFrame(checks)


def build_bilateral_exposure_manifest(network: pd.DataFrame) -> pd.DataFrame:
    descriptions = {
        "exposure_value": "Claim asset of the lender and matching funding liability of the borrower.",
        "funding_layer": "Exact initialized funding layer: repo or unsecured interbank.",
        "collateral_value": "Repo collateral market value, exposure divided by one minus haircut.",
        "collateral_quantity": "Collateral units reserved from borrower holdings.",
        "lender_asset_type": "Agent balance-sheet asset reconciled to the edge.",
        "borrower_liability_type": "Agent balance-sheet liability reconciled to the edge.",
    }
    return pd.DataFrame([
        {
            "column": col,
            "role": "identifier" if col.endswith("_id") or col == "edge_id" else "network_state_or_parameter",
            "missing_share": network[col].isna().mean(),
            "description": descriptions.get(col, "Bilateral exposure network field."),
        }
        for col in network.columns
    ])


def apply_encumbered_collateral_to_agents(
    agents: pd.DataFrame,
    network: pd.DataFrame,
) -> pd.DataFrame:
    """Expose pledged repo quantities to the runtime liquidation engine."""

    output = agents.copy()
    for asset_id in CANONICAL_ASSET_IDS:
        output[f"encumbered_quantity_{asset_id}"] = 0.0
    repo = network.loc[network["exposure_type"].eq("repo")]
    encumbered = repo.groupby(
        ["borrower_agent_id", "collateral_asset_id"]
    )["collateral_quantity"].sum()
    agent_index = output.set_index(output["agent_id"].astype(str)).index
    id_to_row = {
        str(agent_id): idx for idx, agent_id in output["agent_id"].astype(str).items()
    }
    for (borrower_id, asset_id), quantity in encumbered.items():
        if borrower_id not in agent_index or asset_id not in CANONICAL_ASSET_IDS:
            raise ValueError("Cannot attach encumbered collateral to agent holdings.")
        output.at[id_to_row[str(borrower_id)], f"encumbered_quantity_{asset_id}"] = quantity
    return output


def build_bilateral_exposure_summary(agents: pd.DataFrame, network: pd.DataFrame) -> pd.DataFrame:
    active_count = int(pd.to_numeric(agents["is_active_trading_agent"], errors="coerce").eq(1).sum())
    return pd.DataFrame([
        {"metric": "active_network_agents", "value": active_count, "description": "Active agents eligible as bilateral nodes."},
        {"metric": "bilateral_edges", "value": len(network), "description": "Directed repo and interbank edges."},
        {"metric": "repo_exposure", "value": network.loc[network["exposure_type"].eq("repo"), "exposure_value"].sum(), "description": "Exact repo liabilities allocated."},
        {"metric": "interbank_exposure", "value": network.loc[network["exposure_type"].eq("unsecured_interbank"), "exposure_value"].sum(), "description": "Exact interbank liabilities allocated."},
        {"metric": "repo_collateral_value", "value": network.loc[network["exposure_type"].eq("repo"), "collateral_value"].sum(), "description": "Initial repo collateral market value."},
        {"metric": "random_seed", "value": np.nan, "description": "Topology seed is recorded in the network initialization call."},
    ])


def initialise_bilateral_exposure_network(
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build, validate and save the exact bilateral funding network."""

    root = Path(input_root).expanduser()
    agents, assets = load_initialisation_inputs(root)
    network = build_bilateral_exposure_network(agents, assets, random_seed=random_seed)
    validation = validate_bilateral_exposure_network(agents, network)
    failures = validation.loc[validation["status"].eq("fail")]
    if not failures.empty:
        raise ValueError(
            "Bilateral exposure validation failed:\n"
            + failures[["check", "message"]].to_string(index=False)
        )
    manifest = build_bilateral_exposure_manifest(network)
    summary = build_bilateral_exposure_summary(agents, network)
    agents_with_collateral = apply_encumbered_collateral_to_agents(agents, network)
    summary.loc[summary["metric"].eq("random_seed"), "value"] = random_seed

    write_csv_chunked(network, root / BILATERAL_EXPOSURE_NETWORK_FILE.name)
    write_csv_chunked(agents_with_collateral, root / INITIAL_AGENT_BALANCE_SHEETS_FILE.name)
    write_csv_chunked(manifest, root / BILATERAL_EXPOSURE_MANIFEST_FILE.name)
    write_csv_chunked(summary, root / BILATERAL_EXPOSURE_SUMMARY_FILE.name)
    write_csv_chunked(validation, root / BILATERAL_EXPOSURE_VALIDATION_FILE.name)
    print(f"Saved bilateral exposure network: {root / BILATERAL_EXPOSURE_NETWORK_FILE.name}")
    print(f"Saved bilateral exposure manifest: {root / BILATERAL_EXPOSURE_MANIFEST_FILE.name}")
    print(f"Saved bilateral exposure summary: {root / BILATERAL_EXPOSURE_SUMMARY_FILE.name}")
    print(f"Saved bilateral exposure validation: {root / BILATERAL_EXPOSURE_VALIDATION_FILE.name}")
    print("\nBilateral exposure validation:")
    print(validation["status"].value_counts())
    return network, manifest, summary


if __name__ == "__main__":
    initialise_bilateral_exposure_network(DEFAULT_OUTPUT_ROOT, random_seed=42)
