"""Comparison utilities for deterministic CPU/CUDA tick snapshots."""

from pathlib import Path
import pandas as pd
import torch

from .schema import AgentFeature as A, AssetFeature as J, ExposureFeature as E

AGENT_FIELDS = {
    "cash": A.CASH, "total_assets": A.TOTAL_ASSETS, "liabilities": A.LIABILITIES,
    "equity": A.EQUITY, "leverage": A.LEVERAGE, "max_leverage": A.MAX_LEVERAGE,
    "cash_required": A.CASH_REQUIRED, "posted_margin_cash": A.POSTED_MARGIN,
    "required_margin_balance": A.REQUIRED_MARGIN, "margin_call_due": A.MARGIN_CALL_DUE,
    "unpaid_margin_call": A.UNPAID_MARGIN_CALL, "repo_borrowing": A.REPO_BORROWING,
    "interbank_borrowing": A.INTERBANK_BORROWING, "wholesale_funding": A.WHOLESALE_FUNDING,
    "long_term_debt": A.LONG_TERM_DEBT, "other_liabilities": A.OTHER_LIABILITIES,
    "reverse_repo_assets": A.REVERSE_REPO_ASSETS, "interbank_loan_assets": A.INTERBANK_LOAN_ASSETS,
    "funding_shortfall_i_t": A.FUNDING_SHORTFALL, "Breach_lev_i_t": A.BREACH_LEVERAGE,
    "Breach_cash_i_t": A.BREACH_CASH, "Breach_margin_i_t": A.BREACH_MARGIN,
    "Breach_i_t": A.BREACH_TOTAL, "perceived_crisis_probability": A.PERCEIVED_CRISIS_PROBABILITY,
    "private_stress_signal": A.PRIVATE_STRESS_SIGNAL,
    "cumulative_funding_costs": A.CUMULATIVE_FUNDING_COSTS, "default_status": A.DEFAULT_STATUS,
}

ASSET_FIELDS = {
    "price": J.PRICE, "Depth_j_t": J.MARKET_DEPTH, "m_j_t": J.MARGIN_REQUIREMENT,
    "h_j_t": J.COLLATERAL_HAIRCUT, "lambda_j_t": J.PRICE_IMPACT_PARAMETER,
    "Q_sell_j_t": J.SELL_ORDER_QUANTITY, "buy_order_quantity": J.BUY_ORDER_QUANTITY,
    "price_return": J.PRICE_RETURN, "remaining_stabilising_capacity_value": J.REMAINING_STABILISING_CAPACITY,
    "stabilising_inventory_quantity": J.STABILISING_INVENTORY,
    "external_market_cash": J.EXTERNAL_CASH, "external_market_inventory_quantity": J.EXTERNAL_INVENTORY,
    "pending_default_price_impact_quantity": J.PENDING_DEFAULT_QUANTITY,
}

EDGE_FIELDS = {
    "exposure_value": E.VALUE, "initial_exposure_value": E.INITIAL_VALUE,
    "recovery_rate": E.RECOVERY_RATE, "loss_given_default": E.LOSS_GIVEN_DEFAULT,
    "collateral_value": E.COLLATERAL_VALUE, "base_rollover_probability": E.BASE_ROLLOVER_PROBABILITY,
    "rollover_sensitivity_to_crisis": E.ROLLOVER_SENSITIVITY, "is_active": E.IS_ACTIVE,
    "cumulative_default_loss": E.CUMULATIVE_DEFAULT_LOSS,
    "cumulative_funding_withdrawal": E.CUMULATIVE_FUNDING_WITHDRAWAL,
    "maturity_interval_ticks": E.MATURITY_INTERVAL_TICKS, "ticks_to_maturity": E.TICKS_TO_MATURITY,
    "collateral_quantity": E.COLLATERAL_QUANTITY,
}


def compare_full_history(compiled: dict, full: dict[str, torch.Tensor], cpu_root: str | Path) -> pd.DataFrame:
    root = Path(cpu_root)
    cpu_agent = pd.read_csv(root / "46_abm_agent_state_history.csv")
    cpu_asset = pd.read_csv(root / "47_abm_asset_state_history.csv")
    cpu_edge = pd.read_csv(root / "51_abm_bilateral_exposure_network_history.csv")
    rows = []
    specs = (
        ("agent", cpu_agent, "agent_id", compiled["agent_ids"], AGENT_FIELDS),
        ("asset", cpu_asset, "asset_id", compiled["asset_ids"], ASSET_FIELDS),
        ("exposure", cpu_edge, "edge_id", compiled["edge_ids"], EDGE_FIELDS),
    )
    for tick in range(full["agent"].shape[1]):
        for state_name, cpu, id_col, ids, fields in specs:
            tick_values = sorted(cpu["tick_id"].dropna().unique())
            frame = cpu.loc[cpu["tick_id"].eq(tick_values[tick])].set_index(id_col).reindex(ids)
            tensor = full[state_name][0, tick].cpu()
            for column, feature in fields.items():
                expected = torch.tensor(pd.to_numeric(frame[column], errors="coerce").fillna(0.0).to_numpy(copy=True), dtype=torch.float64)
                actual = tensor[:, int(feature)]
                rows.append({"tick": tick, "state": state_name, "field": column, "max_abs_error": float((actual - expected).abs().max())})
    return pd.DataFrame(rows)
