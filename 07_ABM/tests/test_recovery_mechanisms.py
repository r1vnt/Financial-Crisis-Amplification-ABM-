from importlib import import_module

import numpy as np
import pandas as pd


abm = import_module("07_ABM.05_build_balance_sheet")


def _financial_asset(**overrides) -> pd.Series:
    values = {
        "asset_id": "financial_sector_equity_asset",
        "connectedness_node": "FINANCIAL_STRESS",
        "price": 90.0,
        "initial_price": 100.0,
        "fundamental_price": 100.0,
        "previous_shock_indicator": 0.0,
    }
    values.update(overrides)
    return pd.Series(values)


def test_crisis_jump_occurs_only_on_shock_entry() -> None:
    state = pd.Series({
        "SHOCK_FINANCIAL_STRESS": 1.0,
        "threshold_recovery_indicator": 0.0,
    })
    first = abm.compute_fundamental_asset_return(_financial_asset(), state)
    repeated = abm.compute_fundamental_asset_return(
        _financial_asset(previous_shock_indicator=1.0), state
    )

    assert first["shock_entry_indicator"] == 1.0
    assert first["crisis_entry_return"] == -0.030
    assert repeated["shock_entry_indicator"] == 0.0
    assert repeated["crisis_entry_return"] == 0.0
    assert repeated["stressed_daily_return"] == -0.00015
    assert repeated["fundamental_return"] > first["fundamental_return"]


def test_recovery_only_supports_prices_below_fundamental() -> None:
    state = pd.Series({
        "SHOCK_FINANCIAL_STRESS": 0.0,
        "threshold_recovery_indicator": 1.0,
    })
    below = abm.compute_fundamental_asset_return(_financial_asset(price=80.0), state)
    above = abm.compute_fundamental_asset_return(_financial_asset(price=120.0), state)

    assert below["fundamental_price_gap"] > 0.0
    assert below["recovery_return"] > 0.0
    assert above["fundamental_price_gap"] < 0.0
    assert above["recovery_return"] == 0.0


def test_calibration_has_finite_recovery_parameters_for_every_asset() -> None:
    required = {
        "crisis_entry_return",
        "stressed_daily_return",
        "mean_reversion",
        "recovery_multiplier",
        "annual_fundamental_growth",
        "spillover_sensitivity",
        "lower_cap",
        "upper_cap",
    }
    assert set(abm.ASSET_RETURN_CALIBRATION) == set(abm.CANONICAL_ASSET_IDS)
    for calibration in abm.ASSET_RETURN_CALIBRATION.values():
        assert required <= set(calibration)
        assert np.isfinite(list(calibration.values())).all()


def test_stabilising_demand_can_exceed_current_selling_but_not_depth_cap() -> None:
    assets = pd.DataFrame([{
        "price": 80.0,
        "initial_price": 100.0,
        "fundamental_price": 100.0,
        "remaining_stabilising_capacity_value": 10_000.0,
        "Depth_j_t": 100.0,
        "Q_sell_j_t": 0.0,
        "buy_order_quantity": 0.0,
        "stabilising_inventory_quantity": 0.0,
    }])
    updated = abm.apply_reduced_form_stabilising_demand(
        assets, pd.Series({"public_crisis_probability": 1.0})
    )

    assert updated.at[0, "stabilising_buy_order_quantity"] > 0.0
    assert updated.at[0, "stabilising_buy_order_quantity"] <= 20.0
    assert updated.at[0, "buy_order_quantity"] > updated.at[0, "Q_sell_j_t"]


def test_capacity_replenishment_is_bounded_and_recorded() -> None:
    assets = pd.DataFrame([{
        "initial_stabilising_capacity_value": 1_000.0,
        "remaining_stabilising_capacity_value": 500.0,
        "cumulative_stabilising_capacity_replenishment_value": 10.0,
    }])
    updated = abm.replenish_stabilising_capacity(assets)

    assert updated.at[0, "stabilising_capacity_replenishment_value"] == 1.0
    assert updated.at[0, "remaining_stabilising_capacity_value"] == 501.0
    assert updated.at[0, "cumulative_stabilising_capacity_replenishment_value"] == 11.0


def test_stabilising_inventory_sale_recycles_capacity_and_conserves_cash() -> None:
    agents = pd.DataFrame(columns=["agent_id", "cash"])
    assets = pd.DataFrame([{
        "asset_id": "financial_sector_equity_asset",
        "price": 110.0,
        "stabilising_buy_order_quantity": 0.0,
        "stabilising_sell_order_quantity": 5.0,
        "remaining_stabilising_capacity_value": 100.0,
        "stabilising_inventory_quantity": 5.0,
        "cumulative_stabilising_purchases_value": 550.0,
        "external_market_inventory_quantity": 0.0,
        "external_market_cash": 1_000.0,
        "cumulative_external_market_net_purchase_value": 0.0,
    }])
    orders = pd.DataFrame(columns=[
        "agent_id", "asset_id", "side", "order_type", "requested_quantity",
        "filled_quantity", "execution_price", "cash_flow",
    ])
    _, updated, _ = abm.settle_batch_orders(agents, assets, orders)

    assert updated.at[0, "stabilising_sell_filled_quantity"] == 5.0
    assert updated.at[0, "stabilising_inventory_quantity"] == 0.0
    assert updated.at[0, "remaining_stabilising_capacity_value"] == 650.0
    assert updated.at[0, "external_market_cash"] == 450.0
    assert updated.at[0, "external_market_inventory_quantity"] == 5.0


def test_recovery_reentry_increases_but_bounds_portfolio_speed() -> None:
    baseline_speed, baseline_signal = abm.compute_portfolio_decision_speed(
        perceived_crisis_probability=0.10,
        risk_tolerance=0.80,
        recovery_indicator=0.0,
    )
    recovery_speed, recovery_signal = abm.compute_portfolio_decision_speed(
        perceived_crisis_probability=0.10,
        risk_tolerance=0.80,
        recovery_indicator=1.0,
    )

    assert baseline_signal == 0.0
    assert np.isclose(recovery_signal, 0.7)
    assert recovery_speed > baseline_speed
    assert 0.03 <= recovery_speed <= 0.30
    assert abm.select_gap_adjustment_speed(10.0, baseline_speed, recovery_speed) == recovery_speed
    assert abm.select_gap_adjustment_speed(-10.0, baseline_speed, recovery_speed) == baseline_speed
