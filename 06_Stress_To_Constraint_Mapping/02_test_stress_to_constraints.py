from importlib import import_module

import numpy as np
import pandas as pd
import pytest


module = import_module("06_Stress_To_Constraint_Mapping.01_build_stress_to_constraints")
abm_module = import_module("07_ABM.05_build_balance_sheet")
asset_initialiser = import_module("07_ABM.03_initialise_assets")
agent_initialiser = import_module("07_ABM.02_initialise_agents")
bilateral_initialiser = import_module("07_ABM.04_initialise_bilateral_exposure_network")


def base_state(**overrides):
    data = {
        "Dates": pd.to_datetime(["2020-01-01"]),
        "tick_id": [0],
        "FundSI_std": [2.0],
        "threshold_crisis_probability": [0.4],
        "hmm_crisis_probability": [0.8],
        "hmm_available_indicator": [1],
        "threshold_regime": ["crisis"],
        "connectedness_valid_indicator": [1],
        "total_connectedness_index": [50.0],
        "tci_velocity_score_5d": [1.0],
        "systemic_contagion_trigger": [1],
    }
    data.update(overrides)
    return pd.DataFrame(data)


def test_stress_uses_fundsi_and_one_public_probability_only():
    state = base_state()
    expected = 0.55 * 0.5 + 0.45 * 0.8
    assert module.compute_stress_intensity_score(state).iloc[0] == pytest.approx(expected)
    state["threshold_regime"] = "normal"
    assert module.compute_stress_intensity_score(state).iloc[0] == pytest.approx(expected)


def test_connectedness_is_neutral_during_warmup_and_ignores_trigger():
    state = base_state(connectedness_valid_indicator=[0])
    assert module.compute_connectedness_amplifier(state).iloc[0] == 1.0
    state["connectedness_valid_indicator"] = 1
    with_trigger = module.compute_connectedness_amplifier(state).iloc[0]
    state["systemic_contagion_trigger"] = 0
    assert module.compute_connectedness_amplifier(state).iloc[0] == with_trigger


def test_only_channel_specific_shock_changes_funding_target():
    state = base_state(any_abm_shock_indicator=[1], SHOCK_funding_interbank_repo_stress=[0])
    baseline = module.build_funding_cost_constraint(state).iloc[0]
    state["any_abm_shock_indicator"] = 0
    assert module.build_funding_cost_constraint(state).iloc[0] == baseline
    state["SHOCK_funding_interbank_repo_stress"] = 1
    assert module.build_funding_cost_constraint(state).iloc[0] > baseline


def test_cash_buffer_does_not_double_count_public_probability():
    state = base_state(
        S_funding_interbank_repo_stress=[2.0],
        S_market_liquidity_etf_dislocation=[1.0],
    )
    intensity = module.compute_constraint_intensity(state).iloc[0]
    expected = 1.0 + 0.65 * intensity + 0.20 * 0.5 + 0.15 * 0.25
    assert module.build_cash_buffer_requirement_constraint(state).iloc[0] == pytest.approx(expected)

    # holding the already-computed intensity fixed, the formula has no second
    # direct public-probability term.
    frozen = state.copy()
    frozen["constraint_intensity"] = intensity
    original_compute = module.compute_constraint_intensity
    try:
        module.compute_constraint_intensity = lambda _: frozen["constraint_intensity"]
        baseline = module.build_cash_buffer_requirement_constraint(frozen).iloc[0]
        frozen["hmm_crisis_probability"] = 0.0
        assert module.build_cash_buffer_requirement_constraint(frozen).iloc[0] == pytest.approx(baseline)
    finally:
        module.compute_constraint_intensity = original_compute


def test_crisis_label_does_not_directly_force_sales():
    state = base_state(threshold_crisis_indicator=[1])
    crisis_pressure = module.build_forced_sale_pressure_score(state).iloc[0]
    state["threshold_crisis_indicator"] = 0
    assert module.build_forced_sale_pressure_score(state).iloc[0] == crisis_pressure


def test_agent_lending_limit_does_not_reduce_leverage_limit():
    state = module.apply_all_system_constraints(base_state(), node_risk_weights=None)
    node = pd.DataFrame({
        "Dates": state["Dates"], "agent_class": ["Commercial Bank"],
        "lending_limit_multiplier": [0.2], "counterparty_risk_weight": [0.8],
    })
    output = module.build_agent_class_constraint_panel(node, state)
    bank = output.loc[output["agent_class"].eq("Commercial Bank")].iloc[0]
    expected = 1.0 - bank["leverage_sensitivity"] * (1.0 - bank["target_leverage_limit_multiplier"])
    assert bank["agent_target_leverage_limit_multiplier"] == pytest.approx(expected)


def test_asset_values_use_clipped_multipliers_and_credit_index_channel():
    state = module.apply_all_system_constraints(base_state(
        S_credit_spread_cds_stress=[0.2], S_credit_index_loss_stress=[4.0],
        S_safe_asset_demand_flight_to_quality=[4.0],
    ), node_risk_weights=None)
    assets = module.build_asset_class_constraint_panel(state)
    safe = assets.loc[assets["asset_id"].eq("safe_asset")].iloc[0]
    credit = assets.loc[assets["asset_id"].eq("credit_sensitive_asset")].iloc[0]
    assert safe["asset_target_market_depth_multiplier"] == 1.0
    assert safe["asset_target_collateral_haircut_multiplier"] < 1.0
    assert safe["asset_target_collateral_haircut"] == pytest.approx(
        safe["base_collateral_haircut"] * safe["asset_target_collateral_haircut_multiplier"]
    )
    assert credit["asset_stress_signal"] == 4.0
    assert credit["secondary_connectedness_node"] == "credit_index_loss_stress"


def test_mapping_outputs_targets_without_realised_constraint_aliases():
    output = module.apply_all_system_constraints(base_state(), node_risk_weights=None)
    realised_aliases = {
        "funding_cost_multiplier", "collateral_haircut_multiplier",
        "leverage_limit_multiplier", "margin_requirement_multiplier",
        "market_depth_multiplier", "cash_buffer_requirement_multiplier",
    }
    assert realised_aliases.isdisjoint(output.columns)


def test_abm_moves_realised_agent_constraint_towards_target_without_jumping():
    agents = pd.DataFrame({
        "base_max_leverage": [10.0], "max_leverage": [10.0],
        "total_assets": [100.0], "base_liquidity_buffer_target": [0.05],
        "strategy_type": ["constraint_driven"], "perceived_crisis_probability": [0.0],
        "base_funding_cost": [0.03], "cash_buffer_multiplier": [1.0],
        "funding_cost_multiplier": [1.0],
    })
    state = pd.Series({
        "target_leverage_limit_multiplier": 0.5,
        "target_cash_buffer_requirement_multiplier": 2.0,
        "target_funding_cost_multiplier": 2.0,
        "threshold_regime": "crisis",
    })
    realised = abm_module.update_agent_constraints(agents, state)
    assert realised["max_leverage"].iloc[0] == pytest.approx(8.25)
    assert 1.0 < realised["cash_buffer_multiplier"].iloc[0] < 2.0
    assert 1.0 < realised["funding_cost_multiplier"].iloc[0] < 2.0


def test_adjustment_helper_respects_constraint_direction():
    higher_is_tighter = abm_module.adjust_constraint_towards_target(
        1.0, 2.0, tightening_when_higher=True,
    )
    lower_is_tighter = abm_module.adjust_constraint_towards_target(
        1.0, 0.5, tightening_when_higher=False,
    )
    easing = abm_module.adjust_constraint_towards_target(
        2.0, 1.0, tightening_when_higher=True,
    )
    assert higher_is_tighter == pytest.approx(1.35)
    assert lower_is_tighter == pytest.approx(0.825)
    assert easing == pytest.approx(1.92)


def test_empirical_information_at_t_sets_targets_only_at_t_plus_one():
    dates = pd.bdate_range("2020-01-01", periods=3)
    regimes = pd.DataFrame({
        "Dates": dates, "FundSI_std": [1.0, 4.0, 0.0],
        "threshold_crisis_probability": [0.2, 1.0, 0.0],
        "hmm_crisis_probability": [0.2, 1.0, 0.0],
        "hmm_available_indicator": [1, 1, 1],
        "threshold_regime": ["normal", "crisis", "normal"],
    })
    categories = pd.DataFrame({
        "Dates": dates, "S_funding_interbank_repo_stress": [0.0, 4.0, 0.0],
    })
    connectedness = pd.DataFrame({
        "Dates": dates, "tick_id": [0, 1, 2],
        "connectedness_valid_indicator": [1, 1, 1],
        "SHOCK_funding_interbank_repo_stress": [0, 1, 0],
    })
    total = pd.DataFrame({
        "Dates": dates, "total_connectedness_index": [10.0, 90.0, 0.0],
        "tci_velocity_score_5d": [0.0, 2.0, 0.0],
    })

    lagged = module.build_base_constraint_state_panel(
        regimes, categories, connectedness, total,
    )
    targets = module.apply_all_system_constraints(lagged)

    assert pd.isna(targets.loc[0, "empirical_information_date"])
    assert targets.loc[0, "FundSI_std"] == 0.0
    assert targets.loc[1, "FundSI_std"] == 1.0
    assert targets.loc[1, "total_connectedness_index"] == 10.0
    assert targets.loc[1, "SHOCK_funding_interbank_repo_stress"] == 0
    assert targets.loc[2, "FundSI_std"] == 4.0
    assert targets.loc[2, "SHOCK_funding_interbank_repo_stress"] == 1
    assert targets.loc[1, "empirical_information_date"] == dates[0]
    assert targets.loc[1, "target_effective_date"] == dates[1]
    assert targets.loc[2, "target_funding_cost_multiplier"] > targets.loc[1, "target_funding_cost_multiplier"]


def test_long_form_connectedness_becomes_effective_next_tick():
    dates = pd.bdate_range("2020-01-01", periods=3)
    frame = pd.DataFrame({
        "Dates": [dates[0], dates[1]], "node": ["a", "a"], "value": [1.0, 2.0],
    })
    shifted = module.shift_long_form_effective_dates_one_tick(frame, pd.Series(dates))
    assert shifted["empirical_information_date"].tolist() == [dates[0], dates[1]]
    assert shifted["Dates"].tolist() == [dates[1], dates[2]]


def test_continuous_signals_fill_isolated_gaps_but_not_indefinitely():
    state = pd.DataFrame({
        "S_funding_interbank_repo_stress": [2.0] + [np.nan] * 7,
        "threshold_crisis_probability": [0.6] + [np.nan] * 7,
    })
    category = module.get_category_stress_score(
        state, "S_funding_interbank_repo_stress"
    )
    probability = module.get_public_crisis_probability(state)

    assert category.iloc[1] == pytest.approx(0.5)
    assert probability.iloc[1] == pytest.approx(0.6)
    assert category.iloc[5] == pytest.approx(0.5)
    assert probability.iloc[5] == pytest.approx(0.6)
    assert category.iloc[6] == 0.0
    assert probability.iloc[6] == 0.0


def test_shock_flags_are_not_carried_across_missing_observations():
    state = pd.DataFrame({"SHOCK_funding_interbank_repo_stress": [1.0, np.nan, 0.0]})
    shock = module.get_numeric_signal(
        state, "SHOCK_funding_interbank_repo_stress"
    )
    assert shock.tolist() == [1.0, 0.0, 0.0]


def test_connectedness_is_neutral_when_tci_is_missing_despite_valid_flag():
    state = pd.DataFrame({
        "connectedness_valid_indicator": [1.0, 1.0],
        "total_connectedness_index": [50.0, np.nan],
        "tci_velocity_score_5d": [1.0, 1.0],
    })
    amplifier = module.compute_connectedness_amplifier(state)
    assert amplifier.iloc[0] > 1.0
    assert amplifier.iloc[1] == 1.0


def test_pairwise_rows_remain_channel_multipliers_not_exposure_limits():
    pairwise = pd.DataFrame({
        "Dates": pd.to_datetime(["2020-01-01"]),
        "receiver": ["a"], "transmitter": ["b"], "pairwise_risk_weight": [0.25],
    })
    output = module.build_counterparty_constraint_panel(pairwise)
    assert "counterparty_exposure_limit_multiplier" not in output
    assert output["connectedness_channel_multiplier"].iloc[0] == pytest.approx(1.25)


def test_actual_bilateral_edge_receives_connectedness_channel_multiplier():
    agents = pd.DataFrame({
        "agent_id": ["lender", "borrower"], "default_status": [0, 0],
        "agent_class": ["Dealer", "Bank"],
        "private_stress_signal": [0.0, 0.0], "cash": [100.0, 100.0],
        "liabilities": [0.0, 0.0],
        "value_broad_risky_asset": [100.0, 0.0],
        "value_credit_sensitive_asset": [0.0, 200.0],
    })
    network = pd.DataFrame({
        "lender_agent_id": ["lender"], "borrower_agent_id": ["borrower"],
        "collateral_asset_id": ["A001"], "exposure_value": [50.0],
        "initial_exposure_value": [50.0], "base_rollover_probability": [0.85],
        "rollover_sensitivity_to_crisis": [0.4], "is_active": [1],
        "default_loss_realised": [0], "funding_withdrawn_value": [0.0],
        "cumulative_funding_withdrawal": [0.0],
    })
    lookup = pd.DataFrame({
        "Dates": pd.to_datetime(["2020-01-01", "2020-01-01"]),
        "receiver": ["credit_spread_cds_stress", "credit_index_loss_stress"],
        "transmitter": ["volatility_uncertainty", "volatility_uncertainty"],
        "connectedness_channel_multiplier": [1.25, 1.25],
    })
    state = pd.Series({
        "Dates": pd.Timestamp("2020-01-01"), "connectedness_valid_indicator": 1,
        "public_crisis_probability": 0.2, "target_funding_provider_rollover_multiplier": 1.0,
    })
    _, adjusted = abm_module.apply_bilateral_funding_rollover_pressure(
        agents, network, state, connectedness_lookup=lookup
    )
    assert adjusted["connectedness_channel_multiplier"].iloc[0] == pytest.approx(1.25)
    assert adjusted["exposure_value_before_rollover"].iloc[0] == pytest.approx(50.0)
    assert adjusted["channel_adjusted_exposure_value"].iloc[0] == pytest.approx(62.5)
    assert adjusted["effective_exposure_ij"].iloc[0] == pytest.approx(62.5)
    assert adjusted["dominant_transmitter_channel"].iloc[0] == "volatility uncertainty"
    assert adjusted["dominant_receiver_channel"].iloc[0] in {
        "credit spread cds stress", "credit index loss stress"
    }


def test_runtime_class_risk_is_weighted_by_actual_exposure():
    agents = pd.DataFrame({
        "agent_id": ["small_risky", "large_safe", "borrower"],
        "agent_class": ["Dealer", "Dealer", "Bank"],
        "default_status": [0, 0, 0], "private_stress_signal": [0.0, 0.0, 0.0],
        "cash": [100.0, 100.0, 100.0], "liabilities": [0.0, 0.0, 0.0],
        "value_broad_risky_asset": [100.0, 0.0, 0.0],
        "value_safe_asset": [0.0, 900.0, 0.0],
        "value_credit_sensitive_asset": [0.0, 0.0, 100.0],
    })
    network = pd.DataFrame({
        "lender_agent_id": ["small_risky"], "borrower_agent_id": ["borrower"],
        "exposure_value": [10.0], "initial_exposure_value": [10.0],
        "base_rollover_probability": [0.85], "rollover_sensitivity_to_crisis": [0.4],
        "is_active": [1], "default_loss_realised": [0],
        "funding_withdrawn_value": [0.0], "cumulative_funding_withdrawal": [0.0],
    })
    lookup = pd.DataFrame({
        "Dates": pd.to_datetime(["2020-01-01"]),
        "receiver": ["credit_spread_cds_stress"],
        "transmitter": ["volatility_uncertainty"], "connectedness": [50.0],
    })
    state = pd.Series({
        "Dates": pd.Timestamp("2020-01-01"), "connectedness_valid_indicator": 1,
        "public_crisis_probability": 0.0, "target_funding_provider_rollover_multiplier": 1.0,
    })
    adjusted_agents, _ = abm_module.apply_bilateral_funding_rollover_pressure(
        agents, network, state, connectedness_lookup=lookup,
    )
    dealer = adjusted_agents.loc[adjusted_agents["agent_class"].eq("Dealer")]
    # small risky dealer has risk 0.25 and weight 100; large safe dealer has
    # risk zero and weight 900, producing a class exposure-weighted risk 0.025.
    assert dealer["class_exposure_weighted_counterparty_risk"].iloc[0] == pytest.approx(0.025)


def test_system_and_reduced_form_outputs_use_target_names():
    output = module.apply_all_system_constraints(base_state())
    expected = {
        "mean_channel_lending_capacity_multiplier",
        "target_funding_provider_rollover_multiplier",
        "target_policy_support_multiplier",
        "target_fundamental_investor_demand_multiplier",
    }
    assert expected.issubset(output.columns)
    assert {
        "counterparty_lending_multiplier",
        "funding_provider_rollover_multiplier",
        "policy_support_multiplier",
        "fundamental_investor_demand_multiplier",
    }.isdisjoint(output.columns)


def test_abm_loader_requires_revised_system_output_names():
    loader = import_module("07_ABM.01_load_abm_inputs")
    required = {
        "mean_channel_lending_capacity_multiplier",
        "target_funding_provider_rollover_multiplier",
        "target_policy_support_multiplier",
        "target_fundamental_investor_demand_multiplier",
    }
    assert required.issubset(loader.SYSTEM_REQUIRED_COLUMNS)

    complete = pd.DataFrame({col: [1.0] for col in loader.SYSTEM_REQUIRED_COLUMNS})
    complete_validation = loader.validate_required_columns(
        complete,
        loader.SYSTEM_REQUIRED_COLUMNS,
        "system_constraints",
    )
    assert complete_validation["status"].eq("pass").all()

    for missing_col in required:
        validation = loader.validate_required_columns(
            complete.drop(columns=missing_col),
            loader.SYSTEM_REQUIRED_COLUMNS,
            "system_constraints",
        )
        missing_check = validation.loc[
            validation["check"].eq(f"required_column_{missing_col}")
        ]
        assert missing_check["status"].iloc[0] == "fail"


def test_asset_class_loader_rejects_missing_classes_instead_of_synthesising():
    loader = import_module("07_ABM.01_load_abm_inputs")
    date = pd.Timestamp("2020-01-02")
    incomplete = pd.DataFrame({
        "Dates": [date] * (len(loader.EXPECTED_ASSET_CLASSES) - 1),
        "asset_class": loader.EXPECTED_ASSET_CLASSES[:-1],
    })
    system = pd.DataFrame({"Dates": [date], "tick_id": [0]})

    with pytest.raises(ValueError, match="Missing required asset classes"):
        loader.normalise_asset_class_constraints(incomplete, system)


def test_asset_class_loader_uses_only_explicit_names_and_aliases():
    loader = import_module("07_ABM.01_load_abm_inputs")
    assert loader.standardise_asset_class_name("Credit assets") == "Credit-Sensitive Asset"
    assert loader.standardise_asset_class_name("Safe Asset") == "Safe Asset"

    with pytest.raises(ValueError, match="Unknown asset class label"):
        loader.standardise_asset_class_name("some vaguely credit-like instrument")


def test_asset_class_loader_requires_all_classes_on_every_date():
    loader = import_module("07_ABM.01_load_abm_inputs")
    dates = [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")]
    rows = [
        {"Dates": date, "asset_class": asset_class}
        for date in dates
        for asset_class in loader.EXPECTED_ASSET_CLASSES
    ]
    frame = pd.DataFrame(rows)
    frame = frame.loc[
        ~(
            frame["Dates"].eq(dates[1])
            & frame["asset_class"].eq(loader.EXPECTED_ASSET_CLASSES[-1])
        )
    ]
    system = pd.DataFrame({"Dates": dates, "tick_id": [0, 1]})

    with pytest.raises(ValueError, match="Missing required asset classes on"):
        loader.normalise_asset_class_constraints(frame, system)


def make_complete_system_constraints(loader, periods: int = 3) -> pd.DataFrame:
    frame = pd.DataFrame({
        "Dates": pd.bdate_range("2020-01-01", periods=periods),
        "tick_id": np.arange(periods),
        "connectedness_valid_indicator": np.ones(periods),
    })
    for col in loader.SYSTEM_REQUIRED_COLUMNS:
        frame[col] = 1.0
    return frame


def test_clean_system_constraints_rejects_missing_or_nonfinite_core_targets():
    loader = import_module("07_ABM.01_load_abm_inputs")
    for invalid_value in [np.nan, np.inf, -np.inf]:
        frame = make_complete_system_constraints(loader)
        frame.loc[1, "target_funding_cost_multiplier"] = invalid_value
        with pytest.raises(ValueError, match="Missing or non-finite core ABM targets"):
            loader.clean_system_constraints(frame)


@pytest.mark.parametrize(
    ("ticks", "message"),
    [
        ([0, 0, 1], "Duplicate system constraint tick_id"),
        ([0, 2, 3], "strictly increasing, consecutive"),
        ([1, 0, 2], "strictly increasing, consecutive"),
    ],
)
def test_clean_system_constraints_rejects_invalid_tick_alignment(ticks, message):
    loader = import_module("07_ABM.01_load_abm_inputs")
    frame = make_complete_system_constraints(loader)
    frame["tick_id"] = ticks
    with pytest.raises(ValueError, match=message):
        loader.clean_system_constraints(frame)


def test_clean_system_constraints_does_not_create_or_fill_tick_ids():
    loader = import_module("07_ABM.01_load_abm_inputs")
    frame = make_complete_system_constraints(loader)
    with pytest.raises(ValueError, match="must contain 'tick_id'"):
        loader.clean_system_constraints(frame.drop(columns="tick_id"))

    frame.loc[1, "tick_id"] = np.nan
    with pytest.raises(ValueError, match="tick_id contains missing"):
        loader.clean_system_constraints(frame)


def test_public_signals_use_bounded_carry_and_event_flags_do_not_carry():
    loader = import_module("07_ABM.01_load_abm_inputs")
    periods = loader.PUBLIC_SIGNAL_FILL_LIMIT_TICKS + 3
    system = make_complete_system_constraints(loader, periods=periods)
    system["FundSI_std"] = [1.0] + [np.nan] * (periods - 2) + [2.0]
    system["threshold_crisis_indicator"] = [1.0] + [np.nan] * (periods - 1)

    public = loader.build_public_state_panel(system)
    assert public["FundSI_std"].iloc[loader.PUBLIC_SIGNAL_FILL_LIMIT_TICKS] == 1.0
    assert pd.isna(public["FundSI_std"].iloc[loader.PUBLIC_SIGNAL_FILL_LIMIT_TICKS + 1])
    assert public["FundSI_std"].iloc[-1] == 2.0
    assert public["threshold_crisis_indicator"].tolist() == [1.0] + [0.0] * (periods - 1)
    assert public["connectedness_valid_indicator"].eq(1.0).all()


def test_lookup_availability_flags_follow_exact_tick_coverage():
    loader = import_module("07_ABM.01_load_abm_inputs")
    dates = pd.bdate_range("2020-01-01", periods=4)
    master = pd.DataFrame({
        "Dates": dates,
        "abm_public_state_available": [0, 1, 1, 1],
        "abm_connectedness_matrix_lookup_available": [0, 0, 0, 0],
    })
    public = pd.DataFrame({"Dates": dates[[0, 1, 3]], "FundSI_std": [0.0, 1.0, 2.0]})
    matrix = pd.DataFrame({
        "Dates": [dates[2], dates[2]],
        "receiver": ["a", "b"],
        "transmitter": ["b", "a"],
    })

    flagged = loader.apply_lookup_availability_flags(master, public, matrix)
    assert flagged["abm_public_state_available"].tolist() == [0, 1, 0, 1]
    assert flagged["abm_connectedness_matrix_lookup_available"].tolist() == [0, 0, 1, 0]
    assert str(flagged["abm_public_state_available"].dtype) == "int8"
    assert str(flagged["abm_connectedness_matrix_lookup_available"].dtype) == "int8"


def test_public_state_availability_requires_prior_empirical_information():
    loader = import_module("07_ABM.01_load_abm_inputs")
    system = make_complete_system_constraints(loader, periods=3)
    system["FundSI_std"] = [0.0, 1.0, 2.0]
    system["empirical_information_date"] = [pd.NaT, system["Dates"].iloc[0], system["Dates"].iloc[1]]
    system["target_effective_date"] = system["Dates"]
    system["empirical_information_lag_ticks"] = 1

    master, _ = loader.build_abm_master_state_panel(system)
    assert master["abm_public_state_available"].tolist() == [0, 1, 1]


def test_public_state_retains_validity_flags_and_category_stress():
    loader = import_module("07_ABM.01_load_abm_inputs")
    system = make_complete_system_constraints(loader, periods=3)
    system["empirical_information_date"] = [
        pd.NaT,
        system["Dates"].iloc[0],
        system["Dates"].iloc[1],
    ]
    system["threshold_crisis_probability"] = [0.2, 0.7, 0.4]
    system["hmm_crisis_probability"] = [0.0, 0.0, 0.8]
    system["hmm_available_indicator"] = [0, 0, 1]
    system["abm_warmup_indicator"] = [1, 1, 0]
    system["any_abm_shock_indicator"] = [0, 1, 0]
    system["S_funding_interbank_repo_stress"] = [0.1, 1.5, 0.8]
    system["S_market_liquidity_etf_dislocation"] = [0.2, 1.2, 0.6]

    public = loader.build_public_state_panel(system)
    required = {
        "hmm_available_indicator",
        "connectedness_valid_indicator",
        "abm_warmup_indicator",
        "any_abm_shock_indicator",
        "S_funding_interbank_repo_stress",
        "S_market_liquidity_etf_dislocation",
    }
    assert required.issubset(public.columns)
    assert public["public_crisis_probability"].tolist() == pytest.approx([0.2, 0.7, 0.8])
    assert public["S_funding_interbank_repo_stress"].tolist() == pytest.approx([0.1, 1.5, 0.8])


def test_all_produced_category_stress_columns_enter_public_state():
    loader = import_module("07_ABM.01_load_abm_inputs")
    system = make_complete_system_constraints(loader, periods=2)
    category_columns = [
        "S_collateral_sensitive_stress",
        "S_credit_index_loss_stress",
        "S_credit_spread_cds_stress",
        "S_financial_sector_equity_stress",
        "S_funding_interbank_repo_stress",
        "S_market_liquidity_etf_dislocation",
        "S_safe_asset_demand_flight_to_quality",
        "S_volatility_uncertainty",
    ]
    for index, col in enumerate(category_columns):
        system[col] = [float(index), float(index + 1)]

    public = loader.build_public_state_panel(system)
    assert set(category_columns).issubset(public.columns)


def test_pairwise_cleaner_rejects_self_links_and_invalid_units():
    loader = import_module("07_ABM.01_load_abm_inputs")
    dates = pd.bdate_range("2020-01-01", periods=3)
    target_dates = pd.Series(dates)
    self_link = pd.DataFrame({
        "Dates": [dates[0]],
        "receiver": ["funding_stress"],
        "transmitter": ["funding_stress"],
        "connectedness": [20.0],
    })
    with pytest.raises(ValueError, match="unintended self-links"):
        loader.clean_pairwise_connectedness(self_link, target_dates=target_dates)

    invalid_units = self_link.assign(
        receiver="credit_stress",
        connectedness=120.0,
    )
    with pytest.raises(ValueError, match="percentage-point units"):
        loader.clean_pairwise_connectedness(invalid_units, target_dates=target_dates)


def test_pairwise_cleaner_shifts_raw_matrix_once_and_declares_units():
    loader = import_module("07_ABM.01_load_abm_inputs")
    dates = pd.bdate_range("2020-01-01", periods=3)
    raw = pd.DataFrame({
        "Dates": [dates[0]],
        "receiver": ["credit_stress"],
        "transmitter": ["funding_stress"],
        "connectedness": [8.0],
    })
    cleaned = loader.clean_pairwise_connectedness(raw, target_dates=pd.Series(dates))
    assert cleaned["Dates"].iloc[0] == dates[1]
    assert cleaned["empirical_information_date"].iloc[0] == dates[0]
    assert cleaned["connectedness_weight"].iloc[0] == pytest.approx(0.08)
    assert cleaned["connectedness_input_unit"].iloc[0] == loader.PAIRWISE_CONNECTEDNESS_INPUT_UNIT


def test_keyed_lookup_validation_detects_duplicate_and_uncovered_keys():
    loader = import_module("07_ABM.01_load_abm_inputs")
    dates = pd.bdate_range("2020-01-01", periods=2)
    lookup = pd.DataFrame({
        "Dates": [dates[0], dates[0], dates[1]],
        "agent_class": ["Bank", "Bank", "Fund"],
        "value": [1.0, 1.0, np.inf],
    })
    validation = loader.validate_keyed_lookup(
        lookup,
        "agent_lookup",
        ["Dates", "agent_class"],
        {dates[0].to_datetime64()},
        numeric_bounds={"value": (0.0, 2.0)},
    )
    failed = set(validation.loc[validation["status"].eq("fail"), "check"])
    assert {"unique_keys", "dates_within_master_calendar", "finite_value"}.issubset(failed)


def test_validation_failures_abort_before_output_writes():
    loader = import_module("07_ABM.01_load_abm_inputs")
    validation = pd.DataFrame([
        {"dataset": "agent_class_constraints", "check": "unique_keys", "status": "fail", "message": "Duplicate keys."},
        {"dataset": "system_constraints", "check": "rows", "status": "pass", "message": "Rows available."},
    ])
    with pytest.raises(ValueError, match="ABM input validation failed") as exc:
        loader.enforce_validation_success(validation)
    assert "agent_class_constraints" in str(exc.value)
    assert "Duplicate keys" in str(exc.value)


def test_effective_counterparty_targets_are_not_shifted_again():
    loader = import_module("07_ABM.01_load_abm_inputs")
    effective_date = pd.Timestamp("2020-01-03")
    counterparty = pd.DataFrame({
        "Dates": [effective_date],
        "receiver": ["credit_stress"],
        "transmitter": ["funding_stress"],
        "connectedness": [10.0],
        "pairwise_risk_weight": [0.10],
        "connectedness_channel_multiplier": [1.10],
        "toxic_link_flag": [0],
    })
    summary = loader.summarise_counterparty_constraints(counterparty)
    assert summary["Dates"].iloc[0] == effective_date
    assert summary["mean_connectedness_channel_multiplier"].iloc[0] == pytest.approx(1.10)


def test_lookup_manifest_describes_category_channels_and_timing():
    loader = import_module("07_ABM.01_load_abm_inputs")
    one_row = pd.DataFrame({"Dates": [pd.Timestamp("2020-01-01")]})
    manifest = loader.build_abm_lookup_manifest(one_row, one_row, one_row, one_row)
    counterparty = manifest.loc[manifest["lookup"].eq("counterparty_constraints")].iloc[0]
    matrix = manifest.loc[manifest["lookup"].eq("connectedness_matrix")].iloc[0]
    assert "Category-channel connectedness multipliers" in counterparty["purpose"]
    assert "not shifted" in counterparty["timing"]
    assert "not inherently an asset-to-asset or agent-to-agent network" in matrix["purpose"]
    assert "shifted exactly once" in matrix["timing"]


def test_counterparty_panel_always_requires_actual_bilateral_exposure():
    pairwise = pd.DataFrame({
        "Dates": pd.to_datetime(["2020-01-02"]),
        "receiver": ["credit_stress"],
        "transmitter": ["funding_stress"],
        "pairwise_risk_weight": [0.2],
        "requires_bilateral_exposure": [0],
    })
    output = module.build_counterparty_constraint_panel(pairwise)
    assert output["requires_bilateral_exposure"].eq(1).all()


def test_effective_timing_contract_for_long_form_rows():
    loader = import_module("07_ABM.01_load_abm_inputs")
    dates = pd.bdate_range("2020-01-01", periods=3)
    valid = pd.DataFrame({
        "Dates": [dates[1], dates[1], dates[2]],
        "empirical_information_date": [dates[0], dates[0], dates[1]],
        "target_effective_date": [dates[1], dates[1], dates[2]],
        "empirical_information_lag_ticks": [1, 1, 1],
    })
    validation = loader.validate_effective_timing_contract(
        valid, "lookup", pd.Series(dates)
    )
    assert validation["status"].eq("pass").all()

    invalid = valid.copy()
    invalid.loc[1, "empirical_information_date"] = dates[1]
    validation = loader.validate_effective_timing_contract(
        invalid, "lookup", pd.Series(dates)
    )
    failed = set(validation.loc[validation["status"].eq("fail"), "check"])
    assert {
        "empirical_information_is_previous_tick",
        "consistent_timing_metadata_per_date",
    }.issubset(failed)


def test_agent_and_asset_panels_retain_effective_timing_metadata():
    state = base_state()
    state["empirical_information_date"] = pd.to_datetime(["2019-12-31"])
    state["target_effective_date"] = state["Dates"]
    state["empirical_information_lag_ticks"] = 1
    system = module.apply_all_system_constraints(state)
    agents = module.build_agent_class_constraint_panel(None, system)
    assets = module.build_asset_class_constraint_panel(system)
    for frame in [agents, assets]:
        assert frame["target_effective_date"].eq(frame["Dates"]).all()
        assert frame["empirical_information_date"].eq(pd.Timestamp("2019-12-31")).all()
        assert frame["empirical_information_lag_ticks"].eq(1).all()


def test_warmup_indicator_is_lagged_with_empirical_conditioning():
    panel = pd.DataFrame({
        "Dates": pd.bdate_range("2020-01-01", periods=3),
        "abm_warmup_indicator": [1, 0, 0],
        "connectedness_valid_indicator": [0, 1, 1],
    })
    lagged = module.lag_empirical_conditioning_one_tick(panel)
    assert lagged["abm_warmup_indicator"].tolist() == [0, 1, 0]
    assert lagged["connectedness_valid_indicator"].tolist() == [0, 0, 1]


def test_agent_class_targets_drive_asymmetric_stateful_adjustment():
    agents = pd.DataFrame({
        "agent_class": ["Commercial Bank", "Investment Fund"],
        "strategy_type": ["conservative", "liquidity"],
        "total_assets": [100.0, 100.0],
        "base_max_leverage": [6.0, 6.0],
        "max_leverage": [6.0, 6.0],
        "cash_buffer_multiplier": [1.0, 1.0],
        "funding_cost_multiplier": [1.0, 1.0],
        "base_liquidity_buffer_target": [0.05, 0.05],
        "base_funding_cost": [0.03, 0.03],
        "perceived_crisis_probability": [0.0, 0.0],
    })
    lookup = pd.DataFrame({
        "Dates": pd.to_datetime(["2020-01-02", "2020-01-02"]),
        "agent_class": ["Commercial Bank", "Investment Fund"],
        "agent_target_funding_cost_multiplier": [2.0, 1.5],
        "agent_target_collateral_haircut_multiplier": [1.8, 1.4],
        "agent_target_leverage_limit_multiplier": [0.5, 0.8],
        "agent_target_margin_requirement_multiplier": [1.7, 1.3],
        "agent_target_cash_buffer_requirement_multiplier": [2.0, 1.5],
    })
    state = pd.Series({
        "Dates": pd.Timestamp("2020-01-02"),
        "threshold_regime": "stressed",
    })
    adjusted = abm_module.update_agent_constraints(
        agents,
        state,
        agent_class_lookup=lookup,
    )
    assert adjusted["agent_target_leverage_limit_multiplier"].tolist() == pytest.approx([0.5, 0.8])
    assert adjusted["max_leverage"].tolist() == pytest.approx([4.95, 5.58])
    assert adjusted["funding_cost_multiplier"].tolist() == pytest.approx([1.35, 1.175])
    assert adjusted["cash_buffer_multiplier"].tolist() == pytest.approx([1.35, 1.175])
    assert not any(col.startswith("agent_effective_") for col in adjusted.columns)


def test_asset_connectedness_strength_uses_declared_weights_without_clipping_sum():
    matrix = pd.DataFrame({
        "receiver": ["credit_spread_cds_stress", "credit_spread_cds_stress"],
        "transmitter": ["funding_interbank_repo_stress", "volatility_uncertainty"],
        "connectedness_weight": [0.7, 0.6],
    })
    strength, available = asset_initialiser.connectedness_diagnostics(
        matrix, "credit_spread_cds_stress"
    )
    assert strength == pytest.approx(1.3)
    assert available == 1


def test_asset_connectedness_absent_receiver_is_unavailable():
    matrix = pd.DataFrame({
        "receiver": ["volatility_uncertainty"],
        "transmitter": ["funding_interbank_repo_stress"],
        "connectedness_weight": [0.4],
    })
    strength, available = asset_initialiser.connectedness_diagnostics(
        matrix, "credit_spread_cds_stress"
    )
    assert strength == 0.0
    assert available == 0


def test_asset_initial_date_contract_never_falls_forward_to_future_targets():
    initial_date = pd.Timestamp("2020-01-02")
    master = pd.DataFrame({
        "Dates": [initial_date],
        "abm_connectedness_matrix_lookup_available": [0],
    })
    lookup = pd.DataFrame({
        "Dates": [pd.Timestamp("2020-01-03")],
        "asset_id": ["credit_sensitive_asset"],
    })
    agents = pd.DataFrame({"initial_date": [initial_date]})
    mechanisms = pd.DataFrame({"initial_date": [initial_date]})
    with pytest.raises(ValueError, match="future fallback is forbidden"):
        asset_initialiser.get_synchronised_initial_inputs(
            master, lookup, agents, mechanisms, None
        )


def test_seeded_runtime_asset_innovations_are_reproducible_and_bounded():
    assets = pd.DataFrame({
        "asset_id": ["credit_sensitive_asset", "safe_asset"],
        "Depth_j_t": [10.0, 20.0],
        "market_depth": [10.0, 20.0],
    })
    first = abm_module.apply_stochastic_asset_innovations(
        assets, np.random.default_rng(123)
    )
    second = abm_module.apply_stochastic_asset_innovations(
        assets, np.random.default_rng(123)
    )
    assert first["background_return_innovation"].tolist() == pytest.approx(
        second["background_return_innovation"].tolist()
    )
    assert first["stochastic_depth_multiplier"].between(0.5, 1.5).all()
    assert first["Depth_j_t"].gt(0).all()


def test_reduced_form_capacity_uses_template_scale_and_allocates_fully():
    mechanisms = agent_initialiser.build_reduced_form_mechanisms(
        pd.DataFrame({"initial_date": [pd.Timestamp("2020-01-02")]})
    )
    templates = {
        template.agent_group: template
        for template in agent_initialiser.get_agent_templates()
        if template.agent_group in agent_initialiser.REDUCED_FORM_AGENT_GROUPS
    }
    capacity_rate = {
        "funding_provider": "funding_supply_capacity",
        "policy_authority": "policy_support_capacity",
        "fundamental_investor": "stabilising_demand_capacity",
    }
    allocation_columns = [
        f"capacity_value_{asset_id}"
        for asset_id in agent_initialiser.ASSET_CLASSES
    ]
    for _, row in mechanisms.iterrows():
        template = templates[row["agent_group"]]
        expected_scale = (
            template.representative_count * template.balance_sheet_size_mean
        )
        expected_capacity = expected_scale * getattr(
            template, capacity_rate[row["agent_group"]]
        )
        assert row["capacity_scale_value"] == pytest.approx(expected_scale)
        assert row["effective_capacity"] == pytest.approx(expected_capacity)
        assert row[allocation_columns].sum() == pytest.approx(expected_capacity)
        assert row["capacity_unit"] == "model_currency_value"

    fundamental = mechanisms.loc[
        mechanisms["agent_group"].eq("fundamental_investor")
    ].iloc[0]
    legacy_columns = {
        "safe_asset": "capacity_value_safe_asset",
        "corporate_bond": "capacity_value_corporate_bond",
        "equity": "capacity_value_equity",
        "real_estate": "capacity_value_real_estate",
    }
    for bucket, column in legacy_columns.items():
        assert fundamental[column] == pytest.approx(
            fundamental["effective_capacity"]
            * agent_initialiser.LEGACY_FUNDAMENTAL_ASSET_WEIGHTS[bucket]
        )


def test_bilateral_max_flow_allocates_exact_needs_without_self_links():
    capacities = pd.Series({"A": 6.0, "B": 4.0, "C": 5.0})
    needs = pd.Series({"A": 3.0, "B": 7.0, "C": 5.0})
    allocation = bilateral_initialiser._max_flow_allocation(
        capacities, needs, np.random.default_rng(42)
    )
    assert all(lender != borrower for lender, borrower in allocation)
    lender_totals = pd.Series({
        lender: sum(value for (source, _), value in allocation.items() if source == lender)
        for lender in capacities.index
    })
    borrower_totals = pd.Series({
        borrower: sum(value for (_, target), value in allocation.items() if target == borrower)
        for borrower in needs.index
    })
    assert lender_totals.tolist() == pytest.approx(capacities.tolist())
    assert borrower_totals.tolist() == pytest.approx(needs.tolist())


def test_bilateral_max_flow_rejects_capacity_shortfall():
    with pytest.raises(ValueError, match="differ before allocation"):
        bilateral_initialiser._max_flow_allocation(
            pd.Series({"A": 4.0, "B": 3.0}),
            pd.Series({"A": 5.0, "B": 5.0}),
            np.random.default_rng(42),
        )


def test_bilateral_validation_accepts_zero_interbank_layer():
    agents, assets = bilateral_initialiser.load_initialisation_inputs()
    agents = agents.copy()
    agents["interbank_borrowing"] = 0.0
    agents["interbank_lending_capacity"] = 0.0
    agents["interbank_loan_assets"] = 0.0
    network = bilateral_initialiser.build_bilateral_exposure_network(agents, assets, random_seed=42)
    assert set(network["exposure_type"]) == {"repo"}
    validation = bilateral_initialiser.validate_bilateral_exposure_network(agents, network)
    assert validation["status"].eq("pass").all()


def test_free_asset_quantity_excludes_encumbered_collateral():
    agents = pd.DataFrame({"q_safe_asset": [10.0], "encumbered_quantity_safe_asset": [6.5],})
    assert abm_module.get_free_asset_quantity(agents, 0, "safe_asset") == pytest.approx(3.5)
