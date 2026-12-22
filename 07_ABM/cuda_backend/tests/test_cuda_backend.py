from importlib import import_module
from pathlib import Path
import pandas as pd
import numpy as np
import pytest
import torch

compiler = import_module("07_ABM.cuda_backend.compiler")
runner = import_module("07_ABM.cuda_backend.runner")
calibration = import_module("07_ABM.cuda_backend.calibration")
parity = import_module("07_ABM.cuda_backend.parity")
kernels = import_module("07_ABM.cuda_backend.kernels")
state_module = import_module("07_ABM.cuda_backend.state")
schema = import_module("07_ABM.cuda_backend.schema")
external_validation = import_module(
    "07_ABM.26_run_external_dissertation_validation"
)

ROOT = Path(__file__).parents[3] / "01_data" / "funding_stress_index_inputs"


def test_parameter_registry_matches_cuda_parameter_vector():
    registry_path = (
        Path(__file__).parents[2] / "empirical_parameter_registry.csv"
    )
    registry = pd.read_csv(registry_path).set_index("name")
    assert set(runner.PARAMETER_NAMES).issubset(registry.index)
    for index, name in enumerate(runner.PARAMETER_NAMES):
        row = registry.loc[name]
        lower, upper = runner.PARAMETER_BOUNDS[index].tolist()
        assert float(row["lower_bound"]) == pytest.approx(lower)
        assert float(row["upper_bound"]) == pytest.approx(upper)
        assert float(row["default_value"]) == pytest.approx(
            float(runner.BASELINE_PHYSICAL_PARAMETERS[index])
        )


def test_empty_recovery_window_is_not_expanded_to_the_whole_event():
    paths = torch.ones((2, 12, 4), dtype=torch.float64)
    paths[:, 4:, 3] = torch.linspace(1.0, 10.0, 8)
    penalty = runner.dynamic_recovery_plausibility_penalty(
        paths,
        slice(0, 3),
        slice(3, 8),
        slice(0, 0),
    )
    torch.testing.assert_close(penalty, torch.zeros_like(penalty))


def test_recovery_window_before_event_crisis_is_not_applicable():
    paths = torch.ones((2, 12, 4), dtype=torch.float64)
    paths[:, 6:, 3] = torch.linspace(1.0, 10.0, 6)
    penalty = runner.dynamic_recovery_plausibility_penalty(
        paths,
        slice(0, 3),
        slice(6, 10),
        slice(1, 5),
    )
    torch.testing.assert_close(penalty, torch.zeros_like(penalty))


def test_dated_recovery_support_continues_after_detector_returns_to_calm():
    compiled = {
        "dates": [
            "2009-03-09",
            "2009-03-10",
            "2009-06-01",
            "2010-03-09",
            "2010-03-10",
        ]
    }
    detected = torch.zeros(5, dtype=torch.float64)
    detected[1] = 1.0
    supported = runner.dated_recovery_support_indicator(compiled, detected)
    torch.testing.assert_close(
        supported,
        torch.tensor([0.0, 1.0, 1.0, 1.0, 0.0], dtype=torch.float64),
    )


@pytest.fixture(scope="session")
def compiled(tmp_path_factory):
    return compiler.compile_market_window(
        ROOT,
        tmp_path_factory.mktemp("compiled") / "window.pt",
        start_date="2007-01-01",
        ticks=10,
        random_seed=42,
    )


def test_compiler_totals(compiled):
    compiler.verify_compiled_totals(compiled)


def test_compiler_encodes_four_causal_regime_stages():
    frame = pd.DataFrame({
        "threshold_regime": [
            "normal", "stressed", "stressed", "crisis",
            "crisis", "recovery", "recovery", "normal",
        ],
        "threshold_crisis_probability": [
            0.02, 0.20, 0.35, 0.80, 0.95, 0.60, 0.30, 0.05,
        ],
        "threshold_crisis_indicator": [0, 0, 0, 1, 1, 0, 0, 0],
        "threshold_recovery_indicator": [0, 0, 0, 0, 0, 1, 1, 0],
    })
    stage, confidence, age, transition = compiler._compile_regime_signals(
        frame
    )
    assert stage.tolist() == [0, 1, 1, 2, 2, 3, 3, 0]
    assert age.tolist() == [0, 0, 1, 0, 1, 0, 1, 0]
    assert transition.tolist() == [
        False, True, False, True, False, True, False, True,
    ]
    assert torch.all((confidence >= 0.0) & (confidence <= 1.0))


def test_regime_weights_and_geometric_brownian_diffusion():
    stages = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    confidence = torch.tensor([0.95, 0.50, 0.90, 0.50])
    age = torch.tensor([10, 10, 10, 10])
    weights = runner.regime_mechanism_weight(stages, confidence, age)
    torch.testing.assert_close(
        weights[:1],
        torch.zeros(1, dtype=torch.float64),
    )
    assert 0.08 < weights[1].item() < 0.55
    assert weights[2].item() >= 0.55
    assert 0.0 < weights[3].item() < weights[2].item()
    torch.testing.assert_close(
        runner.regime_volatility_multiplier(stages),
        torch.tensor([1.0, 1.5, 2.5, 1.25], dtype=torch.float64),
    )
    sigma = torch.tensor([0.01], dtype=torch.float64)
    result = runner.geometric_brownian_return(
        torch.zeros((1, 2), dtype=torch.float64),
        sigma,
    )
    torch.testing.assert_close(
        result,
        torch.full(
            (1, 2), torch.expm1(torch.tensor(-0.00005)).item(),
            dtype=torch.float64,
        ),
    )


def test_candidate_objective_prefers_all_target_floor_feasibility():
    # candidate zero has lower nrmse but misses one target's 30% floor.
    # candidate one clears every floor and must rank first.
    errors = np.asarray([
        [0.91, -1.28, -0.06, 0.41],
        [0.85, -1.19, -0.90, -0.72],
    ])
    objective, penalty, feasible, minimum_accuracy = (
        calibration.constrained_candidate_objective(errors)
    )
    assert objective[1] < objective[0]
    assert penalty[0] > 10.0
    assert penalty[1] == 0.0
    assert feasible.tolist() == [False, True]
    assert minimum_accuracy[0] < 30.0
    assert minimum_accuracy[1] >= 30.0


def test_candidate_objective_retains_dynamic_leverage_path_penalty():
    errors = np.asarray([
        [0.2, -0.2, 0.2, -0.2],
        [0.2, -0.2, 0.2, -0.2],
    ])
    objective, _, feasible, _ = calibration.constrained_candidate_objective(
        errors,
        dynamic_path_penalty=np.asarray([3.0, 0.0]),
    )
    assert feasible.all()
    assert objective[0] == pytest.approx(objective[1] + 3.0)


def test_targeted_leverage_path_anchors_preserve_endpoint_controls():
    base = calibration._ALL_TARGET_FLOOR_ANCHOR
    anchors = calibration._LEVERAGE_PATH_ANCHORS
    assert len(anchors) >= 5
    controlled = {
        "market_depth_price_impact_scale",
        "secured_funding_withdrawal_sensitivity",
        "forced_liquidation_intensity",
        "equity_buffer_sensitivity",
        "credit_loss_write_down_intensity",
        "acute_secured_rollover_floor",
    }
    for anchor in anchors:
        for name in controlled:
            assert anchor[name] == base[name]
    assert len({
        (
            anchor["target_leverage_adjustment_speed"],
            anchor["deleveraging_execution_speed"],
        )
        for anchor in anchors
    }) == len(anchors)


def test_tick_axis_shows_exact_aligned_dates():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dates = [
        "2006-01-03",
        "2006-01-04",
        "2006-01-05",
        "2006-01-06",
    ]
    figure, axis = plt.subplots()
    runner.add_aligned_tick_date_axis(
        axis, dates, len(dates), maximum_labels=4
    )
    labels = [label.get_text() for label in axis.get_xticklabels()]
    assert labels == [
        "0\n2006-01-03",
        "1\n2006-01-04",
        "2\n2006-01-05",
        "3\n2006-01-06",
    ]
    assert axis.get_xlabel() == (
        "Simulation tick\nAligned historical date"
    )
    plt.close(figure)


def test_tick_axis_can_focus_on_a_recovery_subwindow():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dates = [f"2009-03-{day:02d}" for day in range(1, 11)]
    figure, axis = plt.subplots()
    runner.add_aligned_tick_date_axis(
        axis,
        dates,
        len(dates),
        maximum_labels=3,
        start_tick=4,
        end_tick=10,
    )
    labels = [label.get_text() for label in axis.get_xticklabels()]
    assert labels == [
        "4\n2009-03-05",
        "6\n2009-03-07",
        "9\n2009-03-10",
    ]
    assert axis.get_xlim() == pytest.approx((4.0, 9.0))
    plt.close(figure)


def test_empirical_targets_report_their_own_acute_scoring_ticks():
    aggregates = torch.tensor(
        [
            [
                [100.0, 100.0, 100.0, 10.0],
                [90.0, 95.0, 80.0, 9.8],
                [80.0, 70.0, 85.0, 9.0],
                [85.0, 75.0, 60.0, 9.5],
                [88.0, 78.0, 65.0, 8.0],
            ],
            [
                [100.0, 100.0, 100.0, 10.0],
                [95.0, 80.0, 90.0, 9.0],
                [70.0, 85.0, 75.0, 8.0],
                [75.0, 65.0, 70.0, 8.5],
                [85.0, 75.0, 60.0, 9.5],
            ],
        ],
        dtype=torch.float64,
    )
    names = [
        "secured_financing_contraction",
        "aggregate_asset_contraction",
        "equity_depletion",
        "leverage_contraction",
    ]
    ticks = runner.empirical_target_scored_ticks(
        aggregates,
        names,
        slice(1, 5),
    )
    torch.testing.assert_close(
        ticks,
        torch.tensor(
            [[2, 2, 3, 4], [2, 3, 4, 2]],
            dtype=torch.int64,
        ),
    )


def test_dynamic_recovery_penalty_rejects_explosion_and_no_recovery():
    stable = torch.tensor(
        [
            [100.0, 100.0, 100.0, 10.0],
            [100.0, 100.0, 100.0, 10.0],
            [75.0, 75.0, 40.0, 9.5],
            [80.0, 80.0, 50.0, 12.0],
            [90.0, 90.0, 75.0, 11.0],
            [95.0, 95.0, 90.0, 10.5],
        ],
        dtype=torch.float64,
    ).unsqueeze(0)
    explosive = stable.clone()
    explosive[:, 3:, 3] = torch.tensor(
        [30.0, 28.0, 26.0], dtype=torch.float64
    )
    aggregates = torch.cat((stable, explosive), dim=0)
    penalty = runner.dynamic_recovery_plausibility_penalty(
        aggregates,
        slice(0, 2),
        slice(2, 4),
        slice(4, 6),
        terminal_window_ticks=1,
    )
    assert penalty[0].item() == pytest.approx(0.0)
    assert penalty[1].item() > 5.0


def test_recovery_metrics_measure_gap_closure_and_leverage_overshoot():
    aggregates = torch.tensor(
        [
            [
                [100.0, 100.0, 100.0, 10.0],
                [100.0, 100.0, 100.0, 10.0],
                [80.0, 75.0, 60.0, 9.5],
                [70.0, 65.0, 50.0, 9.0],
                [75.0, 70.0, 55.0, 9.2],
                [85.0, 80.0, 70.0, 9.6],
                [90.0, 90.0, 85.0, 10.0],
                [95.0, 95.0, 95.0, 10.1],
            ],
            [
                [100.0, 100.0, 100.0, 10.0],
                [100.0, 100.0, 100.0, 10.0],
                [80.0, 75.0, 60.0, 9.5],
                [70.0, 65.0, 50.0, 9.0],
                [75.0, 70.0, 55.0, 9.2],
                [85.0, 80.0, 70.0, 12.0],
                [90.0, 90.0, 85.0, 15.0],
                [95.0, 95.0, 95.0, 17.0],
            ],
        ],
        dtype=torch.float64,
    )
    metrics = runner.recovery_plausibility_metrics(
        aggregates,
        slice(0, 2),
        slice(2, 5),
        slice(5, 8),
        terminal_window_ticks=1,
    )
    gap_closure = metrics["gap_closure"]
    assert torch.all(gap_closure[:, :3] > 0.8)
    assert gap_closure[0, 3].item() == pytest.approx(0.0)
    assert gap_closure[1, 3].item() == pytest.approx(0.0)
    peaks = metrics["post_score_leverage_peaks"]
    assert peaks[0].item() == pytest.approx(0.01)
    assert peaks[1].item() == pytest.approx(0.70)


def test_government_bailout_reintroduces_defaulted_agent(compiled):
    state = state_module.CUDAState.from_compiled(compiled, device="cpu")
    agent = 0
    state.agent[0, agent, schema.AgentFeature.DEFAULT_STATUS] = 1
    state.agent[0, agent, schema.AgentFeature.ORDINARY_TRADING_ELIGIBLE] = 0
    state.agent[0, agent, schema.AgentFeature.EQUITY] = -1.0
    state.agent[0, agent, schema.AgentFeature.FUNDING_SHORTFALL] = 2.0
    count = kernels.apply_government_bailout_reentry(
        state, torch.ones(1, dtype=torch.float64), recapitalisation_ratio=0.08
    )
    assert count.item() == 1
    assert state.agent[0, agent, schema.AgentFeature.DEFAULT_STATUS].item() == 0
    assert state.agent[0, agent, schema.AgentFeature.ORDINARY_TRADING_ELIGIBLE].item() == 1
    assert state.agent[0, agent, schema.AgentFeature.FUNDING_SHORTFALL].item() == 0
    assert state.agent[0, agent, schema.AgentFeature.EQUITY].item() > 0


def test_recovery_balance_sheet_rebuilding_is_balanced_and_stage_gated(
    compiled,
):
    state = state_module.CUDAState.from_compiled(compiled, device="cpu")
    kernels.recompute_balance_sheets(state)
    initial_assets = state.agent[
        ..., schema.AgentFeature.TOTAL_ASSETS
    ].clone()
    initial_equity = state.agent[
        ..., schema.AgentFeature.EQUITY
    ].clone()
    agent = int(
        torch.where(
            state.agent[
                0, :, schema.AgentFeature.ORDINARY_TRADING_ELIGIBLE
            ].eq(1)
        )[0][0]
    )
    loss = 0.20 * initial_assets[0, agent]
    state.agent[0, agent, schema.AgentFeature.CASH] -= loss
    kernels.recompute_balance_sheets(state)
    assets_before = state.agent[
        0, agent, schema.AgentFeature.TOTAL_ASSETS
    ].item()
    liabilities_before = state.agent[
        0, agent, schema.AgentFeature.LIABILITIES
    ].item()
    equity_before = state.agent[
        0, agent, schema.AgentFeature.EQUITY
    ].item()

    calm_addition = kernels.apply_recovery_balance_sheet_rebuilding(
        state,
        initial_assets,
        initial_equity,
        torch.zeros(1, dtype=torch.float64),
        recovery_rate=0.01,
    )
    assert calm_addition.item() == pytest.approx(0.0)

    recovery_addition = kernels.apply_recovery_balance_sheet_rebuilding(
        state,
        initial_assets,
        initial_equity,
        torch.ones(1, dtype=torch.float64),
        recovery_rate=0.01,
    )
    addition = recovery_addition.item()
    assert addition > 0.0
    assets_after = state.agent[
        0, agent, schema.AgentFeature.TOTAL_ASSETS
    ].item()
    liabilities_after = state.agent[
        0, agent, schema.AgentFeature.LIABILITIES
    ].item()
    equity_after = state.agent[
        0, agent, schema.AgentFeature.EQUITY
    ].item()
    assert assets_after - assets_before == pytest.approx(addition)
    assert (
        liabilities_after - liabilities_before
        + equity_after - equity_before
    ) == pytest.approx(addition)
    assert assets_after <= initial_assets[0, agent].item() + 1e-9


def test_acute_resolution_preserves_bilateral_contracts(compiled):
    state = state_module.CUDAState.from_compiled(compiled, device="cpu")
    borrower = int(state.borrower_index[0])
    kernels.recompute_balance_sheets(state)
    equity = state.agent[
        0, borrower, schema.AgentFeature.EQUITY
    ].item()
    state.agent[
        0, borrower, schema.AgentFeature.OTHER_LIABILITIES
    ] += equity + 1.0
    kernels.recompute_balance_sheets(state)
    exposure_before = state.exposure.clone()
    defaults = kernels.detect_defaults(
        state,
        default_enabled=torch.ones(1, dtype=torch.bool),
    )
    assert bool(defaults[0, borrower])

    resolved = kernels.apply_government_bailout_reentry(
        state,
        torch.ones(1, dtype=torch.bool),
        recapitalisation_ratio=0.005,
        return_agent_mask=True,
    )
    defaults &= ~resolved
    kernels.propagate_default_cascade(
        state,
        defaults,
        default_enabled=torch.ones(1, dtype=torch.bool),
    )

    assert bool(resolved[0, borrower])
    assert state.agent[
        0, borrower, schema.AgentFeature.DEFAULT_STATUS
    ].item() == 0.0
    assert state.agent[
        0, borrower, schema.AgentFeature.ORDINARY_TRADING_ELIGIBLE
    ].item() == 1.0
    torch.testing.assert_close(state.exposure, exposure_before)


def test_calm_buffer_breach_waits_but_true_insolvency_defaults(compiled):
    state = state_module.CUDAState.from_compiled(compiled, device="cpu")
    agent = int(
        torch.where(
            state.agent[
                0, :, schema.AgentFeature.ORDINARY_TRADING_ELIGIBLE
            ].eq(1)
        )[0][0]
    )
    assets = state.agent[0, agent, schema.AgentFeature.TOTAL_ASSETS].item()
    state.agent[0, agent, schema.AgentFeature.EQUITY] = 0.005 * assets
    calm = torch.zeros(1, dtype=torch.bool)
    defaults = kernels.detect_defaults(
        state,
        include_margin=False,
        equity_buffer_sensitivity=0.01,
        default_enabled=calm,
    )
    assert not defaults[0, agent]
    assert state.agent[0, agent, schema.AgentFeature.DEFAULT_STATUS].item() == 0

    state.agent[0, agent, schema.AgentFeature.EQUITY] = -1.0
    defaults = kernels.detect_defaults(
        state,
        include_margin=False,
        equity_buffer_sensitivity=0.01,
        default_enabled=calm,
    )
    assert defaults[0, agent]
    assert state.agent[0, agent, schema.AgentFeature.DEFAULT_STATUS].item() == 1


def test_funding_cost_charges_only_stress_spread(compiled):
    state = state_module.CUDAState.from_compiled(compiled, device="cpu")
    base = state.agent[..., schema.AgentFeature.BASE_FUNDING_COST].clone()
    state.agent[..., schema.AgentFeature.CURRENT_FUNDING_COST_RATE] = base
    cash_before = state.agent[..., schema.AgentFeature.CASH].clone()
    kernels.apply_funding_costs(state)
    torch.testing.assert_close(
        state.agent[..., schema.AgentFeature.CASH],
        cash_before,
        rtol=0,
        atol=0,
    )

    state.agent[..., schema.AgentFeature.CURRENT_FUNDING_COST_RATE] = base + 0.01
    kernels.apply_funding_costs(state)
    assert torch.any(
        state.agent[..., schema.AgentFeature.CASH] < cash_before
    )


def test_immaterial_arrears_do_not_trigger_systemic_default(compiled):
    state = state_module.CUDAState.from_compiled(compiled, device="cpu")
    agent = int(
        torch.where(
            state.agent[
                0, :, schema.AgentFeature.ORDINARY_TRADING_ELIGIBLE
            ].eq(1)
        )[0][0]
    )
    assets = state.agent[0, agent, schema.AgentFeature.TOTAL_ASSETS].item()
    state.agent[0, agent, schema.AgentFeature.EQUITY] = 0.10 * assets
    state.agent[0, agent, schema.AgentFeature.UNPAID_FUNDING_COST] = (
        0.001 * assets
    )
    state.agent[0, agent, schema.AgentFeature.UNPAID_MARGIN_CALL] = (
        0.001 * assets
    )
    enabled = torch.ones(1, dtype=torch.bool)
    defaults = kernels.detect_defaults(
        state,
        include_margin=True,
        equity_buffer_sensitivity=0.0,
        default_enabled=enabled,
    )
    assert not defaults[0, agent]

    state.agent[0, agent, schema.AgentFeature.UNPAID_MARGIN_CALL] = (
        0.02 * assets
    )
    defaults = kernels.detect_defaults(
        state,
        include_margin=True,
        equity_buffer_sensitivity=0.0,
        default_enabled=enabled,
    )
    assert defaults[0, agent]


def test_funding_arrear_requires_runner_persistence_gate(compiled):
    state = state_module.CUDAState.from_compiled(compiled, device="cpu")
    agent = int(
        torch.where(
            state.agent[
                0, :, schema.AgentFeature.ORDINARY_TRADING_ELIGIBLE
            ].eq(1)
        )[0][0]
    )
    assets = state.agent[0, agent, schema.AgentFeature.TOTAL_ASSETS].item()
    state.agent[0, agent, schema.AgentFeature.EQUITY] = 0.10 * assets
    state.agent[0, agent, schema.AgentFeature.FUNDING_SHORTFALL] = (
        0.02 * assets
    )
    systemic = torch.ones(1, dtype=torch.bool)
    persistence = torch.zeros_like(
        state.agent[..., schema.AgentFeature.DEFAULT_STATUS],
        dtype=torch.bool,
    )
    defaults = kernels.detect_defaults(
        state,
        include_margin=False,
        equity_buffer_sensitivity=0.0,
        default_enabled=systemic,
        funding_default_eligible=persistence,
    )
    assert not defaults[0, agent]

    persistence[0, agent] = True
    defaults = kernels.detect_defaults(
        state,
        include_margin=False,
        equity_buffer_sensitivity=0.0,
        default_enabled=systemic,
        funding_default_eligible=persistence,
    )
    assert defaults[0, agent]


def test_emergency_liquidity_facility_preserves_equity_and_cures_arrear(compiled):
    state = state_module.CUDAState.from_compiled(compiled, device="cpu")
    kernels.recompute_balance_sheets(state)
    agent = int(
        torch.where(
            state.agent[
                0, :, schema.AgentFeature.ORDINARY_TRADING_ELIGIBLE
            ].eq(1)
        )[0][0]
    )
    original_equity = state.agent[
        0, agent, schema.AgentFeature.EQUITY
    ].clone()
    original_cash = state.agent[
        0, agent, schema.AgentFeature.CASH
    ].clone()
    original_other_liabilities = state.agent[
        0, agent, schema.AgentFeature.OTHER_LIABILITIES
    ].clone()
    shortfall = torch.tensor(7.5, dtype=torch.float64)
    state.agent[
        0, agent, schema.AgentFeature.FUNDING_SHORTFALL
    ] = shortfall
    eligible = torch.zeros_like(
        state.agent[..., schema.AgentFeature.DEFAULT_STATUS],
        dtype=torch.bool,
    )
    eligible[0, agent] = True
    capacity = torch.zeros_like(eligible, dtype=torch.float64)
    capacity[0, agent] = 10.0

    draw = kernels.apply_emergency_liquidity_facility(
        state, eligible, capacity
    )

    assert torch.allclose(draw[0, agent], shortfall)
    assert torch.allclose(
        state.agent[0, agent, schema.AgentFeature.CASH],
        original_cash + shortfall,
    )
    assert torch.allclose(
        state.agent[0, agent, schema.AgentFeature.OTHER_LIABILITIES],
        original_other_liabilities + shortfall,
    )
    assert torch.allclose(
        state.agent[0, agent, schema.AgentFeature.EQUITY],
        original_equity,
    )
    assert state.agent[
        0, agent, schema.AgentFeature.FUNDING_SHORTFALL
    ].item() == 0.0
    defaults = kernels.detect_defaults(
        state,
        include_margin=False,
        equity_buffer_sensitivity=0.0,
        default_enabled=torch.ones(1, dtype=torch.bool),
        funding_default_eligible=eligible,
    )
    assert not bool(defaults[0, agent])


def test_cascade_cannot_bypass_funding_persistence_gate(compiled):
    state = state_module.CUDAState.from_compiled(compiled, device="cpu")
    agent = int(
        torch.where(
            state.agent[
                0, :, schema.AgentFeature.ORDINARY_TRADING_ELIGIBLE
            ].eq(1)
        )[0][0]
    )
    assets = state.agent[0, agent, schema.AgentFeature.TOTAL_ASSETS].item()
    state.agent[0, agent, schema.AgentFeature.EQUITY] = 0.10 * assets
    state.agent[0, agent, schema.AgentFeature.FUNDING_SHORTFALL] = (
        0.02 * assets
    )
    initial_defaults = torch.zeros_like(
        state.agent[..., schema.AgentFeature.DEFAULT_STATUS],
        dtype=torch.bool,
    )
    persistence = torch.zeros_like(initial_defaults)
    kernels.propagate_default_cascade(
        state,
        initial_defaults,
        max_rounds=2,
        equity_buffer_sensitivity=0.0,
        default_enabled=torch.ones(1, dtype=torch.bool),
        funding_default_eligible=persistence,
    )
    assert state.agent[
        0, agent, schema.AgentFeature.DEFAULT_STATUS
    ].item() == 0


def test_credit_write_down_respects_loss_absorbing_capital(compiled):
    state = state_module.CUDAState.from_compiled(compiled, device="cpu")
    initial_equity = state.agent[..., schema.AgentFeature.EQUITY].clamp_min(0)
    cap = 0.90 * initial_equity
    for _ in range(20):
        kernels.apply_credit_loss_write_downs(
            state,
            torch.ones(1, dtype=torch.float64),
            0.002,
            maximum_reserve=cap,
        )
    assert torch.all(
        state.agent[..., schema.AgentFeature.CREDIT_LOSS_RESERVE]
        <= cap + 1e-10
    )


def test_credit_write_down_preserves_requested_equity_floor(compiled):
    state = state_module.CUDAState.from_compiled(compiled, device="cpu")
    initial_equity = state.agent[..., schema.AgentFeature.EQUITY].clone()
    equity_floor = 0.25 * initial_equity.clamp_min(0.0)
    kernels.apply_credit_loss_write_downs(
        state,
        torch.ones(1, dtype=torch.float64),
        0.002,
        maximum_reserve=initial_equity,
        minimum_remaining_equity=equity_floor,
    )
    kernels.recompute_balance_sheets(state)
    assert torch.all(
        state.agent[..., schema.AgentFeature.EQUITY]
        >= equity_floor - 1e-8
    )


def test_credit_write_down_search_range_is_active_above_two_per_mille(compiled):
    low = state_module.CUDAState.from_compiled(compiled, device="cpu")
    high = state_module.CUDAState.from_compiled(compiled, device="cpu")
    kernels.apply_credit_loss_write_downs(
        low, torch.ones(1, dtype=torch.float64), 0.002
    )
    kernels.apply_credit_loss_write_downs(
        high, torch.ones(1, dtype=torch.float64), 0.004
    )
    low_reserve = low.agent[
        ..., schema.AgentFeature.CREDIT_LOSS_RESERVE
    ]
    high_reserve = high.agent[
        ..., schema.AgentFeature.CREDIT_LOSS_RESERVE
    ]
    assert torch.all(high_reserve >= low_reserve)
    assert bool((high_reserve > low_reserve + 1e-12).any())


def test_policy_support_level_tracks_rising_crisis_probability():
    previous = torch.tensor([0.2, 0.5])
    crisis = torch.tensor([0.6, 0.3])
    updated = kernels.update_policy_support_level(previous, crisis, decay_speed=0.05)
    # rising crisis probability (0.2 -> 0.6): envelope jumps straight to it.
    assert updated[0].item() == pytest.approx(0.6)
    # falling crisis probability (0.5 -> 0.3): envelope decays by decay_speed,
    # not straight down to the new crisis-probability reading.
    assert updated[1].item() == pytest.approx(0.45)


def test_policy_support_level_never_decays_below_current_crisis_probability():
    previous = torch.tensor([0.1])
    crisis = torch.tensor([0.9])
    updated = kernels.update_policy_support_level(previous, crisis, decay_speed=0.05)
    assert updated[0].item() == pytest.approx(0.9)


def test_policy_support_level_zero_decay_never_falls_once_triggered():
    level = torch.tensor([0.8])
    for _ in range(50):
        level = kernels.update_policy_support_level(
            level, torch.tensor([0.0]), decay_speed=0.0
        )
    assert level[0].item() == pytest.approx(0.8)


def test_policy_adjusted_deleveraging_speed_is_a_no_op_at_zero_intensity():
    base = torch.tensor([0.15, 0.20])
    zero_intensity = torch.zeros(2)
    full_support = torch.ones(2)
    adjusted = kernels.policy_adjusted_deleveraging_speed(
        base, zero_intensity, full_support, relief_cap=0.5
    )
    torch.testing.assert_close(adjusted, base)


def test_policy_adjusted_deleveraging_speed_respects_relief_cap():
    base = torch.tensor([0.20])
    full_intensity = torch.ones(1)
    full_support = torch.ones(1)
    adjusted = kernels.policy_adjusted_deleveraging_speed(
        base, full_intensity, full_support, relief_cap=0.5
    )
    # full intensity and full support: speed reduced by exactly the cap,
    # never further.
    assert adjusted[0].item() == pytest.approx(0.10)


def test_policy_adjusted_credit_loss_intensity_is_a_no_op_at_zero_coverage():
    base = torch.tensor([0.002, 0.004])
    zero_coverage = torch.zeros(2)
    full_support = torch.ones(2)
    adjusted = kernels.policy_adjusted_credit_loss_intensity(
        base, zero_coverage, full_support
    )
    torch.testing.assert_close(adjusted, base)


def test_policy_adjusted_credit_loss_intensity_full_coverage_fully_suppresses():
    base = torch.tensor([0.003])
    full_coverage = torch.ones(1)
    full_support = torch.ones(1)
    adjusted = kernels.policy_adjusted_credit_loss_intensity(
        base, full_coverage, full_support
    )
    assert adjusted[0].item() == pytest.approx(0.0)


def test_policy_driven_balance_sheet_expansion_is_accounting_balanced(compiled):
    state = state_module.CUDAState.from_compiled(compiled, device="cpu")
    kernels.recompute_balance_sheets(state)
    original_equity = state.agent[..., schema.AgentFeature.EQUITY].clone()
    eligible = torch.ones_like(
        state.agent[..., schema.AgentFeature.DEFAULT_STATUS], dtype=torch.bool
    )
    remaining_capacity = torch.full_like(
        state.agent[..., schema.AgentFeature.TOTAL_ASSETS], 1_000.0
    )
    draw = kernels.apply_policy_driven_balance_sheet_expansion(
        state,
        torch.ones(1, dtype=torch.float64),
        0.01,
        eligible,
        remaining_capacity,
    )
    assert bool((draw > 0).any())
    torch.testing.assert_close(
        state.agent[..., schema.AgentFeature.EQUITY], original_equity
    )


def test_policy_driven_balance_sheet_expansion_zero_intensity_is_exact_no_op(compiled):
    state = state_module.CUDAState.from_compiled(compiled, device="cpu")
    kernels.recompute_balance_sheets(state)
    original_cash = state.agent[..., schema.AgentFeature.CASH].clone()
    eligible = torch.ones_like(
        state.agent[..., schema.AgentFeature.DEFAULT_STATUS], dtype=torch.bool
    )
    remaining_capacity = torch.full_like(
        state.agent[..., schema.AgentFeature.TOTAL_ASSETS], 1_000.0
    )
    draw = kernels.apply_policy_driven_balance_sheet_expansion(
        state,
        torch.ones(1, dtype=torch.float64),
        0.0,
        eligible,
        remaining_capacity,
    )
    torch.testing.assert_close(draw, torch.zeros_like(draw))
    torch.testing.assert_close(
        state.agent[..., schema.AgentFeature.CASH], original_cash
    )


def test_funding_rate_suppression_is_a_no_op_at_zero_policy_intensity(compiled):
    state = state_module.CUDAState.from_compiled(compiled, device="cpu")
    condition = torch.zeros(1, 7, dtype=torch.float64)
    condition[:, 0] = 1.0  # funding-cost-multiplier target (must be nonzero
    # or current_funding_cost_rate is zero regardless of suppression)
    condition[:, 6] = 0.9  # elevated crisis probability
    kernels.update_constraints(
        state, condition,
        policy_expansion_intensity=0.0,
        policy_support_level=torch.ones(1, dtype=torch.float64),
        initialise=True,
    )
    after_zero_intensity = state.agent[
        ..., schema.AgentFeature.CURRENT_FUNDING_COST_RATE
    ].clone()
    kernels.update_constraints(
        state, condition,
        policy_expansion_intensity=0.8,
        policy_support_level=torch.ones(1, dtype=torch.float64),
        initialise=True,
    )
    after_nonzero_intensity = state.agent[
        ..., schema.AgentFeature.CURRENT_FUNDING_COST_RATE
    ]
    assert bool((after_nonzero_intensity <= after_zero_intensity + 1e-12).all())
    assert bool((after_nonzero_intensity < after_zero_intensity - 1e-9).any())


def test_crisis_persistence_peak_ignores_pre_crisis_baseline_artifact():
    # 2026-07-31 bug caught before the policy-ablation sweep consumed its
    # output: a real, large tick-0/1 deviation from the baseline window's own
    # running mean (observed in all three live events, for aggregate_assets
    # specifically) was being picked up as the "peak" instead of the actual,
    # smaller, crisis-driven trough later in the series.
    n = 20
    crisis_start_position = 8
    deviation = np.zeros(n)
    deviation[0] = -0.90  # spurious baseline-boundary artifact
    deviation[12] = -0.30  # genuine, smaller crisis-driven peak
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    predicted_crisis_mask = np.zeros(n, dtype=bool)
    true_crisis_mask = np.zeros(n, dtype=bool)
    detected_stage = np.zeros(n)

    result = external_validation._crisis_persistence_diagnostics(
        dates=dates,
        predicted_crisis_mask=predicted_crisis_mask,
        true_crisis_mask=true_crisis_mask,
        detected_stage=detected_stage,
        median_event_changes=deviation[:, None],
        stress_thresholds=np.array([0.10]),
        aggregate_names=("test_metric",),
        runner_module=runner,
        crisis_start_position=crisis_start_position,
    )
    assert result["aggregate_test_metric_peak_deviation"] == pytest.approx(-0.30)
    assert result["aggregate_test_metric_peak_date"] == "2020-01-13"


def test_covid_policy_date_eligibility_full_length():
    dates = ["2020-02-22", "2020-02-23", "2020-02-24", "2020-02-25"]
    mask = runner.covid_policy_date_eligibility(dates, len(dates))
    assert mask.tolist() == [0.0, 0.0, 1.0, 1.0]


def test_covid_policy_date_eligibility_truncated_ticks():
    # 2026-08-01 bug: comparing the full date array's length against a
    # truncated tick_count (e.g. a calibration search scoring only a
    # development sub-window via ticks=<full length) silently zeroed the
    # whole mechanism out, confirmed via a live sensitivity check where
    # cumulative_policy_expansion came back exactly 0.0 regardless of
    # intensity. this is that exact scenario: a full date array longer than
    # tick_count, all of whose first tick_count entries are eligible.
    full_dates = [
        "2020-02-24", "2020-02-25", "2020-02-26", "2020-02-27", "2020-02-28",
        "2020-02-29", "2020-03-01",
    ]
    mask = runner.covid_policy_date_eligibility(full_dates, 3)
    assert mask.tolist() == [1.0, 1.0, 1.0]


def test_covid_policy_date_eligibility_missing_dates_defaults_ineligible():
    mask = runner.covid_policy_date_eligibility([], 4)
    assert mask.tolist() == [0.0, 0.0, 0.0, 0.0]


def test_ai_sentiment_effective_mechanism_weight_is_exact_no_op_at_zero_sensitivity():
    # balance_sheet_v11_ai must be an exact special case of balance_sheet_v11:
    # at sensitivity == 0 the effective weight equals systemic_mechanism_weight
    # regardless of sentiment_score, including strongly-signed scores.
    weight = torch.tensor([0.0, 0.3, 0.7, 1.0])
    for sentiment in (torch.tensor([1.0, -1.0, 1.0, -1.0]), torch.tensor([0.0, 0.0, 0.0, 0.0])):
        effective = kernels.ai_sentiment_effective_mechanism_weight(weight, sentiment, sensitivity=0.0)
        assert effective.tolist() == pytest.approx(weight.tolist())


def test_ai_sentiment_effective_mechanism_weight_positive_sentiment_raises_weight():
    weight = torch.tensor([0.3])
    sentiment = torch.tensor([0.8])
    effective = kernels.ai_sentiment_effective_mechanism_weight(weight, sentiment, sensitivity=0.5)
    assert effective[0].item() == pytest.approx(0.3 + 0.5 * 0.8)


def test_ai_sentiment_effective_mechanism_weight_negative_sentiment_lowers_weight():
    weight = torch.tensor([0.6])
    sentiment = torch.tensor([-0.5])
    effective = kernels.ai_sentiment_effective_mechanism_weight(weight, sentiment, sensitivity=0.4)
    assert effective[0].item() == pytest.approx(0.6 - 0.4 * 0.5)


def test_ai_sentiment_effective_mechanism_weight_clamps_to_unit_interval():
    weight = torch.tensor([0.9, 0.1])
    sentiment = torch.tensor([1.0, -1.0])
    effective = kernels.ai_sentiment_effective_mechanism_weight(weight, sentiment, sensitivity=0.5)
    assert effective[0].item() == pytest.approx(1.0)
    assert effective[1].item() == pytest.approx(0.0)


def test_ai_sentiment_daily_signal_missing_file_defaults_to_zero(tmp_path):
    signal = runner.ai_sentiment_daily_signal(
        ["2006-01-03", "2006-01-04"], 2,
        csv_path=tmp_path / "does_not_exist.csv",
    )
    assert signal.tolist() == [0.0, 0.0]


def test_ai_sentiment_daily_signal_looks_up_matching_dates(tmp_path):
    csv_path = tmp_path / "daily.csv"
    csv_path.write_text(
        "date,sentiment_score\n2006-01-03,0.5\n2006-01-04,-0.25\n",
        encoding="utf-8",
    )
    signal = runner.ai_sentiment_daily_signal(
        ["2006-01-03", "2006-01-04", "2006-01-05"], 3, csv_path=csv_path,
    )
    # 2006-01-05 has no row in the lookup and defaults to neutral.
    assert signal.tolist() == pytest.approx([0.5, -0.25, 0.0])


def test_ai_sentiment_daily_signal_gated_outside_gfc_window(tmp_path):
    # a gfc-tensor date (identity check passes, dates[0] == gfc start) that
    # falls outside the explicit calendar window (e.g. the day after the
    # window closes) must still read as neutral.
    csv_path = tmp_path / "daily.csv"
    csv_path.write_text(
        "date,sentiment_score\n2011-12-30,0.9\n2012-01-03,0.9\n",
        encoding="utf-8",
    )
    signal = runner.ai_sentiment_daily_signal(
        ["2006-01-03", "2011-12-30", "2012-01-03"], 3, csv_path=csv_path,
        window=("2006-01-03", "2011-12-30"),
    )
    assert signal.tolist() == pytest.approx([0.0, 0.9, 0.0])


def test_ai_sentiment_daily_signal_zero_for_non_gfc_tensor_identity(tmp_path):
    # the real bug this guards against: euro-area's compiled window
    # (2010-01-04 to 2013-07-26) overlaps the tail of the gfc window
    # (through 2011-12-30), so its own dates pass a bare calendar-range
    # check just as gfc's do. a tensor that does not start on the gfc
    # tensor's own start date (i.e. is not the gfc tensor) must read as
    # entirely neutral, even though every one of its dates individually
    # falls inside the gfc window and has a matching lookup row.
    csv_path = tmp_path / "daily.csv"
    csv_path.write_text(
        "date,sentiment_score\n2010-01-04,0.9\n2010-01-05,0.9\n",
        encoding="utf-8",
    )
    signal = runner.ai_sentiment_daily_signal(
        ["2010-01-04", "2010-01-05"], 2, csv_path=csv_path,
        window=("2006-01-03", "2011-12-30"),
    )
    assert signal.tolist() == pytest.approx([0.0, 0.0])


def test_ai_sentiment_daily_signal_truncated_ticks(tmp_path):
    # same truncated-ticks scenario that broke covid_policy_date_eligibility
    # (2026-08-01 bug): a full date array longer than tick_count, scored via
    # ticks=<full length (e.g. a calibration search on a development
    # sub-window). guard against the same failure mode recurring here.
    csv_path = tmp_path / "daily.csv"
    csv_path.write_text("date,sentiment_score\n2006-01-03,0.5\n", encoding="utf-8")
    full_dates = ["2006-01-03", "2006-01-04", "2006-01-05", "2006-01-06"]
    signal = runner.ai_sentiment_daily_signal(full_dates, 2, csv_path=csv_path)
    assert signal.tolist() == pytest.approx([0.5, 0.0])


def test_ai_sentiment_daily_signal_registry_mode_dispatches_by_event_identity(tmp_path):
    # registry mode (no csv_path given -- the mode the simulation loop
    # actually uses) must route each event's own tensor to its own file,
    # keyed by that tensor's own first date, not a shared/default file.
    gfc_csv = tmp_path / "gfc.csv"
    gfc_csv.write_text("date,sentiment_score\n2006-01-03,0.4\n", encoding="utf-8")
    euro_csv = tmp_path / "euro_area.csv"
    euro_csv.write_text("date,sentiment_score\n2010-01-04,-0.6\n", encoding="utf-8")
    registry = {
        "2006-01-03": {"csv_path": gfc_csv, "window": ("2006-01-03", "2011-12-30")},
        "2010-01-04": {"csv_path": euro_csv, "window": ("2010-01-04", "2013-07-26")},
    }
    gfc_signal = runner.ai_sentiment_daily_signal(
        ["2006-01-03"], 1, event_registry=registry,
    )
    euro_signal = runner.ai_sentiment_daily_signal(
        ["2010-01-04"], 1, event_registry=registry,
    )
    assert gfc_signal.tolist() == pytest.approx([0.4])
    assert euro_signal.tolist() == pytest.approx([-0.6])


def test_ai_sentiment_daily_signal_registry_mode_unregistered_tensor_is_zero(tmp_path):
    # a compiled tensor whose first date matches nothing in the registry
    # (e.g. repo_2019/covid before those events were registered) must stay
    # a structural no-op, not raise or fall back to some other event's file.
    gfc_csv = tmp_path / "gfc.csv"
    gfc_csv.write_text("date,sentiment_score\n2006-01-03,0.4\n", encoding="utf-8")
    registry = {"2006-01-03": {"csv_path": gfc_csv, "window": ("2006-01-03", "2011-12-30")}}
    signal = runner.ai_sentiment_daily_signal(
        ["2019-06-03", "2019-06-04"], 2, event_registry=registry,
    )
    assert signal.tolist() == pytest.approx([0.0, 0.0])


def test_ai_sentiment_daily_signal_registry_mode_isolates_overlapping_windows(tmp_path):
    # the real-world case that motivated the registry design: euro-area's
    # window overlaps the tail of gfc's window, so a date that is valid for
    # both events' calendar ranges must still only ever read the sentiment
    # file belonging to the tensor that actually produced it.
    gfc_csv = tmp_path / "gfc.csv"
    gfc_csv.write_text("date,sentiment_score\n2011-06-01,0.7\n", encoding="utf-8")
    euro_csv = tmp_path / "euro_area.csv"
    euro_csv.write_text("date,sentiment_score\n2011-06-01,-0.3\n", encoding="utf-8")
    registry = {
        "2006-01-03": {"csv_path": gfc_csv, "window": ("2006-01-03", "2011-12-30")},
        "2010-01-04": {"csv_path": euro_csv, "window": ("2010-01-04", "2013-07-26")},
    }
    gfc_tensor_signal = runner.ai_sentiment_daily_signal(
        ["2006-01-03", "2011-06-01"], 2, event_registry=registry,
    )[1]
    euro_tensor_signal = runner.ai_sentiment_daily_signal(
        ["2010-01-04", "2011-06-01"], 2, event_registry=registry,
    )[1]
    assert gfc_tensor_signal.item() == pytest.approx(0.7)
    assert euro_tensor_signal.item() == pytest.approx(-0.3)


def test_persistent_price_impact_uses_scaled_daily_cap(compiled):
    state = state_module.CUDAState.from_compiled(
        compiled, batch_size=2, device="cpu"
    )
    state.asset[
        ..., schema.AssetFeature.REMAINING_STABILISING_CAPACITY
    ] = 0.0
    sell_orders = torch.full_like(state.holdings, 1.0e9)
    buy_orders = torch.zeros_like(state.holdings)
    asset_count = state.asset.shape[1]
    calibration = compiled["asset_return_calibration"][None].expand(
        2, -1, -1
    ).clone()
    kernels.apply_price_impact(
        state,
        sell_orders,
        buy_orders,
        shock_indicator=torch.zeros((2, asset_count), dtype=torch.float64),
        recovery_indicator=torch.zeros(2, dtype=torch.float64),
        connectedness=torch.eye(
            asset_count, dtype=torch.float64
        )[None].expand(2, -1, -1),
        calibration=calibration,
        policy_support=torch.ones(2, dtype=torch.float64),
        demand_multiplier=torch.ones(2, dtype=torch.float64),
        public_crisis=torch.ones(2, dtype=torch.float64),
        stabilising_participation_rate=0.0,
        market_depth_price_impact_scale=torch.tensor(
            [0.05, 1.0], dtype=torch.float64
        ),
    )
    low_scale_return = state.asset[
        0, :, schema.AssetFeature.PRICE_RETURN
    ].abs()
    baseline_scale_return = state.asset[
        1, :, schema.AssetFeature.PRICE_RETURN
    ].abs()
    assert torch.all(baseline_scale_return > low_scale_return)
    assert baseline_scale_return.max().item() <= 0.0015 + 1e-12
    assert low_scale_return.max().item() <= 0.000075 + 1e-12


def test_calm_brownian_diffusion_is_not_clipped_by_endogenous_cap(compiled):
    state = state_module.CUDAState.from_compiled(
        compiled, batch_size=2, device="cpu"
    )
    state.asset[
        ..., schema.AssetFeature.REMAINING_STABILISING_CAPACITY
    ] = 0.0
    asset_count = state.asset.shape[1]
    innovation = torch.zeros((2, asset_count), dtype=torch.float64)
    innovation[1] = 0.001
    kernels.apply_price_impact(
        state,
        torch.zeros_like(state.holdings),
        torch.zeros_like(state.holdings),
        shock_indicator=torch.zeros((2, asset_count), dtype=torch.float64),
        recovery_indicator=torch.zeros(2, dtype=torch.float64),
        connectedness=torch.zeros(
            (2, asset_count, asset_count), dtype=torch.float64
        ),
        calibration=compiled["asset_return_calibration"][None].expand(
            2, -1, -1
        ).clone(),
        policy_support=torch.ones(2, dtype=torch.float64),
        demand_multiplier=torch.ones(2, dtype=torch.float64),
        public_crisis=torch.zeros(2, dtype=torch.float64),
        market_stress_weight=torch.zeros(2, dtype=torch.float64),
        stabilising_participation_rate=0.0,
        market_depth_price_impact_scale=1.0,
        innovation=innovation,
    )
    price_return = state.asset[..., schema.AssetFeature.PRICE_RETURN]
    torch.testing.assert_close(
        price_return[1] - price_return[0],
        torch.full((asset_count,), 0.001, dtype=torch.float64),
        rtol=0,
        atol=1e-12,
    )


def test_balance_sheet_matches_cpu_reference(compiled):
    cpu = import_module("07_ABM.05_build_balance_sheet")
    assets = cpu.prepare_asset_state(pd.read_csv(ROOT / "44_initial_asset_market_state.csv"))
    agents = cpu.prepare_agent_state(pd.read_csv(ROOT / "42_initial_agent_balance_sheets.csv"), assets)
    edges = cpu.prepare_bilateral_exposure_network(pd.read_csv(ROOT / "45_agent_bilateral_exposure_network.csv"), agents, rng=np.random.default_rng(2026), require_network=True)
    agents = cpu.synchronise_agent_encumbrance(agents, edges)
    conditions = pd.read_csv(ROOT / "40_abm_master_state_panel.csv")
    condition = conditions.loc[
        pd.to_datetime(conditions["Dates"]).eq(pd.Timestamp(compiled["dates"][0]))
    ].iloc[0].copy()
    condition["Dates"] = pd.Timestamp(condition["Dates"])
    agent_lookup = pd.read_csv(ROOT / "40_abm_agent_class_constraint_lookup.csv")
    asset_lookup = pd.read_csv(ROOT / "40_abm_asset_class_constraint_lookup.csv")
    agent_lookup["Dates"] = pd.to_datetime(agent_lookup["Dates"])
    asset_lookup["Dates"] = pd.to_datetime(asset_lookup["Dates"])
    agent_lookup["agent_class_key"] = agent_lookup["agent_class"].map(cpu.normalise_name)
    asset_lookup["asset_class_key"] = asset_lookup["asset_class"].map(cpu.normalise_name)
    assets = cpu.update_asset_constraints_for_tick(assets, condition, asset_class_lookup=asset_lookup, initialise=True)
    agents = cpu.initialise_agents_under_first_state(agents, assets, condition, agent_class_lookup=agent_lookup, edges=edges)
    state = state_module.CUDAState.from_compiled(compiled, device="cpu")
    kernels.recompute_balance_sheets(state)
    for feature, column in ((schema.AgentFeature.TOTAL_ASSETS, "total_assets"), (schema.AgentFeature.LIABILITIES, "liabilities"), (schema.AgentFeature.EQUITY, "equity"), (schema.AgentFeature.LEVERAGE, "leverage")):
        torch.testing.assert_close(state.agent[0, :, feature], torch.tensor(agents[column].to_numpy(), dtype=torch.float64), rtol=1e-10, atol=1e-8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_replicas_and_seeds(compiled):
    candidates = torch.full((1, len(runner.PARAMETER_NAMES)), 0.5, dtype=torch.float64)
    identical = runner.run_batch(compiled, candidates, [7, 7, 7, 7], ticks=2, stochastic=True)
    torch.testing.assert_close(identical.moments, identical.moments[0].expand_as(identical.moments), rtol=0, atol=0)
    repeated = runner.run_batch(compiled, candidates, [7], ticks=2, stochastic=True)
    torch.testing.assert_close(identical.moments[0], repeated.moments[0], rtol=0, atol=0)
    different = runner.run_batch(compiled, candidates, [8], ticks=2, stochastic=True)
    assert not torch.equal(repeated.state.asset[..., schema.AssetFeature.PRICE], different.state.asset[..., schema.AssetFeature.PRICE])
    alternatives = candidates.expand(2, -1).clone()
    alternatives[0, 4], alternatives[1, 4] = 0.0, 1.0
    candidate_result = runner.run_batch(
        compiled, alternatives, [9], ticks=10, stochastic=True,
        capture_diagnostics=True,
    )
    assert not torch.equal(candidate_result.moments[0], candidate_result.moments[1])
    assert candidate_result.aggregate_snapshots.shape == (2, 10, 4)
    assert candidate_result.diagnostic_snapshots.shape[:2] == (2, 10)
    assert {
        "funding_weighted_rate", "short_term_funding", "aggregate_cash",
        "aggregate_cash_required", "severe_distress_share",
    }.issubset(candidate_result.diagnostic_names)


def test_external_validation_sources_are_readable_and_cover_all_events():
    external_root = Path(__file__).parents[3] / "00_inputs" / "external_validation"
    inventory = external_validation.build_source_inventory(external_root)
    assert inventory.loc[
        inventory["validation_use"].eq("primary_or_supporting"), "present"
    ].all()
    observations = external_validation.load_external_observations(external_root)
    assert {item.event for item in observations} == {
        "euro_area", "repo_2019", "covid"
    }
    primary = [item for item in observations if item.primary]
    assert len(primary) == 9
    for event in external_validation.EVENTS:
        local = [item for item in primary if item.event == event["name"]]
        assert len(local) >= 2
        for item in local:
            dates = pd.to_datetime(item.frame["date"])
            assert dates.min() <= pd.Timestamp(event["crisis_start"])
            assert dates.max() >= pd.Timestamp(event["crisis_end"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_objective_v1_parameter_bounds_are_finite_and_invariant_safe(compiled):
    candidates = runner.baseline_candidate().expand(3, -1).clone()
    objective_indexes = [
        runner.PARAMETER_NAMES.index("secured_funding_withdrawal_sensitivity"),
        runner.PARAMETER_NAMES.index("target_leverage_adjustment_speed"),
        runner.PARAMETER_NAMES.index("forced_liquidation_intensity"),
        runner.PARAMETER_NAMES.index("equity_buffer_sensitivity"),
    ]
    candidates[0, objective_indexes] = 0.0
    candidates[1, objective_indexes] = runner.baseline_candidate()[objective_indexes]
    candidates[2, objective_indexes] = 1.0
    result = runner.run_batch(compiled, candidates, [42], ticks=3, stochastic=False)
    assert torch.isfinite(result.moments).all()
    assert result.failed.sum().item() == 0
    assert result.violations.sum().item() == 0
    assert not torch.equal(result.moments[0], result.moments[2])


def test_gross_rollover_volume_diagnostics_are_finite_and_nonnegative(compiled):
    # 2026-08-02: rollover_funding's return signature changed from a single
    # cursor tensor to (cursor, rolled_repo_value, rolled_interbank_value) --
    # gross per-tick rollover flow diagnostics, distinct from the existing
    # repo_stock/interbank_stock stock levels, added to give the observed
    # eonia/sofr "transaction volume" series (which are flows) a genuine
    # flow-type model counterpart instead of only a stock-based proxy.
    result = runner.run_batch(
        compiled, runner.baseline_candidate().unsqueeze(0), [42], ticks=5,
        stochastic=False, capture_diagnostics=True,
    )
    names = {n: i for i, n in enumerate(result.diagnostic_names)}
    assert "gross_repo_rollover_volume" in names
    assert "gross_interbank_rollover_volume" in names
    repo_volume = result.diagnostic_snapshots[..., names["gross_repo_rollover_volume"]]
    interbank_volume = result.diagnostic_snapshots[..., names["gross_interbank_rollover_volume"]]
    assert torch.isfinite(repo_volume).all()
    assert torch.isfinite(interbank_volume).all()
    assert bool((repo_volume >= 0).all())
    assert bool((interbank_volume >= 0).all())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_ten_tick_full_state_cpu_cuda_parity(compiled):
    reference = ROOT / "recovery_final_deterministic_v2_2007_2011" / "48_abm_system_state_history.csv"
    if not reference.exists():
        pytest.skip("Generate the isolated CPU parity reference first.")
    result = runner.run_batch(
        compiled, runner.baseline_candidate().unsqueeze(0), [42], ticks=10,
        stochastic=False, capture_full_state=True,
    )
    report = parity.compare_full_history(compiled, result.full_snapshots, reference.parent)
    core = report.loc[report["field"].ne("leverage"), "max_abs_error"]
    assert core.max() < 1e-6
    # leverage is a ratio and can amplify sub-micro equity differences for
    # agents whose equity is extremely close to zero.
    assert report.loc[report["field"].eq("leverage"), "max_abs_error"].max() < 0.02
