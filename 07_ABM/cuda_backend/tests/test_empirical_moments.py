from __future__ import annotations

from importlib import import_module

import pandas as pd
import pytest
import torch


em = import_module("07_ABM.cuda_backend.empirical_moments")


ASSETS = [
    "broad_risky_asset",
    "credit_sensitive_asset",
    "financial_sector_equity_asset",
    "liquidity_sensitive_etf_market_dislocation_asset",
    "real_estate_collateral_sensitive_asset",
    "safe_asset",
]


def synthetic_prices(batch: int = 2, ticks: int = 300) -> torch.Tensor:
    base = torch.linspace(100.0, 130.0, ticks, dtype=torch.float64)
    down_ticks = min(80, max(2, ticks // 2))
    trough = torch.cat([
        torch.linspace(100.0, 50.0, down_ticks, dtype=torch.float64),
        torch.linspace(50.0, 140.0, ticks - down_ticks, dtype=torch.float64),
    ])
    paths = []
    for scale in (1.0, 0.8, 1.2, 0.9, 1.1, 0.2):
        paths.append((base * (1 - scale * 0.01)).clone())
    paths[0] = trough
    paths[5] = torch.linspace(100.0, 110.0, ticks, dtype=torch.float64)
    price = torch.stack(paths, dim=1).unsqueeze(0).repeat(batch, 1, 1)
    if batch > 1:
        price[1] = price[1] * 1.01
    return price


def target_frame(names: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "target_name": names,
        "target_block": [
            "asset_market" if "drawdown" in name or "volatility" in name or "safe_minus" in name or "correlation" in name
            else "balance_sheet_funding"
            for name in names
        ],
        "observed_value": [0.0] * len(names),
        "normalisation_scale": [1.0] * len(names),
        "included_in_loss": [True] * len(names),
    })


def test_hand_calculated_drawdown_time_and_recovery():
    prices = synthetic_prices(batch=1, ticks=400)
    inputs = em.EmpiricalMomentInputs(prices, ASSETS)
    names = [
        "drawdown_broad_risky_asset",
        "trading_days_crisis_onset_to_trough",
        "drawdown_recovered_after_60d",
        "drawdown_recovered_after_120d",
        "drawdown_recovered_after_252d",
    ]
    _, values = em.empirical_moments(inputs, names)
    assert values[0, 0].item() == pytest.approx(-0.5)
    assert values[0, 1].item() == 80.0
    assert values[0, 2].item() > 0.0
    assert values[0, 3].item() > values[0, 2].item()
    assert values[0, 4].item() > values[0, 3].item()


def test_rolling_vol_safe_minus_risky_and_correlation():
    prices = synthetic_prices(batch=1)
    inputs = em.EmpiricalMomentInputs(
        prices,
        ASSETS,
        baseline_slice=slice(0, 50),
        crisis_slice=slice(60, 120),
    )
    names = [
        "peak_20d_realised_volatility_risky_basket",
        "safe_minus_risky_return_acute",
        "cross_asset_loss_correlation_increase",
    ]
    _, values = em.empirical_moments(inputs, names)
    assert values.shape == (1, 3)
    assert values[0, 0].item() >= 0.0
    expected = prices[0, -1, ASSETS.index("safe_asset")] / prices[0, 0, ASSETS.index("safe_asset")] - prices[0, -1, 0] / prices[0, 0, 0]
    assert values[0, 1].item() == pytest.approx(expected.item())
    assert torch.isfinite(values).all()


def test_aggregate_contractions_and_units():
    prices = synthetic_prices(batch=1)
    inputs = em.EmpiricalMomentInputs(
        prices,
        ASSETS,
        aggregate_assets=torch.tensor([[100.0, 80.0, 90.0]], dtype=torch.float64),
        aggregate_leverage=torch.tensor([[10.0, 7.0, 8.0]], dtype=torch.float64),
        short_term_funding=torch.tensor([[50.0, 40.0, 45.0]], dtype=torch.float64),
        secured_financing=torch.tensor([[30.0, 21.0, 25.0]], dtype=torch.float64),
        aggregate_equity=torch.tensor([[20.0, 12.0, 15.0]], dtype=torch.float64),
        severe_distress_share=torch.tensor([[0.1, 0.3, 0.2]], dtype=torch.float64),
    )
    names = [
        "max_aggregate_financial_sector_asset_contraction",
        "aggregate_asset_contraction",
        "max_leverage_reduction",
        "leverage_contraction",
        "max_short_term_funding_contraction",
        "short_term_funding_contraction",
        "max_repo_secured_financing_contraction",
        "secured_financing_contraction",
        "peak_equity_depletion",
        "equity_depletion",
        "cumulative_default_or_severe_distress_rate",
    ]
    _, values = em.empirical_moments(inputs, names)
    assert values.tolist()[0] == pytest.approx([-0.2, -0.2, -0.3, -0.3, -0.2, -0.2, -0.3, -0.3, 0.4, 0.4, 0.3])


def test_missing_asset_and_window_fail_fast():
    prices = synthetic_prices(batch=1, ticks=40)[:, :, :5]
    with pytest.raises(KeyError):
        em.empirical_moments(
            em.EmpiricalMomentInputs(prices, ASSETS[:5]),
            ["drawdown_safe_asset"],
        )
    with pytest.raises(ValueError):
        em.empirical_moments(
            em.EmpiricalMomentInputs(synthetic_prices(batch=1, ticks=40), ASSETS),
            ["drawdown_recovered_after_60d"],
        )


def test_batch_size_invariance():
    single = synthetic_prices(batch=1)
    repeated = single.repeat(4, 1, 1)
    names = ["drawdown_broad_risky_asset", "safe_minus_risky_return_acute"]
    _, one = em.empirical_moments(em.EmpiricalMomentInputs(single, ASSETS), names)
    _, many = em.empirical_moments(em.EmpiricalMomentInputs(repeated, ASSETS), names)
    assert torch.allclose(many, one.repeat(4, 1))


def test_named_loss_exact_match_order_invariance_and_perturbation():
    names = ["drawdown_broad_risky_asset", "safe_minus_risky_return_acute"]
    targets = target_frame(names)
    simulated = torch.zeros((2, 2), dtype=torch.float64)
    loss, diagnostics = em.named_empirical_loss(names, simulated, targets)
    assert torch.allclose(loss, torch.zeros_like(loss))
    assert diagnostics["mean_huber_loss"].sum() == 0.0

    reversed_loss, _ = em.named_empirical_loss(
        list(reversed(names)),
        simulated[:, [1, 0]],
        targets,
    )
    assert torch.allclose(reversed_loss, loss)

    perturbed = simulated.clone()
    perturbed[:, 0] = 2.0
    changed, changed_diag = em.named_empirical_loss(names, perturbed, targets)
    assert torch.all(changed > 0)
    assert changed_diag.loc[changed_diag["target_name"].eq(names[0]), "mean_huber_loss"].iloc[0] > 0
    assert changed_diag.loc[changed_diag["target_name"].eq(names[1]), "mean_huber_loss"].iloc[0] == 0


def test_block_averaging_and_penalties():
    names = [
        "drawdown_broad_risky_asset",
        "drawdown_credit_sensitive_asset",
        "drawdown_safe_asset",
        "max_leverage_reduction",
    ]
    targets = target_frame(names)
    targets.loc[targets["target_name"].eq("max_leverage_reduction"), "target_block"] = "balance_sheet_funding"
    simulated = torch.ones((1, len(names)), dtype=torch.float64)
    loss, _ = em.named_empirical_loss(
        names,
        simulated,
        targets,
        failed=torch.tensor([1]),
        violations=torch.tensor([2]),
    )
    data_only, _ = em.named_empirical_loss(names, simulated, targets)
    assert loss.item() == pytest.approx(data_only.item() + 1_020_000.0)
    assert data_only.item() < 4.0


def test_target_manifest_hash_changes_when_target_changes(tmp_path):
    versioning = import_module("07_ABM.cuda_backend.versioning")
    path = tmp_path / "targets.csv"
    target_frame(["drawdown_broad_risky_asset"]).to_csv(path, index=False)
    first = versioning.sha256_file(path)
    edited = target_frame(["drawdown_broad_risky_asset"])
    edited["observed_value"] = 1.0
    edited.to_csv(path, index=False)
    assert versioning.sha256_file(path) != first
