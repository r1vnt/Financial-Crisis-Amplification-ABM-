"""Post-calibration seed and historical-window validation."""

from __future__ import annotations
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from .runner import (
    CALIBRATION_MOMENT_NAMES,
    baseline_candidate,
    denormalise_parameters,
    run_chunked,
)


def cpu_targets(compiled: dict, cpu_root: str | Path) -> torch.Tensor:
    root = Path(cpu_root)
    assets = pd.read_csv(root / "47_abm_asset_state_history.csv")
    system = pd.read_csv(root / "48_abm_system_state_history.csv")
    dates = pd.to_datetime(compiled["dates"])
    assets["Dates"] = pd.to_datetime(assets["Dates"])
    system["Dates"] = pd.to_datetime(system["Dates"])
    assets = assets.loc[assets["Dates"].isin(dates)].copy()
    system = system.loc[system["Dates"].isin(dates)].sort_values("Dates")
    ordered = assets.pivot(index="Dates", columns="asset_id", values="price").reindex(
        index=dates, columns=compiled["asset_ids"]
    )
    price_path = ordered.to_numpy(dtype=float)
    initial_prices = compiled["asset"][0, :, 1].numpy()
    trough_index = price_path.argmin(axis=0)
    trough_price = price_path[trough_index, range(price_path.shape[1])]
    final_rows = assets.loc[assets["Dates"].eq(dates[-1])].set_index("asset_id").reindex(compiled["asset_ids"])
    fundamental = pd.to_numeric(final_rows["fundamental_price"]).to_numpy()
    target = trough_price + 0.5 * np.maximum(fundamental - trough_price, 0.0)
    half_lives = []
    for asset_index, trough_tick in enumerate(trough_index):
        recovered = np.flatnonzero(
            price_path[trough_tick:, asset_index] >= target[asset_index]
        )
        half_lives.append(
            int(recovered[0]) if len(recovered) else len(price_path) - trough_tick
        )
    initial_holdings = compiled["holdings"][0].sum(0).numpy()
    final_holdings = pd.to_numeric(final_rows["total_agent_holdings"]).to_numpy()
    initial_depth = compiled["asset"][0, :, 3].numpy()
    final_depth = pd.to_numeric(final_rows["Depth_j_t"]).to_numpy()
    values = [
        float(np.maximum(1.0 - price_path / initial_prices[None], 0.0).max()),
        float((trough_index + 1).mean() / len(price_path)),
        float(np.mean(half_lives) / len(price_path)),
        float(np.mean(price_path[-1] / np.maximum(trough_price, 1e-12) - 1.0)),
        float(np.mean(final_depth / np.maximum(initial_depth, 1e-12))),
        float(pd.to_numeric(system["aggregate_forced_sales"]).fillna(0.0).gt(1e-8).mean()),
        float(np.mean(final_holdings / np.maximum(initial_holdings, 1e-12))),
    ]
    if len(values) != len(CALIBRATION_MOMENT_NAMES):
        raise AssertionError("CPU recovery target vector does not match CUDA moments.")
    return torch.tensor(values, dtype=torch.float64)


def evaluate_best(
    compiled_path: str | Path, cma_state_path: str | Path, cpu_root: str | Path,
    seeds: list[int], output_path: str | Path, *, evaluation_name: str,
    version_metadata: dict | None = None,
) -> dict:
    compiled = torch.load(compiled_path, map_location="cpu", weights_only=False)
    with Path(cma_state_path).open("rb") as handle:
        es, generation = pickle.load(handle)
    best = list(es.result.xbest)
    candidate = baseline_candidate().unsqueeze(0)
    candidate[0, :len(best)] = torch.tensor(best, dtype=torch.float64)
    target = cpu_targets(compiled, cpu_root)
    result = run_chunked(
        compiled, candidate, seeds, targets=target, requested_replica_batch=256,
    )
    moments = result.moments.detach().cpu()
    losses = result.replica_loss.detach().cpu()
    physical = denormalise_parameters(candidate)[0]
    payload = {
        "evaluation": evaluation_name,
        "version_metadata": version_metadata or {},
        "cma_generation": int(generation),
        "seeds": seeds,
        "normalised_parameters": candidate[0].tolist(),
        "physical_parameters": physical.tolist(),
        "target_moments": target.detach().cpu().tolist(),
        "mean_moments": moments.mean(0).tolist(),
        "std_moments": moments.std(0, unbiased=False).tolist(),
        "mean_loss": float(losses.mean()),
        "max_loss": float(losses.max()),
        "failed_simulations": int(result.failed.sum().cpu()),
        "invariant_violations": int(result.violations.sum().cpu()),
    }
    output = Path(output_path); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame({
        "seed": seeds, "loss": losses.tolist(), "failed": result.failed.cpu().tolist(),
        "violations": result.violations.cpu().tolist(),
    }).to_csv(output.with_suffix(".csv"), index=False)
    return payload
