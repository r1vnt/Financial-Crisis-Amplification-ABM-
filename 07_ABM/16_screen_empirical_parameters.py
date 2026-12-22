from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from importlib import import_module


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "01_data" / "funding_stress_index_inputs"
OUTPUT_ROOT = DATA_ROOT / "empirical_calibration" / "sensitivity"
FIGURE_ROOT = ROOT / "02_figures" / "empirical_calibration" / "sensitivity"
OBJECTIVE_V1_IDENTIFIABLE_FAMILIES = (
    "funding_cost_sensitivity",
    "funding_withdrawal_response",
    "deleveraging_or_liquidation_speed",
    "loss_absorption_or_equity_depletion_severity",
)
OBJECTIVE_V1_ELIGIBLE_PARAMETERS = {
    "secured_funding_withdrawal_sensitivity",
    "target_leverage_adjustment_speed",
    "forced_liquidation_intensity",
    "equity_buffer_sensitivity",
}

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def latin_hypercube(samples: int, dimensions: int, seed: int = 20260720) -> np.ndarray:
    rng = np.random.default_rng(seed)
    result = np.empty((samples, dimensions), dtype=float)
    base = (np.arange(samples) + rng.random(samples)) / samples
    for dim in range(dimensions):
        result[:, dim] = rng.permutation(base)
    return result


def plot_heatmap(matrix: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    image = ax.imshow(matrix.to_numpy(dtype=float), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_yticklabels([i.replace("_", " ") for i in matrix.index], fontsize=8)
    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_xticklabels([c.replace("_", " ") for c in matrix.columns], rotation=45, ha="right", fontsize=8)
    fig.colorbar(image, ax=ax, label="Standardised rank sensitivity")
    ax.set_title("Parameter-target sensitivity screening")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def safe_corr(left: pd.Series, right: pd.Series) -> float:
    left = pd.to_numeric(left, errors="coerce")
    right = pd.to_numeric(right, errors="coerce")
    if left.std(ddof=0) == 0 or right.std(ddof=0) == 0:
        return 0.0
    value = left.corr(right)
    return float(value) if np.isfinite(value) else 0.0


def screen(
    compiled_path: Path,
    output_root: Path = OUTPUT_ROOT,
    *,
    figure_root: Path = FIGURE_ROOT,
    samples: int = 64,
    seeds: list[int] | None = None,
    target_manifest: Path | None = None,
    ticks: int | None = 10,
) -> dict[str, str]:
    runner = import_module("07_ABM.cuda_backend.runner")
    compiled = torch.load(compiled_path, map_location="cpu", weights_only=False)
    seeds = seeds or [101, 202, 303, 404]
    candidates = torch.tensor(
        latin_hypercube(samples, len(runner.PARAMETER_NAMES)),
        dtype=torch.float64,
    )
    result = runner.run_chunked(
        compiled,
        candidates,
        seeds,
        requested_replica_batch=256,
        stochastic=True,
        empirical_target_manifest=str(target_manifest) if target_manifest else None,
        ticks=ticks,
    )
    moment_names = list(result.moment_names)
    moments = result.moments.detach().cpu().reshape(samples, len(seeds), -1).mean(1).numpy()
    candidate_frame = pd.DataFrame(candidates.numpy(), columns=runner.PARAMETER_NAMES)
    moment_frame = pd.DataFrame(moments, columns=moment_names)
    sensitivity = pd.DataFrame(index=runner.PARAMETER_NAMES, columns=moment_names, dtype=float)
    for parameter in runner.PARAMETER_NAMES:
        for target in moment_names:
            sensitivity.loc[parameter, target] = safe_corr(
                candidate_frame[parameter].rank(),
                moment_frame[target].rank(),
            )
    sensitivity = sensitivity.fillna(0.0)
    importance = sensitivity.abs().max(axis=1).sort_values(ascending=False).rename("max_abs_sensitivity").reset_index()
    importance = importance.rename(columns={"index": "parameter"})
    importance["rank"] = np.arange(1, len(importance) + 1)
    importance["recommended_for_objective_v1_cma"] = False
    importance["currently_exposed_in_cuda"] = True
    importance["objective_v1_family_eligible"] = importance["parameter"].isin(OBJECTIVE_V1_ELIGIBLE_PARAMETERS)
    eligible_strong = importance["objective_v1_family_eligible"] & importance["max_abs_sensitivity"].ge(0.10)
    selected_index = importance.loc[eligible_strong].head(4).index
    if len(selected_index) >= 2:
        importance.loc[selected_index, "recommended_for_objective_v1_cma"] = True
    importance["objective_v1_identification_note"] = np.where(
        importance["objective_v1_family_eligible"],
        "Eligible objective-v1 control; final status still depends on monotonicity, seed stability and collinearity diagnostics.",
        "Bridge/literature-fixed parameter under objective v1 unless independent companion targets are added.",
    )
    importance["required_next_step"] = np.where(
        importance["objective_v1_family_eligible"],
        "Use identification table diagnostics before CMA; keep only approximately 2-4 stable independent controls.",
        "Keep fixed or profile in robustness exercises under objective v1.",
    )
    inactive = importance.loc[importance["max_abs_sensitivity"].lt(0.05)].copy()
    interactions = []
    corr = candidate_frame.corr().abs()
    for i, left in enumerate(runner.PARAMETER_NAMES):
        for right in runner.PARAMETER_NAMES[i + 1:]:
            effect_similarity = safe_corr(sensitivity.loc[left], sensitivity.loc[right])
            interactions.append({
                "parameter_a": left,
                "parameter_b": right,
                "effect_profile_correlation": effect_similarity,
                "sample_correlation": float(corr.loc[left, right]),
                "near_identical_effect": abs(effect_similarity) > 0.90,
            })
    failed = pd.DataFrame({
        "sample": np.arange(samples).repeat(len(seeds)),
        "seed": seeds * samples,
        "failed": result.failed.detach().cpu().numpy().astype(int),
        "invariant_violations": result.violations.detach().cpu().numpy().astype(int),
    })
    output_root.mkdir(parents=True, exist_ok=True)
    figure_root.mkdir(parents=True, exist_ok=True)
    paths = {
        "sensitivity_matrix": output_root / "parameter_target_sensitivity_matrix.csv",
        "importance": output_root / "parameter_importance_ranking.csv",
        "inactive": output_root / "inactive_parameter_report.csv",
        "interactions": output_root / "parameter_interaction_report.csv",
        "failed_map": output_root / "failed_simulation_map.csv",
        "heatmap": figure_root / "parameter_target_sensitivity_heatmap.png",
        "selection": output_root / "objective_v1_parameter_selection_report.csv",
        "sampled_parameters": output_root / "screen_sampled_parameters.csv",
        "simulated_moments": output_root / "screen_simulated_moments.csv",
    }
    sensitivity.to_csv(paths["sensitivity_matrix"])
    importance.to_csv(paths["importance"], index=False)
    inactive.to_csv(paths["inactive"], index=False)
    importance.to_csv(paths["selection"], index=False)
    pd.DataFrame(interactions).to_csv(paths["interactions"], index=False)
    failed.to_csv(paths["failed_map"], index=False)
    candidate_frame.to_csv(paths["sampled_parameters"], index=False)
    moment_frame.to_csv(paths["simulated_moments"], index=False)
    plot_heatmap(sensitivity, paths["heatmap"])
    (output_root / "screening_manifest.json").write_text(json.dumps({
        "mode": "empirical" if target_manifest else "recovery_bridge",
        "target_manifest": str(target_manifest) if target_manifest else "",
        "moment_names": moment_names,
        "samples": samples,
        "seeds": seeds,
        "ticks": ticks or "full_compiled_window",
        "recommended_parameter_count_rule": "Aim for 2-4 active parameters under objective v1; keep price/recovery/network parameters fixed unless independently identified.",
        "identifiable_parameter_families": OBJECTIVE_V1_IDENTIFIABLE_FAMILIES,
        "recommended_parameters": importance.loc[
            importance["recommended_for_objective_v1_cma"], "parameter"
        ].tolist(),
    }, indent=2), encoding="utf-8")
    return {key: str(path) for key, path in paths.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Screen empirical CUDA parameters with common random numbers.")
    parser.add_argument("--compiled", type=Path, default=DATA_ROOT / "cuda_compiled" / "recovery_window_2007-01-01_10t.pt")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--figure-root", type=Path, default=FIGURE_ROOT)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--seeds", default="101,202,303,404")
    parser.add_argument("--target-manifest", type=Path)
    parser.add_argument("--ticks", type=int, default=10, help="Use 0 for the full compiled window.")
    args = parser.parse_args()
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    print(json.dumps(screen(args.compiled, args.output_root, figure_root=args.figure_root, samples=args.samples, seeds=seeds, target_manifest=args.target_manifest, ticks=args.ticks or None), indent=2))


if __name__ == "__main__":
    main()
