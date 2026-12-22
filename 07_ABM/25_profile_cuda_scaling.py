from __future__ import annotations

import argparse
import json
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "01_data" / "funding_stress_index_inputs"
DEFAULT_COMPILED = DATA_ROOT / "cuda_compiled" / "empirical_gfc_2006-01-03_2011-12-30.pt"
DEFAULT_TARGET_MANIFEST = (
    DATA_ROOT
    / "empirical_calibration"
    / "objective_v1"
    / "empirical_target_audit_objective_v1.csv"
)
OUTPUT_ROOT = DATA_ROOT / "empirical_calibration" / "objective_v1" / "cuda_profile"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_matrix(text: str) -> list[tuple[int, int, int]]:
    rows = []
    for item in text.split(";"):
        item = item.strip()
        if not item:
            continue
        candidates, seeds, ticks = item.split("x")
        rows.append((int(candidates), int(seeds), int(ticks)))
    return rows


def latin_candidates(runner, count: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    candidates = runner.baseline_candidate(device="cpu").repeat(count, 1)
    objective_indexes = [runner.PARAMETER_NAMES.index(name) for name in (
        "secured_funding_withdrawal_sensitivity",
        "target_leverage_adjustment_speed",
        "forced_liquidation_intensity",
        "equity_buffer_sensitivity",
    )]
    for index in objective_indexes:
        candidates[:, index] = torch.tensor(rng.random(count), dtype=torch.float64)
    return candidates


def cuda_profile_case(
    runner,
    compiled: dict,
    *,
    candidates: int,
    seeds: int,
    ticks: int,
    target_manifest: Path,
    invariant_frequency: int,
    stochastic_scale: float,
    seed_base: int,
) -> dict:
    seed_values = [seed_base + i * 101 for i in range(seeds)]
    candidate_tensor = latin_candidates(runner, candidates, seed_base + candidates * 13 + seeds)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        free_before, total_memory = torch.cuda.mem_get_info()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start_event.record()
    else:
        free_before, total_memory = 0, 0
        start_event = end_event = None
    started = time.perf_counter()
    result = runner.run_batch(
        compiled,
        candidate_tensor,
        seed_values,
        ticks=ticks,
        stochastic=True,
        stochastic_scale=stochastic_scale,
        empirical_target_manifest=str(target_manifest),
        invariant_frequency=invariant_frequency,
    )
    if torch.cuda.is_available():
        end_event.record()
        torch.cuda.synchronize()
        cuda_elapsed_seconds = float(start_event.elapsed_time(end_event) / 1000.0)
        free_after, _ = torch.cuda.mem_get_info()
        peak_allocated = torch.cuda.max_memory_allocated()
    else:
        cuda_elapsed_seconds = np.nan
        free_after = peak_allocated = 0
    wall_seconds = time.perf_counter() - started
    replicas = candidates * seeds
    activation = result.activation_diagnostics.detach().cpu().numpy()
    activation_means = {
        f"mean_{name}": float(activation[:, index].mean())
        for index, name in enumerate(result.activation_names)
    }
    return {
        "backend": "cuda",
        "candidates": candidates,
        "seeds": seeds,
        "ticks": ticks,
        "replicas": replicas,
        "invariant_frequency": invariant_frequency,
        "wall_seconds": wall_seconds,
        "cuda_event_seconds": cuda_elapsed_seconds,
        "python_overhead_seconds": wall_seconds - cuda_elapsed_seconds if np.isfinite(cuda_elapsed_seconds) else np.nan,
        "replicas_per_hour_wall": replicas / max(wall_seconds, 1e-12) * 3600.0,
        "replica_ticks_per_second_wall": replicas * ticks / max(wall_seconds, 1e-12),
        "cuda_total_memory_bytes": int(total_memory),
        "cuda_free_before_bytes": int(free_before),
        "cuda_free_after_bytes": int(free_after),
        "cuda_peak_allocated_bytes": int(peak_allocated),
        "failed_rate": float(result.failed.detach().cpu().to(torch.float64).mean()),
        "violation_mean": float(result.violations.detach().cpu().to(torch.float64).mean()),
        **activation_means,
    }


def cpu_profile_case(*, ticks: int, seed: int) -> dict:
    cpu = import_module("07_ABM.05_build_balance_sheet")
    started = time.perf_counter()
    system_history, *_ = cpu.build_balance_sheet_abm(
        input_root=DATA_ROOT,
        start_date="2006-01-03",
        max_ticks=ticks,
        random_seed=seed,
        stochastic_return_scale=0.001,
        stochastic_depth_scale=0.001,
        record_agent_frequency=max(ticks + 1, 1),
        record_detailed_events=False,
    )
    wall_seconds = time.perf_counter() - started
    return {
        "backend": "cpu",
        "candidates": 1,
        "seeds": 1,
        "ticks": ticks,
        "replicas": 1,
        "invariant_frequency": np.nan,
        "wall_seconds": wall_seconds,
        "cuda_event_seconds": np.nan,
        "python_overhead_seconds": np.nan,
        "replicas_per_hour_wall": 3600.0 / max(wall_seconds, 1e-12),
        "replica_ticks_per_second_wall": ticks / max(wall_seconds, 1e-12),
        "cuda_total_memory_bytes": 0,
        "cuda_free_before_bytes": 0,
        "cuda_free_after_bytes": 0,
        "cuda_peak_allocated_bytes": 0,
        "failed_rate": np.nan,
        "violation_mean": np.nan,
        "mean_final_cumulative_default_share": float(
            system_history["default_count"].iloc[-1] / max(system_history["active_agents"].iloc[0], 1)
        ) if {"default_count", "active_agents"}.issubset(system_history.columns) and not system_history.empty else np.nan,
    }


def run_profile(
    *,
    compiled_path: Path,
    target_manifest: Path,
    output_root: Path,
    matrix: list[tuple[int, int, int]],
    invariant_frequency: int,
    stochastic_scale: float,
    include_cpu: bool,
) -> dict[str, str]:
    runner = import_module("07_ABM.cuda_backend.runner")
    compiled = torch.load(compiled_path, map_location="cpu", weights_only=False)
    rows = []
    for candidates, seeds, ticks in matrix:
        rows.append(cuda_profile_case(
            runner,
            compiled,
            candidates=candidates,
            seeds=seeds,
            ticks=ticks,
            target_manifest=target_manifest,
            invariant_frequency=invariant_frequency,
            stochastic_scale=stochastic_scale,
            seed_base=1000 + candidates * 17 + seeds * 31 + ticks,
        ))
    if include_cpu:
        for ticks in sorted({ticks for _, _, ticks in matrix}):
            rows.append(cpu_profile_case(ticks=ticks, seed=42))
    frame = pd.DataFrame(rows)
    output_root.mkdir(parents=True, exist_ok=True)
    profile_path = output_root / "cuda_scaling_profile.csv"
    manifest_path = output_root / "cuda_scaling_profile_manifest.json"
    frame.to_csv(profile_path, index=False)
    manifest = {
        "compiled": str(compiled_path),
        "target_manifest": str(target_manifest),
        "matrix": [{"candidates": c, "seeds": s, "ticks": t} for c, s, t in matrix],
        "invariant_frequency": invariant_frequency,
        "stochastic_scale": stochastic_scale,
        "include_cpu": include_cpu,
        "outputs": {"profile": str(profile_path)},
        "notes": [
            "cuda_event_seconds measures queued CUDA work bracketed by CUDA events.",
            "wall_seconds includes Python tick-loop overhead, tensor indexing, and launch overhead.",
            "This script does not update any objective-v1 calibration gate.",
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"profile": str(profile_path), "manifest": str(manifest_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile CUDA ABM scaling without checkpoint or calibration gate updates.")
    parser.add_argument("--compiled", type=Path, default=DEFAULT_COMPILED)
    parser.add_argument("--target-manifest", type=Path, default=DEFAULT_TARGET_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument(
        "--matrix",
        default="1x1x30;1x1x300;1x32x30;1x32x300;32x1x30;32x1x300;32x8x30;32x8x300;128x8x30;128x8x300",
        help="Semicolon-separated candidates x seeds x ticks cases.",
    )
    parser.add_argument("--invariant-frequency", type=int, default=0)
    parser.add_argument("--stochastic-scale", type=float, default=0.001)
    parser.add_argument("--include-cpu", action="store_true")
    args = parser.parse_args()
    paths = run_profile(
        compiled_path=args.compiled,
        target_manifest=args.target_manifest,
        output_root=args.output_root,
        matrix=parse_matrix(args.matrix),
        invariant_frequency=args.invariant_frequency,
        stochastic_scale=args.stochastic_scale,
        include_cpu=args.include_cpu,
    )
    print(json.dumps(paths, indent=2))


if __name__ == "__main__":
    main()
