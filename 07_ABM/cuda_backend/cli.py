"""Command-line entry points for compilation, verification and calibration."""

from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
import torch

from .calibration import run_cmaes
from .compiler import compile_market_window, verify_compiled_totals
from .runner import PARAMETER_NAMES, baseline_candidate, benchmark_batches, run_batch
from .parity import compare_full_history
from .evaluate import evaluate_best
from .versioning import loss_version_metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("compile", "verify", "parity", "parity-full", "smoke", "pilot", "benchmark", "evaluate"))
    parser.add_argument("--input-root", default="01_data/funding_stress_index_inputs")
    parser.add_argument("--compiled", default="01_data/funding_stress_index_inputs/cuda_compiled/recovery_window_2007-01-01_10t.pt")
    parser.add_argument("--output", default="01_data/funding_stress_index_inputs/cuda_calibration")
    parser.add_argument("--start-date", default="2007-01-01")
    parser.add_argument("--cpu-reference", default="01_data/funding_stress_index_inputs/recovery_final_deterministic_v2_2007_2011/48_abm_system_state_history.csv")
    parser.add_argument("--cma-state", default="01_data/funding_stress_index_inputs/cuda_calibration/pilot/cma_state.pkl")
    parser.add_argument("--seed-start", type=int, default=201)
    parser.add_argument("--seed-count", type=int, default=32)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--ticks", type=int, default=10)
    parser.add_argument("--evaluation-name", default="pilot_best_evaluation")
    parser.add_argument("--objective-version", default="provisional_cpu_derived_v1")
    parser.add_argument("--seed-set-id", default="")
    args = parser.parse_args()
    if args.command == "compile":
        data = compile_market_window(
            args.input_root,
            args.compiled,
            start_date=args.start_date,
            ticks=args.ticks,
            random_seed=args.random_seed,
        )
        print(json.dumps(verify_compiled_totals(data), indent=2))
        return
    data = torch.load(args.compiled, map_location="cpu", weights_only=False)
    seed_set_id = args.seed_set_id or f"{args.command}_{args.seed_start}_{args.seed_count}"
    version = loss_version_metadata(
        objective_version=args.objective_version,
        seed_set_id=seed_set_id,
        market_tensor_path=args.compiled,
    )
    if args.command in ("verify", "parity", "parity-full"):
        candidates = baseline_candidate().unsqueeze(0)
        result = run_batch(data, candidates, [2026], ticks=args.ticks, stochastic=False, capture_snapshots=args.command == "parity", capture_full_state=args.command == "parity-full")
        if args.command == "verify":
            print({"cuda": torch.cuda.get_device_name(), "failed": result.failed.tolist(), "moments": result.moments.cpu().tolist()})
        elif args.command == "parity":
            cpu = pd.read_csv(args.cpu_reference)
            cuda = result.snapshots[0].cpu()
            rows = []
            for tick in range(len(cuda)):
                rows.append({
                    "tick": tick, "cpu_defaults": int(cpu.iloc[tick]["default_count"]), "cuda_defaults": int(cuda[tick, 0]),
                    "cpu_assets": float(cpu.iloc[tick]["aggregate_assets"]), "cuda_assets": float(cuda[tick, 1]),
                    "cpu_equity": float(cpu.iloc[tick]["aggregate_equity"]), "cuda_equity": float(cuda[tick, 3]),
                    "cpu_exposure": float(cpu.iloc[tick]["aggregate_bilateral_exposure"]), "cuda_exposure": float(cuda[tick, 4]),
                })
            print(pd.DataFrame(rows).to_string(index=False))
        else:
            report = compare_full_history(data, result.full_snapshots, Path(args.cpu_reference).parent)
            print(report.sort_values("max_abs_error", ascending=False).head(30).to_string(index=False))
            print({"maximum_error": float(report["max_abs_error"].max()), "errors_over_1e-6": int(report["max_abs_error"].gt(1e-6).sum())})
    elif args.command == "benchmark":
        print(json.dumps(benchmark_batches(data), indent=2))
    elif args.command == "evaluate":
        seeds = list(range(args.seed_start, args.seed_start + args.seed_count))
        result_path = Path(args.output) / f"{args.evaluation_name}.json"
        print(evaluate_best(args.compiled, args.cma_state, Path(args.cpu_reference).parent, seeds, result_path, evaluation_name=args.evaluation_name, version_metadata=version))
    elif args.command == "smoke":
        version["seed_set_id"] = args.seed_set_id or "smoke_11_22_33_44"
        print(run_cmaes(data, Path(args.output) / "smoke", dimensions=4, population=8, seeds=[11, 22, 33, 44], generations=3, requested_replica_batch=256, version_metadata=version))
    else:
        version["seed_set_id"] = args.seed_set_id or "pilot_101_108"
        print(run_cmaes(data, Path(args.output) / "pilot", dimensions=8, population=16, seeds=list(range(101, 109)), generations=10, requested_replica_batch=256, version_metadata=version))


if __name__ == "__main__": main()
