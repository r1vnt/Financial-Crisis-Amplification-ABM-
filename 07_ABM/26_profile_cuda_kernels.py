from __future__ import annotations

import argparse
import sys
from importlib import import_module
from pathlib import Path

import torch
import torch.profiler as profiler


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "01_data" / "funding_stress_index_inputs"
DEFAULT_COMPILED = DATA_ROOT / "cuda_compiled" / "empirical_gfc_2006-01-03_2011-12-30.pt"
DEFAULT_TARGET_MANIFEST = (
    DATA_ROOT
    / "empirical_calibration"
    / "objective_v1"
    / "empirical_target_audit_objective_v1.csv"
)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile CUDA kernels for a short ABM run.")
    parser.add_argument("--compiled", type=Path, default=DEFAULT_COMPILED)
    parser.add_argument("--target-manifest", type=Path, default=DEFAULT_TARGET_MANIFEST)
    parser.add_argument("--candidates", type=int, default=128)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--ticks", type=int, default=5)
    parser.add_argument("--row-limit", type=int, default=30)
    parser.add_argument("--invariant-frequency", type=int, default=0)
    args = parser.parse_args()

    runner = import_module("07_ABM.cuda_backend.runner")
    compiled = torch.load(args.compiled, map_location="cpu", weights_only=False)
    candidates = runner.baseline_candidate(device="cpu").repeat(args.candidates, 1)
    seeds = [1000 + i for i in range(args.seeds)]
    torch.cuda.empty_cache()
    activities = [profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(profiler.ProfilerActivity.CUDA)
    with profiler.profile(
        activities=activities,
        record_shapes=False,
        with_stack=False,
        profile_memory=False,
    ) as trace:
        runner.run_batch(
            compiled,
            candidates,
            seeds,
            ticks=args.ticks,
            stochastic=True,
            empirical_target_manifest=str(args.target_manifest),
            invariant_frequency=args.invariant_frequency,
        )
    print(trace.key_averages().table(sort_by="cuda_time_total", row_limit=args.row_limit))


if __name__ == "__main__":
    main()
