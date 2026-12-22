from __future__ import annotations

import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "01_data" / "funding_stress_index_inputs"
DEFAULT_COMPILED = DATA_ROOT / "cuda_compiled" / "empirical_gfc_2006-01-03_2011-12-30.pt"
OUTPUT_ROOT = DATA_ROOT / "empirical_calibration" / "objective_v1" / "parity"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


OBJECTIVE_PARAMS = {
    "secured_funding_withdrawal_sensitivity": (0.25, 1.0, 3.0),
    "target_leverage_adjustment_speed": (0.25, 1.0, 3.0),
    "forced_liquidation_intensity": (0.25, 1.0, 3.0),
    "equity_buffer_sensitivity": (0.0, 0.0, 0.05),
}


def candidate_for(setting: str, runner) -> tuple[torch.Tensor, dict[str, float]]:
    candidate = runner.baseline_candidate().unsqueeze(0)
    physical = {}
    for name, values in OBJECTIVE_PARAMS.items():
        low, mid, high = values
        value = {"lower": low, "midpoint": mid, "upper": high}[setting]
        idx = runner.PARAMETER_NAMES.index(name)
        bounds = runner.PARAMETER_BOUNDS[idx]
        candidate[0, idx] = (value - bounds[0]) / (bounds[1] - bounds[0])
        physical[name] = float(value)
    return candidate, physical


def compare_setting(compiled: dict, setting: str, ticks: int, seed: int) -> pd.DataFrame:
    cpu = import_module("07_ABM.05_build_balance_sheet")
    runner = import_module("07_ABM.cuda_backend.runner")
    candidate, physical = candidate_for(setting, runner)
    dates = compiled["dates"][:ticks]
    cpu_result = cpu.build_balance_sheet_abm(
        input_root=DATA_ROOT,
        start_date=dates[0],
        max_ticks=ticks,
        random_seed=seed,
        stochastic_return_scale=0.0,
        stochastic_depth_scale=0.0,
        **physical,
    )
    system = cpu_result[2].copy()
    cuda = runner.run_batch(
        compiled, candidate, [seed], ticks=ticks,
        stochastic=False, capture_snapshots=True,
    )
    snapshots = cuda.snapshots[0].detach().cpu().numpy()
    rows = []
    mapping = {
        "default_count": (0, "default_count"),
        "aggregate_assets": (1, "aggregate_assets"),
        "aggregate_liabilities": (2, "aggregate_liabilities"),
        "aggregate_equity": (3, "aggregate_equity"),
        "aggregate_bilateral_exposure": (4, "aggregate_bilateral_exposure"),
        "aggregate_cash": (5, "aggregate_cash"),
    }
    for field, (idx, cpu_col) in mapping.items():
        if cpu_col not in system.columns:
            continue
        cpu_values = pd.to_numeric(system[cpu_col], errors="coerce").to_numpy()[:ticks]
        cuda_values = snapshots[: len(cpu_values), idx]
        max_abs = float(abs(cpu_values - cuda_values).max()) if len(cpu_values) else float("nan")
        rel = max_abs / max(1.0, float(abs(cpu_values).max()) if len(cpu_values) else 1.0)
        rows.append({
            "setting": setting,
            "field": field,
            "max_abs_error": max_abs,
            "max_relative_error": rel,
            "ticks": ticks,
            "seed": seed,
        })
    return pd.DataFrame(rows)


def run_parity(compiled_path: Path, output_root: Path = OUTPUT_ROOT, ticks: int = 3, seed: int = 42) -> dict[str, str]:
    compiled = torch.load(compiled_path, map_location="cpu", weights_only=False)
    output_root.mkdir(parents=True, exist_ok=True)
    report = pd.concat(
        [compare_setting(compiled, setting, ticks, seed) for setting in ("lower", "midpoint", "upper")],
        ignore_index=True,
    )
    report["status"] = report["max_relative_error"].le(1e-4).map({True: "pass", False: "review"})
    report_path = output_root / "objective_v1_cpu_cuda_parity_report.csv"
    manifest_path = output_root / "objective_v1_cpu_cuda_parity_manifest.json"
    report.to_csv(report_path, index=False)
    manifest = {
        "status": "pass" if report["status"].eq("pass").all() else "review_required",
        "settings": ["lower", "midpoint", "upper"],
        "ticks": ticks,
        "seed": seed,
        "note": "Aggregate CPU-CUDA parity harness for objective-v1 parameter controls; tighten tolerances after full-window screen configuration is fixed.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"report": str(report_path), "manifest": str(manifest_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Check CPU-CUDA parity for objective-v1 controls at midpoint and bounds.")
    parser.add_argument("--compiled", type=Path, default=DEFAULT_COMPILED)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--ticks", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run_parity(args.compiled, args.output_root, args.ticks, args.seed), indent=2))


if __name__ == "__main__":
    main()
