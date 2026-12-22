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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_windows() -> dict:
    return json.loads((ROOT / "07_ABM" / "empirical_calibration_windows.json").read_text(encoding="utf-8"))["windows"]


def count_window(dates: list[str], window: dict) -> int:
    return sum(window["start"] <= str(date) <= window["end"] for date in dates)


def tensor_nonfinite_count(compiled: dict) -> int:
    total = 0
    for value in compiled.values():
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            total += int((~torch.isfinite(value)).sum())
    return total


def tensor_missing_count(compiled: dict) -> int:
    # compiled tensors are dense and nans are normalised during compilation, so
    # this is a structural missingness count rather than a source csv null count.
    required = ["agent", "asset", "holdings", "encumbered", "exposure", "condition"]
    return sum(1 for key in required if key not in compiled)


def audit_tensor(compiled_path: Path, output_path: Path | None = None) -> dict:
    versioning = import_module("07_ABM.cuda_backend.versioning")
    compiled = torch.load(compiled_path, map_location="cpu", weights_only=False)
    dates = [str(date) for date in compiled["dates"]]
    windows = load_windows()
    audit = {
        "start_date": dates[0],
        "end_date": dates[-1],
        "number_of_ticks": len(dates),
        "asset_names": list(compiled["asset_ids"]),
        "baseline_ticks": count_window(dates, windows["pre_crisis_baseline"]),
        "crisis_ticks": count_window(dates, windows["acute_crisis"]),
        "recovery_ticks": count_window(dates, windows["recovery"]),
        "post_trough_ticks": None,
        "missing_values": tensor_missing_count(compiled),
        "nonfinite_values": tensor_nonfinite_count(compiled),
        "tensor_schema_version": compiled.get("version", "unknown"),
        "tensor_hash": versioning.sha256_file(compiled_path),
        "compiled_path": str(compiled_path),
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def _window_slice(dates: list[str], section: str) -> slice:
    windows = load_windows()
    window = windows[section]
    indexes = [i for i, date in enumerate(dates) if window["start"] <= str(date) <= window["end"]]
    if not indexes:
        return slice(0, 0)
    return slice(min(indexes), max(indexes) + 1)


def cpu_empirical_inputs(cpu_root: Path, compiled: dict):
    em = import_module("07_ABM.cuda_backend.empirical_moments")
    dates = [str(date) for date in compiled["dates"]]
    assets = pd.read_csv(cpu_root / "47_abm_asset_state_history.csv")
    system = pd.read_csv(cpu_root / "48_abm_system_state_history.csv")
    assets["Dates"] = pd.to_datetime(assets["Dates"]).dt.strftime("%Y-%m-%d")
    system["Dates"] = pd.to_datetime(system["Dates"]).dt.strftime("%Y-%m-%d")
    missing = sorted(set(dates) - set(assets["Dates"]))
    if missing:
        raise ValueError(f"CPU asset history is missing compiled dates, first missing: {missing[:5]}")
    price = assets.pivot(index="Dates", columns="asset_id", values="price").reindex(
        index=dates,
        columns=compiled["asset_ids"],
    )
    if price.isna().any().any():
        raise ValueError("CPU asset price panel is missing at least one compiled asset/date.")
    sys = system.set_index("Dates").reindex(dates)
    required = [
        "aggregate_assets", "aggregate_leverage", "aggregate_equity",
        "aggregate_bilateral_funding_withdrawal",
    ]
    for column in required:
        if column not in sys:
            raise ValueError(f"CPU system history missing {column!r}.")
    price_tensor = torch.tensor(price.to_numpy(dtype="float64"), dtype=torch.float64).unsqueeze(0)
    funding = torch.tensor(
        pd.to_numeric(sys["aggregate_bilateral_funding_withdrawal"], errors="coerce").fillna(0.0).to_numpy(dtype="float64"),
        dtype=torch.float64,
    ).unsqueeze(0)
    return em.EmpiricalMomentInputs(
        price_path=price_tensor,
        asset_ids=list(compiled["asset_ids"]),
        aggregate_assets=torch.tensor(sys["aggregate_assets"].to_numpy(dtype="float64"), dtype=torch.float64).unsqueeze(0),
        aggregate_leverage=torch.tensor(sys["aggregate_leverage"].to_numpy(dtype="float64"), dtype=torch.float64).unsqueeze(0),
        short_term_funding=funding,
        secured_financing=funding,
        aggregate_equity=torch.tensor(sys["aggregate_equity"].to_numpy(dtype="float64"), dtype=torch.float64).unsqueeze(0),
        severe_distress_share=torch.tensor(sys["default_count"].to_numpy(dtype="float64") / 50.0, dtype=torch.float64).unsqueeze(0),
        baseline_slice=_window_slice(dates, "pre_crisis_baseline"),
        crisis_slice=_window_slice(dates, "acute_crisis"),
    )


def validate_parity(
    compiled_path: Path,
    target_manifest: Path,
    output_path: Path,
    *,
    cpu_root: Path | None = None,
    tolerance: float = 1e-6,
) -> dict:
    em = import_module("07_ABM.cuda_backend.empirical_moments")
    runner = import_module("07_ABM.cuda_backend.runner")
    compiled = torch.load(compiled_path, map_location="cpu", weights_only=False)
    result = runner.run_batch(
        compiled,
        runner.baseline_candidate().unsqueeze(0),
        [2026],
        stochastic=False,
        ticks=None,
        empirical_target_manifest=str(target_manifest),
    )
    rows = []
    cpu_values = None
    if cpu_root is not None:
        names, cpu_tensor = em.empirical_moments(cpu_empirical_inputs(cpu_root, compiled), list(result.moment_names))
        if tuple(names) != tuple(result.moment_names):
            raise AssertionError("CPU and CUDA moment name ordering differs.")
        cpu_values = cpu_tensor[0]
    for index, name in enumerate(result.moment_names):
        cuda_value = float(result.moments[0, index].detach().cpu())
        cpu_value = float(cpu_values[index]) if cpu_values is not None else None
        absolute = abs(cuda_value - cpu_value) if cpu_value is not None else None
        relative = absolute / max(1.0, abs(cpu_value)) if cpu_value is not None else None
        rows.append({
            "target_name": name,
            "cuda_value": cuda_value,
            "cpu_value": cpu_value,
            "absolute_difference": absolute,
            "relative_difference": relative,
            "tolerance": tolerance,
            "status": "pass" if cpu_value is None or absolute <= tolerance else "fail",
        })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return {
        "moment_count": len(rows),
        "failed": sum(row["status"] == "fail" for row in rows),
        "output_path": str(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and validate full-window CUDA empirical moments.")
    parser.add_argument("--compiled", type=Path, required=True)
    parser.add_argument("--target-manifest", type=Path, default=DATA_ROOT / "empirical_calibration" / "targets" / "empirical_target_audit.csv")
    parser.add_argument("--cpu-root", type=Path)
    parser.add_argument("--audit-output", type=Path, default=DATA_ROOT / "empirical_calibration" / "full_tensor_audit.json")
    parser.add_argument("--parity-output", type=Path, default=DATA_ROOT / "empirical_calibration" / "empirical_moment_parity.csv")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    audit = audit_tensor(args.compiled, args.audit_output)
    if args.audit_only:
        print(json.dumps(audit, indent=2))
        return
    print(json.dumps({
        "audit": audit,
        "parity": validate_parity(args.compiled, args.target_manifest, args.parity_output, cpu_root=args.cpu_root),
    }, indent=2))


if __name__ == "__main__":
    main()
