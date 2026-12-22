from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "01_data" / "funding_stress_index_inputs"
OUTPUT_ROOT = DATA_ROOT / "empirical_calibration" / "provisional_cpu_derived"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def best_candidate(log_path: Path) -> dict:
    if not log_path.exists():
        return {"status": "missing", "path": str(log_path)}
    candidates = pd.read_csv(log_path)
    ok = candidates.loc[candidates["status"].eq("ok")].copy()
    if ok.empty:
        return {"status": "no_ok_candidates", "path": str(log_path)}
    grouped = ok.groupby(["generation", "candidate"], as_index=False)["loss"].mean()
    winner = grouped.sort_values("loss").iloc[0]
    rows = ok.loc[
        ok["generation"].eq(winner["generation"])
        & ok["candidate"].eq(winner["candidate"])
    ]
    first = rows.iloc[0]
    normalised = {
        column.removeprefix("normalised_"): float(first[column])
        for column in rows.columns
        if column.startswith("normalised_")
    }
    physical = {
        column.removeprefix("physical_"): float(first[column])
        for column in rows.columns
        if column.startswith("physical_")
    }
    return {
        "status": "ok",
        "source": str(log_path),
        "generation": int(winner["generation"]),
        "candidate": int(winner["candidate"]),
        "mean_seed_loss": float(winner["loss"]),
        "normalised_parameters": normalised,
        "physical_parameters": physical,
        "seed_losses": rows[["seed", "loss", "status"]].to_dict("records"),
    }


def tensor_schema() -> dict:
    schema = importlib.import_module("07_ABM.cuda_backend.schema")
    return {
        "agent_features": {item.name: int(item.value) for item in schema.AgentFeature},
        "asset_features": {item.name: int(item.value) for item in schema.AssetFeature},
        "exposure_features": {item.name: int(item.value) for item in schema.ExposureFeature},
        "constraint_features": {item.name: int(item.value) for item in schema.ConstraintFeature},
        "agent_source_columns": {
            item.name: column for item, column in schema.AGENT_SOURCE_COLUMNS.items()
        },
        "asset_source_columns": {
            item.name: column for item, column in schema.ASSET_SOURCE_COLUMNS.items()
        },
        "exposure_source_columns": {
            item.name: column for item, column in schema.EXPOSURE_SOURCE_COLUMNS.items()
        },
        "constraint_columns": list(schema.CONSTRAINT_COLUMNS),
    }


def calibration_settings() -> dict:
    runner = importlib.import_module("07_ABM.cuda_backend.runner")
    calibration = importlib.import_module("07_ABM.cuda_backend.calibration")
    bounds = runner.PARAMETER_BOUNDS.detach().cpu().tolist()
    return {
        "label": "provisional_cpu_derived",
        "parameter_names": list(runner.PARAMETER_NAMES),
        "parameter_bounds": {
            name: {"lower": float(bound[0]), "upper": float(bound[1])}
            for name, bound in zip(runner.PARAMETER_NAMES, bounds)
        },
        "baseline_physical_parameters": {
            name: float(value)
            for name, value in zip(
                runner.PARAMETER_NAMES,
                runner.BASELINE_PHYSICAL_PARAMETERS.detach().cpu().tolist(),
            )
        },
        "calibration_moment_names": list(runner.CALIBRATION_MOMENT_NAMES),
        "default_targets": calibration.DEFAULT_TARGETS,
        "smoke": {
            "dimensions": 4,
            "population": 8,
            "seeds": [101, 202, 303, 404],
            "generations": 3,
        },
        "pilot": {
            "dimensions": 8,
            "population": 16,
            "seeds": [101, 202, 303, 404, 505, 606, 707, 808],
            "generations": 10,
            "benchmarked_batch_size": 256,
        },
        "reevaluation_additional_seeds": list(range(201, 233)),
        "validation_untouched_seeds": list(range(1001, 1065)),
        "validation_unseen_2001_03_02_seeds": list(range(2001, 2065)),
    }


def cuda_environment() -> dict:
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "precision": "float64",
    }
    if torch.cuda.is_available():
        info.update({
            "gpu_count": torch.cuda.device_count(),
            "gpu_name": torch.cuda.get_device_name(0),
            "device_capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
        })
        props = torch.cuda.get_device_properties(0)
        info["total_vram_mib"] = int(props.total_memory / 1024 / 1024)
    return info


def freeze(output_root: Path = OUTPUT_ROOT) -> dict:
    output_root.mkdir(parents=True, exist_ok=True)
    pt_rows = []
    for path in sorted((DATA_ROOT / "cuda_compiled").glob("*.pt")):
        pt_rows.append({
            "path": str(path.relative_to(ROOT)),
            "bytes": path.stat().st_size,
            "modified_utc": datetime.fromtimestamp(
                path.stat().st_mtime, timezone.utc
            ).isoformat(),
            "sha256": sha256_file(path),
        })
    with (output_root / "compiled_tensor_hashes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "bytes", "modified_utc", "sha256"])
        writer.writeheader()
        writer.writerows(pt_rows)

    manifest = {
        "label": "provisional_cpu_derived",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "cpu_reference_model": "07_ABM/05_build_balance_sheet.py",
        "do_not_change_while_constructing_empirical_targets": [
            "accounting_equations",
            "event_order",
            "CUDA_kernels",
        ],
        "environment": cuda_environment(),
        "calibration": calibration_settings(),
        "tensor_schema": tensor_schema(),
        "compiled_tensor_hashes": pt_rows,
        "best_candidate": best_candidate(
            DATA_ROOT / "cuda_recovery_calibration" / "pilot" / "candidates.csv"
        ),
        "evaluation_files": {
            "benchmark": str(DATA_ROOT / "cuda_recovery_calibration" / "batch_benchmark.json"),
            "reevaluation": str(DATA_ROOT / "cuda_recovery_calibration" / "reevaluation_additional_seeds.json"),
            "untouched_seed_validation": str(DATA_ROOT / "cuda_recovery_calibration" / "validation_untouched_seeds.json"),
            "secondary_unseen_window": str(DATA_ROOT / "cuda_recovery_calibration" / "validation_unseen_2001_03_02.json"),
        },
    }
    (output_root / "provisional_baseline_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    candidate = manifest["best_candidate"]
    if candidate.get("status") == "ok":
        pd.DataFrame([
            {"parameter": name, "normalised_value": value, "physical_value": candidate["physical_parameters"][name]}
            for name, value in candidate["normalised_parameters"].items()
        ]).to_csv(output_root / "current_best_candidate.csv", index=False)
    pd.DataFrame([
        {"condition": condition, "moment": moment, "target_value": value, "label": "provisional_cpu_derived"}
        for condition, values in manifest["calibration"]["default_targets"].items()
        for moment, value in zip(manifest["calibration"]["calibration_moment_names"], values)
    ]).to_csv(output_root / "provisional_target_vector.csv", index=False)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze the provisional CUDA calibration baseline.")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    manifest = freeze(args.output_root)
    print(json.dumps({
        "label": manifest["label"],
        "output_root": str(args.output_root),
        "hashed_pt_files": len(manifest["compiled_tensor_hashes"]),
        "best_candidate_status": manifest["best_candidate"]["status"],
    }, indent=2))


if __name__ == "__main__":
    main()
