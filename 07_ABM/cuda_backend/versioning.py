"""Version metadata for comparable calibration losses."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WINDOW_CONFIG = ROOT / "07_ABM" / "empirical_calibration_windows.json"
DEFAULT_PARAMETER_REGISTRY = ROOT / "07_ABM" / "empirical_parameter_registry.csv"
DEFAULT_TARGET_MANIFEST = (
    ROOT / "01_data" / "funding_stress_index_inputs" / "empirical_calibration"
    / "targets" / "empirical_target_audit.csv"
)


def sha256_file(path: str | Path | None) -> str:
    if path is None:
        return "not_provided"
    target = Path(path)
    if not target.exists():
        return "missing"
    digest = hashlib.sha256()
    with target.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def code_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout.strip()
    except Exception:
        return "not_git_repository"


def loss_version_metadata(
    *,
    objective_version: str,
    seed_set_id: str,
    market_tensor_path: str | Path | None = None,
    target_manifest_path: str | Path = DEFAULT_TARGET_MANIFEST,
    window_config_path: str | Path = DEFAULT_WINDOW_CONFIG,
    parameter_registry_path: str | Path = DEFAULT_PARAMETER_REGISTRY,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata = {
        "objective_version": objective_version,
        "target_manifest_hash": sha256_file(target_manifest_path),
        "window_config_hash": sha256_file(window_config_path),
        "parameter_registry_hash": sha256_file(parameter_registry_path),
        "seed_set_id": seed_set_id,
        "market_tensor_hash": sha256_file(market_tensor_path),
        "code_commit": code_commit(),
        "target_manifest_path": str(target_manifest_path),
        "window_config_path": str(window_config_path),
        "parameter_registry_path": str(parameter_registry_path),
        "market_tensor_path": str(market_tensor_path) if market_tensor_path else "not_provided",
    }
    if extra:
        metadata.update(extra)
    return metadata


def write_metadata(path: str | Path, metadata: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
