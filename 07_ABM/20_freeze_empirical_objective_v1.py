from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "01_data" / "funding_stress_index_inputs"
OUTPUT_ROOT = DATA_ROOT / "empirical_calibration" / "objective_v1"
DEFAULT_TARGET_AUDIT = DATA_ROOT / "empirical_calibration" / "targets" / "empirical_target_audit.csv"
DEFAULT_COMPILED = DATA_ROOT / "cuda_compiled" / "empirical_gfc_2006-01-03_2011-12-30.pt"
Z1_FUNDING_TARGETS = DATA_ROOT / "empirical_calibration" / "external_balance_sheet" / "external_balance_sheet_targets.csv"
NYFED_FUNDING_TARGETS = DATA_ROOT / "empirical_calibration" / "external_funding" / "external_funding_targets.csv"
IDENTIFICATION_REGISTRY = ROOT / "07_ABM" / "empirical_parameter_identification_registry.json"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


OBJECTIVE_V1_TARGETS = {
    "secured_financing_contraction",
    "aggregate_asset_contraction",
    "equity_depletion",
    "leverage_contraction",
}


def target_summary(target_audit: Path) -> pd.DataFrame:
    df = pd.read_csv(target_audit)
    included = df.loc[df["included_in_loss"].astype(bool)].copy()
    names = set(included["target_name"])
    if names != OBJECTIVE_V1_TARGETS:
        raise ValueError(
            "Objective v1 must contain exactly the four frozen targets. "
            f"Expected={sorted(OBJECTIVE_V1_TARGETS)}, actual={sorted(names)}"
        )
    if included["used_as_cuda_input"].astype(bool).any():
        raise ValueError("Objective v1 target set contains CUDA-supplied targets.")
    if included["derived_from_cpu_abm"].astype(bool).any() or included["derived_from_cuda_abm"].astype(bool).any():
        raise ValueError("Objective v1 target set contains ABM-derived targets.")
    if not included["external_observation"].astype(bool).all():
        raise ValueError("Objective v1 targets must be external observations.")
    return included


def write_robustness_manifest(target_audit: Path, output_root: Path) -> Path:
    base = pd.read_csv(target_audit)
    z1 = pd.read_csv(Z1_FUNDING_TARGETS)
    repo = z1.loc[z1["target_name"].eq("z1_repo_liability_contraction")]
    if repo.empty or repo["observed_value"].isna().all():
        return Path("")
    repo_row = repo.iloc[0].to_dict()
    alt = base.copy()
    nyfed_mask = alt["target_name"].eq("secured_financing_contraction")
    alt.loc[nyfed_mask, "included_in_loss"] = False
    alt.loc[nyfed_mask, "exclusion_reason"] = "substituted_by_z1_repo_liability_robustness"
    substitute = alt.loc[nyfed_mask].iloc[0].to_dict()
    for field in (
        "observed_value", "lower_bound", "upper_bound", "normalisation_scale",
        "normalisation_method", "source_file", "source_column", "data_source",
        "frequency", "calibration_window", "source_identifier",
        "source_description", "calculation", "notes",
    ):
        if field in repo_row and field in substitute:
            substitute[field] = repo_row[field]
    substitute["target_name"] = "secured_financing_contraction"
    substitute["abm_output_name"] = "secured_financing"
    substitute["included_in_loss"] = True
    substitute["requested_in_loss"] = True
    substitute["exclusion_reason"] = ""
    substitute["role"] = "Robustness substitution"
    substitute["notes"] = (
        str(substitute.get("notes", ""))
        + " Robustness target: Z.1 repo liabilities substituted for NY Fed secured financing, not added alongside it."
    ).strip()
    alt = alt.loc[~nyfed_mask].copy()
    alt = pd.concat([alt, pd.DataFrame([substitute])], ignore_index=True)
    robustness_path = output_root / "empirical_target_audit_objective_v1_z1_repo_substitution.csv"
    alt.to_csv(robustness_path, index=False)
    return robustness_path


def freeze_objective(target_audit: Path, compiled: Path, output_root: Path) -> dict[str, str]:
    versioning = __import__("07_ABM.cuda_backend.versioning", fromlist=["versioning"])
    included = target_summary(target_audit)
    output_root.mkdir(parents=True, exist_ok=True)
    frozen_target_path = output_root / "empirical_target_audit_objective_v1.csv"
    pd.read_csv(target_audit).to_csv(frozen_target_path, index=False)
    included_path = output_root / "included_targets_objective_v1.csv"
    included.to_csv(included_path, index=False)
    robustness_path = write_robustness_manifest(target_audit, output_root)
    metadata = versioning.loss_version_metadata(
        objective_version="empirical_fixed_network_objective_v1_four_external_targets",
        seed_set_id="not_run_freeze_only",
        market_tensor_path=compiled,
        target_manifest_path=frozen_target_path,
        parameter_registry_path=IDENTIFICATION_REGISTRY,
        extra={
            "included_target_count": int(len(included)),
            "included_targets": included["target_name"].tolist(),
            "identification_rule": "Use sensitivity screening to choose approximately 2-4 active parameters; do not estimate price/recovery/network parameters unless independent companion targets are added.",
            "primary_parameter_families": [
                "funding_cost_sensitivity",
                "funding_withdrawal_response",
                "deleveraging_or_liquidation_speed",
                "loss_absorption_or_equity_depletion_severity",
            ],
            "under_identification_warning": "Four empirical moments cannot support broad calibration. Parameters outside demonstrably sensitive funding/balance-sheet families should remain fixed or be profiled in robustness checks.",
            "robustness_manifest": str(robustness_path) if robustness_path else "not_available",
        },
    )
    metadata_path = output_root / "objective_v1_freeze_manifest.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {
        "frozen_target_manifest": str(frozen_target_path),
        "included_targets": str(included_path),
        "objective_manifest": str(metadata_path),
        "robustness_z1_repo_substitution_manifest": str(robustness_path) if robustness_path else "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze empirical calibration objective version 1.")
    parser.add_argument("--target-audit", type=Path, default=DEFAULT_TARGET_AUDIT)
    parser.add_argument("--compiled", type=Path, default=DEFAULT_COMPILED)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    print(json.dumps(freeze_objective(args.target_audit, args.compiled, args.output_root), indent=2))


if __name__ == "__main__":
    main()
