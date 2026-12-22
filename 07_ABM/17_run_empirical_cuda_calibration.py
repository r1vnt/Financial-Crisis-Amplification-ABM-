from __future__ import annotations

import argparse
import json
import pickle
import sys
from importlib import import_module
from pathlib import Path

import torch
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "01_data" / "funding_stress_index_inputs"
OUTPUT_ROOT = DATA_ROOT / "empirical_calibration" / "cuda_calibration"
IDENTIFICATION_REGISTRY = ROOT / "07_ABM" / "empirical_parameter_identification_registry.json"
IDENTIFICATION_TABLE = DATA_ROOT / "empirical_calibration" / "objective_v1" / "objective_v1_parameter_identification_table.csv"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


STAGES = {
    "objective_v1_identification_screen": {
        "status": "screen_first_no_cma",
        "parameters": "approximately_2_to_4_parameters_to_be_selected_after_sensitivity_screening",
        "target_set": [
            "secured_financing_contraction",
            "aggregate_asset_contraction",
            "equity_depletion",
            "leverage_contraction",
        ],
        "instruction": "Run 16_screen_empirical_parameters.py first. Do not launch CMA-ES until identifiable funding/deleveraging/loss-absorption parameters are exposed in CUDA and selected by screening.",
    },
    "objective_v1": {
        "status": "gated_by_identification_table",
        "dimensions": 4,
        "target_set": [
            "secured_financing_contraction",
            "aggregate_asset_contraction",
            "equity_depletion",
            "leverage_contraction",
        ],
        "candidate_parameters": [
            "secured_funding_withdrawal_sensitivity",
            "target_leverage_adjustment_speed",
            "forced_liquidation_intensity",
            "equity_buffer_sensitivity",
        ],
        "instruction": "Run CMA-ES only on parameters marked calibrated_candidate by objective_v1_parameter_identification_table.csv.",
    },
    "exploratory_all_targets": {
        "status": "active_exploratory",
        "dimensions": 13,
        "target_set": [
            "secured_financing_contraction",
            "aggregate_asset_contraction",
            "equity_depletion",
            "leverage_contraction",
        ],
        "candidate_parameters": [
            "market_depth_price_impact_scale",
            "secured_funding_withdrawal_sensitivity",
            "target_leverage_adjustment_speed",
            "forced_liquidation_intensity",
            "equity_buffer_sensitivity",
            "credit_loss_write_down_intensity",
            "deleveraging_execution_speed",
            "acute_secured_rollover_floor",
            "balance_sheet_recovery_rate",
            "policy_support_strength",
            "acute_liquidity_facility_sensitivity",
            "haircut_sensitivity",
            "recapitalisation_intensity",
        ],
        "fixed_parameters": {
            "crisis_entry_return_scale": 1.0,
            "stressed_daily_return_scale": 1.0
        },
        "dynamic_objective_gate": (
            "Each target is scored at its own seed-specific acute-window "
            "minimum. Seed-level realised leverage may temporarily rise up "
            "to the accounting-consistent crisis cap, while every crisis gap "
            "must close by at least 25 percent during the first recovery year."
        ),
        "target_accuracy_floor": (
            "CMA-ES ranks candidates clearing 30 percent accuracy on every "
            "empirical target ahead of infeasible candidates, then minimises "
            "balanced normalised RMSE."
        ),
        "final_recovery_gate": (
            "Full-history unseen-seed validation must close at least 25 "
            "percent of every crisis gap, keep the median post-score leverage "
            "peak below +125 percent and p95 below +150 percent, and end the "
            "first recovery year with median absolute leverage deviation "
            "below 35 percent and p95 below 60 percent."
        ),
        "instruction": (
            "Nine-parameter structural calibration with historical return "
            "scales fixed at 1.0 and an acute leverage-path plausibility "
            "penalty, accounting-balanced recovery rebuilding and a hard "
            "30-percent per-target accuracy floor; "
            "ten-parameter refinement follows only after an acceptable "
            "structural and recovery fit."
        ),
    },
    "exploratory_refinement": {
        "status": "active_exploratory",
        "dimensions": 10,
        "target_set": [
            "secured_financing_contraction",
            "aggregate_asset_contraction",
            "equity_depletion",
            "leverage_contraction",
        ],
        "candidate_parameters": [
            "crisis_entry_return_scale",
            "stressed_daily_return_scale",
            "market_depth_price_impact_scale",
            "secured_funding_withdrawal_sensitivity",
            "target_leverage_adjustment_speed",
            "forced_liquidation_intensity",
            "equity_buffer_sensitivity",
            "credit_loss_write_down_intensity",
            "deleveraging_execution_speed",
            "acute_secured_rollover_floor",
        ],
        "instruction": (
            "Final narrow refinement only after the nine-parameter structural "
            "stage obtains an acceptable balanced endpoint and recovery fit; "
            "the structural recovery rate remains frozen and return scales "
            "are bounded to 0.75-1.25."
        ),
    },
    "stress_to_constraint": {
        "status": "pending_cuda_parameter_exposure",
        "parameters": [
            "funding_cost_sensitivity", "haircut_sensitivity",
            "margin_sensitivity", "leverage_limit_sensitivity",
            "market_depth_sensitivity",
        ],
    },
    "prices_recovery": {
        "status": "active_bridge_only",
        "target_bridge": "Uses the current seven CUDA recovery moments for engineering smoke runs only. Do not describe as empirical estimation unless independent companion market targets pass the audit.",
        "dimensions": 8,
        "parameters": [
            "crisis_entry_return_scale", "stressed_daily_return_scale",
            "mean_reversion_scale", "recovery_multiplier_scale",
            "annual_fundamental_growth_scale", "stabilising_participation_rate",
            "capacity_recovery_rate", "reentry_sensitivity",
        ],
    },
    "behaviour_systemic": {
        "status": "pending_cuda_parameter_exposure",
        "parameters": [
            "liquidation_speed", "liquidity_buffer_behaviour",
            "rollover_sensitivity", "default_threshold",
            "loss_transmission_severity",
        ],
    },
    "joint_refinement": {
        "status": "active_bridge_only",
        "target_bridge": "Uses the current seven CUDA recovery moments for engineering smoke runs only. Full empirical joint refinement requires external funding/balance-sheet and independent companion market targets.",
        "dimensions": 8,
        "parameters": "all_currently_exposed_cuda_parameters",
    },
}


def run_stage(
    stage: str,
    compiled_path: Path,
    output_root: Path,
    *,
    generations: int,
    population: int,
    seeds: list[int],
    restart: int,
    target_manifest: Path | None,
    ticks: int | None,
    requested_replica_batch: int = 256,
    max_seconds: float | None = None,
    event_specs: list[dict] | None = None,
) -> dict:
    calibration = import_module("07_ABM.cuda_backend.calibration")
    versioning = import_module("07_ABM.cuda_backend.versioning")
    compiled = torch.load(compiled_path, map_location="cpu", weights_only=False)
    regime_stage = compiled.get("regime_stage")
    if regime_stage is not None:
        labels = list(
            compiled.get(
                "regime_labels",
                ("calm", "buildup", "crisis", "recovery"),
            )
        )
        counts = {
            label: int(torch.as_tensor(regime_stage).eq(index).sum())
            for index, label in enumerate(labels)
        }
        transitions = int(
            torch.as_tensor(regime_stage)[1:].ne(
                torch.as_tensor(regime_stage)[:-1]
            ).sum()
        )
        print(
            "Detected crisis-stage path: "
            + ", ".join(f"{label}={count:,} ticks" for label, count in counts.items())
            + f"; transitions={transitions}. Calm prices use discrete GBM; "
            "behavioural mechanisms are stage weighted.",
            flush=True,
        )
    spec = STAGES[stage]
    stage_root = output_root / stage / f"restart_{restart:02d}"
    stage_root.mkdir(parents=True, exist_ok=True)
    (stage_root / "stage_manifest.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    selected_parameter_names = None
    if stage in {"exploratory_all_targets", "exploratory_refinement"}:
        selected_parameter_names = list(spec["candidate_parameters"])
        if target_manifest is None:
            raise ValueError("exploratory_all_targets requires the audited target manifest.")
    elif stage == "objective_v1":
        if not IDENTIFICATION_TABLE.exists():
            return {
                "stage": stage,
                "status": "blocked_missing_identification_table",
                "stage_root": str(stage_root),
                "reason": "Run 22_build_objective_v1_parameter_identification_table.py after a broad screen.",
            }
        table = pd.read_csv(IDENTIFICATION_TABLE)
        selected_parameter_names = table.loc[
            table["final_status"].eq("calibrated_candidate"), "parameter"
        ].tolist()
        if len(selected_parameter_names) < 2:
            return {
                "stage": stage,
                "status": "blocked_insufficient_identified_parameters",
                "stage_root": str(stage_root),
                "identified_parameters": selected_parameter_names,
                "reason": "Objective-v1 CMA requires at least two stable independently influential parameters.",
            }
        spec = {**spec, "dimensions": len(selected_parameter_names), "status": "active"}
    if target_manifest is not None and spec["status"] == "active_bridge_only":
        return {
            "stage": stage,
            "status": "blocked_by_objective_v1_identification_rule",
            "stage_root": str(stage_root),
            "reason": "Objective v1 has four funding/balance-sheet targets; current exposed stage parameters are price/recovery bridge parameters and should remain fixed or robustness-only.",
        }
    if spec["status"] not in {"active", "active_bridge_only", "active_exploratory"}:
        return {"stage": stage, "status": spec["status"], "stage_root": str(stage_root)}
    runner = import_module("07_ABM.cuda_backend.runner")
    parameter_indices = (
        [runner.PARAMETER_NAMES.index(name) for name in selected_parameter_names]
        if selected_parameter_names is not None else None
    )
    refinement_initial = None
    if stage == "exploratory_refinement":
        structural_state = (
            output_root / "exploratory_all_targets"
            / f"restart_{restart:02d}" / "cma_state.pkl"
        )
        if not structural_state.exists():
            raise FileNotFoundError(
                "Refinement requires the completed structural checkpoint at "
                f"{structural_state}."
            )
        with structural_state.open("rb") as handle:
            structural_es, _ = pickle.load(handle)
        structural_names = STAGES["exploratory_all_targets"][
            "candidate_parameters"
        ]
        structural_best = list(structural_es.result.xbest)
        full_initial = runner.baseline_candidate().tolist()
        for name, value in zip(
            structural_names, structural_best, strict=True
        ):
            full_initial[runner.PARAMETER_NAMES.index(name)] = float(value)
        refinement_initial = [
            full_initial[index] for index in parameter_indices
        ]
        print(
            "Initialising ten-parameter refinement from structural winner: "
            f"{structural_state}",
            flush=True,
        )
    metadata = versioning.loss_version_metadata(
        objective_version=(
            f"empirical_fixed_network_{stage}_multi_event_regime_recovery_gated_floor30_pathsweep_nrmse_v8"
            if event_specs
            else f"empirical_fixed_network_{stage}_dated_targets_full_year_recovery_rebuilding_floor30_nrmse_v11"
            if target_manifest else f"empirical_fixed_network_{stage}_recovery_moment_bridge_v1"
        ),
        seed_set_id=f"{stage}_restart_{restart}_" + "_".join(map(str, seeds)),
        market_tensor_path=compiled_path,
        target_manifest_path=target_manifest or versioning.DEFAULT_TARGET_MANIFEST,
        parameter_registry_path=IDENTIFICATION_REGISTRY,
        extra={
            "stage": stage,
            "restart": restart,
            "mode": "empirical" if target_manifest else "recovery_bridge",
            "identification_registry_path": str(IDENTIFICATION_REGISTRY),
            "identification_warning": (
                "Current price/recovery CUDA parameters are bridge/robustness-only unless independent companion market targets are included."
            ),
            "selected_parameter_names": selected_parameter_names or "default_first_dimensions",
            "events": [event["name"] for event in event_specs] if event_specs else ["gfc"],
        },
    )
    result = calibration.run_cmaes(
        compiled,
        stage_root,
        dimensions=int(spec["dimensions"]),
        population=population,
        seeds=seeds,
        generations=generations,
        requested_replica_batch=requested_replica_batch,
        condition_name="historical_recovery_2007_2011",
        version_metadata=metadata,
        empirical_target_manifest=(
            None
            if event_specs
            else str(target_manifest) if target_manifest else None
        ),
        ticks=ticks,
        parameter_indices=parameter_indices,
        max_seconds=max_seconds,
        event_specs=event_specs,
        initial_normalised_candidate=refinement_initial,
    )
    return {"stage": stage, "status": "complete", **result}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run staged empirical fixed-network CUDA calibration.")
    parser.add_argument("--compiled", type=Path, default=DATA_ROOT / "cuda_compiled" / "recovery_window_2007-01-01_10t.pt")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--stage", choices=list(STAGES) + ["all"], default="prices_recovery")
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--seeds", default="101,202,303,404,505,606,707,808")
    parser.add_argument("--restart", type=int, default=1)
    parser.add_argument("--target-manifest", type=Path)
    parser.add_argument("--ticks", type=int, default=10, help="Use 0 for the full compiled window.")
    args = parser.parse_args()
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    stages = [s for s in STAGES if args.stage == "all" or args.stage == s]
    results = [
        run_stage(s, args.compiled, args.output_root, generations=args.generations,
                  population=args.population, seeds=seeds, restart=args.restart,
                  target_manifest=args.target_manifest, ticks=args.ticks or None)
        for s in stages
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
