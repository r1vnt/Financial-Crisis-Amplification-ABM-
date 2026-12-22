"""Canonical entry point for the KCL dissertation pipeline and CUDA workflows."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from importlib import import_module
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "01_data"
FIGURE_ROOT = PROJECT_ROOT / "02_figures"
MODEL_DATA_ROOT = DATA_ROOT / "funding_stress_index_inputs"
INPUT_ROOT = PROJECT_ROOT / "00_inputs"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def comma_separated_ints(value: str) -> list[int]:
    values = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("at least one integer is required")
    return values


def require_cuda() -> dict[str, object]:
    try:
        import torch
    except ImportError as error:
        raise RuntimeError(
            "PyTorch is unavailable. Use the project's CUDA virtual environment."
        ) from error
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access an NVIDIA CUDA device.")

    index = torch.cuda.current_device()
    torch.cuda.set_device(index)
    properties = torch.cuda.get_device_properties(index)
    details = {
        "device": f"cuda:{index}",
        "name": properties.name,
        "memory_gib": round(properties.total_memory / 1024**3, 2),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
    }
    print("Using current GPU:")
    print(json.dumps(details, indent=2))
    return details


def run_pipeline() -> None:
    module = import_module("00_Main.main")
    module.run_pipeline()


def rebuild_constraints() -> None:
    module = import_module("06_Stress_To_Constraint_Mapping.01_build_stress_to_constraints")
    module.build_stress_to_constraints(input_root=MODEL_DATA_ROOT)


def clean_generated_outputs(args: argparse.Namespace) -> None:
    
    if not args.yes:
        raise RuntimeError("Refusing to clean without the explicit --yes flag.")
    raw_input_root = INPUT_ROOT / "raw_data"
    if not raw_input_root.exists() or not any(raw_input_root.glob("*.xlsx")):
        raise RuntimeError(
            "Permanent source workbooks are missing from 00_inputs/raw_data; "
            "cleaning would make the pipeline unrecoverable."
        )
    expected = {
        DATA_ROOT.resolve(): PROJECT_ROOT.resolve(),
        FIGURE_ROOT.resolve(): PROJECT_ROOT.resolve(),
    }
    for target, project in expected.items():
        if target.parent != project:
            raise RuntimeError(f"Unsafe generated-output path: {target}")
        target.mkdir(parents=True, exist_ok=True)
        for child in target.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
        target.mkdir(parents=True, exist_ok=True)
    print(
        json.dumps(
            {
                "status": "clean",
                "preserved_inputs": str(raw_input_root),
                "emptied": [str(DATA_ROOT), str(FIGURE_ROOT)],
            },
            indent=2,
        )
    )


def build_figures(args: argparse.Namespace) -> None:
    """Regenerate figure groups from their existing data through root main.py."""

    scope = args.scope
    if scope == "all":
        # the numbered dissertation figures are produced alongside their data
        # stages, so the full pipeline is the authoritative all-figure route.
        run_pipeline()
        return
    if scope == "constraints":
        rebuild_constraints()
        return
    if scope == "abm":
        module = import_module("07_ABM.06_plot_abm_outputs")
        module.plot_abm_outputs(
            input_root=MODEL_DATA_ROOT,
            smoothing_window=args.smoothing_window,
            scenario_name=args.scenario_name,
            scenario_type=args.scenario_type,
            run_id=args.run_id,
        )
        return
    if scope == "experiments":
        module = import_module("07_ABM.08_results")
        module.plot_abm_experiment_results(
            input_root=MODEL_DATA_ROOT,
            batch_id=args.batch_id,
            baseline_name=args.baseline_name,
            minimum_metric_coverage=args.minimum_metric_coverage,
        )
        return
    if scope == "calibration":
        module = import_module("07_ABM.13_plot_calibration_evidence")
        result = module.build_figures(
            FIGURE_ROOT / "empirical_calibration"
        )
        print(json.dumps(result, indent=2))
        return
    if scope == "recovery":
        module = import_module("07_ABM.09_analyse_recovery")
        result = module.analyse_recovery(
            input_root=MODEL_DATA_ROOT,
            diagnostics_root=MODEL_DATA_ROOT / "recovery_diagnostics",
            figure_root=FIGURE_ROOT / "recovery_diagnostics",
        )
        print(result)
        return
    raise ValueError(f"Unsupported figure scope: {scope}")


def ensure_cuda_calibration_inputs(args: argparse.Namespace) -> None:
    """Compile the GFC tensor and recreate the four-target manifest if absent."""

    import pandas as pd

    required_compiled_keys = {
        "channel_lending_capacity",
        "initial_collateral_quantity",
        "agent_liquidity_hoarding_pressure",
        "asset_forced_sale_pressure",
        "repo_haircut_binding_v1",
        "channel_capacity_mapping_v2",
        "credit_loss_reserve_schema_v1",
        "crisis_gate_schema_v1",
        "regime_stage",
        "regime_confidence",
        "regime_age",
        "regime_schema_v1",
        "calm_brownian_schema_v1",
        "time_step_days",
    }
    compiled_is_stale = False
    if args.compiled.exists():
        import torch
        try:
            compiled_schema = torch.load(
                args.compiled, map_location="cpu", weights_only=False
            )
            compiled_is_stale = not required_compiled_keys.issubset(compiled_schema)
            del compiled_schema
        except Exception:
            compiled_is_stale = True

    if not args.compiled.exists() or compiled_is_stale:
        required = [
            MODEL_DATA_ROOT / filename
            for filename in (
                "40_abm_master_state_panel.csv",
                "40_abm_agent_class_constraint_lookup.csv",
                "40_abm_asset_class_constraint_lookup.csv",
                "40_abm_connectedness_matrix_lookup.csv",
                "42_initial_agent_balance_sheets.csv",
                "44_initial_asset_market_state.csv",
                "45_agent_bilateral_exposure_network.csv",
                "45_agent_bilateral_exposure_validation.csv",
            )
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "CUDA compilation requires the completed ABM initialisation "
                f"stages. Missing: {missing}"
            )
        conditions = pd.read_csv(
            MODEL_DATA_ROOT / "40_abm_master_state_panel.csv",
            usecols=["Dates"],
        )
        dates = pd.to_datetime(conditions["Dates"], errors="coerce")
        ticks = int(
            dates.between(
                pd.Timestamp("2006-01-03"), pd.Timestamp("2011-12-30")
            ).sum()
        )
        if ticks < 2:
            raise RuntimeError("The empirical GFC compilation window is empty.")
        reason = "stale" if compiled_is_stale else "missing"
        print(
            f"Compiling {reason} CUDA GFC tensor ({ticks} ticks): {args.compiled}",
            flush=True,
        )
        compiler = import_module("07_ABM.cuda_backend.compiler")
        compiler.compile_market_window(
            MODEL_DATA_ROOT,
            args.compiled,
            start_date="2006-01-03",
            ticks=ticks,
            random_seed=2026,
        )

    if args.target_manifest is not None:
        if not args.target_manifest.exists():
            print(
                f"Creating missing four-target manifest: "
                f"{args.target_manifest}"
            )
            args.target_manifest.parent.mkdir(parents=True, exist_ok=True)
            target_frame = pd.DataFrame([
                {
                    "target_name": "secured_financing_contraction",
                    "target_block": "balance_sheet_funding",
                    "observed_value": -0.2530556,
                    "normalisation_scale": 0.05,
                    "lower_bound": -0.3530556,
                    "upper_bound": -0.1530556,
                    "included_in_loss": True,
                },
                {
                    "target_name": "aggregate_asset_contraction",
                    "target_block": "balance_sheet_funding",
                    "observed_value": -0.2525781,
                    "normalisation_scale": 0.05,
                    "lower_bound": -0.3525781,
                    "upper_bound": -0.1525781,
                    "included_in_loss": True,
                },
                {
                    "target_name": "equity_depletion",
                    "target_block": "systemic_damage",
                    "observed_value": 0.6206065,
                    "normalisation_scale": 0.10,
                    "lower_bound": 0.4206065,
                    "upper_bound": 0.8206065,
                    "included_in_loss": True,
                },
                {
                    "target_name": "leverage_contraction",
                    "target_block": "balance_sheet_funding",
                    "observed_value": -0.0499686,
                    "normalisation_scale": 0.02,
                    "lower_bound": -0.0899686,
                    "upper_bound": -0.0099686,
                    "included_in_loss": True,
                },
            ])
        else:
            target_frame = pd.read_csv(args.target_manifest)

        # these targets are extrema observed inside the dated acute window.
        # they are not four values observed simultaneously at its final date.
        # persist that distinction so every downstream table and figure can
        # report the actual seed-specific tick at which each target is scored.
        scoring_metadata = {
            "scoring_statistic": (
                "pre_crisis_mean_to_acute_window_minimum"
            ),
            "baseline_window_start": "2006-01-03",
            "baseline_window_end": "2006-12-29",
            "scoring_window_start": "2008-09-15",
            "scoring_window_end": "2009-03-09",
            "observation_role": (
                "acute_window_extreme_not_simultaneous_endpoint"
            ),
            "scoring_date_rule": (
                "seed_specific_simulated_minimum_date_reported_per_target"
            ),
            "fixed_empirical_date_available": False,
        }
        manifest_changed = not args.target_manifest.exists()
        for column, value in scoring_metadata.items():
            if (
                column not in target_frame
                or not target_frame[column].astype(str).eq(value).all()
            ):
                target_frame[column] = value
                manifest_changed = True
        if manifest_changed:
            target_frame.to_csv(args.target_manifest, index=False)
            print(
                "Target manifest records acute-window minimum scoring from "
                "2008-09-15 through 2009-03-09; targets may have different "
                "scored ticks.",
                flush=True,
            )


def prepare_joint_crisis_events(
    args: argparse.Namespace, *, include_covid_holdout: bool = False
) -> list[dict]:
    """Compile crisis windows and build transparent comparison manifests."""

    import pandas as pd
    import torch

    definitions = [
        {
            "name": "gfc",
            "label": "Global Financial Crisis",
            "baseline_start": "2006-01-03",
            "baseline_end": "2006-12-29",
            "crisis_start": "2008-09-15",
            "crisis_end": "2009-03-09",
            "compiled_path": args.compiled,
        },
        {
            "name": "euro_area",
            "label": "Euro-area funding stress",
            "baseline_start": "2010-01-04",
            "baseline_end": "2010-12-31",
            "crisis_start": "2011-07-01",
            "crisis_end": "2012-07-26",
            "compiled_path": MODEL_DATA_ROOT / "cuda_compiled"
            / "empirical_euro_area_2010-01-04_2012-07-26.pt",
        },
        {
            "name": "repo_2019",
            "label": "September 2019 repo disruption",
            "baseline_start": "2019-06-03",
            "baseline_end": "2019-09-13",
            "crisis_start": "2019-09-16",
            "crisis_end": "2019-10-11",
            "compiled_path": MODEL_DATA_ROOT / "cuda_compiled"
            / "empirical_repo_2019-06-03_2019-10-11.pt",
        },
    ]
    if include_covid_holdout:
        definitions.append({
            "name": "covid_holdout",
            "label": "COVID funding-stress holdout",
            "baseline_start": "2019-10-14",
            "baseline_end": "2020-02-21",
            "crisis_start": "2020-02-24",
            "crisis_end": "2020-04-30",
            "compiled_path": MODEL_DATA_ROOT / "cuda_compiled"
            / "empirical_covid_holdout_2019-10-14_2020-04-30.pt",
        })
    compiler = import_module("07_ABM.cuda_backend.compiler")
    required_schema = {
        "channel_lending_capacity", "agent_liquidity_hoarding_pressure",
        "asset_forced_sale_pressure", "repo_haircut_binding_v1",
        "channel_capacity_mapping_v2",
        "credit_loss_reserve_schema_v1",
        "regime_stage", "regime_confidence", "regime_age",
        "regime_schema_v1", "calm_brownian_schema_v1",
        "time_step_days",
    }
    master = pd.read_csv(MODEL_DATA_ROOT / "40_abm_master_state_panel.csv")
    master["Dates"] = pd.to_datetime(master["Dates"], errors="coerce")
    base_targets = pd.read_csv(args.target_manifest)
    base_targets = base_targets.loc[
        base_targets["included_in_loss"].astype(str).str.lower().isin(
            {"true", "1", "yes"}
        )
    ].copy()

    def severity(frame: pd.DataFrame) -> dict[str, float]:
        return {
            "secured_financing_contraction": max(
                1.0 - pd.to_numeric(
                    frame["mean_channel_lending_capacity_multiplier"],
                    errors="coerce",
                ).min(), 1e-6
            ),
            "aggregate_asset_contraction": max(
                pd.to_numeric(
                    frame["forced_sale_pressure_score"], errors="coerce"
                ).max(), 1e-6
            ),
            "equity_depletion": max(
                pd.to_numeric(
                    frame["constraint_intensity"], errors="coerce"
                ).max(), 1e-6
            ),
            "leverage_contraction": max(
                1.0 - pd.to_numeric(
                    frame["target_leverage_limit_multiplier"], errors="coerce"
                ).min(), 1e-6
            ),
        }

    gfc = definitions[0]
    gfc_frame = master.loc[master["Dates"].between(
        pd.Timestamp(gfc["crisis_start"]), pd.Timestamp(gfc["crisis_end"])
    )]
    gfc_severity = severity(gfc_frame)
    events = []
    target_root = (
        MODEL_DATA_ROOT / "empirical_calibration" / "multi_event_targets"
    )
    target_root.mkdir(parents=True, exist_ok=True)
    for definition in definitions:
        path = definition["compiled_path"]
        stale = not path.exists()
        if path.exists():
            try:
                schema = torch.load(path, map_location="cpu", weights_only=False)
                stale = not required_schema.issubset(schema)
                if definition["name"] != "gfc":
                    stale = stale or bool(
                        schema.get("initialise_first_state", True)
                    )
                del schema
            except Exception:
                stale = True
        window = master.loc[master["Dates"].between(
            pd.Timestamp(definition["baseline_start"]),
            pd.Timestamp(definition["crisis_end"]),
        )]
        if window.empty:
            raise RuntimeError(
                f"No empirical rows for {definition['label']}."
            )
        if stale:
            print(
                f"Compiling {definition['label']} CUDA tensor "
                f"({len(window):,} ticks): {path}",
                flush=True,
            )
            compiler.compile_market_window(
                MODEL_DATA_ROOT, path,
                start_date=definition["baseline_start"],
                ticks=len(window), random_seed=2026,
                initialise_first_state=definition["name"] == "gfc",
            )
        compiled = torch.load(path, map_location="cpu", weights_only=False)
        dates = pd.to_datetime(compiled["dates"])
        baseline_positions = [
            index for index, date in enumerate(dates)
            if pd.Timestamp(definition["baseline_start"]) <= date
            <= pd.Timestamp(definition["baseline_end"])
        ]
        crisis_positions = [
            index for index, date in enumerate(dates)
            if pd.Timestamp(definition["crisis_start"]) <= date
            <= pd.Timestamp(definition["crisis_end"])
        ]
        if not baseline_positions or not crisis_positions:
            raise RuntimeError(
                f"Incomplete baseline/crisis ticks for {definition['label']}."
            )
        manifest = args.target_manifest
        if definition["name"] != "gfc":
            event_frame = master.loc[master["Dates"].between(
                pd.Timestamp(definition["crisis_start"]),
                pd.Timestamp(definition["crisis_end"]),
            )]
            event_severity = severity(event_frame)
            rows = base_targets.copy()
            ratios = {
                name: min(max(event_severity[name] / gfc_severity[name], 0.15), 1.25)
                for name in gfc_severity
            }
            for row_index, row in rows.iterrows():
                ratio = ratios[row["target_name"]]
                rows.at[row_index, "observed_value"] = (
                    float(row["observed_value"]) * ratio
                )
                rows.at[row_index, "normalisation_scale"] = (
                    float(row["normalisation_scale"]) * max(ratio, 0.35)
                )
            rows["event_name"] = definition["name"]
            rows["target_status"] = (
                "holdout_severity_comparator_not_used_for_estimation"
                if definition["name"] == "covid_holdout"
                else "empirical_severity_scaled_proxy"
            )
            rows["target_source"] = (
                "lagged event-specific funding/leverage/liquidity constraint series"
            )
            rows["provisional_proxy"] = True
            manifest = target_root / f"{definition['name']}_targets.csv"
            rows.to_csv(manifest, index=False)
        events.append({
            **definition,
            "compiled": compiled,
            "target_manifest": str(manifest),
            "baseline_slice": slice(
                baseline_positions[0], baseline_positions[-1] + 1
            ),
            "crisis_slice": slice(
                crisis_positions[0], crisis_positions[-1] + 1
            ),
        })
    pd.DataFrame([
        {
            key: value for key, value in event.items()
            if key not in {"compiled", "baseline_slice", "crisis_slice"}
        }
        | {
            "baseline_tick_start": event["baseline_slice"].start,
            "baseline_tick_stop": event["baseline_slice"].stop,
            "crisis_tick_start": event["crisis_slice"].start,
            "crisis_tick_stop": event["crisis_slice"].stop,
        }
        for event in events
    ]).to_csv(target_root / "multi_event_manifest.csv", index=False)
    return events


def run_cross_event_robustness(
    args: argparse.Namespace,
    calibration_result: dict,
    *,
    data_root: Path,
    figure_root: Path,
) -> dict:
    """Evaluate frozen GFC estimates on later crises without re-estimation."""

    import numpy as np
    import pandas as pd
    import torch
    import matplotlib.pyplot as plt

    runner = import_module("07_ABM.cuda_backend.runner")
    events = prepare_joint_crisis_events(args, include_covid_holdout=True)
    evaluation_events = [
        event for event in events if event["name"] != "gfc"
    ]
    candidate = runner.baseline_candidate().unsqueeze(0)
    parameter_indices = calibration_result["parameter_indices"]
    candidate[0, parameter_indices] = torch.tensor(
        calibration_result["best_normalised"], dtype=torch.float64
    )
    output = data_root / "cross_event_evaluation"
    output.mkdir(parents=True, exist_ok=True)
    figure_root.mkdir(parents=True, exist_ok=True)
    seed_rows = []
    summaries = []
    regime_rows = []
    target_names = [
        "secured_financing_contraction",
        "aggregate_asset_contraction",
        "equity_depletion",
        "leverage_contraction",
    ]
    for event_index, event in enumerate(evaluation_events, start=1):
        event_stage = torch.as_tensor(
            event["compiled"].get(
                "regime_stage",
                torch.where(
                    torch.as_tensor(
                        event["compiled"].get(
                            "crisis_indicator",
                            torch.zeros(len(event["compiled"]["condition"])),
                        )
                    ).bool(),
                    runner.REGIME_CRISIS,
                    runner.REGIME_CALM,
                ),
            ),
            dtype=torch.int64,
        )
        event_confidence = torch.as_tensor(
            event["compiled"].get(
                "regime_confidence",
                event["compiled"]["condition"][:, 6],
            ),
            dtype=torch.float64,
        )
        event_age = torch.as_tensor(
            event["compiled"].get(
                "regime_age", torch.zeros(len(event_stage))
            ),
            dtype=torch.int64,
        )
        event_weight = runner.regime_mechanism_weight(
            event_stage, event_confidence, event_age
        )
        event_labels = list(
            event["compiled"].get("regime_labels", runner.REGIME_NAMES)
        )
        for tick, stage_code in enumerate(event_stage.tolist()):
            regime_rows.append({
                "event": event["name"],
                "event_label": event["label"],
                "tick": tick,
                "date": event["compiled"]["dates"][tick],
                "regime_code": stage_code,
                "regime": event_labels[stage_code],
                "confidence": float(event_confidence[tick]),
                "mechanism_weight": float(event_weight[tick]),
            })
        print(
            f"\nFROZEN-PARAMETER EVALUATION {event_index}/"
            f"{len(evaluation_events)}: {event['label']}",
            flush=True,
        )
        result = runner.run_chunked(
            event["compiled"],
            candidate,
            args.validation_seeds,
            requested_replica_batch=args.replica_batch,
            empirical_target_manifest=event["target_manifest"],
            ticks=event["crisis_slice"].stop,
            baseline_slice=event["baseline_slice"],
            crisis_slice=event["crisis_slice"],
            progress_interval_ticks=20,
            progress_label=f"Frozen GFC estimate; event={event['name']}",
            early_stop_catastrophic_rmse=None,
        )
        values = result.moments.detach().cpu().numpy()
        for seed_index, seed in enumerate(args.validation_seeds):
            for target_index, target_name in enumerate(target_names):
                seed_rows.append({
                    "event": event["name"],
                    "event_label": event["label"],
                    "role": (
                        "untouched_holdout"
                        if event["name"] == "covid_holdout"
                        else "cross_event_robustness"
                    ),
                    "seed": seed,
                    "target": target_name,
                    "simulated_value": float(values[seed_index, target_index]),
                })
        for target_index, target_name in enumerate(target_names):
            target_values = values[:, target_index]
            summaries.append({
                "event": event["name"],
                "event_label": event["label"],
                "role": (
                    "untouched_holdout"
                    if event["name"] == "covid_holdout"
                    else "cross_event_robustness"
                ),
                "target": target_name,
                "mean": float(np.mean(target_values)),
                "median": float(np.median(target_values)),
                "p05": float(np.quantile(target_values, 0.05)),
                "p95": float(np.quantile(target_values, 0.95)),
                "failed_replicas": int(result.failed.sum().item()),
            })
        del result
        torch.cuda.empty_cache()
    seed_frame = pd.DataFrame(seed_rows)
    summary_frame = pd.DataFrame(summaries)
    seed_path = output / "frozen_parameter_event_results.csv"
    summary_path = output / "frozen_parameter_event_summary.csv"
    regime_path = output / "detected_event_regime_paths.csv"
    seed_frame.to_csv(seed_path, index=False)
    summary_frame.to_csv(summary_path, index=False)
    pd.DataFrame(regime_rows).to_csv(regime_path, index=False)
    metadata_path = output / "evaluation_design.json"
    metadata_path.write_text(json.dumps({
        "estimation_event": "gfc",
        "parameters_frozen": True,
        "regime_detection": "four_stage_causal_regime_v1",
        "calm_price_process": "discrete_geometric_brownian_motion",
        "robustness_events": ["euro_area", "repo_2019"],
        "holdout_event": "covid_holdout",
        "holdout_used_for_parameter_selection": False,
        "parameter_names": calibration_result["parameter_names"],
        "best_normalised": calibration_result["best_normalised"],
        "seed_count": len(args.validation_seeds),
        "warning": (
            "Later-event severity comparators are not independent observed "
            "balance-sheet targets and do not affect parameter selection."
        ),
    }, indent=2), encoding="utf-8")

    labels = {
        "secured_financing_contraction": "Secured financing",
        "aggregate_asset_contraction": "Aggregate assets",
        "equity_depletion": "Equity depletion",
        "leverage_contraction": "Leverage",
    }
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), squeeze=False)
    event_order = [event["name"] for event in evaluation_events]
    event_labels = [event["label"] for event in evaluation_events]
    for axis, target_name in zip(axes.flat, target_names):
        local = summary_frame.loc[
            summary_frame["target"].eq(target_name)
        ].set_index("event").reindex(event_order)
        positions = np.arange(len(event_order))
        axis.errorbar(
            positions,
            local["mean"],
            yerr=[
                local["mean"] - local["p05"],
                local["p95"] - local["mean"],
            ],
            fmt="o", capsize=5,
        )
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_xticks(positions, event_labels, rotation=18, ha="right")
        axis.set_title(labels[target_name])
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle(
        "Frozen GFC calibration across robustness and holdout episodes"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    figure_path = figure_root / "cross_event_frozen_parameter_outcomes.png"
    fig.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return {
        "data": [
            str(seed_path), str(summary_path), str(regime_path),
            str(metadata_path),
        ],
        "figures": [str(figure_path)],
    }


def run_cuda_evolution(args: argparse.Namespace) -> None:
    gpu = require_cuda()
    validation_gate_failure: str | None = None
    if not 0.0 <= float(args.minimum_validation_accuracy) <= 100.0:
        raise ValueError(
            "--minimum-validation-accuracy must be between 0 and 100."
        )
    ensure_cuda_calibration_inputs(args)
    if args.seed_count is not None:
        if args.seed_count < 1:
            raise ValueError("--seed-count must be at least 1.")
        args.seeds = list(range(args.seed_start, args.seed_start + args.seed_count))
        args.replica_batch = max(args.replica_batch, args.population * len(args.seeds))
        print(
            f"GPU-fill Monte Carlo configuration: {args.population} candidates x "
            f"{len(args.seeds)} seeds = {args.population * len(args.seeds):,} "
            f"concurrent replicas (replica batch={args.replica_batch:,}).",
            flush=True,
        )
    if args.validation_seed_count is not None:
        if args.validation_seed_count < 1:
            raise ValueError("--validation-seed-count must be at least 1.")
        args.validation_seeds = list(range(
            args.validation_seed_start,
            args.validation_seed_start + args.validation_seed_count,
        ))
    freeze_certificate = (
        args.output_root / args.stage / f"restart_{args.restart:02d}"
        / "final_dissertation_freeze" / "FINAL_DISSERTATION_FREEZE.json"
    )
    if freeze_certificate.exists():
        frozen = json.loads(freeze_certificate.read_text(encoding="utf-8"))
        if frozen.get("status") == "FROZEN":
            raise RuntimeError(
                f"Restart {args.restart} is dissertation-frozen and cannot be "
                "resumed or overwritten. Choose a new --restart. Certificate: "
                f"{freeze_certificate}"
            )
    module = import_module("07_ABM.17_run_empirical_cuda_calibration")
    event_specs = (
        prepare_joint_crisis_events(args)
        if args.joint_event_regularisation and not args.single_event
        else None
    )
    if event_specs:
        print(
            "Joint calibration events: "
            + ", ".join(event["label"] for event in event_specs)
            + ". Events receive equal objective weight; COVID remains untouched.",
            flush=True,
        )
    else:
        print(
            "Headline workflow: CMA-ES estimates on GFC empirical endpoints "
            "only. After estimation, parameters are frozen for Euro-area and "
            "2019 robustness evaluation and the COVID holdout.",
            flush=True,
        )
    result = module.run_stage(
        args.stage,
        args.compiled,
        args.output_root,
        generations=args.generations,
        population=args.population,
        seeds=args.seeds,
        restart=args.restart,
        target_manifest=args.target_manifest,
        ticks=args.ticks or None,
        requested_replica_batch=args.replica_batch,
        max_seconds=args.max_hours * 3600.0 if args.max_hours else None,
        event_specs=event_specs,
    )
    if result.get("status") == "complete":
        figure_root = (
            FIGURE_ROOT / "cuda_calibration" / args.stage / f"restart_{args.restart:02d}"
        )
        result["figures"] = plot_evolution_results(
            Path(result["log_path"]),
            figure_root,
            args.target_manifest,
        )
        if args.target_manifest is not None and not args.skip_final_validation:
            validation = run_final_validation(
                args=args,
                result=result,
                data_root=Path(result["log_path"]).parent,
                figure_root=figure_root,
            )
            result["figures"].extend(validation["figures"])
            result["validation_data"] = validation["data"]
            result["validation_fit"] = {
                "economic_baseline_balanced_nrmse": validation[
                    "baseline_balanced_nrmse"
                ],
                "economic_baseline_average_accuracy_percent": validation[
                    "baseline_average_accuracy_percent"
                ],
                "balanced_nrmse": validation["balanced_nrmse"],
                "average_accuracy_percent": validation[
                    "average_accuracy_percent"
                ],
                "minimum_target_accuracy_percent": validation[
                    "minimum_target_accuracy_percent"
                ],
                "accuracy_gain_percentage_points": validation[
                    "accuracy_gain_percentage_points"
                ],
                "minimum_accuracy_percent": validation[
                    "minimum_accuracy_percent"
                ],
                "gate_passed": validation["validation_gate_passed"],
                "economic_dynamics_gate_passed": validation[
                    "economic_dynamics_gate_passed"
                ],
                "economic_dynamics_checks": validation[
                    "economic_dynamics_checks"
                ],
                "seed_count": len(args.validation_seeds),
            }
            if not validation["validation_gate_passed"]:
                failure_reasons = []
                if (
                    validation["average_accuracy_percent"]
                    < validation["minimum_accuracy_percent"]
                ):
                    failure_reasons.append(
                        "unseen-seed accuracy "
                        f"{validation['average_accuracy_percent']:.1f}% is "
                        "below "
                        f"{validation['minimum_accuracy_percent']:.1f}%"
                    )
                if (
                    validation["minimum_target_accuracy_percent"]
                    < validation["minimum_accuracy_percent"]
                ):
                    failure_reasons.append(
                        "weakest target accuracy "
                        f"{validation['minimum_target_accuracy_percent']:.1f}% "
                        "is below "
                        f"{validation['minimum_accuracy_percent']:.1f}%"
                    )
                if not validation["economic_dynamics_gate_passed"]:
                    failure_reasons.append(
                        "one or more economic-dynamics checks failed"
                    )
                validation_gate_failure = (
                    "Calibration acceptance gate failed: "
                    + "; ".join(failure_reasons)
                    + ". The checkpoint and observable evidence were saved, "
                    "but the calibration is not accepted."
                )
        if (
            args.target_manifest is not None
            and not args.skip_cross_event_validation
            and not event_specs
        ):
            cross_event = run_cross_event_robustness(
                args,
                result,
                data_root=Path(result["log_path"]).parent,
                figure_root=figure_root,
            )
            result["figures"].extend(cross_event["figures"])
            result["cross_event_data"] = cross_event["data"]
        summary_path = Path(result["log_path"]).parent / "evolution_summary.json"
        summary = {
            "gpu": gpu,
            "stage": args.stage,
            "generations": args.generations,
            "population": args.population,
            "seeds": args.seeds,
            "replica_batch": args.replica_batch,
            "simulation_runs": args.generations * args.population * len(args.seeds),
            "ticks_per_run": args.ticks or "full_window",
            **result,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        result["summary_path"] = str(summary_path)
    print(json.dumps(result, indent=2))
    if str(result.get("status", "")).startswith("blocked"):
        raise RuntimeError(result.get("reason", "CUDA evolution was blocked"))
    if validation_gate_failure is not None:
        raise RuntimeError(validation_gate_failure)


def run_final_dissertation_freeze(args: argparse.Namespace) -> None:
    """Revalidate, externally test and cryptographically freeze one result."""

    import hashlib
    import subprocess

    import pandas as pd
    import torch

    gpu = require_cuda()
    if args.validation_seed_count != 1028:
        raise ValueError(
            "The final dissertation freeze requires exactly 1,028 unseen "
            "seeds so its acceptance evidence is comparable with restart 45."
        )
    args.validation_seeds = list(range(
        args.validation_seed_start,
        args.validation_seed_start + args.validation_seed_count,
    ))
    args.minimum_validation_accuracy = 30.0
    args.response_grid = 7
    args.ticks = 0
    args.stage = "exploratory_all_targets"
    args.output_root = (
        MODEL_DATA_ROOT / "empirical_calibration" / "cuda_calibration"
    )
    restart_root = (
        args.output_root / args.stage / f"restart_{args.restart:02d}"
    )
    summary_path = restart_root / "evolution_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Restart {args.restart} has no evolution summary: {summary_path}"
        )
    result = json.loads(summary_path.read_text(encoding="utf-8"))
    required_result = {
        "best_normalised", "parameter_indices", "parameter_names", "log_path",
    }
    missing = required_result.difference(result)
    if missing:
        raise RuntimeError(
            "The selected calibration summary is incomplete: "
            + ", ".join(sorted(missing))
        )
    if result.get("stage") not in {None, args.stage}:
        raise RuntimeError(
            f"Restart {args.restart} belongs to {result.get('stage')!r}, "
            f"not {args.stage!r}."
        )
    figure_root = (
        FIGURE_ROOT / "cuda_calibration" / args.stage
        / f"restart_{args.restart:02d}"
    )
    freeze_data_root = restart_root / "final_dissertation_freeze"
    freeze_figure_root = figure_root / "final_dissertation_freeze"
    freeze_data_root.mkdir(parents=True, exist_ok=True)
    freeze_figure_root.mkdir(parents=True, exist_ok=True)

    print(
        "\nFINAL DISSERTATION FREEZE\n"
        f"  calibration: restart {args.restart}\n"
        f"  unseen seeds: {args.validation_seeds[0]}--"
        f"{args.validation_seeds[-1]} ({len(args.validation_seeds):,})\n"
        "  GFC acceptance: average >=45%, every target >=30%, all dynamics\n"
        "  external events: Euro area, September 2019 repo and COVID\n"
        "  external observations are read-only and cannot enter CMA-ES",
        flush=True,
    )

    print("\nFREEZE PREFLIGHT: running the complete CUDA regression suite.", flush=True)
    regression = subprocess.run(
        [
            sys.executable, "-B", "-m", "pytest",
            str(
                PROJECT_ROOT / "07_ABM" / "cuda_backend" / "tests"
                / "test_cuda_backend.py"
            ),
            "-q",
        ],
        cwd=PROJECT_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    regression_log_path = freeze_data_root / "regression_test_output.txt"
    regression_log_path.write_text(
        regression.stdout or "", encoding="utf-8"
    )
    print(regression.stdout or "", flush=True)
    regression_gate = regression.returncode == 0
    if not regression_gate:
        raise RuntimeError(
            "Final dissertation freeze preflight failed. Full output: "
            f"{regression_log_path}"
        )

    ensure_cuda_calibration_inputs(args)
    gfc_validation = run_final_validation(
        args=args,
        result=result,
        data_root=restart_root,
        figure_root=figure_root,
    )
    gfc_gate = bool(
        gfc_validation["validation_gate_passed"]
        and gfc_validation["average_accuracy_percent"] >= 50.0
        and gfc_validation["minimum_target_accuracy_percent"] >= 30.0
        and gfc_validation["balanced_nrmse"] < 1.0
        and gfc_validation["unseen_seed_crisis_recall_percent"] >= 50.0
        and gfc_validation["unseen_seed_crisis_precision_percent"] >= 50.0
        and gfc_validation["economic_dynamics_gate_passed"]
    )
    print(
        "\nGFC FREEZE GATE: "
        f"{'PASS' if gfc_gate else 'FAIL'} | "
        f"NRMSE={gfc_validation['balanced_nrmse']:.4f}, "
        f"average accuracy={gfc_validation['average_accuracy_percent']:.1f}%, "
        f"weakest target="
        f"{gfc_validation['minimum_target_accuracy_percent']:.1f}%, "
        f"crisis recall={gfc_validation['unseen_seed_crisis_recall_percent']:.1f}%, "
        f"crisis precision="
        f"{gfc_validation['unseen_seed_crisis_precision_percent']:.1f}%",
        flush=True,
    )

    runner = import_module("07_ABM.cuda_backend.runner")
    candidate = runner.baseline_candidate().unsqueeze(0)
    candidate[0, result["parameter_indices"]] = torch.tensor(
        result["best_normalised"], dtype=torch.float64
    )
    external_module = import_module(
        "07_ABM.26_run_external_dissertation_validation"
    )
    external = external_module.run_external_validation(
        project_root=PROJECT_ROOT,
        model_data_root=MODEL_DATA_ROOT,
        input_root=INPUT_ROOT / "external_validation",
        data_root=freeze_data_root / "external_validation",
        figure_root=freeze_figure_root,
        candidate=candidate,
        seeds=args.validation_seeds,
        requested_replica_batch=args.replica_batch,
    )

    physical = runner.denormalise_parameters(candidate)[0].tolist()
    frozen_parameters = {
        "source_restart": args.restart,
        "stage": args.stage,
        "estimation_event": "Global Financial Crisis only",
        "parameter_selection_used_external_data": False,
        "normalised_candidate": candidate[0].tolist(),
        "physical_parameters": dict(zip(runner.PARAMETER_NAMES, physical)),
        "calibrated_parameter_names": result["parameter_names"],
        "calibrated_parameter_indices": result["parameter_indices"],
        "calibrated_best_normalised": result["best_normalised"],
    }
    frozen_parameter_path = freeze_data_root / "frozen_parameters.json"
    frozen_parameter_path.write_text(
        json.dumps(frozen_parameters, indent=2), encoding="utf-8"
    )

    extended_manifest = restart_root / "extended_figure_manifest.csv"
    existing_figure_count = 0
    missing_reported_figures: list[str] = []
    if extended_manifest.exists():
        extended = pd.read_csv(extended_manifest)
        existing_figure_count = len(extended)
        for value in extended.get("figure", pd.Series(dtype=str)).astype(str):
            path = Path(value)
            if not path.is_absolute():
                path = figure_root / path
            if not path.exists():
                missing_reported_figures.append(str(path))
    figure_gate = bool(
        extended_manifest.exists()
        and existing_figure_count == 18
        and not missing_reported_figures
        and all(Path(path).exists() for path in external["figures"])
    )

    def file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    code_files = [
        PROJECT_ROOT / "main.py",
        PROJECT_ROOT / "07_ABM" / "cuda_backend" / "compiler.py",
        PROJECT_ROOT / "07_ABM" / "cuda_backend" / "runner.py",
        PROJECT_ROOT / "07_ABM" / "cuda_backend" / "kernels.py",
        PROJECT_ROOT / "07_ABM" / "cuda_backend" / "calibration.py",
        PROJECT_ROOT / "07_ABM"
        / "26_run_external_dissertation_validation.py",
    ]
    code_hashes = {
        str(path.relative_to(PROJECT_ROOT)): file_sha256(path)
        for path in code_files
    }
    artifact_paths = [
        Path(path)
        for path in [
            *gfc_validation["data"], *gfc_validation["figures"],
            *external["data"], *external["figures"],
            str(frozen_parameter_path), str(regression_log_path),
        ]
        if Path(path).exists()
    ]
    artifact_manifest = pd.DataFrame([
        {
            "path": str(path.relative_to(PROJECT_ROOT)),
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        for path in sorted(set(artifact_paths))
    ])
    artifact_manifest_path = (
        freeze_data_root / "freeze_artifact_manifest.csv"
    )
    artifact_manifest.to_csv(artifact_manifest_path, index=False)

    all_gates = {
        "gfc_unseen_seed_accuracy_and_dynamics": gfc_gate,
        "gfc_balanced_nrmse_below_one": (
            gfc_validation["balanced_nrmse"] < 1.0
        ),
        "gfc_average_accuracy_at_least_50_percent": (
            gfc_validation["average_accuracy_percent"] >= 50.0
        ),
        "every_gfc_target_at_least_30_percent": (
            gfc_validation["minimum_target_accuracy_percent"] >= 30.0
        ),
        "gfc_unseen_seed_crisis_recall_at_least_50_percent": (
            gfc_validation["unseen_seed_crisis_recall_percent"] >= 50.0
        ),
        "gfc_unseen_seed_crisis_precision_at_least_50_percent": (
            gfc_validation["unseen_seed_crisis_precision_percent"] >= 50.0
        ),
        "external_validation": bool(external["external_gate_passed"]),
        "complete_cuda_regression_suite": regression_gate,
        "all_18_dissertation_figures_plus_external_figures_present": figure_gate,
        "exactly_1028_unseen_validation_seeds": (
            len(args.validation_seeds) == 1028
        ),
        "external_data_excluded_from_parameter_selection": True,
    }
    freeze_passed = all(all_gates.values())
    certificate = {
        "status": "FROZEN" if freeze_passed else "NOT_FROZEN",
        "source_restart": args.restart,
        "created_by": "main.py final-freeze",
        "gpu": gpu,
        "acceptance_gates": all_gates,
        "gfc_validation": {
            "balanced_nrmse": gfc_validation["balanced_nrmse"],
            "average_accuracy_percent": gfc_validation[
                "average_accuracy_percent"
            ],
            "minimum_target_accuracy_percent": gfc_validation[
                "minimum_target_accuracy_percent"
            ],
            "unseen_seed_crisis_recall_percent": gfc_validation[
                "unseen_seed_crisis_recall_percent"
            ],
            "unseen_seed_crisis_precision_percent": gfc_validation[
                "unseen_seed_crisis_precision_percent"
            ],
            "economic_dynamics_gate_passed": gfc_validation[
                "economic_dynamics_gate_passed"
            ],
            "unseen_seed_count": len(args.validation_seeds),
        },
        "external_validation": {
            "status": external["status"],
            "events": external["event_quality"],
        },
        "figures": {
            "existing_dissertation_figure_count": existing_figure_count,
            "external_figure_count": len(external["figures"]),
            "missing": missing_reported_figures,
        },
        "code_sha256": code_hashes,
        "artifact_manifest": str(artifact_manifest_path),
        "frozen_parameters": str(frozen_parameter_path),
        "reproduction_command": (
            "python -u -B main.py final-freeze "
            f"--restart {args.restart} --validation-seed-count 1028 "
            f"--validation-seed-start {args.validation_seed_start}"
        ),
    }
    certificate_path = freeze_data_root / "FINAL_DISSERTATION_FREEZE.json"
    certificate_path.write_text(
        json.dumps(certificate, indent=2), encoding="utf-8"
    )
    print("\n" + "=" * 78, flush=True)
    print(
        f"FINAL DISSERTATION FREEZE: {certificate['status']}\n"
        f"Certificate: {certificate_path}\n"
        f"Frozen parameters: {frozen_parameter_path}\n"
        f"Artifact manifest: {artifact_manifest_path}",
        flush=True,
    )
    print("=" * 78, flush=True)
    print(json.dumps(certificate, indent=2), flush=True)
    if not freeze_passed:
        failed = [name for name, passed in all_gates.items() if not passed]
        raise RuntimeError(
            "Final dissertation freeze refused; failed gates: "
            + ", ".join(failed)
        )


def plot_evolution_results(
    log_path: Path,
    output_root: Path,
    target_manifest: Path | None = None,
) -> list[str]:
    """Create CMA-ES convergence and parameter-evolution figures."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    frame = pd.read_csv(log_path)
    valid = frame.loc[frame["status"].eq("ok")].copy()
    if valid.empty:
        raise RuntimeError(f"No successful evolutionary candidates found in {log_path}")
    output_root.mkdir(parents=True, exist_ok=True)

    candidate_loss = (
        valid.groupby(["generation", "candidate"], as_index=False)["loss"].mean()
    )
    generation_loss = candidate_loss.groupby("generation")["loss"].agg(
        best="min",
        q25=lambda values: values.quantile(0.25),
        median="median",
        q75=lambda values: values.quantile(0.75),
    )
    generation_loss["best_so_far"] = generation_loss["best"].cummin()
    parameter_columns = sorted(
        column for column in valid.columns
        if column.startswith("normalised_")
    )
    current_signature = tuple(parameter_columns)
    restart_logs = sorted(log_path.parent.parent.glob("restart_*/candidates.csv"))
    if not restart_logs:
        restart_logs = [log_path]
    comparable_restarts = []
    for restart_log in restart_logs:
        try:
            restart_frame = pd.read_csv(restart_log)
        except (pd.errors.EmptyDataError, OSError):
            print(f"Skipping empty/unreadable restart log: {restart_log}", flush=True)
            continue
        if not {"status", "generation", "candidate", "loss"}.issubset(restart_frame.columns):
            print(f"Skipping incomplete restart log: {restart_log}", flush=True)
            continue
        restart_signature = tuple(sorted(
            column for column in restart_frame.columns
            if column.startswith("normalised_")
        ))
        if restart_signature != current_signature:
            continue
        restart_frame = restart_frame.loc[restart_frame["status"].eq("ok")]
        if restart_frame.empty:
            continue
        restart_candidates = restart_frame.groupby(
            ["generation", "candidate"], as_index=False
        )["loss"].mean()
        restart_generation = restart_candidates.groupby("generation")["loss"].agg(
            best="min",
            q25=lambda values: values.quantile(0.25),
            median="median",
            q75=lambda values: values.quantile(0.75),
        )
        restart_generation["best_so_far"] = restart_generation["best"].cummin()
        restart_number = int(restart_log.parent.name.rsplit("_", 1)[-1])
        final = restart_generation.iloc[-1]
        comparable_restarts.append({
            "restart": restart_number,
            "best": float(restart_generation["best"].min()),
            "q25": float(final["q25"]),
            "median": float(final["median"]),
            "q75": float(final["q75"]),
            "generations": int(len(restart_generation)),
        })

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    generation_axis, restart_axis = axes
    generation_axis.plot(
        generation_loss.index,
        generation_loss["best_so_far"],
        marker="o", linewidth=2.2, label="Best objective so far",
    )
    generation_axis.plot(
        generation_loss.index,
        generation_loss["median"],
        marker="s", linestyle="--", linewidth=1.8,
        label="Population median",
    )
    generation_axis.fill_between(
        generation_loss.index,
        generation_loss["q25"],
        generation_loss["q75"],
        alpha=0.20,
        label="Population IQR",
    )
    generation_axis.set(
        xlabel="Generation",
        ylabel="Multi-target objective",
        title=f"Accepted restart ({log_path.parent.name.replace('_', ' ')})",
    )
    if len(generation_loss) == 1:
        only_generation = float(generation_loss.index[0])
        generation_axis.set_xlim(only_generation - 0.5, only_generation + 0.5)
        generation_axis.set_xticks([only_generation])
        generation_axis.annotate(
            "One diagnostic generation; cross-restart panel shows\n"
            "the structural-calibration improvement sequence.",
            xy=(generation_loss.index[0], generation_loss["median"].iloc[0]),
            xytext=(18, 30), textcoords="offset points", fontsize=9,
            arrowprops={"arrowstyle": "->", "color": "#555555"},
        )
    if generation_loss["best"].gt(0).all():
        generation_axis.set_yscale("log")
    generation_axis.grid(alpha=0.25)
    generation_axis.legend(frameon=False)

    restart_diagnostics = (
        pd.DataFrame(comparable_restarts)
        .sort_values("restart")
        .tail(12)
    )
    restart_axis.plot(
        restart_diagnostics["restart"],
        restart_diagnostics["best"],
        marker="o", linewidth=2.2, label="Best objective",
    )
    restart_axis.plot(
        restart_diagnostics["restart"],
        restart_diagnostics["median"],
        marker="s", linestyle="--", linewidth=1.8,
        label="Population median",
    )
    restart_axis.fill_between(
        restart_diagnostics["restart"],
        restart_diagnostics["q25"],
        restart_diagnostics["q75"],
        alpha=0.20, label="Population IQR",
    )
    restart_axis.set(
        xlabel="Structurally comparable restart",
        ylabel="Multi-target objective",
        title="Calibration development across comparable restarts",
    )
    if restart_diagnostics["best"].gt(0).all():
        restart_axis.set_yscale("log")
    restart_axis.grid(alpha=0.25)
    restart_axis.legend(frameon=False)
    fig.suptitle("Convergence of the multi-target CMA-ES calibration")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    convergence_path = output_root / "cuda_cmaes_convergence.png"
    fig.savefig(convergence_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    parameter_columns = [
        column for column in valid.columns if column.startswith("normalised_")
    ]
    candidate_parameters = valid.groupby(
        ["generation", "candidate"], as_index=False
    )[parameter_columns].first()
    best_rows = candidate_loss.loc[
        candidate_loss.groupby("generation")["loss"].idxmin()
    ][["generation", "candidate"]]
    best_parameters = best_rows.merge(
        candidate_parameters, on=["generation", "candidate"], how="left"
    ).set_index("generation")
    fig, ax = plt.subplots(figsize=(12, 7))
    for column in parameter_columns:
        ax.plot(
            best_parameters.index,
            best_parameters[column],
            marker="o",
            label=column.removeprefix("normalised_").replace("_", " "),
        )
    ax.set(
        xlabel="Evolution / generation",
        ylabel="Normalised parameter value",
        title="Best CUDA CMA-ES parameters by generation",
        ylim=(0, 1),
    )
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    parameters_path = output_root / "cuda_cmaes_parameter_evolution.png"
    fig.savefig(parameters_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    paths = [str(convergence_path), str(parameters_path)]
    simulated_columns = [
        column for column in valid.columns if column.startswith("simulated_")
    ]
    if target_manifest is not None and simulated_columns:
        targets = pd.read_csv(target_manifest)
        targets = targets.loc[targets["included_in_loss"].astype(bool)].copy()
        best_key = candidate_loss.loc[candidate_loss["loss"].idxmin()]
        best = valid.loc[
            valid["generation"].eq(best_key["generation"])
            & valid["candidate"].eq(best_key["candidate"])
        ]
        names = targets["target_name"].tolist()
        simulated = [
            best[f"simulated_{name}"].mean() for name in names
        ]
        observed = targets["observed_value"].astype(float).to_numpy()
        scales = targets["normalisation_scale"].astype(float).to_numpy()
        labels = [name.replace("_", " ") for name in names]
        x = range(len(names))

        fig, ax = plt.subplots(figsize=(11, 6))
        ax.errorbar(
            x,
            observed,
            yerr=scales,
            fmt="o",
            capsize=5,
            label="Observed acute-window extreme ± scale",
        )
        ax.set_xticks(list(x), labels, rotation=25, ha="right")
        simulated_low = [
            best[f"simulated_{name}"].quantile(0.025) for name in names
        ]
        simulated_high = [
            best[f"simulated_{name}"].quantile(0.975) for name in names
        ]
        ax.errorbar(
            list(x),
            simulated,
            yerr=[
                [mean - low for mean, low in zip(simulated, simulated_low)],
                [high - mean for mean, high in zip(simulated, simulated_high)],
            ],
            fmt="D",
            capsize=5,
            label=(
                "Calibrated seed-specific acute extrema "
                "(mean and 95% interval)"
            ),
        )
        ax.set(
            ylabel="Crisis outcome",
            title=(
                "Observed and calibrated simulated acute-window outcomes"
            ),
        )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fit_path = output_root / "observed_vs_simulated_targets.png"
        fig.savefig(fit_path, dpi=220, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(fit_path))

        seed_distributions = [
            best[f"simulated_{name}"].astype(float).to_numpy() for name in names
        ]
        fig, ax = plt.subplots(figsize=(12, 7))
        violin = ax.violinplot(
            seed_distributions,
            positions=list(x),
            widths=0.72,
            showmeans=True,
            showmedians=True,
            showextrema=True,
        )
        for body in violin["bodies"]:
            body.set_facecolor("#4c78a8")
            body.set_edgecolor("#24496b")
            body.set_alpha(0.35)
        rng = __import__("numpy").random.default_rng(2026)
        for index, values in enumerate(seed_distributions):
            jitter = rng.uniform(-0.12, 0.12, len(values))
            ax.scatter(
                index + jitter,
                values,
                s=24,
                alpha=0.65,
                color="#24557a",
                label="Seed-level simulation" if index == 0 else None,
            )
        ax.errorbar(
            list(x),
            observed,
            yerr=scales,
            fmt="D",
            color="#c23b33",
            capsize=6,
            markersize=7,
            label="Observed acute-window extreme ± empirical scale",
            zorder=5,
        )
        ax.set_xticks(list(x), labels, rotation=25, ha="right")
        ax.set(
            ylabel="Target value",
            title="Monte Carlo distribution for the best CUDA calibration",
        )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        monte_carlo_path = output_root / "monte_carlo_best_candidate_targets.png"
        fig.savefig(monte_carlo_path, dpi=220, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(monte_carlo_path))

        residuals = (simulated - observed) / scales
        fit_table = targets[
            [
                "target_name", "target_block", "observed_value",
                "normalisation_scale", "lower_bound", "upper_bound",
            ]
        ].copy()
        fit_table["simulated_mean"] = simulated
        fit_table["normalised_residual"] = residuals
        fit_table["within_empirical_bounds"] = (
            fit_table["simulated_mean"].ge(fit_table["lower_bound"])
            & fit_table["simulated_mean"].le(fit_table["upper_bound"])
        )
        fit_table.to_csv(log_path.parent / "calibration_target_fit.csv", index=False)
        fig, ax = plt.subplots(figsize=(11, 6))
        colours = ["#b33b3b" if abs(value) > 1 else "#2d7f5e" for value in residuals]
        ax.bar(x, residuals, color=colours)
        ax.set_xticks(list(x), labels, rotation=25, ha="right")
        ax.set(
            ylabel="Normalised residual",
            title="Normalised residuals of the calibrated empirical targets",
        )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axhline(1, color="grey", linestyle="--", linewidth=0.8)
        ax.axhline(-1, color="grey", linestyle="--", linewidth=0.8)
        fig.tight_layout()
        residual_path = output_root / "normalised_target_residuals.png"
        fig.savefig(residual_path, dpi=220, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(residual_path))
    return paths


def run_final_validation(
    *,
    args: argparse.Namespace,
    result: dict,
    data_root: Path,
    figure_root: Path,
) -> dict[str, object]:
    """Evaluate the best candidate on unseen seeds and plot dynamics/responses."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch

    runner = import_module("07_ABM.cuda_backend.runner")
    compiled = torch.load(args.compiled, map_location="cpu", weights_only=False)
    acute_endpoint = runner._window_slice(compiled, "acute_crisis").stop
    if not acute_endpoint:
        raise RuntimeError(
            "The compiled model has no acute-crisis calibration window; "
            "unseen-seed endpoint validation cannot be aligned with the "
            "estimated objective."
        )
    endpoint_ticks = int(acute_endpoint)
    if args.ticks:
        endpoint_ticks = min(endpoint_ticks, int(args.ticks))
    early_recovery_endpoint = runner._window_slice(
        compiled, "early_recovery_evaluation"
    ).stop
    comparison_ticks = max(
        endpoint_ticks,
        int(early_recovery_endpoint or endpoint_ticks),
    )
    if args.ticks:
        comparison_ticks = min(comparison_ticks, int(args.ticks))
    candidate = runner.baseline_candidate().unsqueeze(0)
    candidate[0, result["parameter_indices"]] = torch.tensor(
        result["best_normalised"], dtype=torch.float64
    )
    # evaluate the unchanged economic baseline and calibrated winner on the
    # exact same unseen seeds.  this provides an apples-to-apples observable
    # improvement test instead of comparing unrelated training summaries.
    comparison_candidates = torch.cat(
        (runner.baseline_candidate().unsqueeze(0), candidate), dim=0
    )
    print(
        "FINAL VALIDATION PHASE 1/3: comparing the economic baseline and "
        f"calibrated winner on {len(args.validation_seeds):,} identical "
        f"unseen seeds through the first recovery year (tick "
        f"{comparison_ticks:,}); empirical moments remain scored only "
        f"through the acute-crisis endpoint at tick {endpoint_ticks:,}.",
        flush=True,
    )
    comparison = runner.run_chunked(
        compiled,
        comparison_candidates,
        args.validation_seeds,
        requested_replica_batch=args.replica_batch,
        ticks=comparison_ticks,
        empirical_target_manifest=str(args.target_manifest),
        stochastic=True,
        progress_interval_ticks=100,
        progress_label="Final validation phase 1/3",
    )
    comparison_moments = comparison.moments.detach().cpu().reshape(
        2, len(args.validation_seeds), -1
    )
    comparison_replica_loss = comparison.replica_loss.detach().cpu().reshape(
        2, len(args.validation_seeds)
    )
    from types import SimpleNamespace

    validation_summary = SimpleNamespace(
        moments=comparison_moments[1],
        replica_loss=comparison_replica_loss[1],
        moment_names=comparison.moment_names,
        activation_diagnostics=(
            None
            if comparison.activation_diagnostics is None
            else comparison.activation_diagnostics.detach().cpu().reshape(
                2, len(args.validation_seeds), -1
            )[1]
        ),
        activation_names=comparison.activation_names,
    )
    validation_activation = {
        name: validation_summary.activation_diagnostics[:, index].numpy()
        for index, name in enumerate(validation_summary.activation_names)
    }
    recovery_metric_columns = (
        "recovery_gap_closure_secured_financing",
        "recovery_gap_closure_aggregate_assets",
        "recovery_gap_closure_aggregate_equity",
        "recovery_gap_closure_aggregate_leverage",
    )
    large_sample_recovery_closure = np.column_stack([
        validation_activation.get(
            name,
            np.full(len(args.validation_seeds), np.nan),
        )
        for name in recovery_metric_columns
    ])
    large_sample_recovery_peak = validation_activation.get(
        "early_recovery_post_score_leverage_peak",
        np.full(len(args.validation_seeds), np.nan),
    )
    large_sample_terminal_leverage = validation_activation.get(
        "early_recovery_terminal_absolute_leverage_deviation",
        np.full(len(args.validation_seeds), np.nan),
    )
    large_sample_recovery_rows = []
    for seed_index, seed in enumerate(args.validation_seeds):
        large_sample_recovery_rows.append({
            "seed": int(seed),
            **{
                name: float(
                    large_sample_recovery_closure[seed_index, index]
                )
                for index, name in enumerate(recovery_metric_columns)
            },
            "early_recovery_post_score_leverage_peak": float(
                large_sample_recovery_peak[seed_index]
            ),
            "early_recovery_terminal_absolute_leverage_deviation": float(
                large_sample_terminal_leverage[seed_index]
            ),
            "recovery_balance_sheet_rebuilding_total": float(
                validation_activation.get(
                    "recovery_balance_sheet_rebuilding_total",
                    np.full(len(args.validation_seeds), np.nan),
                )[seed_index]
            ),
        })
    large_sample_recovery_path = (
        data_root / "unseen_seed_recovery_validation.csv"
    )
    pd.DataFrame(large_sample_recovery_rows).to_csv(
        large_sample_recovery_path, index=False
    )
    dynamic_seeds = args.validation_seeds[: min(32, len(args.validation_seeds))]
    print(
        "FINAL VALIDATION PHASE 2/3: running "
        f"{len(dynamic_seeds):,} unseen seeds through the full "
        f"{len(compiled['condition']):,}-tick history for recovery paths, "
        "economic-style checks and full-state figures.",
        flush=True,
    )
    validation = runner.run_batch(
        compiled,
        candidate,
        dynamic_seeds,
        ticks=args.ticks or None,
        empirical_target_manifest=str(args.target_manifest),
        stochastic=True,
        capture_snapshots=True,
        capture_full_state=True,
        progress_interval_ticks=100,
        progress_label="Final validation phase 2/3",
    )
    targets = pd.read_csv(args.target_manifest)
    targets = targets.loc[targets["included_in_loss"].astype(bool)].reset_index(drop=True)
    names = list(validation_summary.moment_names)
    moments = validation_summary.moments.detach().cpu().numpy()
    rows = []
    for seed_index, seed in enumerate(args.validation_seeds):
        for target_index, name in enumerate(names):
            rows.append({
                "seed": seed,
                "target_name": name,
                "simulated_value": moments[seed_index, target_index],
            })
    validation_path = data_root / "unseen_seed_target_results.csv"
    pd.DataFrame(rows).to_csv(validation_path, index=False)
    target_lookup = targets.set_index("target_name")
    observed_values = target_lookup.loc[names, "observed_value"].to_numpy(
        dtype=float
    )
    normalisation_scales = target_lookup.loc[
        names, "normalisation_scale"
    ].to_numpy(dtype=float)
    simulated_means = moments.mean(axis=0)
    simulated_p05, simulated_p95 = np.quantile(
        moments, [0.05, 0.95], axis=0
    )
    normalised_errors = (
        simulated_means - observed_values
    ) / normalisation_scales
    unseen_nrmse = float(np.sqrt(np.mean(normalised_errors ** 2)))
    target_accuracies = np.exp(-np.abs(normalised_errors)) * 100.0
    unseen_accuracy = float(target_accuracies.mean())
    baseline_seed_moments = comparison_moments[0].numpy()
    baseline_means = baseline_seed_moments.mean(axis=0)
    baseline_p05, baseline_p95 = np.quantile(
        baseline_seed_moments, [0.05, 0.95], axis=0
    )
    baseline_errors = (
        baseline_means - observed_values
    ) / normalisation_scales
    baseline_nrmse = float(np.sqrt(np.mean(baseline_errors ** 2)))
    baseline_target_accuracies = (
        np.exp(-np.abs(baseline_errors)) * 100.0
    )
    baseline_accuracy = float(baseline_target_accuracies.mean())
    fit_rows = [
        {
            "target_name": name,
            "observed_value": observed_values[index],
            "unseen_seed_mean": simulated_means[index],
            "unseen_seed_p05": simulated_p05[index],
            "unseen_seed_p95": simulated_p95[index],
            "normalised_error": normalised_errors[index],
            "target_accuracy_percent": target_accuracies[index],
            "balanced_nrmse": unseen_nrmse,
            "average_accuracy_percent": unseen_accuracy,
            "seed_count": len(args.validation_seeds),
        }
        for index, name in enumerate(names)
    ]
    fit_summary_path = data_root / "unseen_seed_fit_summary.csv"
    pd.DataFrame(fit_rows).to_csv(fit_summary_path, index=False)
    comparison_rows = []
    for (
        model_label, model_means, model_p05, model_p95, model_errors,
        model_accuracies, nrmse, accuracy,
    ) in (
        (
            "economic_baseline", baseline_means, baseline_p05, baseline_p95,
            baseline_errors,
            baseline_target_accuracies, baseline_nrmse, baseline_accuracy,
        ),
        (
            "calibrated_winner", simulated_means, simulated_p05,
            simulated_p95, normalised_errors,
            target_accuracies, unseen_nrmse, unseen_accuracy,
        ),
    ):
        for index, name in enumerate(names):
            comparison_rows.append({
                "model": model_label,
                "target_name": name,
                "observed_value": observed_values[index],
                "unseen_seed_mean": model_means[index],
                "unseen_seed_p05": model_p05[index],
                "unseen_seed_p95": model_p95[index],
                "normalised_error": model_errors[index],
                "target_accuracy_percent": model_accuracies[index],
                "balanced_nrmse": nrmse,
                "average_accuracy_percent": accuracy,
                "seed_count": len(args.validation_seeds),
            })
    comparison_path = data_root / "observable_accuracy_comparison.csv"
    comparison_frame = pd.DataFrame(comparison_rows)
    comparison_frame.to_csv(comparison_path, index=False)
    accuracy_gain = unseen_accuracy - baseline_accuracy
    nrmse_reduction = baseline_nrmse - unseen_nrmse
    minimum_accuracy = float(args.minimum_validation_accuracy)
    minimum_target_accuracy = float(np.min(target_accuracies))
    average_accuracy_passed = bool(unseen_accuracy >= minimum_accuracy)
    minimum_target_accuracy_passed = bool(
        minimum_target_accuracy >= minimum_accuracy
    )
    # a high mean must not hide one badly fitted outcome. the same requested
    # threshold therefore applies both to the balanced average and to the
    # weakest individual empirical target of the accepted candidate.
    accuracy_passed = bool(
        average_accuracy_passed and minimum_target_accuracy_passed
    )
    # the average alone can be misleading: two excellent targets and two
    # catastrophic misses can still exceed 30%.  require every target to lie
    # inside its frozen empirical tolerance band (two normalisation units) so
    # the final certificate represents a genuinely balanced four-target fit.
    maximum_absolute_normalised_error = float(
        np.max(np.abs(normalised_errors))
    )
    target_balance_passed = bool(
        maximum_absolute_normalised_error <= 2.0
    )
    style_aggregates = validation.aggregate_snapshots.detach().cpu().numpy()
    style_baseline_slice = runner._window_slice(
        compiled, "pre_crisis_baseline"
    )
    crisis_flags_for_style = compiled.get("crisis_indicator")
    crisis_onset_for_style = (
        int(torch.nonzero(crisis_flags_for_style, as_tuple=False)[0])
        if (
            isinstance(crisis_flags_for_style, torch.Tensor)
            and bool(crisis_flags_for_style.any())
        )
        else int(style_baseline_slice.stop or 0)
    )
    style_baseline = style_aggregates[
        :, style_baseline_slice, :
    ].mean(axis=1, keepdims=True)
    style_changes = (
        style_aggregates / np.clip(style_baseline, 1e-12, None) - 1.0
    )
    style_acute_slice = runner._window_slice(compiled, "acute_crisis")
    # the official recovery gate covers the first year immediately following
    # the 9 march 2009 trough. the later 2010-11 euro-area recurrence remains
    # in the full simulation and robustness figures, but must not be mistaken
    # for failure to recover from the gfc itself.
    style_recovery_slice = runner._window_slice(
        compiled, "early_recovery_evaluation"
    )
    if not style_recovery_slice.stop:
        style_recovery_slice = runner._window_slice(compiled, "recovery")
    style_target_names = [
        "secured_financing_contraction",
        "aggregate_asset_contraction",
        "equity_depletion",
        "leverage_contraction",
    ]
    style_scored_ticks = runner.empirical_target_scored_ticks(
        torch.as_tensor(style_aggregates, dtype=torch.float64),
        style_target_names,
        style_acute_slice,
    ).cpu().numpy()
    style_path_indexes = np.arange(style_aggregates.shape[0])[:, None]
    style_variable_indexes = np.arange(4)[None, :]
    style_scored_levels = style_aggregates[
        style_path_indexes,
        style_scored_ticks,
        style_variable_indexes,
    ]
    style_scored_changes = (
        style_scored_levels
        / np.clip(style_baseline[:, 0, :], 1e-12, None)
        - 1.0
    )
    recovery_start_tick = max(
        int(style_recovery_slice.start or 0), 0
    )
    recovery_stop_tick = min(
        int(style_recovery_slice.stop or style_aggregates.shape[1]),
        style_aggregates.shape[1],
    )
    recovery_window_available = bool(
        recovery_stop_tick > recovery_start_tick
    )
    if recovery_window_available:
        recovery_metrics = runner.recovery_plausibility_metrics(
            torch.as_tensor(style_aggregates, dtype=torch.float64),
            style_baseline_slice,
            style_acute_slice,
            style_recovery_slice,
        )
        style_scored_ticks = recovery_metrics[
            "score_ticks"
        ].cpu().numpy()
        style_scored_changes = recovery_metrics[
            "scored_changes"
        ].cpu().numpy()
        terminal_recovery_changes = recovery_metrics[
            "terminal_changes"
        ].cpu().numpy()
        recovery_gap_closure = recovery_metrics[
            "gap_closure"
        ].cpu().numpy()
        post_score_leverage_peaks = recovery_metrics[
            "post_score_leverage_peaks"
        ].cpu().numpy()
        recovery_start_tick = int(
            recovery_metrics["recovery_start_tick"]
        )
        recovery_stop_tick = int(
            recovery_metrics["recovery_stop_tick"]
        )
        recovery_terminal_start = int(
            recovery_metrics["terminal_start_tick"]
        )
        median_recovery_gap_closure = np.median(
            recovery_gap_closure, axis=0
        )
        median_post_score_leverage_peak = float(
            np.median(post_score_leverage_peaks)
        )
        p95_post_score_leverage_peak = float(
            np.quantile(post_score_leverage_peaks, 0.95)
        )
        median_terminal_absolute_leverage_deviation = float(
            np.median(np.abs(terminal_recovery_changes[:, 3]))
        )
        p95_terminal_absolute_leverage_deviation = float(
            np.quantile(
                np.abs(terminal_recovery_changes[:, 3]), 0.95
            )
        )
    else:
        recovery_terminal_start = recovery_stop_tick
        terminal_recovery_changes = np.full(
            (style_changes.shape[0], 4), np.nan
        )
        recovery_gap_closure = np.full(
            (style_changes.shape[0], 4), np.nan
        )
        median_recovery_gap_closure = np.full(4, np.nan)
        post_score_leverage_peaks = np.full(
            style_changes.shape[0], np.nan
        )
        median_post_score_leverage_peak = float("inf")
        p95_post_score_leverage_peak = float("inf")
        median_terminal_absolute_leverage_deviation = float("inf")
        p95_terminal_absolute_leverage_deviation = float("inf")
    full_horizon_post_score_leverage_peaks = np.asarray([
        np.max(
            style_changes[
                path_index,
                int(style_scored_ticks[path_index, 3]):,
                3,
            ]
        )
        for path_index in range(style_changes.shape[0])
    ], dtype=float)
    median_full_horizon_post_score_leverage_peak = float(
        np.median(full_horizon_post_score_leverage_peaks)
    )
    p95_full_horizon_post_score_leverage_peak = float(
        np.quantile(full_horizon_post_score_leverage_peaks, 0.95)
    )
    large_sample_recovery_available = bool(
        np.isfinite(large_sample_recovery_closure).all()
        and np.isfinite(large_sample_recovery_peak).all()
        and np.isfinite(large_sample_terminal_leverage).all()
    )
    official_median_recovery_gap_closure = (
        np.median(large_sample_recovery_closure, axis=0)
        if large_sample_recovery_available
        else median_recovery_gap_closure
    )
    official_median_post_score_leverage_peak = (
        float(np.median(large_sample_recovery_peak))
        if large_sample_recovery_available
        else median_post_score_leverage_peak
    )
    official_p95_post_score_leverage_peak = (
        float(np.quantile(large_sample_recovery_peak, 0.95))
        if large_sample_recovery_available
        else p95_post_score_leverage_peak
    )
    official_median_terminal_absolute_leverage_deviation = (
        float(np.median(large_sample_terminal_leverage))
        if large_sample_recovery_available
        else median_terminal_absolute_leverage_deviation
    )
    official_p95_terminal_absolute_leverage_deviation = (
        float(np.quantile(large_sample_terminal_leverage, 0.95))
        if large_sample_recovery_available
        else p95_terminal_absolute_leverage_deviation
    )
    calm_max_deviation = np.max(
        np.abs(style_changes[:, style_baseline_slice, :]), axis=(0, 1)
    )
    aggregate_equity_positive = bool(
        np.all(style_aggregates[:, :, 2] > 0.0)
    )
    finite_dynamic_paths = bool(np.isfinite(style_aggregates).all())
    mean_asset_path = style_changes[:, :, 1].mean(axis=0)
    asset_trough_tick = int(np.argmin(mean_asset_path))
    crisis_timing_passed = bool(
        asset_trough_tick >= crisis_onset_for_style
    )
    full_agent_state = validation.full_snapshots["agent"]
    schema_module = import_module("07_ABM.cuda_backend.schema")
    default_status = full_agent_state[
        ..., int(schema_module.AgentFeature.DEFAULT_STATUS)
    ]
    precrisis_default_share = float(
        default_status[
            :, :crisis_onset_for_style
        ].eq(1).to(torch.float64).mean(dim=2).max().item()
    )
    full_asset_state = validation.full_snapshots["asset"]
    price_feature = int(schema_module.AssetFeature.PRICE)
    validation_prices = full_asset_state[
        ..., price_feature
    ].detach().cpu().numpy()
    validation_log_returns = np.diff(
        np.log(np.clip(validation_prices, 1e-12, None)),
        axis=1,
    )
    validation_regime_stage = torch.as_tensor(
        compiled.get(
            "regime_stage",
            torch.where(
                torch.as_tensor(
                    compiled.get(
                        "crisis_indicator",
                        torch.zeros(validation_prices.shape[1]),
                    )
                ).bool(),
                runner.REGIME_CRISIS,
                runner.REGIME_CALM,
            ),
        ),
        dtype=torch.int64,
    )[: validation_prices.shape[1]]
    # "detected_regime_code" is an exogenous input replay (fixed by the
    # compiled regime schedule, not inferred from the candidate's simulated
    # dynamics), so comparing it to the acute-crisis window would only ever
    # measure how the input data's own buildup window overlaps a
    # differently-defined scoring window -- a property of the data
    # pipeline, not of the calibrated parameters, and therefore blind to
    # recalibration. instead, treat a tick as model-predicted-crisis when
    # the simulated aggregate balance-sheet state itself breaches the same
    # calm-deviation bands used by the calm-period acceptance gates above
    # (10% for secured financing and assets, 15% for equity and leverage):
    # a genuine, calibration-sensitive signal of whether the model's own
    # dynamics discriminate the true crisis window from calm/recovery.
    # the true-positive window is crisis onset through the end of the
    # scored horizon, not just the narrow acute sub-window: a balance-sheet
    # contagion model legitimately keeps showing elevated stress throughout
    # a multi-quarter recovery tail (the same premise behind the recovery
    # gap-closure gates above), so scoring that realistic recovery stress as
    # a false positive against an acute-only window would penalise correct
    # behaviour. only the pre-crisis baseline is treated as the negative
    # (calm) class.
    crisis_onset_tick = int(
        (runner._window_slice(compiled, "acute_crisis").start or 0)
    )
    median_style_changes = np.median(style_changes, axis=0)[
        : validation_prices.shape[1]
    ]
    style_stress_thresholds = np.array([0.10, 0.10, 0.15, 0.15])
    predicted_crisis_mask = np.any(
        np.abs(median_style_changes) > style_stress_thresholds[None, :],
        axis=1,
    )
    true_crisis_mask = np.zeros(len(predicted_crisis_mask), dtype=bool)
    true_crisis_mask[crisis_onset_tick:] = True
    crisis_true_positive_ticks = int(np.sum(predicted_crisis_mask & true_crisis_mask))
    crisis_false_positive_ticks = int(np.sum(predicted_crisis_mask & ~true_crisis_mask))
    crisis_false_negative_ticks = int(np.sum(~predicted_crisis_mask & true_crisis_mask))
    unseen_seed_crisis_recall = (
        crisis_true_positive_ticks
        / (crisis_true_positive_ticks + crisis_false_negative_ticks)
        if (crisis_true_positive_ticks + crisis_false_negative_ticks)
        else float("nan")
    )
    unseen_seed_crisis_precision = (
        crisis_true_positive_ticks
        / (crisis_true_positive_ticks + crisis_false_positive_ticks)
        if (crisis_true_positive_ticks + crisis_false_positive_ticks)
        else float("nan")
    )
    calm_return_mask = (
        validation_regime_stage[1:].eq(runner.REGIME_CALM)
        & validation_regime_stage[:-1].eq(runner.REGIME_CALM)
    ).numpy()
    calm_returns = validation_log_returns[:, calm_return_mask, :].reshape(-1)
    calm_return_std = (
        float(np.std(calm_returns)) if calm_returns.size else 0.0
    )
    calm_return_mean = (
        float(np.mean(calm_returns)) if calm_returns.size else float("nan")
    )
    adjacent_calm_mask = (
        calm_return_mask[1:] & calm_return_mask[:-1]
        if len(calm_return_mask) > 1
        else np.zeros(0, dtype=bool)
    )
    if adjacent_calm_mask.any():
        previous_calm_returns = validation_log_returns[
            :, :-1, :
        ][:, adjacent_calm_mask, :].reshape(-1)
        current_calm_returns = validation_log_returns[
            :, 1:, :
        ][:, adjacent_calm_mask, :].reshape(-1)
        calm_return_lag1_autocorrelation = float(
            np.corrcoef(previous_calm_returns, current_calm_returns)[0, 1]
        )
    else:
        calm_return_lag1_autocorrelation = float("nan")
    validation_regime_confidence = torch.as_tensor(
        compiled.get(
            "regime_confidence",
            compiled["condition"][:, 6],
        ),
        dtype=torch.float64,
    )[: len(validation_regime_stage)]
    validation_regime_age = torch.as_tensor(
        compiled.get(
            "regime_age",
            torch.zeros(len(validation_regime_stage)),
        ),
        dtype=torch.int64,
    )[: len(validation_regime_stage)]
    validation_mechanism_weight = runner.regime_mechanism_weight(
        validation_regime_stage,
        validation_regime_confidence,
        validation_regime_age,
    )
    calm_mechanism_max = float(
        validation_mechanism_weight[
            validation_regime_stage.eq(runner.REGIME_CALM)
        ].max().item()
        if bool(validation_regime_stage.eq(runner.REGIME_CALM).any())
        else 0.0
    )
    dynamics_checks = {
        "finite_dynamic_paths": finite_dynamic_paths,
        "aggregate_equity_remains_positive": aggregate_equity_positive,
        "no_precrisis_defaults": precrisis_default_share == 0.0,
        "calm_crisis_mechanisms_are_inactive": calm_mechanism_max <= 1e-12,
        "calm_price_diffusion_is_non_degenerate": calm_return_std > 1e-6,
        "calm_price_returns_are_finite": bool(
            np.isfinite(calm_returns).all() and calm_returns.size > 0
        ),
        "calm_price_returns_have_low_serial_dependence": bool(
            np.isfinite(calm_return_lag1_autocorrelation)
            and abs(calm_return_lag1_autocorrelation) <= 0.25
        ),
        "asset_trough_occurs_after_crisis_onset": crisis_timing_passed,
        "unseen_seed_crisis_recall_at_least_50pct": bool(
            not np.isnan(unseen_seed_crisis_recall)
            and unseen_seed_crisis_recall >= 0.50
        ),
        "unseen_seed_crisis_precision_at_least_50pct": bool(
            not np.isnan(unseen_seed_crisis_precision)
            and unseen_seed_crisis_precision >= 0.50
        ),
        "calm_secured_financing_deviation_below_10pct": bool(
            calm_max_deviation[0] <= 0.10
        ),
        "calm_asset_deviation_below_10pct": bool(
            calm_max_deviation[1] <= 0.10
        ),
        "calm_equity_deviation_below_15pct": bool(
            calm_max_deviation[2] <= 0.15
        ),
        "calm_leverage_deviation_below_15pct": bool(
            calm_max_deviation[3] <= 0.15
        ),
        "full_post_gfc_recovery_window_is_present": (
            recovery_window_available
        ),
        "all_balance_sheet_variables_close_at_least_25pct_of_crisis_gap": bool(
            recovery_window_available
            and np.isfinite(official_median_recovery_gap_closure).all()
            and (official_median_recovery_gap_closure >= 0.25).all()
        ),
        "median_crisis_leverage_peak_below_125pct": bool(
            official_median_post_score_leverage_peak <= 1.25
        ),
        "p95_crisis_leverage_peak_below_150pct": bool(
            official_p95_post_score_leverage_peak <= 1.50
        ),
        "median_full_horizon_post_score_leverage_peak_below_125pct": bool(
            median_full_horizon_post_score_leverage_peak <= 1.25
        ),
        "p95_full_horizon_post_score_leverage_peak_below_150pct": bool(
            p95_full_horizon_post_score_leverage_peak <= 1.50
        ),
        "median_early_recovery_leverage_within_35pct_of_baseline": bool(
            official_median_terminal_absolute_leverage_deviation <= 0.35
        ),
        "p95_early_recovery_leverage_within_60pct_of_baseline": bool(
            official_p95_terminal_absolute_leverage_deviation <= 0.60
        ),
    }
    dynamics_passed = all(dynamics_checks.values())
    validation_passed = bool(
        accuracy_passed and target_balance_passed and dynamics_passed
    )
    from hashlib import sha256

    calibration_module = import_module("07_ABM.cuda_backend.calibration")
    compiler_module = import_module("07_ABM.cuda_backend.compiler")
    kernel_module = import_module("07_ABM.cuda_backend.kernels")
    evidence_code_paths = (
        Path(__file__).resolve(),
        Path(compiler_module.__file__).resolve(),
        Path(runner.__file__).resolve(),
        Path(kernel_module.__file__).resolve(),
        Path(calibration_module.__file__).resolve(),
    )
    code_hashes = {
        str(path.relative_to(PROJECT_ROOT)): sha256(
            path.read_bytes()
        ).hexdigest()
        for path in evidence_code_paths
    }
    physical_candidate = runner.denormalise_parameters(candidate)[0]
    certificate_regime_stage = torch.as_tensor(
        compiled.get(
            "regime_stage",
            torch.where(
                torch.as_tensor(
                    compiled.get(
                        "crisis_indicator",
                        torch.zeros(len(compiled["condition"])),
                    )
                ).bool(),
                runner.REGIME_CRISIS,
                runner.REGIME_CALM,
            ),
        ),
        dtype=torch.int64,
    )
    certificate_regime_labels = list(
        compiled.get("regime_labels", runner.REGIME_NAMES)
    )
    certificate_regime_counts = {
        label: int(certificate_regime_stage.eq(index).sum())
        for index, label in enumerate(certificate_regime_labels)
    }
    certificate_regime_transitions = int(
        certificate_regime_stage[1:].ne(
            certificate_regime_stage[:-1]
        ).sum()
    )
    certificate_dates = list(compiled.get("dates", []))
    target_scoring_summary = []
    for target_index, target_name in enumerate(style_target_names):
        score_tick_q25, score_tick_median, score_tick_q75 = np.quantile(
            style_scored_ticks[:, target_index],
            [0.25, 0.50, 0.75],
        )
        median_tick = int(round(score_tick_median))
        target_scoring_summary.append({
            "target_name": target_name,
            "statistic": (
                "pre_crisis_mean_to_seed_specific_acute_window_minimum"
            ),
            "scored_tick_q25": float(score_tick_q25),
            "scored_tick_median": float(score_tick_median),
            "scored_tick_q75": float(score_tick_q75),
            "scored_date_median": (
                str(certificate_dates[median_tick])[:10]
                if 0 <= median_tick < len(certificate_dates)
                else ""
            ),
        })
    verification = {
        "status": "passed" if validation_passed else "failed",
        "minimum_unseen_seed_accuracy_percent": minimum_accuracy,
        "minimum_individual_target_accuracy_percent": minimum_target_accuracy,
        "preferred_unseen_seed_accuracy_percent": 50.0,
        "accuracy_gate_passed": accuracy_passed,
        "average_accuracy_gate_passed": average_accuracy_passed,
        "minimum_target_accuracy_gate_passed": (
            minimum_target_accuracy_passed
        ),
        "all_targets_within_empirical_tolerance": target_balance_passed,
        "maximum_absolute_normalised_error": (
            maximum_absolute_normalised_error
        ),
        "unseen_seed_crisis_recall_percent": (
            100.0 * unseen_seed_crisis_recall
        ),
        "unseen_seed_crisis_precision_percent": (
            100.0 * unseen_seed_crisis_precision
        ),
        "unseen_seed_crisis_recall_gate_passed": dynamics_checks[
            "unseen_seed_crisis_recall_at_least_50pct"
        ],
        "unseen_seed_crisis_precision_gate_passed": dynamics_checks[
            "unseen_seed_crisis_precision_at_least_50pct"
        ],
        "economic_dynamics_gate_passed": dynamics_passed,
        "unseen_seed_count": len(args.validation_seeds),
        "unseen_seed_first": int(args.validation_seeds[0]),
        "unseen_seed_last": int(args.validation_seeds[-1]),
        "unseen_seed_set_sha256": sha256(
            ",".join(map(str, args.validation_seeds)).encode("utf-8")
        ).hexdigest(),
        "gpu": {
            "name": torch.cuda.get_device_name(0),
            "cuda_device": "cuda:0",
        },
        "calibrated_parameters": {
            name: float(physical_candidate[index])
            for name, index in zip(
                result["parameter_names"],
                result["parameter_indices"],
                strict=True,
            )
        },
        "code_sha256": code_hashes,
        "regime_detection": {
            "schema": "four_stage_causal_regime_v1",
            "labels": certificate_regime_labels,
            "tick_counts": certificate_regime_counts,
            "transition_count": certificate_regime_transitions,
            "calm_price_process": "discrete_geometric_brownian_motion",
        },
        "economic_baseline": {
            "balanced_nrmse": baseline_nrmse,
            "average_accuracy_percent": baseline_accuracy,
        },
        "calibrated_winner": {
            "balanced_nrmse": unseen_nrmse,
            "average_accuracy_percent": unseen_accuracy,
            "minimum_target_accuracy_percent": minimum_target_accuracy,
        },
        "improvement": {
            "accuracy_percentage_points": accuracy_gain,
            "balanced_nrmse_reduction": nrmse_reduction,
        },
        "economic_dynamics": {
            "checks": dynamics_checks,
            "precrisis_max_default_share": precrisis_default_share,
            "calm_price_return_mean": calm_return_mean,
            "calm_price_return_standard_deviation": calm_return_std,
            "calm_price_return_lag1_autocorrelation": (
                calm_return_lag1_autocorrelation
            ),
            "calm_mechanism_weight_maximum": calm_mechanism_max,
            "asset_trough_tick": asset_trough_tick,
            "systemic_crisis_onset_tick": crisis_onset_for_style,
            "calm_max_absolute_deviation": {
                "secured_financing": float(calm_max_deviation[0]),
                "aggregate_assets": float(calm_max_deviation[1]),
                "aggregate_equity": float(calm_max_deviation[2]),
                "aggregate_leverage": float(calm_max_deviation[3]),
            },
            "target_scoring_alignment": target_scoring_summary,
            "post_gfc_recovery": {
                "window_start_tick": recovery_start_tick,
                "window_start_date": (
                    str(certificate_dates[recovery_start_tick])[:10]
                    if (
                        0 <= recovery_start_tick
                        < len(certificate_dates)
                    )
                    else ""
                ),
                "window_end_tick": max(
                    recovery_start_tick, recovery_stop_tick - 1
                ),
                "window_end_date": (
                    str(certificate_dates[recovery_stop_tick - 1])[:10]
                    if (
                        recovery_stop_tick > 0
                        and recovery_stop_tick <= len(certificate_dates)
                    )
                    else ""
                ),
                "median_crisis_gap_closed_by_variable": {
                    variable: float(
                        official_median_recovery_gap_closure[index]
                    )
                    for index, variable in enumerate(
                        (
                            "secured_financing",
                            "aggregate_assets",
                            "aggregate_equity",
                            "aggregate_leverage",
                        )
                    )
                },
                "median_post_score_leverage_peak_change": (
                    official_median_post_score_leverage_peak
                ),
                "p95_post_score_leverage_peak_change": (
                    official_p95_post_score_leverage_peak
                ),
                "median_full_horizon_post_score_leverage_peak_change": (
                    median_full_horizon_post_score_leverage_peak
                ),
                "p95_full_horizon_post_score_leverage_peak_change": (
                    p95_full_horizon_post_score_leverage_peak
                ),
                "median_terminal_absolute_leverage_deviation": (
                    official_median_terminal_absolute_leverage_deviation
                ),
                "p95_terminal_absolute_leverage_deviation": (
                    official_p95_terminal_absolute_leverage_deviation
                ),
                "official_recovery_seed_count": (
                    len(args.validation_seeds)
                    if large_sample_recovery_available
                    else len(dynamic_seeds)
                ),
            },
        },
        "targets": [
            {
                "target_name": name,
                "observed": float(observed_values[index]),
                "economic_baseline_mean": float(baseline_means[index]),
                "economic_baseline_p05": float(baseline_p05[index]),
                "economic_baseline_p95": float(baseline_p95[index]),
                "calibrated_mean": float(simulated_means[index]),
                "calibrated_p05": float(simulated_p05[index]),
                "calibrated_p95": float(simulated_p95[index]),
                "economic_baseline_normalised_error": float(
                    baseline_errors[index]
                ),
                "calibrated_normalised_error": float(
                    normalised_errors[index]
                ),
            }
            for index, name in enumerate(names)
        ],
    }
    verification_path = data_root / "calibration_accuracy_verification.json"
    verification_path.write_text(
        json.dumps(verification, indent=2), encoding="utf-8"
    )
    figure_root.mkdir(parents=True, exist_ok=True)
    proof_figure = figure_root / "00_observable_accuracy_improvement.png"
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    model_labels = ["Economic baseline", "Calibrated winner"]
    axes[0, 0].bar(
        model_labels, [baseline_accuracy, unseen_accuracy],
        color=["#8c8c8c", "#24557a"],
    )
    axes[0, 0].axhline(
        minimum_accuracy, color="#c23b33", linestyle="--",
        label=f"Required minimum ({minimum_accuracy:.0f}%)",
    )
    axes[0, 0].axhline(
        50.0, color="#3d7f4e", linestyle=":",
        label="Preferred level (50%)",
    )
    axes[0, 0].set(
        title="Unseen-seed balanced average accuracy",
        ylabel="Accuracy (%)",
    )
    axes[0, 0].legend(frameon=False)
    axes[0, 1].bar(
        model_labels, [baseline_nrmse, unseen_nrmse],
        color=["#8c8c8c", "#24557a"],
    )
    axes[0, 1].set(
        title="Unseen-seed balanced normalised RMSE",
        ylabel="NRMSE (lower is better)",
    )
    x = np.arange(len(names))
    width = 0.36
    axes[1, 0].bar(
        x - width / 2, baseline_errors, width,
        label="Economic baseline", color="#8c8c8c",
    )
    axes[1, 0].bar(
        x + width / 2, normalised_errors, width,
        label="Calibrated winner", color="#24557a",
    )
    axes[1, 0].axhline(0.0, color="black", linewidth=0.8)
    axes[1, 0].axhline(1.0, color="#c23b33", linestyle="--")
    axes[1, 0].axhline(-1.0, color="#c23b33", linestyle="--")
    axes[1, 0].set_xticks(
        x, [name.replace("_", " ") for name in names],
        rotation=20, ha="right",
    )
    axes[1, 0].set(
        title="Normalised target residuals",
        ylabel="Normalised error",
    )
    axes[1, 0].legend(frameon=False)
    for index, name in enumerate(names):
        axes[1, 1].plot(
            [0, 1],
            [baseline_means[index], simulated_means[index]],
            marker="o",
            label=name.replace("_", " "),
        )
        axes[1, 1].scatter(
            [1], [observed_values[index]], marker="D", color="black",
            s=28, zorder=4,
        )
    axes[1, 1].scatter(
        [], [], marker="D", color="black", s=28, label="Observed value"
    )
    axes[1, 1].set_xticks([0, 1], model_labels)
    axes[1, 1].set(
        title="Movement from baseline toward observed targets",
        ylabel="Crisis outcome",
    )
    axes[1, 1].legend(frameon=False, fontsize=8)
    for axis in axes.flat:
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle(
        "Observable improvement from CUDA ABM calibration "
        f"({len(args.validation_seeds):,} unseen seeds)"
    )
    fig.text(
        0.5, 0.01,
        "Economic-dynamics checks: "
        f"{'PASS' if dynamics_passed else 'FAIL'}; "
        "all-target tolerance: "
        f"{'PASS' if target_balance_passed else 'FAIL'}; "
        f"pre-crisis default share={precrisis_default_share:.3f}; "
        f"asset trough tick={asset_trough_tick} "
        f"(crisis onset={crisis_onset_for_style})",
        ha="center", fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    fig.savefig(proof_figure, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(
        "UNSEEN-SEED VALIDATION: "
        f"balanced NRMSE={unseen_nrmse:.4f}, "
        f"average accuracy={unseen_accuracy:.1f}% "
        f"(weakest target={minimum_target_accuracy:.1f}%) "
        f"(baseline={baseline_accuracy:.1f}%, "
        f"gain={accuracy_gain:+.1f} percentage points) "
        f"across {len(args.validation_seeds):,} seeds; "
        f"accuracy gate={'PASS' if accuracy_passed else 'FAIL'}, "
        "all-target tolerance="
        f"{'PASS' if target_balance_passed else 'FAIL'} "
        f"(max |normalised residual|="
        f"{maximum_absolute_normalised_error:.3f}), "
        f"dynamics gate={'PASS' if dynamics_passed else 'FAIL'}.",
        flush=True,
    )
    print(
        "RECOVERY/PLAUSIBILITY VALIDATION: "
        "median crisis-gap closure="
        + ", ".join(
            f"{variable}="
            f"{100.0 * official_median_recovery_gap_closure[index]:.1f}%"
            for index, variable in enumerate(
                ("secured", "assets", "equity", "leverage")
            )
        )
        + "; full-horizon post-score leverage peak "
        f"median="
        f"{100.0 * median_full_horizon_post_score_leverage_peak:.1f}%, "
        f"p95={100.0 * p95_full_horizon_post_score_leverage_peak:.1f}% "
        "(first-recovery-year peak "
        f"median={100.0 * official_median_post_score_leverage_peak:.1f}%, "
        f"p95={100.0 * official_p95_post_score_leverage_peak:.1f}%); "
        "early-recovery terminal absolute leverage deviation "
        f"median="
        f"{100.0 * official_median_terminal_absolute_leverage_deviation:.1f}%, "
        f"p95="
        f"{100.0 * official_p95_terminal_absolute_leverage_deviation:.1f}%; "
        f"recovery seeds="
        f"{len(args.validation_seeds) if large_sample_recovery_available else len(dynamic_seeds):,}; "
        f"gate={'PASS' if dynamics_passed else 'FAIL'}.",
        flush=True,
    )

    aggregates = validation.aggregate_snapshots.detach().cpu().numpy()
    if (
        aggregates.ndim != 3
        or aggregates.shape[0] == 0
        or aggregates.shape[1] < 2
        or aggregates.shape[2] < 4
    ):
        raise RuntimeError(
            "Final validation returned no usable dynamic paths "
            f"(aggregate snapshot shape={aggregates.shape}). "
            "Refusing to save empty calibration figures."
        )
    if not np.isfinite(aggregates).any(axis=(0, 1)).all():
        raise RuntimeError(
            "Final validation contains an aggregate variable with no finite "
            "time-series observations. Refusing to save empty figures."
        )
    aggregate_names = [
        "secured_financing", "aggregate_assets", "aggregate_equity", "aggregate_leverage"
    ]
    dynamic_dates = list(
        compiled.get("dates", [])
    )[: aggregates.shape[1]]
    dynamic_rows = []
    for seed_index, seed in enumerate(dynamic_seeds):
        for tick in range(aggregates.shape[1]):
            for variable_index, variable in enumerate(aggregate_names):
                dynamic_rows.append({
                    "seed": seed,
                    "tick": tick,
                    "date": (
                        dynamic_dates[tick]
                        if tick < len(dynamic_dates)
                        else ""
                    ),
                    "variable": variable,
                    "value": aggregates[seed_index, tick, variable_index],
                })
    dynamic_path = data_root / "unseen_seed_dynamic_paths.csv"
    pd.DataFrame(dynamic_rows).to_csv(dynamic_path, index=False)

    target_by_name = targets.set_index("target_name")["observed_value"].astype(float)
    target_alignment_rows = []
    target_alignment_summary_rows = []
    for target_index, target_name in enumerate(style_target_names):
        target_score_ticks = style_scored_ticks[:, target_index]
        score_tick_q25, score_tick_median, score_tick_q75 = np.quantile(
            target_score_ticks, [0.25, 0.50, 0.75]
        )
        for seed_index, seed in enumerate(dynamic_seeds):
            score_tick = int(target_score_ticks[seed_index])
            raw_change = float(
                style_scored_changes[seed_index, target_index]
            )
            reported_value = (
                -raw_change
                if target_name == "equity_depletion"
                else raw_change
            )
            target_alignment_rows.append({
                "seed": int(seed),
                "target_name": target_name,
                "scoring_statistic": (
                    "pre_crisis_mean_to_acute_window_minimum"
                ),
                "scored_tick": score_tick,
                "scored_date": (
                    dynamic_dates[score_tick]
                    if score_tick < len(dynamic_dates)
                    else ""
                ),
                "raw_level_change": raw_change,
                "reported_target_value": reported_value,
                "observed_target_value": float(
                    target_by_name[target_name]
                ),
            })
        median_tick = int(round(score_tick_median))
        target_alignment_summary_rows.append({
            "target_name": target_name,
            "scoring_statistic": (
                "pre_crisis_mean_to_seed_specific_acute_window_minimum"
            ),
            "scored_tick_q25": float(score_tick_q25),
            "scored_tick_median": float(score_tick_median),
            "scored_tick_q75": float(score_tick_q75),
            "scored_date_median": (
                dynamic_dates[median_tick]
                if median_tick < len(dynamic_dates)
                else ""
            ),
            "dynamic_unseen_seed_count": len(dynamic_seeds),
        })
    target_alignment_path = (
        data_root / "target_scoring_alignment_by_unseen_seed.csv"
    )
    pd.DataFrame(target_alignment_rows).to_csv(
        target_alignment_path, index=False
    )
    target_alignment_summary_path = (
        data_root / "target_scoring_alignment_summary.csv"
    )
    pd.DataFrame(target_alignment_summary_rows).to_csv(
        target_alignment_summary_path, index=False
    )
    endpoint_targets = [
        float(target_by_name["secured_financing_contraction"]),
        float(target_by_name["aggregate_asset_contraction"]),
        -float(target_by_name["equity_depletion"]),
        float(target_by_name["leverage_contraction"]),
    ]
    titles = [
        "Panel A. Secured financing", "Panel B. Aggregate assets",
        "Panel C. Equity", "Panel D. Leverage",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True)
    ticks = np.arange(aggregates.shape[1])
    baseline_slice = runner._window_slice(compiled, "pre_crisis_baseline")
    acute_slice = runner._window_slice(compiled, "acute_crisis")
    crisis_flags = compiled.get("crisis_indicator")
    crisis_onset = (
        int(torch.nonzero(crisis_flags, as_tuple=False)[0])
        if isinstance(crisis_flags, torch.Tensor) and bool(crisis_flags.any())
        else int(acute_slice.start or 0)
    )
    acute_start = int(acute_slice.start or crisis_onset)
    calibration_endpoint = min(
        int((acute_slice.stop or len(ticks)) - 1),
        len(ticks) - 1,
    )
    for index, ax in enumerate(axes.flat):
        values = aggregates[:, :, index]
        baseline = values[:, baseline_slice].mean(axis=1, keepdims=True)
        changes = values / np.clip(baseline, 1e-12, None) - 1.0
        mean = changes.mean(axis=0)
        low, high = np.quantile(changes, [0.025, 0.975], axis=0)
        ax.plot(ticks, mean, linewidth=1.8, label="Unseen-seed mean")
        ax.fill_between(ticks, low, high, alpha=0.22, label="95% simulation interval")
        ax.axhline(
            endpoint_targets[index], color="#c23b33", linestyle="--",
            label="Empirical event-window target",
        )
        score_ticks = style_scored_ticks[:, index]
        score_tick_q25, event_extreme_tick, score_tick_q75 = np.quantile(
            score_ticks, [0.25, 0.50, 0.75]
        )
        event_extreme_tick = int(round(event_extreme_tick))
        scored_changes = changes[
            np.arange(changes.shape[0]), score_ticks
        ]
        ax.axvspan(
            score_tick_q25,
            score_tick_q75,
            color="#24557a",
            alpha=0.08,
            label="Scored-tick IQR" if index == 0 else None,
        )
        ax.axvline(
            event_extreme_tick,
            color="#24557a",
            linestyle="--",
            linewidth=1.1,
            label="Median scored tick" if index == 0 else None,
        )
        ax.scatter(
            [event_extreme_tick], [np.median(scored_changes)],
            marker="o", facecolors="white", edgecolors="#24557a",
            linewidths=1.4, s=42, zorder=5,
            label=(
                "Median seed-specific scored extreme"
                if index == 0 else None
            ),
        )
        ax.axvline(
            crisis_onset, color="#8b6f47", linestyle=":",
            label="Systemic-crisis regime" if index == 0 else None,
        )
        ax.axvline(
            acute_start, color="#815ac0", linestyle=":",
            label="Acute calibration window" if index == 0 else None,
        )
        ax.axvline(
            calibration_endpoint, color="black", linestyle=":",
            label="Calibration endpoint" if index == 0 else None,
        )
        score_date = (
            str(dynamic_dates[event_extreme_tick])[:10]
            if event_extreme_tick < len(dynamic_dates)
            else "date unavailable"
        )
        ax.set_title(
            f"{titles[index]}\n"
            f"median scored tick {event_extreme_tick} ({score_date})"
        )
        ax.set_ylabel("Change from pre-crisis baseline")
        ax.grid(alpha=0.25)
        runner.add_aligned_tick_date_axis(
            ax, dynamic_dates, len(ticks)
        )
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(
        "Dynamic adjustment of calibrated balance-sheet variables "
        "(targets are acute-window extrema)"
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    dynamic_figure = figure_root / "dynamic_adjustment_calibrated_balance_sheets.png"
    fig.savefig(dynamic_figure, dpi=220, bbox_inches="tight")
    plt.close(fig)

    recovery_variable_labels = (
        "Secured financing",
        "Aggregate assets",
        "Equity",
        "Leverage",
    )
    recovery_rows = []
    recovery_summary_rows = []
    recovery_ticks = np.arange(
        recovery_start_tick, recovery_stop_tick
    )
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True)
    for variable_index, ax in enumerate(axes.flat):
        indexed_levels = (
            100.0
            * aggregates[:, :, variable_index]
            / np.clip(style_baseline[:, :, variable_index], 1e-12, None)
        )
        recovery_indexed = indexed_levels[
            :, recovery_start_tick:recovery_stop_tick
        ]
        median, low, high = np.quantile(
            recovery_indexed, [0.50, 0.05, 0.95], axis=0
        )
        ax.plot(
            recovery_ticks,
            median,
            linewidth=1.8,
            label="Unseen-seed median",
        )
        ax.fill_between(
            recovery_ticks,
            low,
            high,
            alpha=0.20,
            label="5–95% interval",
        )
        ax.axhline(
            100.0,
            color="black",
            linestyle="--",
            linewidth=1.0,
            label="Pre-crisis baseline",
        )
        ax.axvline(
            recovery_start_tick,
            color="#2d7f5e",
            linestyle=":",
            linewidth=1.2,
            label="Recovery starts (10 March 2009)",
        )
        median_score_tick = int(round(np.median(
            style_scored_ticks[:, variable_index]
        )))
        median_score_date = (
            str(dynamic_dates[median_score_tick])[:10]
            if median_score_tick < len(dynamic_dates)
            else ""
        )
        median_gap_closed = float(
            median_recovery_gap_closure[variable_index]
        )
        ax.set_title(
            f"{recovery_variable_labels[variable_index]}\n"
            f"acute minimum t={median_score_tick} "
            f"({median_score_date}); terminal gap closed="
            f"{100.0 * median_gap_closed:.1f}%"
        )
        ax.set_ylabel("Index (pre-crisis baseline = 100)")
        ax.grid(alpha=0.25)
        runner.add_aligned_tick_date_axis(
            ax,
            dynamic_dates,
            len(ticks),
            start_tick=recovery_start_tick,
            end_tick=recovery_stop_tick,
        )
        for seed_index, seed in enumerate(dynamic_seeds):
            scored_gap = max(
                abs(style_scored_changes[
                    seed_index, variable_index
                ]),
                1e-6,
            )
            for tick in recovery_ticks:
                change = float(
                    style_changes[seed_index, tick, variable_index]
                )
                recovery_rows.append({
                    "seed": int(seed),
                    "tick": int(tick),
                    "date": (
                        dynamic_dates[tick]
                        if tick < len(dynamic_dates)
                        else ""
                    ),
                    "variable": recovery_variable_labels[variable_index],
                    "indexed_level": float(
                        indexed_levels[seed_index, tick]
                    ),
                    "change_from_precrisis_baseline": change,
                    "gap_closed_from_scored_acute_minimum": (
                        1.0 - abs(change) / scored_gap
                    ),
                })
        recovery_summary_rows.append({
            "variable": recovery_variable_labels[variable_index],
            "median_scored_tick": median_score_tick,
            "median_scored_date": median_score_date,
            "median_acute_minimum_index": float(np.median(
                100.0 * (
                    1.0
                    + style_scored_changes[:, variable_index]
                )
            )),
            "median_terminal_index": float(np.median(
                100.0 * (
                    1.0
                    + terminal_recovery_changes[:, variable_index]
                )
            )),
            "median_crisis_gap_closed": median_gap_closed,
            "closes_at_least_25pct_of_crisis_gap": bool(
                median_gap_closed >= 0.25
            ),
        })
    handles, recovery_legend_labels = (
        axes.flat[0].get_legend_handles_labels()
    )
    fig.legend(
        handles,
        recovery_legend_labels,
        loc="lower center",
        ncol=4,
        frameon=False,
    )
    fig.suptitle(
        "Post-GFC normalisation after the March 2009 trough"
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    recovery_figure = (
        figure_root / "post_gfc_recovery_normalisation.png"
    )
    fig.savefig(recovery_figure, dpi=220, bbox_inches="tight")
    plt.close(fig)
    recovery_path = data_root / "post_gfc_recovery_paths.csv"
    pd.DataFrame(recovery_rows).to_csv(recovery_path, index=False)
    recovery_summary_path = (
        data_root / "post_gfc_recovery_summary.csv"
    )
    pd.DataFrame(recovery_summary_rows).to_csv(
        recovery_summary_path, index=False
    )

    regime_stage_tensor = torch.as_tensor(
        compiled.get(
            "regime_stage",
            torch.where(
                torch.as_tensor(
                    compiled.get("crisis_indicator", torch.zeros(len(ticks)))
                ).bool(),
                runner.REGIME_CRISIS,
                runner.REGIME_CALM,
            ),
        ),
        dtype=torch.int64,
    )[: len(ticks)]
    regime_confidence_tensor = torch.as_tensor(
        compiled.get("regime_confidence", compiled["condition"][:, 6]),
        dtype=torch.float64,
    )[: len(ticks)].clamp(0.0, 1.0)
    regime_age_tensor = torch.as_tensor(
        compiled.get("regime_age", torch.zeros(len(ticks))),
        dtype=torch.int64,
    )[: len(ticks)]
    regime_weight_tensor = runner.regime_mechanism_weight(
        regime_stage_tensor,
        regime_confidence_tensor,
        regime_age_tensor,
    )
    regime_volatility_tensor = runner.regime_volatility_multiplier(
        regime_stage_tensor
    )
    regime_labels = list(
        compiled.get("regime_labels", runner.REGIME_NAMES)
    )
    public_probability = torch.as_tensor(
        compiled["condition"][: len(ticks), 6], dtype=torch.float64
    )
    regime_time_step_days = torch.as_tensor(
        compiled.get("time_step_days", torch.ones(len(ticks))),
        dtype=torch.float64,
    )[: len(ticks)].clamp(1.0, 10.0)
    regime_frame = pd.DataFrame({
        "tick": ticks,
        "date": list(compiled.get("dates", []))[: len(ticks)],
        "regime_code": regime_stage_tensor.numpy(),
        "regime": [
            regime_labels[int(code)]
            for code in regime_stage_tensor.tolist()
        ],
        "regime_confidence": regime_confidence_tensor.numpy(),
        "regime_age_ticks": regime_age_tensor.numpy(),
        "public_crisis_probability": public_probability.numpy(),
        "mechanism_weight": regime_weight_tensor.numpy(),
        "brownian_volatility_multiplier": (
            regime_volatility_tensor.numpy()
        ),
        "calendar_time_step_days": regime_time_step_days.numpy(),
        "brownian_effective_sigma": (
            0.001
            * regime_volatility_tensor
            * regime_time_step_days.sqrt()
        ).numpy(),
    })
    regime_frame["regime_transition"] = (
        regime_frame["regime_code"].ne(
            regime_frame["regime_code"].shift(1)
        )
    )
    regime_path = data_root / "detected_crisis_regime_paths.csv"
    regime_frame.to_csv(regime_path, index=False)

    regime_colours = {
        "calm": "#d9f0d3",
        "buildup": "#fee08b",
        "crisis": "#fc8d59",
        "recovery": "#91bfdb",
    }

    def shade_regimes(axis) -> None:
        starts = regime_frame.index[
            regime_frame["regime_transition"]
        ].tolist()
        for start, stop in zip(starts, starts[1:] + [len(regime_frame)]):
            label = str(regime_frame.loc[start, "regime"])
            axis.axvspan(
                start,
                stop - 1,
                color=regime_colours.get(label, "#eeeeee"),
                alpha=0.16,
                linewidth=0,
            )

    fig, axes = plt.subplots(3, 1, figsize=(16, 11), sharex=True)
    axes[0].plot(
        ticks,
        regime_frame["public_crisis_probability"],
        label="Observed crisis probability",
        linewidth=1.5,
    )
    axes[0].plot(
        ticks,
        regime_frame["regime_confidence"],
        label="Detected-stage confidence",
        linewidth=1.4,
    )
    axes[0].plot(
        ticks,
        regime_frame["mechanism_weight"],
        label="Behavioural mechanism weight",
        linewidth=1.6,
    )
    axes[0].set(
        title="Observed evidence and stage-conditioned mechanism intensity",
        ylabel="Probability / weight",
    )
    axes[0].legend(frameon=False, ncol=3)
    axes[1].step(
        ticks,
        regime_frame["regime_code"],
        where="post",
        linewidth=1.8,
        color="#313695",
    )
    axes[1].set_yticks(
        range(len(regime_labels)),
        [label.title() for label in regime_labels],
    )
    axes[1].set(
        title="Causally detected market regime",
        ylabel="Detected stage",
    )
    aggregate_changes = (
        aggregates
        / np.clip(aggregates[:, :1, :], 1e-12, None)
        - 1.0
    )
    for index, label in enumerate(
        ("Secured financing", "Assets", "Equity", "Leverage")
    ):
        axes[2].plot(
            ticks,
            aggregate_changes[:, :, index].mean(axis=0),
            linewidth=1.3,
            label=label,
        )
    axes[2].axhline(0.0, color="black", linewidth=0.8)
    axes[2].set(
        title="Stage-conditioned simulated balance-sheet response",
        xlabel="Simulation tick",
        ylabel="Change from start",
    )
    axes[2].legend(frameon=False, ncol=4)
    for axis in axes:
        shade_regimes(axis)
        axis.grid(alpha=0.22)
        runner.add_aligned_tick_date_axis(
            axis, dynamic_dates, len(ticks)
        )
    fig.suptitle(
        "Detected crisis stage and instance-conditioned CUDA ABM dynamics"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    regime_figure = figure_root / "26_detected_crisis_stage_and_model_fit.png"
    fig.savefig(regime_figure, dpi=220, bbox_inches="tight")
    plt.close(fig)

    grid = np.linspace(0.0, 1.0, args.response_grid)
    response_candidates = candidate.expand(
        len(result["parameter_indices"]) * len(grid), -1
    ).clone()
    response_meta = []
    row = 0
    for parameter_index, parameter_name in zip(
        result["parameter_indices"], result["parameter_names"]
    ):
        for value in grid:
            response_candidates[row, parameter_index] = float(value)
            response_meta.append((parameter_name, float(value)))
            row += 1
    print(
        "FINAL VALIDATION PHASE 3/3: evaluating "
        f"{len(response_candidates):,} parameter-response candidates on "
        f"{min(4, len(args.validation_seeds))} unseen seeds through tick "
        f"{endpoint_ticks:,}.",
        flush=True,
    )
    response = runner.run_batch(
        compiled,
        response_candidates,
        args.validation_seeds[: min(4, len(args.validation_seeds))],
        ticks=endpoint_ticks,
        empirical_target_manifest=str(args.target_manifest),
        stochastic=True,
        progress_interval_ticks=100,
        progress_label="Final validation phase 3/3",
    )
    response_moments = response.moments.detach().cpu().numpy().reshape(
        len(response_candidates), -1, len(names)
    )
    response_rows = []
    for candidate_index, (parameter_name, normalised_value) in enumerate(response_meta):
        for seed_index in range(response_moments.shape[1]):
            for target_index, target_name in enumerate(names):
                response_rows.append({
                    "parameter": parameter_name,
                    "normalised_parameter_value": normalised_value,
                    "seed": args.validation_seeds[seed_index],
                    "target_name": target_name,
                    "simulated_value": response_moments[candidate_index, seed_index, target_index],
                })
    response_path = data_root / "parameter_target_response_curves.csv"
    response_frame = pd.DataFrame(response_rows)
    response_frame.to_csv(response_path, index=False)

    response_rows_count = int(np.ceil(len(result["parameter_names"]) / 2))
    fig, axes = plt.subplots(
        response_rows_count, 2,
        figsize=(16, 5 * response_rows_count),
        sharex=True,
        squeeze=False,
    )
    observed_map = targets.set_index("target_name")["observed_value"].astype(float)
    scale_map = targets.set_index("target_name")["normalisation_scale"].astype(float)
    for ax, parameter_name in zip(axes.flat, result["parameter_names"]):
        subset = response_frame.loc[response_frame["parameter"].eq(parameter_name)]
        for target_name in names:
            local = subset.loc[subset["target_name"].eq(target_name)]
            grouped = local.groupby("normalised_parameter_value")["simulated_value"]
            mean = grouped.mean()
            low = grouped.quantile(0.025)
            high = grouped.quantile(0.975)
            normalised_mean = (mean - observed_map[target_name]) / scale_map[target_name]
            normalised_low = (low - observed_map[target_name]) / scale_map[target_name]
            normalised_high = (high - observed_map[target_name]) / scale_map[target_name]
            ax.plot(mean.index, normalised_mean, label=target_name.replace("_", " "))
            ax.fill_between(mean.index, normalised_low, normalised_high, alpha=0.12)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(parameter_name.replace("_", " "))
        ax.set_ylabel("Normalised simulated target")
        ax.grid(alpha=0.25)
    for ax in list(axes.flat)[len(result["parameter_names"]):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Normalised parameter value")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Empirical-target responses to identified parameters")
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    response_figure = figure_root / "empirical_target_parameter_responses.png"
    fig.savefig(response_figure, dpi=220, bbox_inches="tight")
    plt.close(fig)
    additional = build_extended_calibration_figures(
        plt=plt,
        np=np,
        pd=pd,
        torch=torch,
        runner=runner,
        compiled=compiled,
        candidate=candidate,
        validation=validation,
        validation_summary=validation_summary,
        dynamic_seeds=dynamic_seeds,
        targets=targets,
        names=names,
        aggregates=aggregates,
        response_frame=response_frame,
        args=args,
        result=result,
        data_root=data_root,
        figure_root=figure_root,
    )
    return {
        "figures": [
            str(proof_figure), str(dynamic_figure),
            str(recovery_figure), str(response_figure), str(regime_figure),
            *additional["figures"],
        ],
        "data": [
            str(validation_path), str(fit_summary_path),
            str(comparison_path), str(verification_path), str(dynamic_path),
            str(target_alignment_path),
            str(target_alignment_summary_path),
            str(large_sample_recovery_path),
            str(recovery_path), str(recovery_summary_path),
            str(response_path), str(regime_path), *additional["data"],
        ],
        "baseline_balanced_nrmse": baseline_nrmse,
        "baseline_average_accuracy_percent": baseline_accuracy,
        "balanced_nrmse": unseen_nrmse,
        "average_accuracy_percent": unseen_accuracy,
        "minimum_target_accuracy_percent": minimum_target_accuracy,
        "accuracy_gain_percentage_points": accuracy_gain,
        "minimum_accuracy_percent": minimum_accuracy,
        "accuracy_gate_passed": accuracy_passed,
        "unseen_seed_crisis_recall_percent": 100.0 * unseen_seed_crisis_recall,
        "unseen_seed_crisis_precision_percent": (
            100.0 * unseen_seed_crisis_precision
        ),
        "economic_dynamics_gate_passed": dynamics_passed,
        "economic_dynamics_checks": dynamics_checks,
        "validation_gate_passed": validation_passed,
    }


def build_extended_calibration_figures(
    *, plt, np, pd, torch, runner, compiled, candidate, validation, targets,
    validation_summary, dynamic_seeds, names, aggregates, response_frame,
    args, result, data_root, figure_root,
) -> dict[str, list[str]]:
    """Build the 18 dissertation robustness and mechanism figures."""
    from importlib import import_module

    schema = import_module("07_ABM.cuda_backend.schema")
    A, J, E = schema.AgentFeature, schema.AssetFeature, schema.ExposureFeature
    figure_root.mkdir(parents=True, exist_ok=True)
    data_root.mkdir(parents=True, exist_ok=True)
    figures: list[str] = []
    data_paths: list[str] = []
    manifest: list[dict] = []

    def save(fig, filename: str, title: str, source: str) -> None:
        path = figure_root / filename
        fig.savefig(path, dpi=220, bbox_inches="tight")
        plt.close(fig)
        figures.append(str(path))
        manifest.append({"figure": filename, "title": title, "source_data": source})

    def export(frame, filename: str):
        path = data_root / filename
        frame.to_csv(path, index=False)
        data_paths.append(str(path))
        return path

    full = validation.full_snapshots
    if not full:
        raise RuntimeError("Extended figures require capture_full_state=True.")
    asset = full["asset"].detach().cpu().numpy()
    agent = full["agent"].detach().cpu().numpy()
    holdings = full["holdings"].detach().cpu().numpy()
    exposure = full["exposure"].detach().cpu().numpy()
    nseed, ntick = asset.shape[:2]
    if nseed == 0 or ntick < 2 or aggregates.shape[:2] != (nseed, ntick):
        raise RuntimeError(
            "Extended calibration figures require aligned, non-empty full-state "
            f"and aggregate paths; full-state={(nseed, ntick)}, "
            f"aggregates={aggregates.shape[:2]}."
        )
    ticks = np.arange(ntick)
    aligned_dates = list(compiled.get("dates", []))[:ntick]
    asset_ids = [str(x) for x in compiled.get("asset_ids", range(asset.shape[2]))]
    agent_ids = [str(x) for x in compiled.get("agent_ids", range(agent.shape[2]))]
    observed = targets.set_index("target_name")["observed_value"].astype(float)
    scales = targets.set_index("target_name")["normalisation_scale"].astype(float)

    # 1. observed versus simulated time-series paths.
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True)
    endpoint = [
        observed["secured_financing_contraction"], observed["aggregate_asset_contraction"],
        -observed["equity_depletion"], observed["leverage_contraction"],
    ]
    labels = ["Secured financing", "Aggregate assets", "Equity", "Leverage"]
    baseline_slice = runner._window_slice(compiled, "pre_crisis_baseline")
    acute_slice = runner._window_slice(compiled, "acute_crisis")
    crisis_flags = compiled.get("crisis_indicator")
    crisis_onset = (
        int(torch.nonzero(crisis_flags, as_tuple=False)[0])
        if isinstance(crisis_flags, torch.Tensor) and bool(crisis_flags.any())
        else int(acute_slice.start or 0)
    )
    acute_start = int(acute_slice.start or crisis_onset)
    calibration_endpoint = min(
        int((acute_slice.stop or ntick) - 1),
        ntick - 1,
    )
    target_score_ticks = runner.empirical_target_scored_ticks(
        torch.as_tensor(aggregates, dtype=torch.float64),
        names,
        acute_slice,
    ).cpu().numpy()
    time_rows = []
    for k, ax in enumerate(axes.flat):
        baseline = aggregates[:, baseline_slice, k].mean(
            axis=1, keepdims=True
        )
        change = aggregates[:, :, k] / np.clip(baseline, 1e-12, None) - 1
        median, low, high = np.quantile(change, [0.5, 0.05, 0.95], axis=0)
        ax.plot(ticks, median, label="Simulated median")
        ax.fill_between(ticks, low, high, alpha=.2, label="5–95% interval")
        ax.axhline(
            endpoint[k], color="crimson", ls="--",
            label="Observed event-window target",
        )
        score_tick_q25, event_extreme_tick, score_tick_q75 = np.quantile(
            target_score_ticks[:, k], [0.25, 0.50, 0.75]
        )
        event_extreme_tick = int(round(event_extreme_tick))
        seed_scored_values = change[
            np.arange(change.shape[0]), target_score_ticks[:, k]
        ]
        ax.axvspan(
            score_tick_q25,
            score_tick_q75,
            color="#24557a",
            alpha=0.08,
            label="Scored-tick IQR" if k == 0 else None,
        )
        ax.axvline(
            event_extreme_tick,
            color="#24557a",
            linestyle="--",
            linewidth=1.0,
            label="Median scored tick" if k == 0 else None,
        )
        ax.scatter(
            [event_extreme_tick], [np.median(seed_scored_values)],
            marker="o", facecolors="white", edgecolors="#24557a",
            linewidths=1.2, s=34, zorder=5,
            label=(
                "Median seed-specific scored extreme"
                if k == 0 else None
            ),
        )
        ax.axvline(
            crisis_onset, color="#8b6f47", ls=":",
            label="Systemic-crisis regime" if k == 0 else None,
        )
        ax.axvline(
            acute_start, color="#815ac0", ls=":",
            label="Acute calibration window" if k == 0 else None,
        )
        ax.axvline(
            calibration_endpoint, color="black", ls=":",
            label="Calibration endpoint" if k == 0 else None,
        )
        score_date = (
            str(aligned_dates[event_extreme_tick])[:10]
            if event_extreme_tick < len(aligned_dates)
            else ""
        )
        ax.set_title(
            f"{labels[k]}\nmedian scored tick "
            f"{event_extreme_tick} ({score_date})"
        )
        ax.grid(alpha=.25)
        runner.add_aligned_tick_date_axis(
            ax, aligned_dates, ntick
        )
        for t in ticks:
            time_rows.append({
                "tick": t,
                "date": aligned_dates[t] if t < len(aligned_dates) else "",
                "variable": labels[k], "median": median[t],
                "p05": low[t], "p95": high[t],
                "observed_event_window_target": endpoint[k],
                "target_statistic": "acute_window_minimum",
                "scored_tick_q25": float(score_tick_q25),
                "scored_tick_median": float(event_extreme_tick),
                "scored_tick_q75": float(score_tick_q75),
                "scored_date_median": score_date,
            })
    fig.suptitle(
        "Observed event-window targets and simulated time-series paths"
    )
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, .05, 1, .96))
    time_path = export(pd.DataFrame(time_rows), "observed_simulated_time_series.csv")
    save(fig, "08_observed_vs_simulated_time_series.png",
         "Observed versus simulated time-series paths", time_path.name)

    # 2. normalised asset-price paths.
    prices = asset[..., int(J.PRICE)]
    indexed = prices / np.clip(prices[:, :1], 1e-12, None) * 100
    fig, ax = plt.subplots(figsize=(14, 7))
    price_rows = []
    for j, asset_id in enumerate(asset_ids):
        med = np.median(indexed[:, :, j], axis=0)
        ax.plot(ticks, med, lw=1.2, label=asset_id)
        for t, value in enumerate(med):
            price_rows.append({
                "tick": t,
                "date": aligned_dates[t] if t < len(aligned_dates) else "",
                "asset": asset_id,
                "median_index": value,
            })
    ax.set(title="Normalised simulated asset-price paths", ylabel="Index (start=100)")
    runner.add_aligned_tick_date_axis(ax, aligned_dates, ntick)
    ax.grid(alpha=.25); ax.legend(ncol=2, fontsize=8)
    price_path = export(pd.DataFrame(price_rows), "normalised_asset_price_paths.csv")
    save(fig, "09_normalised_asset_price_paths.png", "Normalised asset-price paths", price_path.name)

    # 3. calibration versus unseen-validation fit.
    candidates_log = pd.read_csv(result["log_path"])
    final_generation = candidates_log["generation"].max()
    calibration_fit = candidates_log.loc[candidates_log["generation"].eq(final_generation)]
    calibration_means = calibration_fit.groupby("candidate")["loss"].mean()
    validation_loss = validation_summary.replica_loss.detach().cpu().numpy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].boxplot(calibration_means.dropna()); axes[0].set_title("Final-generation calibration losses")
    axes[1].boxplot(validation_loss[np.isfinite(validation_loss)]); axes[1].set_title("Best candidate: unseen-seed losses")
    for ax in axes: ax.set_ylabel("Objective loss"); ax.grid(alpha=.25)
    cv_path = export(pd.DataFrame({
        "sample": ["calibration"] * len(calibration_means) + ["validation"] * len(validation_loss),
        "loss": [*calibration_means.tolist(), *validation_loss.tolist()],
    }), "calibration_vs_validation_fit.csv")
    fig.suptitle("Calibration versus unseen-validation fit")
    save(fig, "10_calibration_vs_unseen_validation_fit.png",
         "Calibration versus unseen-validation fit", cv_path.name)

    # 4. loss distribution across seeds.
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.violinplot([validation_loss[np.isfinite(validation_loss)]], showmeans=True, showextrema=True)
    ax.set_xticks([1], ["Calibrated candidate"]); ax.set_ylabel("Loss")
    ax.set_title("Loss distribution across unseen seeds"); ax.grid(alpha=.25)
    loss_path = export(pd.DataFrame({"seed": args.validation_seeds, "loss": validation_loss}),
                       "unseen_seed_loss_distribution.csv")
    save(fig, "11_loss_distribution_across_seeds.png", "Loss distribution across seeds", loss_path.name)

    # 5. target contribution to total loss.
    sim = validation_summary.moments.detach().cpu().numpy()
    contributions = ((sim - targets["observed_value"].to_numpy()) /
                     targets["normalisation_scale"].to_numpy()) ** 2
    contribution_mean = contributions.mean(axis=0)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar([n.replace("_", " ") for n in names], contribution_mean)
    ax.set(title="Target contribution to total calibration loss", ylabel="Mean squared normalised error")
    ax.tick_params(axis="x", rotation=25); ax.grid(axis="y", alpha=.25)
    contribution_path = export(pd.DataFrame({"target": names, "mean_contribution": contribution_mean}),
                               "target_loss_contributions.csv")
    save(fig, "12_target_contribution_to_total_loss.png",
         "Target contribution to total loss", contribution_path.name)

    # 6. parameter identification profiles from the response grid.
    profile = response_frame.copy()
    profile["residual2"] = profile.apply(
        lambda r: ((r.simulated_value - observed[r.target_name]) / scales[r.target_name]) ** 2, axis=1
    )
    profile_loss = profile.groupby(["parameter", "normalised_parameter_value"])["residual2"].mean().reset_index()
    profile_rows_count = int(np.ceil(len(result["parameter_names"]) / 2))
    fig, axes = plt.subplots(
        profile_rows_count, 2,
        figsize=(14, 4.5 * profile_rows_count),
        squeeze=False,
    )
    for ax, parameter in zip(axes.flat, result["parameter_names"]):
        local = profile_loss.loc[profile_loss.parameter.eq(parameter)]
        ax.plot(local.normalised_parameter_value, local.residual2, marker="o")
        ax.axvline(float(candidate[0, result["parameter_indices"][result["parameter_names"].index(parameter)]]),
                   color="crimson", ls="--")
        ax.set_title(parameter.replace("_", " ")); ax.grid(alpha=.25)
    for ax in list(axes.flat)[len(result["parameter_names"]):]:
        ax.set_visible(False)
    fig.suptitle("Parameter identification profiles")
    profile_path = export(profile_loss, "parameter_identification_profiles.csv")
    save(fig, "13_parameter_identification_profiles.png", "Parameter identification profile", profile_path.name)

    # 7. parameter trade-off heatmap among top final-generation candidates.
    normalised_cols = [f"normalised_{p}" for p in result["parameter_names"]]
    ranked = calibration_fit.groupby("candidate")["loss"].mean().nsmallest(max(5, len(calibration_means)//4)).index
    top = calibration_fit.loc[calibration_fit.candidate.isin(ranked)].drop_duplicates("candidate")
    correlation = top[normalised_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(correlation, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(normalised_cols)), result["parameter_names"], rotation=35, ha="right")
    ax.set_yticks(range(len(normalised_cols)), result["parameter_names"])
    fig.colorbar(image, ax=ax, label="Correlation"); ax.set_title("Parameter correlation among best candidates")
    corr_path = export(correlation.rename_axis("parameter").reset_index(), "parameter_tradeoff_correlation.csv")
    save(fig, "14_parameter_tradeoff_heatmap.png", "Parameter correlation or trade-off heatmap", corr_path.name)

    # 8. seed stability fan charts.
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True)
    fan_series = [
        indexed.mean(axis=2),
        (agent[..., int(A.DEFAULT_STATUS)] == 1).mean(axis=2),
        asset[..., int(J.SELL_ORDER_QUANTITY)].sum(axis=2),
        agent[..., int(A.LEVERAGE)].mean(axis=2),
    ]
    fan_labels = ["Mean asset-price index", "Default share", "Forced/sell orders", "Mean leverage"]
    fan_rows = []
    for ax, values, label in zip(axes.flat, fan_series, fan_labels):
        q05, q50, q95 = np.quantile(values, [.05, .5, .95], axis=0)
        ax.plot(ticks, q50); ax.fill_between(ticks, q05, q95, alpha=.2)
        ax.set_title(label); ax.grid(alpha=.25)
        runner.add_aligned_tick_date_axis(ax, aligned_dates, ntick)
        fan_rows.extend({
            "tick": t,
            "date": aligned_dates[t] if t < len(aligned_dates) else "",
            "variable": label,
            "p05": q05[t],
            "median": q50[t],
            "p95": q95[t],
        } for t in ticks)
    fig.suptitle("Seed stability of calibrated dynamic outcomes")
    fan_path = export(pd.DataFrame(fan_rows), "seed_stability_fan_charts.csv")
    save(fig, "15_seed_stability_dynamic_outcomes.png", "Seed stability of dynamic outcomes", fan_path.name)

    # 9. crisis transmission sequence.
    condition = compiled["condition"][:ntick].detach().cpu().numpy()
    sequence = {
        "Funding stress": condition[:, 0] if condition.shape[1] else np.zeros(ntick),
        "Mean haircut": asset[..., int(J.COLLATERAL_HAIRCUT)].mean(axis=(0, 2)),
        "Sell orders": asset[..., int(J.SELL_ORDER_QUANTITY)].sum(axis=2).mean(axis=0),
        "Inverse market depth": 1 / np.clip(asset[..., int(J.MARKET_DEPTH)].mean(axis=(0, 2)), 1e-12, None),
        "Price loss": 1 - indexed.mean(axis=(0, 2)) / 100,
        "Default share": (agent[..., int(A.DEFAULT_STATUS)] == 1).mean(axis=(0, 2)),
    }
    fig, axes = plt.subplots(3, 2, figsize=(15, 12), sharex=True)
    for ax, (label, values) in zip(axes.flat, sequence.items()):
        ax.plot(ticks, values); ax.set_title(label); ax.grid(alpha=.25)
        runner.add_aligned_tick_date_axis(ax, aligned_dates, ntick)
    fig.suptitle("Crisis transmission sequence")
    sequence_path = export(pd.DataFrame({
        "tick": ticks,
        "date": [
            aligned_dates[t] if t < len(aligned_dates) else ""
            for t in ticks
        ],
        **sequence,
    }), "crisis_transmission_sequence.csv")
    save(fig, "16_crisis_transmission_sequence.png", "Crisis transmission sequence", sequence_path.name)

    # 10. cross-asset contagion heatmap.
    returns = np.diff(np.log(np.clip(prices, 1e-12, None)), axis=1).reshape(-1, prices.shape[2])
    contagion = np.corrcoef(returns, rowvar=False)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(contagion, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(asset_ids)), asset_ids, rotation=35, ha="right")
    ax.set_yticks(range(len(asset_ids)), asset_ids); fig.colorbar(im, ax=ax)
    ax.set_title("Cross-asset return contagion")
    contagion_path = export(pd.DataFrame(contagion, index=asset_ids, columns=asset_ids).rename_axis("asset").reset_index(),
                            "cross_asset_contagion.csv")
    save(fig, "17_cross_asset_contagion_heatmap.png", "Cross-asset contagion heatmap", contagion_path.name)

    # 11. agent outcomes (individual agents; type labels retained where available).
    equity_loss = 1 - agent[:, -1, :, int(A.EQUITY)] / np.clip(agent[:, 0, :, int(A.EQUITY)], 1e-12, None)
    defaults = (agent[:, -1, :, int(A.DEFAULT_STATUS)] == 1).mean(axis=0)
    deleverage = 1 - agent[:, -1, :, int(A.LEVERAGE)] / np.clip(agent[:, 0, :, int(A.LEVERAGE)], 1e-12, None)
    agent_outcomes = pd.DataFrame({"agent": agent_ids, "equity_loss": equity_loss.mean(axis=0),
                                   "deleveraging": deleverage.mean(axis=0), "default_rate": defaults})
    fig, ax = plt.subplots(figsize=(14, 7))
    shown = agent_outcomes.sort_values("equity_loss", ascending=False).head(20)
    ax.bar(shown.agent, shown.equity_loss, label="Equity loss")
    ax.plot(shown.agent, shown.default_rate, color="crimson", marker="o", label="Default rate")
    ax.tick_params(axis="x", rotation=60); ax.legend(); ax.set_title("Agent-level crisis outcomes")
    agent_path = export(agent_outcomes, "agent_outcomes.csv")
    save(fig, "18_agent_type_outcomes.png", "Agent-type outcomes", agent_path.name)

    # 12. default and distress timing.
    default_share = (agent[..., int(A.DEFAULT_STATUS)] == 1).mean(axis=2)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(ticks, np.median(default_share, axis=0))
    ax.fill_between(ticks, *np.quantile(default_share, [.05, .95], axis=0), alpha=.2)
    ax.set(title="Default and distress timing", ylabel="Cumulative default share")
    runner.add_aligned_tick_date_axis(ax, aligned_dates, ntick)
    ax.grid(alpha=.25)
    default_path = export(pd.DataFrame({"tick": np.tile(ticks, nseed),
                                        "date": np.tile([
                                            aligned_dates[t]
                                            if t < len(aligned_dates)
                                            else ""
                                            for t in ticks
                                        ], nseed),
                                        "seed": np.repeat(dynamic_seeds, ntick),
                                        "default_share": default_share.ravel()}), "default_distress_timing.csv")
    save(fig, "19_default_and_distress_timing.png", "Default and distress timing", default_path.name)

    # 13. exposure network before crisis and at peak stress.
    edge_count = exposure.shape[2]
    side = int(np.ceil(np.sqrt(edge_count)))
    before = np.zeros((side, side)); peak = np.zeros((side, side))
    before.flat[:edge_count] = exposure[:, 0, :, int(E.VALUE)].mean(axis=0)
    peak_tick = int(np.argmax(default_share.mean(axis=0)))
    peak.flat[:edge_count] = exposure[:, peak_tick, :, int(E.VALUE)].mean(axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    peak_date = (
        aligned_dates[peak_tick]
        if peak_tick < len(aligned_dates)
        else "date unavailable"
    )
    start_date = aligned_dates[0] if aligned_dates else "date unavailable"
    for ax, matrix, title in zip(
        axes,
        [before, peak],
        [
            f"Before crisis (tick 0; {start_date})",
            f"Peak stress (tick {peak_tick}; {peak_date})",
        ],
    ):
        im = ax.imshow(matrix, cmap="magma"); ax.set_title(title); fig.colorbar(im, ax=ax)
    fig.suptitle("Bilateral exposure network intensity")
    network_path = export(pd.DataFrame({"edge": range(edge_count), "before": before.flat[:edge_count],
                                        "peak_stress": peak.flat[:edge_count]}), "network_contagion_states.csv")
    save(fig, "20_network_contagion_visualisation.png", "Network contagion visualisation", network_path.name)

    # counterfactual runs used by figures 14–17.
    diagnostic_candidates = torch.cat([
        runner.baseline_candidate().unsqueeze(0), candidate.cpu(),
        torch.rand(
            candidate.shape,
            dtype=candidate.dtype,
            generator=torch.Generator().manual_seed(2026),
        ),
    ], dim=0)
    ablation_labels = ["Baseline", "Calibrated", "Random"]
    ablation_specs = [
        ("secured_funding_withdrawal_sensitivity", "No funding withdrawal"),
        ("target_leverage_adjustment_speed", "Slow leverage response"),
        ("forced_liquidation_intensity", "Low forced liquidation"),
        ("equity_buffer_sensitivity", "No equity-buffer default channel"),
        ("market_depth_price_impact_scale", "Low market-depth price impact"),
    ]
    for parameter_name, label in ablation_specs:
        parameter_index = result["parameter_indices"][
            result["parameter_names"].index(parameter_name)
        ]
        altered = candidate.cpu().clone(); altered[0, parameter_index] = 0.0
        diagnostic_candidates = torch.cat([diagnostic_candidates, altered], dim=0)
        ablation_labels.append(label)
    diagnostic = runner.run_batch(
        compiled, diagnostic_candidates, args.validation_seeds[:min(4, len(args.validation_seeds))],
        ticks=args.ticks or None, empirical_target_manifest=str(args.target_manifest), stochastic=True,
        progress_interval_ticks=100,
        progress_label="Extended-figure counterfactual validation",
    )
    diagnostic_moments = diagnostic.moments.detach().cpu().numpy().reshape(
        len(diagnostic_candidates), -1, len(names)
    )
    diagnostic_rows = []
    for c, label in enumerate(ablation_labels):
        for s in range(diagnostic_moments.shape[1]):
            for j, name in enumerate(names):
                diagnostic_rows.append({"model": label, "seed": s, "target": name,
                                        "value": diagnostic_moments[c, s, j],
                                        "normalised_error": (diagnostic_moments[c, s, j] - observed[name]) / scales[name]})
    diagnostic_frame = pd.DataFrame(diagnostic_rows)
    diagnostic_path = export(diagnostic_frame, "baseline_ablation_diagnostics.csv")

    # 14. baseline versus calibrated.
    comparison = diagnostic_frame.loc[diagnostic_frame.model.isin(["Baseline", "Calibrated", "Random"])]
    comp = comparison.groupby(["model", "target"]).normalised_error.apply(lambda x: np.mean(np.abs(x))).unstack()
    fig, ax = plt.subplots(figsize=(12, 6)); comp.plot.bar(ax=ax)
    ax.set(title="Baseline versus calibrated model", ylabel="Mean absolute normalised error"); ax.grid(axis="y", alpha=.25)
    save(fig, "21_baseline_versus_calibrated_model.png", "Baseline versus calibrated model", diagnostic_path.name)

    # 15. ablation heatmap.
    ablation = diagnostic_frame.groupby(["model", "target"]).normalised_error.mean().unstack()
    fig, ax = plt.subplots(figsize=(12, 7)); im = ax.imshow(ablation, cmap="coolwarm", aspect="auto")
    ax.set_yticks(range(len(ablation.index)), ablation.index)
    ax.set_xticks(range(len(ablation.columns)), ablation.columns, rotation=30, ha="right")
    fig.colorbar(im, ax=ax, label="Mean normalised error"); ax.set_title("Calibration-mechanism ablation results")
    save(fig, "22_ablation_results.png", "Ablation results", diagnostic_path.name)

    # 16. stress severity curves using the identified funding-withdrawal channel.
    severity = response_frame.loc[response_frame.parameter.eq("secured_funding_withdrawal_sensitivity")]
    sev = severity.groupby(["normalised_parameter_value", "target_name"]).simulated_value.mean().reset_index()
    fig, ax = plt.subplots(figsize=(12, 7))
    for name in names:
        local = sev.loc[sev.target_name.eq(name)]
        ax.plot(local.normalised_parameter_value, local.simulated_value, marker="o", label=name)
    ax.set(title="Stress-scenario severity curves", xlabel="Normalised funding-shock sensitivity",
           ylabel="Crisis outcome"); ax.legend(); ax.grid(alpha=.25)
    severity_path = export(sev, "stress_scenario_severity_curves.csv")
    save(fig, "23_stress_scenario_severity_curves.png", "Stress-scenario severity curves", severity_path.name)

    # 17. alternative target-weight sensitivity (objective re-evaluation).
    base_error = diagnostic_frame.groupby(["model", "target"]).normalised_error.apply(lambda x: np.mean(x*x)).unstack()
    weight_sets = {"Equal": np.ones(len(names)), "Funding-heavy": np.array([2,1,1,1]),
                   "Equity-heavy": np.array([1,1,2,1]), "Leverage-heavy": np.array([1,1,1,2])}
    weight_rows = []
    for label, weights in weight_sets.items():
        weights = weights[:len(names)] / weights[:len(names)].sum()
        for model in base_error.index:
            weight_rows.append({"weight_scheme": label, "model": model,
                                "weighted_loss": float(np.dot(base_error.loc[model, names], weights))})
    weight_frame = pd.DataFrame(weight_rows)
    fig, ax = plt.subplots(figsize=(12, 6))
    weight_frame.pivot(index="weight_scheme", columns="model", values="weighted_loss").plot.bar(ax=ax)
    ax.set(title="Alternative target-weight sensitivity", ylabel="Re-evaluated weighted loss"); ax.grid(axis="y", alpha=.25)
    weight_path = export(weight_frame, "alternative_target_weight_sensitivity.csv")
    save(fig, "24_alternative_target_weight_sensitivity.png",
         "Alternative target-weight sensitivity", weight_path.name)

    # 18. recovery diagnostics.
    recovery_rows = []
    recovery_series = {
        "prices": indexed.mean(axis=2),
        "equity": aggregates[:, :, 2] / np.clip(aggregates[:, :1, 2], 1e-12, None) * 100,
        "leverage": aggregates[:, :, 3] / np.clip(aggregates[:, :1, 3], 1e-12, None) * 100,
        "liquidity": asset[..., int(J.MARKET_DEPTH)].mean(axis=2) /
                     np.clip(asset[:, :1, :, int(J.MARKET_DEPTH)].mean(axis=2), 1e-12, None) * 100,
    }
    for variable, values in recovery_series.items():
        for seed_index, seed in enumerate(dynamic_seeds):
            trough = int(np.argmin(values[seed_index]))
            recovered = np.flatnonzero(values[seed_index, trough:] >= 95)
            recovery_tick = (
                trough + int(recovered[0])
                if len(recovered)
                else None
            )
            recovery_rows.append({
                "variable": variable,
                "seed": seed,
                "trough_tick": trough,
                "trough_date": (
                    aligned_dates[trough]
                    if trough < len(aligned_dates)
                    else ""
                ),
                "recovery_tick": (
                    recovery_tick
                    if recovery_tick is not None
                    else np.nan
                ),
                "recovery_date": (
                    aligned_dates[recovery_tick]
                    if (
                        recovery_tick is not None
                        and recovery_tick < len(aligned_dates)
                    )
                    else ""
                ),
                "recovery_ticks": (
                    int(recovered[0])
                    if len(recovered)
                    else np.nan
                ),
            })
    recovery_frame = pd.DataFrame(recovery_rows)
    recovery_order = ["prices", "liquidity", "equity", "leverage"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    recovered_groups = []
    recovered_labels = []
    for variable in recovery_order:
        values = recovery_frame.loc[
            recovery_frame["variable"].eq(variable), "recovery_ticks"
        ].dropna().to_numpy(dtype=float)
        if len(values):
            recovered_groups.append(values)
            recovered_labels.append(variable)
    if recovered_groups:
        # matplotlib 3.9+ renamed the argument from ``labels`` to
        # ``tick_labels`` and the rapids environment no longer accepts the
        # deprecated name.
        axes[0].boxplot(recovered_groups, tick_labels=recovered_labels)
    else:
        axes[0].text(
            .5, .5, "No variable reached 95% recovery",
            ha="center", va="center", transform=axes[0].transAxes,
        )
    axes[0].set(
        title="Recovery time when 95% is attained",
        xlabel="Variable", ylabel="Ticks from trough",
    )
    recovery_rates = [
        recovery_frame.loc[
            recovery_frame["variable"].eq(variable), "recovery_ticks"
        ].notna().mean() * 100.0
        for variable in recovery_order
    ]
    bars = axes[1].bar(recovery_order, recovery_rates, color="#24557a")
    axes[1].set(
        title="Share of unseen paths recovering within the horizon",
        xlabel="Variable", ylabel="Paths reaching 95% recovery (%)",
        ylim=(0, 105),
    )
    for bar, rate in zip(bars, recovery_rates, strict=True):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2, max(rate, 1.5),
            f"{rate:.0f}%", ha="center", va="bottom",
        )
    for ax in axes:
        ax.grid(axis="y", alpha=.25)
    fig.suptitle("Recovery diagnostics across unseen seeds")
    fig.tight_layout(rect=(0, 0, 1, .94))
    recovery_path = export(recovery_frame, "recovery_diagnostics.csv")
    save(fig, "25_recovery_diagnostics.png", "Recovery diagnostics", recovery_path.name)

    manifest_path = data_root / "extended_figure_manifest.csv"
    pd.DataFrame(manifest).to_csv(manifest_path, index=False)
    data_paths.append(str(manifest_path))
    print(f"Extended dissertation figures complete: {len(figures)}/18", flush=True)
    return {"figures": figures, "data": data_paths}


def run_cuda_identification(args: argparse.Namespace) -> None:
    require_cuda()
    module = import_module("07_ABM.24_run_objective_v1_global_identification")
    paths = module.run_identification(
        compiled_path=args.compiled,
        target_manifest=args.target_manifest,
        output_root=args.output_root,
        samples=args.samples,
        seeds=args.seeds,
        refinement_seeds=args.refinement_seeds,
        refinement_points=args.refinement_points,
        lhs_seed=args.lhs_seed,
        batch_size=args.batch_size,
        ticks=args.ticks or None,
        stochastic_scale=args.stochastic_scale,
        bootstrap_draws=args.bootstrap_draws,
        skip_refinement=args.skip_refinement,
        update_gate=args.update_gate,
        resume=args.resume,
        checkpoint_candidates=args.checkpoint_candidates or None,
        invariant_frequency=args.invariant_frequency,
    )
    print(json.dumps(paths, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("pipeline", help="run the full dissertation pipeline")
    clean = commands.add_parser(
        "clean",
        help="empty generated 01_data and 02_figures while preserving 00_inputs",
    )
    clean.add_argument(
        "--yes",
        action="store_true",
        help="confirm deletion of all generated data and figures",
    )
    commands.add_parser(
        "constraints",
        help="rebuild stress constraints and figures 24-26",
    )
    figures = commands.add_parser(
        "figures",
        help="regenerate dissertation figures through root main.py",
    )
    figures.add_argument(
        "--scope",
        choices=("all", "constraints", "abm", "experiments", "calibration", "recovery"),
        default="all",
        help=(
            "all runs the authoritative full pipeline; other scopes regenerate "
            "a figure group from existing data"
        ),
    )
    figures.add_argument("--smoothing-window", type=int, default=15)
    figures.add_argument("--scenario-name", default=None)
    figures.add_argument("--scenario-type", default=None)
    figures.add_argument("--run-id", default="main_figure_regeneration")
    figures.add_argument("--batch-id", default=None)
    figures.add_argument("--baseline-name", default="baseline")
    figures.add_argument("--minimum-metric-coverage", type=float, default=0.80)

    evolution = commands.add_parser(
        "cuda-evolution", help="run the CUDA CMA-ES evolutionary algorithm"
    )
    evolution.add_argument(
        "--compiled",
        type=Path,
        default=MODEL_DATA_ROOT / "cuda_compiled"
        / "empirical_gfc_2006-01-03_2011-12-30.pt",
    )
    evolution.add_argument(
        "--validation-seeds",
        type=comma_separated_ints,
        default=[2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008],
        help="unseen seeds used for final intervals and dynamic plots",
    )
    evolution.add_argument(
        "--validation-seed-count",
        type=int,
        default=None,
        help="generate this many consecutive unseen seeds for final validation",
    )
    evolution.add_argument(
        "--validation-seed-start",
        type=int,
        default=2001,
        help="first unseen seed when --validation-seed-count is supplied",
    )
    evolution.add_argument(
        "--minimum-validation-accuracy",
        type=float,
        default=30.0,
        help=(
            "fail the completed workflow when balanced average accuracy on "
            "unseen seeds is below this percentage"
        ),
    )
    evolution.add_argument(
        "--response-grid",
        type=int,
        default=7,
        help="grid points per calibrated parameter for response curves",
    )
    evolution.add_argument(
        "--output-root",
        type=Path,
        default=MODEL_DATA_ROOT / "empirical_calibration" / "cuda_calibration",
    )
    evolution.add_argument(
        "--stage",
        choices=("exploratory_all_targets", "exploratory_refinement", "prices_recovery", "objective_v1", "joint_refinement"),
        default="exploratory_all_targets",
    )
    evolution.add_argument("--generations", type=int, default=10)
    evolution.add_argument(
        "--population",
        type=int,
        default=32,
        help="CMA-ES candidates per generation",
    )
    evolution.add_argument(
        "--seeds",
        type=comma_separated_ints,
        default=[101, 202, 303, 404, 505, 606, 707, 808],
    )
    evolution.add_argument(
        "--seed-count",
        type=int,
        default=None,
        help="generate this many consecutive Monte Carlo seeds instead of listing --seeds",
    )
    evolution.add_argument(
        "--seed-start",
        type=int,
        default=101,
        help="first generated calibration seed when --seed-count is supplied",
    )
    evolution.add_argument(
        "--replica-batch",
        type=int,
        default=256,
        help="concurrent full-window CUDA replicas",
    )
    evolution.add_argument(
        "--restart",
        type=int,
        default=3,
        help="restart identifier; defaults to a fresh run after existing restarts 1-2",
    )
    evolution.add_argument(
        "--target-manifest",
        type=Path,
        default=MODEL_DATA_ROOT / "empirical_calibration" / "objective_v1"
        / "included_targets_objective_v1.csv",
    )
    evolution.add_argument("--ticks", type=int, default=0)
    evolution.add_argument(
        "--single-event",
        action="store_true",
        help="compatibility flag; GFC-only estimation is now the default",
    )
    evolution.add_argument(
        "--joint-event-regularisation",
        action="store_true",
        help=(
            "opt into proxy-based joint fitting across GFC, Euro-area and "
            "2019 repo events; not recommended for the headline specification"
        ),
    )
    evolution.add_argument(
        "--skip-cross-event-validation",
        action="store_true",
        help="skip frozen-parameter Euro-area, 2019 repo and COVID evaluation",
    )
    evolution.add_argument(
        "--skip-final-validation",
        action="store_true",
        help=(
            "skip winner-only unseen-seed validation for short diagnostic "
            "CMA passes; omit this flag for the final reported run"
        ),
    )
    evolution.add_argument(
        "--max-hours",
        type=float,
        default=1.0,
        help="checkpoint and stop after this many hours; use 0 for no time limit",
    )

    freeze = commands.add_parser(
        "final-freeze",
        help=(
            "revalidate a completed GFC calibration, run independent external "
            "event validation and issue the dissertation freeze certificate"
        ),
    )
    freeze.add_argument(
        "--restart",
        type=int,
        default=45,
        help="completed exploratory_all_targets restart to freeze",
    )
    freeze.add_argument(
        "--compiled",
        type=Path,
        default=MODEL_DATA_ROOT / "cuda_compiled"
        / "empirical_gfc_2006-01-03_2011-12-30.pt",
    )
    freeze.add_argument(
        "--target-manifest",
        type=Path,
        default=MODEL_DATA_ROOT / "empirical_calibration" / "objective_v1"
        / "included_targets_objective_v1.csv",
    )
    freeze.add_argument(
        "--validation-seed-count",
        type=int,
        default=1028,
        help="locked unseen Monte Carlo sample; final freeze requires 1028",
    )
    freeze.add_argument(
        "--validation-seed-start",
        type=int,
        default=5001,
        help="first seed in the locked unseen validation block",
    )
    freeze.add_argument(
        "--replica-batch",
        type=int,
        default=2056,
        help="maximum concurrent CUDA replicas for validation",
    )

    identification = commands.add_parser(
        "cuda-identification", help="run objective-v1 global CUDA identification"
    )
    identification.add_argument(
        "--compiled",
        type=Path,
        default=MODEL_DATA_ROOT / "cuda_compiled"
        / "empirical_gfc_2006-01-03_2011-12-30.pt",
    )
    identification.add_argument(
        "--target-manifest",
        type=Path,
        default=MODEL_DATA_ROOT / "empirical_calibration" / "objective_v1"
        / "empirical_target_audit_objective_v1.csv",
    )
    identification.add_argument(
        "--output-root",
        type=Path,
        default=MODEL_DATA_ROOT / "empirical_calibration" / "objective_v1"
        / "global_identification",
    )
    identification.add_argument("--samples", type=int, default=512)
    identification.add_argument(
        "--seeds",
        type=comma_separated_ints,
        default=[101, 202, 303, 404, 505, 606, 707, 808],
    )
    identification.add_argument(
        "--refinement-seeds",
        type=comma_separated_ints,
        default=[9101, 9202, 9303, 9404, 9505, 9606, 9707, 9808],
    )
    identification.add_argument("--refinement-points", type=int, default=256)
    identification.add_argument("--lhs-seed", type=int, default=20260720)
    identification.add_argument("--batch-size", type=int, default=8192)
    identification.add_argument("--ticks", type=int, default=0)
    identification.add_argument("--stochastic-scale", type=float, default=0.001)
    identification.add_argument("--bootstrap-draws", type=int, default=500)
    identification.add_argument("--checkpoint-candidates", type=int, default=0)
    identification.add_argument("--invariant-frequency", type=int, default=1)
    identification.add_argument("--skip-refinement", action="store_true")
    identification.add_argument("--resume", action="store_true")
    identification.add_argument("--update-gate", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command in {None, "pipeline"}:
        run_pipeline()
    elif args.command == "clean":
        clean_generated_outputs(args)
    elif args.command == "constraints":
        rebuild_constraints()
    elif args.command == "figures":
        build_figures(args)
    elif args.command == "cuda-evolution":
        run_cuda_evolution(args)
    elif args.command == "final-freeze":
        run_final_dissertation_freeze(args)
    elif args.command == "cuda-identification":
        run_cuda_identification(args)


if __name__ == "__main__":
    main()
