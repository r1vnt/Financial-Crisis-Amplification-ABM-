import argparse, json, sys
from importlib import import_module
from inspect import Parameter, signature
from pathlib import Path

MAIN_DIR, PROJECT_DIR = Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent
[sys.path.insert(0, str(d)) for d in (PROJECT_DIR, MAIN_DIR) if str(d) not in sys.path]

from load_financial_data import get_financial_data
from parameters import PARAMETERS
from research_project_tools.plot_bucket_assignment import plot_bucket_assignments
from research_project_tools.split_by_bucket import split_by_bucket
from research_project_tools.split_by_bucket_and_region import split_by_bucket_and_region

audit_core_fsi_inputs_module = import_module("03_funding_stress_index.02_audit_core_fsi_inputs")
selected_core_fsi_module = import_module("03_funding_stress_index.03_create_selected_core_fsi_manifest")
core_fsi_inputs_module = import_module("03_funding_stress_index.01_get_FSI_core_inputs")
stress_transformation_module = import_module("03_funding_stress_index.04_fsi_stress_transformation")
stress_signal_panel_module = import_module("03_funding_stress_index.05_build_stress_signal_panel")
funding_stress_index_module = import_module("03_funding_stress_index.06_build_funding_stress_index")
regime_detection_module = import_module("05_HMM_regime_detection.01_build_regime_detection")
connectedness_input_module = import_module("04_connectedness_model_DBY.01_build_connectedness_input_panel")
dynamic_connectedness_module = import_module("04_connectedness_model_DBY.02_build_dynamic_connectedness")
stress_to_constraints_module = import_module("06_Stress_To_Constraint_Mapping.01_build_stress_to_constraints")
abm_inputs_module = import_module("07_ABM.01_load_abm_inputs")
abm_agents_module = import_module("07_ABM.02_initialise_agents")
abm_assets_module = import_module("07_ABM.03_initialise_assets")
abm_bilateral_module = import_module("07_ABM.04_initialise_bilateral_exposure_network")
abm_balance_sheet_module = import_module("07_ABM.05_build_balance_sheet")
abm_outputs_module = import_module("07_ABM.06_plot_abm_outputs")
abm_experiments_module = import_module("07_ABM.07_run_abm_experiments")
abm_results_module = import_module("07_ABM.08_results")

audit_core_fsi_inputs = audit_core_fsi_inputs_module.audit_core_fsi_inputs
create_selected_core_fsi_manifest = audit_core_fsi_inputs_module.create_selected_core_fsi_manifest
plot_core_fsi_audit_coverage = audit_core_fsi_inputs_module.plot_core_fsi_audit_coverage
plot_core_fsi_variable_counts = audit_core_fsi_inputs_module.plot_core_fsi_variable_counts

create_selected_core_fsi_inputs = selected_core_fsi_module.create_selected_core_fsi_inputs
plot_selected_core_fsi_counts = selected_core_fsi_module.plot_selected_core_fsi_counts

CORE_FSI_MANIFEST_FILE = PARAMETERS.paths.funding_stress_index_input_root / core_fsi_inputs_module.CORE_FSI_MANIFEST_FILE.name
CORE_FSI_OUTPUT_FILE = PARAMETERS.paths.funding_stress_index_input_root / core_fsi_inputs_module.CORE_FSI_OUTPUT_FILE.name
DEFAULT_OUTPUT_ROOT, FINANCIAL_DATA_FILE = PARAMETERS.paths.funding_stress_index_input_root, PARAMETERS.paths.financial_data_file
create_core_fsi_inputs = core_fsi_inputs_module.create_core_fsi_inputs
plot_core_fsi_input_counts = core_fsi_inputs_module.plot_core_fsi_input_counts

create_stress_transformation_rules = stress_transformation_module.create_stress_transformation_rules
plot_stress_transformation_rules = stress_transformation_module.plot_stress_transformation_rules

build_stress_signal_panel = stress_signal_panel_module.build_stress_signal_panel
plot_stress_signal_panel_outputs = stress_signal_panel_module.plot_stress_signal_panel_outputs
plot_stress_signal_panel_summary = stress_signal_panel_module.plot_stress_signal_panel_summary

build_funding_stress_index = funding_stress_index_module.build_funding_stress_index
build_regime_detection_layer = regime_detection_module.build_regime_detection_layer
build_connectedness_input_panel = connectedness_input_module.build_connectedness_input_panel
build_dynamic_connectedness = dynamic_connectedness_module.build_dynamic_connectedness
plot_average_connectedness_network = dynamic_connectedness_module.plot_average_connectedness_network
build_stress_to_constraints = stress_to_constraints_module.build_stress_to_constraints
load_abm_inputs = abm_inputs_module.load_abm_inputs
initialise_agents = abm_agents_module.initialise_agents
initialise_assets = abm_assets_module.initialise_assets
initialise_bilateral_exposure_network = abm_bilateral_module.initialise_bilateral_exposure_network
build_balance_sheet_abm = abm_balance_sheet_module.build_balance_sheet_abm
plot_abm_outputs = abm_outputs_module.plot_abm_outputs
run_abm_experiments = abm_experiments_module.run_abm_experiments
plot_abm_experiment_results = abm_results_module.plot_abm_experiment_results

BUCKET_OUTPUT_DIR, BUCKET_REGION_OUTPUT_DIR = PARAMETERS.paths.funding_bucket_output_dir, PARAMETERS.paths.funding_bucket_region_output_dir
CORE_FSI_AUDIT_START_DATE, CORE_FSI_AUDIT_END_DATE, MIN_NON_MISSING_RATIO = PARAMETERS.funding_stress.core_fsi_audit_start_date, PARAMETERS.funding_stress.core_fsi_audit_end_date, PARAMETERS.funding_stress.min_non_missing_ratio
CRISIS_THRESHOLD, SEVERE_CRISIS_THRESHOLD, PERCENTILE_THRESHOLD, RECOVERY_LOOKBACK, RECOVERY_PERSISTENCE_WINDOW, RUN_HMM = PARAMETERS.regime_detection.crisis_threshold, PARAMETERS.regime_detection.severe_crisis_threshold, PARAMETERS.regime_detection.percentile_threshold, PARAMETERS.regime_detection.recovery_lookback, PARAMETERS.regime_detection.recovery_persistence_window, PARAMETERS.regime_detection.run_hmm
ABM_RANDOM_SEED, ABM_START_DATE, ABM_END_DATE, ABM_MAX_TICKS, ABM_RECORD_AGENT_FREQUENCY, ABM_SCENARIO_NAME, ABM_SCENARIO_TYPE, ABM_SMOOTHING_WINDOW, RUN_ABM_EXPERIMENTS, ABM_EXPERIMENT_MAX_TICKS, ABM_EXPERIMENT_RECORD_AGENT_FREQUENCY = PARAMETERS.abm.random_seed, PARAMETERS.abm.start_date, PARAMETERS.abm.end_date, PARAMETERS.abm.max_ticks, PARAMETERS.abm.record_agent_frequency, PARAMETERS.abm.scenario_name, PARAMETERS.abm.scenario_type, PARAMETERS.abm.output_smoothing_window, PARAMETERS.abm.run_experiments, PARAMETERS.abm.experiment_max_ticks, PARAMETERS.abm.experiment_record_agent_frequency

def _get_parameter(namespace: object, name: str, default: object) -> object:
    return getattr(namespace, name, default)

def _normalise_experiment_seeds(value: object) -> list[int]:
    seeds = [ABM_RANDOM_SEED + i for i in range(5)] if value is None else ([int(x.strip()) for x in value.split(",")] if isinstance(value, str) else ([value] if isinstance(value, int) else [int(x) for x in value]))
    if not seeds:
        raise ValueError("experiment_random_seeds must contain at least one seed.")
    if len(set(seeds)) != len(seeds):
        raise ValueError("experiment_random_seeds must contain unique seeds.")
    return seeds

def _as_bool(value: object, parameter_name: str) -> bool:
    if isinstance(value, bool): return value
    if isinstance(value, str) and (n := value.strip().lower()) in {"true", "1", "yes", "on", "false", "0", "no", "off"}: return n in {"true", "1", "yes", "on"}
    if isinstance(value, int) and value in {0, 1}: return bool(value)
    raise ValueError(f"{parameter_name} must be boolean.")

def _resolve_experiment_configuration() -> dict[str, object]:
    seeds = _normalise_experiment_seeds(_get_parameter(PARAMETERS.abm, "experiment_random_seeds", None))
    
    if (replicates := int(_get_parameter(PARAMETERS.abm, "experiment_replicates", 1))) < 1:
        raise ValueError("experiment_replicates must be at least one.")
        
    if not 0.0 <= (minimum_metric_coverage := float(_get_parameter(PARAMETERS.abm, "experiment_minimum_metric_coverage", 0.80))) <= 1.0:
        raise ValueError("experiment_minimum_metric_coverage must lie between zero and one.")
        
    batch_id = (b := _get_parameter(PARAMETERS.abm, "experiment_batch_id", None)) is not None and (str(b).strip() or None) or None
    
    if (baseline_name := str(_get_parameter(PARAMETERS.abm, "experiment_baseline_name", "baseline")).strip()) != "baseline":
        raise ValueError("The current experiment runner requires experiment_baseline_name='baseline'.")
        
    if len(seeds) * replicates < 2:
        print("Warning: fewer than two paired stochastic runs were requested; confidence intervals will be unavailable.")
        
    return {"random_seeds": seeds, "replicates": replicates, "batch_id": batch_id, "baseline_name": baseline_name, "fail_fast": _as_bool(_get_parameter(PARAMETERS.abm, "experiment_fail_fast", False), "experiment_fail_fast"), "minimum_metric_coverage": minimum_metric_coverage,}


def _supported_optional_kwargs(function: object, **candidates: object) -> dict[str, object]:
    parameters = signature(function).parameters
    if any(item.kind == Parameter.VAR_KEYWORD for item in parameters.values()): return candidates
    return (supported := {k: v for k, v in candidates.items() if k in parameters}, skipped := sorted(set(candidates).difference(supported)), skipped and print(f"Skipping unsupported optional arguments for {function.__name__}: {', '.join(skipped)}"), supported)[-1]

def _extract_completed_experiment_batch(experiment_index, baseline_name: str, expected_baseline_runs: int) -> str:
    if experiment_index is None or experiment_index.empty: raise RuntimeError("The experiment runner returned an empty experiment index.")
    if missing := sorted({"batch_id", "status", "scenario_name"}.difference(experiment_index.columns)): raise ValueError(f"The experiment index is missing required columns: {missing}.")
    if len(batch_ids := experiment_index["batch_id"].dropna().astype(str).unique().tolist()) != 1: raise ValueError(f"One main-pipeline experiment invocation must produce exactly one batch; found {batch_ids}.")
    if (completed := experiment_index.loc[experiment_index["status"].astype(str).str.lower().eq("completed")]).empty: raise RuntimeError(f"Experiment batch {batch_ids[0]} contains no completed runs; , a report cannot be produced.")
    if len(completed_baselines := completed.loc[completed["scenario_name"].astype(str).eq(baseline_name)]) != expected_baseline_runs: raise RuntimeError(f"Experiment batch {batch_ids[0]} completed {len(completed_baselines)} of {expected_baseline_runs} required paired baseline runs. Resolve the failed baseline runs before producing the paired report.")
    return batch_ids[0]

def run_pipeline() -> None:
    (print(f"Using existing financial data: {FINANCIAL_DATA_FILE}") if FINANCIAL_DATA_FILE.exists() else (print(f"{FINANCIAL_DATA_FILE} not found. Building it from Excel files..."), get_financial_data(output_file=FINANCIAL_DATA_FILE)))
    [print(msg) or fn() for msg, fn in [
        ("\nPlotting funding bucket assignments...", lambda: plot_bucket_assignments(input_path=FINANCIAL_DATA_FILE)),
        ("\nSplitting financial data by funding bucket...", lambda: split_by_bucket(input_path=FINANCIAL_DATA_FILE, output_dir=BUCKET_OUTPUT_DIR)),
        ("\nSplitting financial data by funding bucket and region...", lambda: split_by_bucket_and_region(input_path=FINANCIAL_DATA_FILE, output_dir=BUCKET_REGION_OUTPUT_DIR)),
    ]]

    (print(f"\nUsing existing core FSI inputs: {CORE_FSI_OUTPUT_FILE}") if CORE_FSI_OUTPUT_FILE.exists() and CORE_FSI_MANIFEST_FILE.exists() else (print("\nCreating core FSI inputs..."), create_core_fsi_inputs(input_path=FINANCIAL_DATA_FILE, output_root=DEFAULT_OUTPUT_ROOT)))
    [print(msg) or fn() for msg, fn in [
        ("\nPlotting core FSI input counts...", lambda: plot_core_fsi_input_counts(input_root=DEFAULT_OUTPUT_ROOT)),
        ("\nAuditing core FSI inputs...", lambda: audit_core_fsi_inputs(input_root=DEFAULT_OUTPUT_ROOT, min_non_missing_ratio=MIN_NON_MISSING_RATIO, start_date=CORE_FSI_AUDIT_START_DATE, end_date=CORE_FSI_AUDIT_END_DATE)),
        ("\nCreating selected core FSI manifest...", lambda: create_selected_core_fsi_manifest(input_root=DEFAULT_OUTPUT_ROOT, min_non_missing_ratio=MIN_NON_MISSING_RATIO)),
        ("\nPlotting core FSI audit coverage...", lambda: plot_core_fsi_audit_coverage(input_root=DEFAULT_OUTPUT_ROOT)),
        ("\nCreating selected core FSI inputs...", lambda: create_selected_core_fsi_inputs(input_root=DEFAULT_OUTPUT_ROOT, start_date=CORE_FSI_AUDIT_START_DATE, end_date=CORE_FSI_AUDIT_END_DATE)),
        ("\nPlotting selected core FSI counts...", lambda: plot_selected_core_fsi_counts(input_root=DEFAULT_OUTPUT_ROOT)),
        ("\nPlotting core FSI variable counts...", lambda: plot_core_fsi_variable_counts(input_root=DEFAULT_OUTPUT_ROOT)),
        ("\nCreating FSI stress transformation rules...", lambda: create_stress_transformation_rules(input_path=FINANCIAL_DATA_FILE, input_root=DEFAULT_OUTPUT_ROOT, use_core_manifest=PARAMETERS.funding_stress.use_core_manifest_for_transformations, use_selected_manifest=PARAMETERS.funding_stress.use_selected_manifest_for_transformations, core_only=PARAMETERS.funding_stress.core_only_transformations)),
        ("\nPlotting FSI stress transformation rules...", lambda: plot_stress_transformation_rules(input_root=DEFAULT_OUTPUT_ROOT)),
        ("\nBuilding stress signal panel...", lambda: build_stress_signal_panel(input_root=DEFAULT_OUTPUT_ROOT, min_non_missing_ratio=MIN_NON_MISSING_RATIO)),
        ("\nPlotting stress signal panel summary...", lambda: plot_stress_signal_panel_summary(input_root=DEFAULT_OUTPUT_ROOT)),
        ("\nPlotting stress signal panel outputs...", lambda: plot_stress_signal_panel_outputs(input_root=DEFAULT_OUTPUT_ROOT)),
        ("\nBuilding final Funding Stress Index...", lambda: build_funding_stress_index(input_root=DEFAULT_OUTPUT_ROOT)),
        ("\nBuilding regime-detection layer...", lambda: build_regime_detection_layer(input_root=DEFAULT_OUTPUT_ROOT, crisis_threshold=CRISIS_THRESHOLD, severe_crisis_threshold=SEVERE_CRISIS_THRESHOLD, percentile_threshold=PERCENTILE_THRESHOLD, recovery_lookback=RECOVERY_LOOKBACK, recovery_persistence_window=RECOVERY_PERSISTENCE_WINDOW, minimum_crisis_persistence=PARAMETERS.regime_detection.minimum_crisis_persistence, minimum_stressed_persistence=PARAMETERS.regime_detection.minimum_stressed_persistence, crisis_exit_threshold=PARAMETERS.regime_detection.crisis_exit_threshold, stressed_exit_threshold=PARAMETERS.regime_detection.stressed_exit_threshold, threshold_probability_smoothing_window=PARAMETERS.regime_detection.threshold_probability_smoothing_window, run_hmm=RUN_HMM, hmm_feature_sets=PARAMETERS.regime_detection.hmm_feature_sets, hmm_state_options=PARAMETERS.regime_detection.hmm_state_options, preferred_hmm_feature_set=PARAMETERS.regime_detection.preferred_hmm_feature_set, preferred_hmm_states=PARAMETERS.regime_detection.preferred_hmm_states, hmm_covariance_type=PARAMETERS.regime_detection.hmm_covariance_type, hmm_transformation=PARAMETERS.regime_detection.hmm_transformation, hmm_difference_window=PARAMETERS.regime_detection.hmm_difference_window, hmm_n_iter=PARAMETERS.regime_detection.hmm_n_iter, hmm_random_state=PARAMETERS.regime_detection.hmm_random_state, persistent_transition_probability=PARAMETERS.regime_detection.persistent_transition_probability, hmm_probability_smoothing_window=PARAMETERS.regime_detection.hmm_probability_smoothing_window, systemic_hmm_crisis_entry_probability=PARAMETERS.regime_detection.systemic_hmm_crisis_entry_probability, systemic_hmm_crisis_exit_probability=PARAMETERS.regime_detection.systemic_hmm_crisis_exit_probability, systemic_hmm_minimum_crisis_entry_days=PARAMETERS.regime_detection.systemic_hmm_minimum_crisis_entry_days, systemic_hmm_minimum_crisis_exit_days=PARAMETERS.regime_detection.systemic_hmm_minimum_crisis_exit_days, systemic_hmm_minimum_non_crisis_state_days=PARAMETERS.regime_detection.systemic_hmm_minimum_non_crisis_state_days, run_category_panel_hmms=PARAMETERS.regime_detection.run_category_panel_hmms, category_hmm_posterior_retention=PARAMETERS.regime_detection.category_hmm_posterior_retention, category_hmm_probability_smoothing_window=PARAMETERS.regime_detection.category_hmm_probability_smoothing_window, category_hmm_crisis_entry_probability=PARAMETERS.regime_detection.category_hmm_crisis_entry_probability, category_hmm_crisis_exit_probability=PARAMETERS.regime_detection.category_hmm_crisis_exit_probability, category_hmm_minimum_crisis_entry_days=PARAMETERS.regime_detection.category_hmm_minimum_crisis_entry_days, category_hmm_minimum_crisis_exit_days=PARAMETERS.regime_detection.category_hmm_minimum_crisis_exit_days)),
        ("\nBuilding connectedness input panel...", lambda: build_connectedness_input_panel(input_root=DEFAULT_OUTPUT_ROOT, transformation=PARAMETERS.connectedness.input_transformation, difference_window=PARAMETERS.connectedness.input_difference_window, standardise=PARAMETERS.connectedness.input_standardise, rolling_standardisation_window=PARAMETERS.connectedness.input_rolling_standardisation_window, rolling_min_periods=PARAMETERS.connectedness.input_rolling_min_periods, shock_window=PARAMETERS.connectedness.input_shock_window, shock_quantile=PARAMETERS.connectedness.input_shock_quantile, time_frequency=PARAMETERS.connectedness.input_time_frequency, max_forward_fill_gap=PARAMETERS.connectedness.input_max_forward_fill_gap, fill_initial_standardised_value=PARAMETERS.connectedness.input_fill_initial_standardised_value, drop_incomplete_rows=PARAMETERS.connectedness.input_drop_incomplete_rows)),
        ("\nBuilding dynamic connectedness...", lambda: build_dynamic_connectedness(input_root=DEFAULT_OUTPUT_ROOT, window_size=PARAMETERS.connectedness.window_size, lag_order=PARAMETERS.connectedness.lag_order, forecast_horizon=PARAMETERS.connectedness.forecast_horizon, smoothing_window=PARAMETERS.connectedness.smoothing_window, stability_threshold=PARAMETERS.connectedness.stability_threshold, tci_velocity_trigger_window=PARAMETERS.connectedness.tci_velocity_trigger_window, tci_velocity_trigger_quantile=PARAMETERS.connectedness.tci_velocity_trigger_quantile, fixed_velocity_trigger=PARAMETERS.connectedness.fixed_velocity_trigger, risk_threshold_window=PARAMETERS.connectedness.risk_threshold_window, risk_threshold_quantile=PARAMETERS.connectedness.risk_threshold_quantile, fixed_toxic_threshold=PARAMETERS.connectedness.fixed_toxic_threshold, **_supported_optional_kwargs(build_dynamic_connectedness, fixed_pairwise_threshold=_get_parameter(PARAMETERS.connectedness, "fixed_pairwise_threshold", PARAMETERS.connectedness.fixed_toxic_threshold), run_specification_sensitivity=_get_parameter(PARAMETERS.connectedness, "run_specification_sensitivity", False), sensitivity_sampling_step=_get_parameter(PARAMETERS.connectedness, "sensitivity_sampling_step", 5)))),
        *([("\nBuilding stress-to-constraint mapping...", lambda: build_stress_to_constraints(input_root=DEFAULT_OUTPUT_ROOT))] if PARAMETERS.constraints.enabled else []),
        ("\nLoading ABM inputs...", lambda: load_abm_inputs(input_root=DEFAULT_OUTPUT_ROOT)),
        ("\nInitialising ABM agents...", lambda: initialise_agents(input_root=DEFAULT_OUTPUT_ROOT, random_seed=ABM_RANDOM_SEED, start_date=ABM_START_DATE, end_date=ABM_END_DATE)),
        ("\nInitialising ABM assets...", lambda: initialise_assets(input_root=DEFAULT_OUTPUT_ROOT)),
        ("\nInitialising ABM bilateral exposure network...", lambda: initialise_bilateral_exposure_network(input_root=DEFAULT_OUTPUT_ROOT, random_seed=ABM_RANDOM_SEED)),
        ("\nRunning balance-sheet ABM...", lambda: build_balance_sheet_abm(input_root=DEFAULT_OUTPUT_ROOT, start_date=ABM_START_DATE, end_date=ABM_END_DATE, max_ticks=ABM_MAX_TICKS, record_agent_frequency=ABM_RECORD_AGENT_FREQUENCY, scenario_name=ABM_SCENARIO_NAME, scenario_type=ABM_SCENARIO_TYPE, random_seed=ABM_RANDOM_SEED, connectedness_scale=PARAMETERS.abm.connectedness_scale, stochastic_return_scale=PARAMETERS.abm.stochastic_return_scale, stochastic_depth_scale=PARAMETERS.abm.stochastic_depth_scale, enable_bilateral_network=PARAMETERS.abm.enable_bilateral_network, record_detailed_events=PARAMETERS.abm.record_detailed_events, external_market_depth_multiple=PARAMETERS.abm.external_market_depth_multiple, repo_liquidation_discount=PARAMETERS.abm.repo_liquidation_discount)),
        ("\nPlotting ABM outputs...", lambda: plot_abm_outputs(input_root=DEFAULT_OUTPUT_ROOT, smoothing_window=ABM_SMOOTHING_WINDOW, scenario_name=ABM_SCENARIO_NAME, scenario_type=ABM_SCENARIO_TYPE, run_id=f"standalone_{ABM_SCENARIO_TYPE}_{ABM_SCENARIO_NAME}_seed_{ABM_RANDOM_SEED}")),
        *(([
            ("\nRunning ABM experiments...", lambda: None), # handled via assignment below
        ]) if RUN_ABM_EXPERIMENTS else [])
    ]]

    if RUN_ABM_EXPERIMENTS:
        cfg = _resolve_experiment_configuration()
        print("\nRunning ABM experiments...")
        idx, _, _ = run_abm_experiments(input_root=DEFAULT_OUTPUT_ROOT, max_ticks=ABM_EXPERIMENT_MAX_TICKS, record_agent_frequency=ABM_EXPERIMENT_RECORD_AGENT_FREQUENCY, random_seeds=cfg["random_seeds"], replicates=cfg["replicates"], batch_id=cfg["batch_id"], fail_fast=cfg["fail_fast"])
        print("\nPlotting ABM experiment results...")
        plot_abm_experiment_results(input_root=DEFAULT_OUTPUT_ROOT, batch_id=_extract_completed_experiment_batch(idx, baseline_name=cfg["baseline_name"], expected_baseline_runs=len(cfg["random_seeds"]) * cfg["replicates"]), baseline_name=cfg["baseline_name"], minimum_metric_coverage=cfg["minimum_metric_coverage"])

    print("\nPipeline complete.")

def _parse_int_list(value: str) -> list[int]:
    if not (values := [int(x.strip()) for x in value.split(",") if x.strip()]): raise argparse.ArgumentTypeError("at least one integer is required")
    return values

def _require_current_cuda_device() -> dict[str, object]:
    try: import torch
    except ImportError as e: raise RuntimeError("CUDA commands require the CUDA environment and PyTorch. , Run main.py with the project's CUDA Python environment.") from e
    if not torch.cuda.is_available(): raise RuntimeError("PyTorch cannot access CUDA. Check the CUDA environment and NVIDIA driver.")
    torch.cuda.set_device(idx := torch.cuda.current_device())
    p = torch.cuda.get_device_properties(idx)
    status = {"device_index": idx, "device": f"cuda:{idx}", "name": p.name, "total_memory_gib": round(p.total_memory / 1024**3, 2), "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda}
    print(f"CUDA preflight:\n{json.dumps(status, indent=2)}")
    return status

def run_cuda_evolution(args: argparse.Namespace) -> None:
    _require_current_cuda_device()
    result = import_module("07_ABM.17_run_empirical_cuda_calibration").run_stage(args.stage, args.compiled, args.output_root, generations=args.generations, population=args.population, seeds=args.seeds, restart=args.restart, target_manifest=args.target_manifest, ticks=args.ticks or None, requested_replica_batch=args.replica_batch)
    print(json.dumps(result, indent=2))
    if str(result.get("status", "")).startswith("blocked"): raise RuntimeError(result.get("reason", "CUDA evolutionary stage was blocked"))

def run_cuda_identification(args: argparse.Namespace) -> None:
    _require_current_cuda_device()
    paths = import_module("07_ABM.24_run_objective_v1_global_identification").run_identification(compiled_path=args.compiled, target_manifest=args.target_manifest, output_root=args.output_root, samples=args.samples, seeds=args.seeds, refinement_seeds=args.refinement_seeds, refinement_points=args.refinement_points, lhs_seed=args.lhs_seed, batch_size=args.batch_size, ticks=args.ticks or None, stochastic_scale=args.stochastic_scale, bootstrap_draws=args.bootstrap_draws, skip_refinement=args.skip_refinement, update_gate=args.update_gate, resume=args.resume, checkpoint_candidates=args.checkpoint_candidates or None, invariant_frequency=args.invariant_frequency)
    print(json.dumps(paths, indent=2))

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="KCL dissertation pipeline and CUDA calibration entry point.")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("pipeline", help="run the complete CPU research pipeline")
    data_root = PARAMETERS.paths.funding_stress_index_input_root
    
    evolution = commands.add_parser("cuda-evolution", help="run the CUDA CMA-ES evolutionary calibration")
    for name, kwargs in [
        ("--compiled", {"type": Path, "default": data_root / "cuda_compiled" / "recovery_window_2007-01-01_10t.pt"}),
        ("--output-root", {"type": Path, "default": data_root / "empirical_calibration" / "cuda_calibration"}),
        ("--stage", {"choices": ["objective_v1", "prices_recovery", "joint_refinement", "stress_to_constraint", "behaviour_systemic", "objective_v1_identification_screen"], "default": "prices_recovery"}),
        ("--generations", {"type": int, "default": 10}),
        ("--population", {"type": int, "default": 3072}),
        ("--seeds", {"type": _parse_int_list, "default": [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010, 1111, 1212, 1313, 1414, 1515, 1616]}),
        ("--replica-batch", {"type": int, "default": 49152}),
        ("--restart", {"type": int, "default": 3}),
        ("--target-manifest", {"type": Path}),
        ("--ticks", {"type": int, "default": 10})
    ]: evolution.add_argument(name, **kwargs)

    identification = commands.add_parser("cuda-identification", help="run objective-v1 global parameter identification on CUDA")
    for name, kwargs in [
        ("--compiled", {"type": Path, "default": data_root / "cuda_compiled" / "empirical_gfc_2006-01-03_2011-12-30.pt"}),
        ("--target-manifest", {"type": Path, "default": data_root / "empirical_calibration" / "objective_v1" / "empirical_target_audit_objective_v1.csv"}),
        ("--output-root", {"type": Path, "default": data_root / "empirical_calibration" / "objective_v1" / "global_identification"}),
        ("--samples", {"type": int, "default": 512}),
        ("--seeds", {"type": _parse_int_list, "default": [101, 202, 303, 404, 505, 606, 707, 808]}),
        ("--refinement-seeds", {"type": _parse_int_list, "default": list(range(9101, 9109))}),
        ("--refinement-points", {"type": int, "default": 256}),
        ("--lhs-seed", {"type": int, "default": 20260720}),
        ("--batch-size", {"type": int, "default": 8192}),
        ("--ticks", {"type": int, "default": 0}),
        ("--stochastic-scale", {"type": float, "default": 0.001}),
        ("--bootstrap-draws", {"type": int, "default": 500}),
        ("--checkpoint-candidates", {"type": int, "default": 0}),
        ("--invariant-frequency", {"type": int, "default": 1}),
        ("--skip-refinement", {"action": "store_true"}),
        ("--resume", {"action": "store_true"}),
        ("--update-gate", {"action": "store_true"})
    ]: identification.add_argument(name, **kwargs)

    return parser

def main() -> None:
    args = build_parser().parse_args()
    (run_pipeline if args.command in {None, "pipeline"} else (run_cuda_evolution if args.command == "cuda-evolution" else run_cuda_identification))(args) if args.command in {"cuda-evolution", "cuda-identification"} else run_pipeline()

if __name__ == "__main__":
    main()