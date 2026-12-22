from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

@dataclass(frozen=True)
class DataAndFigureParameters:
    """
    Central paths for the 01_data and 02_figures layers.

    Change these if you want the whole pipeline to read/write from a different
    data root or figure root. Most modules still define their own filename
    constants, but main.py now passes these roots consistently.
    """
    project_dir: Path = PROJECT_DIR
    data_root: Path = PROJECT_DIR / "01_data"
    figure_root: Path = PROJECT_DIR / "02_figures"
    financial_data_file: Path = PROJECT_DIR / "01_data" / "financial_data.csv"
    funding_stress_index_input_root: Path = PROJECT_DIR / "01_data" / "funding_stress_index_inputs"
    funding_bucket_output_dir: Path = PROJECT_DIR / "01_data" / "funding_buckets"
    funding_bucket_region_output_dir: Path = PROJECT_DIR / "01_data" / "funding_buckets_by_region"

    data_outputs: dict[str, str] = field(default_factory=lambda: {
        "core_fsi_inputs": "01_core_fsi_inputs.csv", "core_fsi_manifest": "01_core_fsi_manifest.csv",
        "core_fsi_audit": "02_core_fsi_audit.csv", "selected_core_fsi_manifest": "02_selected_core_fsi_manifest.csv",
        "selected_core_fsi_inputs": "03_selected_core_fsi_inputs.csv", "core_fsi_variable_counts": "04_core_fsi_variable_counts_by_bucket_region.csv",
        "stress_transformation_rules": "05_stress_transformation_rules.csv", "stress_transformation_summary": "05_stress_transformation_rule_summary.csv",
        "transformed_stress_panel_raw": "06_transformed_stress_panel_raw.csv", "stress_signal_panel": "06_stress_signal_panel.csv",
        "stress_signal_manifest": "06_stress_signal_manifest.csv", "stress_signal_output_asset_list": "07_stress_signal_output_asset_list.csv",
        "funding_stress_index": "08_funding_stress_index.csv", "category_subindices": "09_funding_stress_category_subindices.csv",
        "region_subindices": "10_funding_stress_region_subindices.csv", "threshold_regimes": "12_threshold_regimes.csv",
        "threshold_transition_matrix": "13_threshold_transition_matrix.csv", "hmm_regimes": "14_hmm_regimes.csv",
        "hmm_transition_matrix": "15_hmm_transition_matrix.csv", "hmm_regime_summary": "16_hmm_regime_summary.csv",
        "hmm_model_comparison": "17_hmm_model_comparison.csv", "regime_validation_summary": "18_regime_validation_summary.csv",
        "regime_duration_summary": "18_regime_duration_summary.csv", "regime_confusion_matrix": "18_regime_confusion_matrix.csv",
        "regime_correlations": "18_regime_correlations.csv", "recognised_stress_episodes": "18_recognised_stress_episodes.csv",
        "regime_detection_outputs": "19_regime_detection_outputs.csv", "hmm_feature_panel": "20_hmm_feature_panel.csv",
        "hmm_category_panel_regimes": "21_hmm_category_panel_regimes.csv", "hmm_category_panel_summary": "22_hmm_category_panel_summary.csv",
        "hmm_category_panel_model_comparison": "23_hmm_category_panel_model_comparison.csv", "hmm_category_panel_indices": "24_hmm_category_panel_indices.csv",
        "connectedness_input_panel": "25_connectedness_input_panel.csv", "connectedness_input_manifest": "25_connectedness_input_manifest.csv",
        "connectedness_input_summary": "25_connectedness_input_summary.csv", "total_connectedness_index": "26_total_connectedness_index.csv",
        "directional_connectedness_to": "27_directional_connectedness_to.csv", "directional_connectedness_from": "28_directional_connectedness_from.csv",
        "net_connectedness": "29_net_connectedness.csv", "pairwise_connectedness_matrices": "30_pairwise_connectedness_matrices.csv",
        "connectedness_regime_summary": "31_connectedness_regime_summary.csv", "connectedness_model_summary": "32_connectedness_model_summary.csv",
        "connectedness_abm_node_risk_weights": "33_connectedness_abm_node_risk_weights.csv", "connectedness_specification_sensitivity": "35_connectedness_specification_sensitivity.csv",
        "connectedness_abm_pairwise_risk_limits": "34_connectedness_abm_pairwise_risk_limits.csv", "stress_constraint_panel": "35_stress_constraint_panel.csv",
        "agent_class_constraint_panel": "36_agent_class_constraint_panel.csv", "asset_class_constraint_panel": "37_asset_class_constraint_panel.csv",
        "counterparty_constraint_panel": "38_counterparty_constraint_panel.csv", "constraint_mapping_summary": "39_constraint_mapping_summary.csv",
        "abm_master_state_panel": "40_abm_master_state_panel.csv", "abm_public_state_panel": "40_abm_public_state_panel.csv",
        "abm_agent_class_constraint_lookup": "40_abm_agent_class_constraint_lookup.csv", "abm_asset_class_constraint_lookup": "40_abm_asset_class_constraint_lookup.csv",
        "abm_counterparty_constraint_lookup": "40_abm_counterparty_constraint_lookup.csv", "abm_connectedness_matrix_lookup": "40_abm_connectedness_matrix_lookup.csv",
        "abm_input_validation_summary": "41_abm_input_validation_summary.csv", "abm_input_manifest": "41_abm_input_manifest.csv",
        "abm_lookup_manifest": "41_abm_lookup_manifest.csv", "initial_agent_balance_sheets": "42_initial_agent_balance_sheets.csv",
        "agent_parameter_manifest": "43_agent_parameter_manifest.csv", "agent_initialisation_summary": "43_agent_initialisation_summary.csv",
        "initial_asset_market_state": "44_initial_asset_market_state.csv", "asset_parameter_manifest": "45_asset_parameter_manifest.csv",
        "asset_initialisation_summary": "45_asset_initialisation_summary.csv", "agent_bilateral_exposure_network": "45_agent_bilateral_exposure_network.csv",
        "agent_bilateral_exposure_manifest": "45_agent_bilateral_exposure_manifest.csv", "agent_bilateral_exposure_summary": "45_agent_bilateral_exposure_summary.csv",
        "abm_agent_state_history": "46_abm_agent_state_history.csv", "abm_asset_state_history": "47_abm_asset_state_history.csv",
        "abm_system_state_history": "48_abm_system_state_history.csv", "abm_trade_history": "49_abm_trade_history.csv",
        "abm_default_history": "50_abm_default_history.csv", "abm_simulation_summary": "50_abm_simulation_summary.csv",
        "abm_portfolio_overlap_network": "51_abm_portfolio_overlap_network.csv", "abm_scenario_metadata": "51_abm_scenario_metadata.csv",
        "abm_bilateral_exposure_network_history": "51_abm_bilateral_exposure_network_history.csv", "abm_evaluation_summary": "52_abm_evaluation_summary.csv",
        "abm_output_manifest": "52_abm_output_manifest.csv", "abm_run_metadata": "52_abm_run_metadata.csv",
        "abm_reproducibility_database": "53_abm_experiment_results.sqlite", "abm_experiment_index": "54_abm_experiment_index.csv",
        "abm_experiment_comparison": "55_abm_experiment_comparison.csv", "abm_experiment_metric_matrix": "55_abm_experiment_metric_matrix.csv",
        "abm_scenario_key_metrics": "56_abm_scenario_key_metrics.csv", "abm_scenario_rankings": "56_abm_scenario_rankings.csv",
        "abm_scenario_interpretation_table": "56_abm_scenario_interpretation_table.csv", "abm_experiment_comparison_database": "57_abm_experiment_comparison.sqlite"
    })

    figure_outputs: dict[str, str] = field(default_factory=lambda: {
        "core_fsi_inputs": "01_get_FSI_core_inputs.png", "core_fsi_audit": "02_audit_core_fsi_inputs.png",
        "selected_core_fsi_manifest": "03_create_selected_core_fsi_manifest.png", "core_fsi_variable_counts": "04_core_fsi_variable_counts_by_bucket_region.png",
        "stress_transformation": "05_fsi_stress_transformation.png", "stress_signal_panel": "06_build_stress_signal_panel.png",
        "stress_signal_outputs": "07_stress_signal_panel_outputs.png", "funding_stress_index": "08_funding_stress_index.png",
        "funding_stress_category_subindices": "09_funding_stress_category_subindices.png", "funding_stress_region_subindices": "10_funding_stress_region_subindices.png",
        "funding_stress_category_contributions": "11_funding_stress_category_contributions.png", "regime_detection_layer": "12_regime_detection_layer.png",
        "regime_detection_model_overview": "13_regime_detection_model_overview.png", "category_panel_hmm_heatmap": "14_category_panel_hmm_heatmap.png",
        "connectedness_input_panel": "15_connectedness_input_panel.png", "connectedness_input_collateral_sensitive": "15_A_connectedness_collateral_sensitive_stress.png",
        "connectedness_input_credit_index_loss": "15_B_connectedness_credit_index_loss_stress.png", "connectedness_input_credit_spread_cds": "15_C_connectedness_credit_spread_cds_stress.png",
        "connectedness_input_financial_sector_equity": "15_D_connectedness_financial_sector_equity_stress.png", "connectedness_input_funding_interbank_repo": "15_E_connectedness_funding_interbank_repo_stress.png",
        "connectedness_input_market_liquidity_etf": "15_F_connectedness_market_liquidity_etf_dislocation.png", "connectedness_input_safe_asset_demand": "15_G_connectedness_safe_asset_demand_flight_to_quality.png",
        "connectedness_input_volatility_uncertainty": "15_H_connectedness_volatility_uncertainty.png", "total_connectedness_index": "16_total_connectedness_index.png",
        "directional_connectedness": "17_directional_connectedness.png", "net_connectedness": "18_net_connectedness.png",
        "connectedness_matrix_snapshots": "19_connectedness_matrix_snapshots.png", "connectedness_network": "20_connectedness_network.png",
        "tci_velocity": "23_tci_velocity.png", "stress_constraint_multipliers": "24_stress_constraint_multipliers.png",
        "agent_class_constraints": "25_agent_class_constraints.png", "counterparty_constraints": "26_counterparty_constraints.png",
        "abm_system_outputs": "27_abm_system_outputs.png", "abm_asset_price_paths": "28_abm_asset_price_paths.png",
        "abm_asset_stress_and_spillovers": "29_abm_asset_stress_and_spillovers.png", "abm_agent_balance_sheet_outputs": "30_abm_agent_balance_sheet_outputs.png",
        "abm_default_and_forced_sale_outputs": "31_abm_default_and_forced_sale_outputs.png", "abm_portfolio_overlap_network_summary": "32_abm_portfolio_overlap_network_summary.png",
        "abm_evaluation_metrics": "33_abm_evaluation_metrics.png", "abm_scenario_default_comparison": "34_abm_scenario_default_comparison.png",
        "abm_scenario_forced_sale_comparison": "35_abm_scenario_forced_sale_comparison.png", "abm_scenario_loss_comparison": "36_abm_scenario_loss_comparison.png",
        "abm_scenario_liquidity_comparison": "37_abm_scenario_liquidity_comparison.png", "abm_scenario_metric_heatmap": "38_abm_scenario_metric_heatmap.png"
    })

@dataclass(frozen=True)
class FundingStressIndexParameters:
    core_fsi_audit_start_date: str = "2000-01-01"
    core_fsi_audit_end_date: str = "2026-05-25"
    min_non_missing_ratio: float = 0.70
    use_core_manifest_for_transformations: bool = False
    use_selected_manifest_for_transformations: bool = True
    core_only_transformations: bool = True

@dataclass(frozen=True)
class RegimeDetectionParameters:
    crisis_threshold: float = 1.5
    severe_crisis_threshold: float = 2.0
    percentile_threshold: float = 0.90
    recovery_lookback: int = 60
    recovery_persistence_window: int = 10
    minimum_crisis_persistence: int = 10
    minimum_stressed_persistence: int = 5
    crisis_exit_threshold: float = 1.25
    stressed_exit_threshold: float = -0.10
    threshold_probability_smoothing_window: int = 30
    run_hmm: bool = True
    hmm_feature_sets: tuple[str, ...] = ("total",)
    hmm_state_options: tuple[int, ...] = (3,)
    preferred_hmm_feature_set: str = "total"
    preferred_hmm_states: int = 3
    hmm_covariance_type: str | None = None
    hmm_transformation: str = "level"
    hmm_difference_window: int = 5
    hmm_n_iter: int = 1000
    hmm_random_state: int = 42
    persistent_transition_probability: float = 0.96
    hmm_probability_smoothing_window: int = 30
    systemic_hmm_crisis_entry_probability: float = 0.65
    systemic_hmm_crisis_exit_probability: float = 0.35
    systemic_hmm_minimum_crisis_entry_days: int = 10
    systemic_hmm_minimum_crisis_exit_days: int = 10
    systemic_hmm_minimum_non_crisis_state_days: int = 5
    run_category_panel_hmms: bool = True
    category_hmm_posterior_retention: float = 0.90
    category_hmm_probability_smoothing_window: int = 30
    category_hmm_crisis_entry_probability: float = 0.60
    category_hmm_crisis_exit_probability: float = 0.30
    category_hmm_minimum_crisis_entry_days: int = 10
    category_hmm_minimum_crisis_exit_days: int = 10

@dataclass(frozen=True)
class ConnectednessParameters:
    input_transformation: str = "diff"
    input_difference_window: int = 1
    input_standardise: bool = True
    input_rolling_standardisation_window: int = 252
    input_rolling_min_periods: int = 60
    input_shock_window: int = 252
    input_shock_quantile: float = 0.95
    input_time_frequency: str | None = "B"
    input_max_forward_fill_gap: int | None = 5
    input_fill_initial_standardised_value: float | None = None
    input_drop_incomplete_rows: bool = False
    window_size: int = 252
    lag_order: int = 1
    forecast_horizon: int = 10
    smoothing_window: int = 15
    stability_threshold: float = 0.995
    tci_velocity_trigger_window: int = 252
    tci_velocity_trigger_quantile: float = 0.95
    fixed_velocity_trigger: float = 15.0
    risk_threshold_window: int = 252
    risk_threshold_quantile: float = 0.95
    fixed_toxic_threshold: float = 40.0
    fixed_pairwise_threshold: float = 20.0
    run_specification_sensitivity: bool = True
    sensitivity_sampling_step: int = 21

@dataclass(frozen=True)
class ConstraintMappingParameters:
    enabled: bool = True

@dataclass(frozen=True)
class ABMParameters:
    random_seed: int = 42
    start_date: str | None = "2000-01-01"
    end_date: str | None = None
    max_ticks: int | None = None
    record_agent_frequency: int = 1
    scenario_name: str = "full_history_2000_onwards"
    scenario_type: str = "historical"
    connectedness_scale: float = 1.0
    stochastic_return_scale: float = 1.0
    stochastic_depth_scale: float = 1.0
    enable_bilateral_network: bool = True
    record_detailed_events: bool = False
    external_market_depth_multiple: float = 5.0
    repo_liquidation_discount: float = 0.10
    output_smoothing_window: int = 15
    run_experiments: bool = False
    experiment_max_ticks: int | None = 500
    experiment_record_agent_frequency: int = 1
    experiment_random_seeds: tuple[int, ...] | None = None
    experiment_replicates: int = 1
    experiment_batch_id: str | None = None
    experiment_baseline_name: str = "baseline"
    experiment_fail_fast: bool = False
    experiment_minimum_metric_coverage: float = 0.80

@dataclass(frozen=True)
class PipelineParameters:
    paths: DataAndFigureParameters = field(default_factory=DataAndFigureParameters)
    funding_stress: FundingStressIndexParameters = field(default_factory=FundingStressIndexParameters)
    regime_detection: RegimeDetectionParameters = field(default_factory=RegimeDetectionParameters)
    connectedness: ConnectednessParameters = field(default_factory=ConnectednessParameters)
    constraints: ConstraintMappingParameters = field(default_factory=ConstraintMappingParameters)
    abm: ABMParameters = field(default_factory=ABMParameters)

PARAMETERS = PipelineParameters()