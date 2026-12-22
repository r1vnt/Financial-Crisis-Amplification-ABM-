from pathlib import Path
from importlib import import_module

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import networkx as nx
from numba import njit, prange
from joblib import Parallel, delayed

core_fsi_inputs_module = import_module("03_funding_stress_index.01_get_FSI_core_inputs")
DEFAULT_OUTPUT_ROOT = core_fsi_inputs_module.DEFAULT_OUTPUT_ROOT
PROJECT_DIR = core_fsi_inputs_module.PROJECT_DIR


CONNECTEDNESS_INPUT_PANEL_FILE = DEFAULT_OUTPUT_ROOT / "25_connectedness_input_panel.csv"
CONNECTEDNESS_INPUT_MANIFEST_FILE = DEFAULT_OUTPUT_ROOT / "25_connectedness_input_manifest.csv"

TOTAL_CONNECTEDNESS_FILE = DEFAULT_OUTPUT_ROOT / "26_total_connectedness_index.csv"
DIRECTIONAL_TO_FILE = DEFAULT_OUTPUT_ROOT / "27_directional_connectedness_to.csv"
DIRECTIONAL_FROM_FILE = DEFAULT_OUTPUT_ROOT / "28_directional_connectedness_from.csv"
NET_CONNECTEDNESS_FILE = DEFAULT_OUTPUT_ROOT / "29_net_connectedness.csv"
PAIRWISE_CONNECTEDNESS_FILE = DEFAULT_OUTPUT_ROOT / "30_pairwise_connectedness_matrices.csv"
CONNECTEDNESS_REGIME_SUMMARY_FILE = DEFAULT_OUTPUT_ROOT / "31_connectedness_regime_summary.csv"
CONNECTEDNESS_MODEL_SUMMARY_FILE = DEFAULT_OUTPUT_ROOT / "32_connectedness_model_summary.csv"
ABM_NODE_RISK_WEIGHTS_FILE = DEFAULT_OUTPUT_ROOT / "33_connectedness_abm_node_risk_weights.csv"
ABM_PAIRWISE_RISK_LIMITS_FILE = DEFAULT_OUTPUT_ROOT / "34_connectedness_abm_pairwise_risk_limits.csv"
CONNECTEDNESS_SENSITIVITY_FILE = DEFAULT_OUTPUT_ROOT / "35_connectedness_specification_sensitivity.csv"

TOTAL_CONNECTEDNESS_GRAPH_FILE = PROJECT_DIR / "02_figures" / "16_total_connectedness_index.png"
DIRECTIONAL_CONNECTEDNESS_GRAPH_FILE = PROJECT_DIR / "02_figures" / "17_directional_connectedness.png"
NET_CONNECTEDNESS_GRAPH_FILE = PROJECT_DIR / "02_figures" / "18_net_connectedness.png"
CONNECTEDNESS_MATRIX_GRAPH_FILE = PROJECT_DIR / "02_figures" / "19_connectedness_matrix_snapshots.png"
CONNECTEDNESS_NETWORK_GRAPH_FILE = PROJECT_DIR / "02_figures" / "20_connectedness_network.png"
TCI_VELOCITY_GRAPH_FILE = PROJECT_DIR / "02_figures" / "23_tci_velocity.png"

REGIME_COLUMNS = ["threshold_regime","threshold_crisis_indicator","threshold_recovery_indicator","threshold_crisis_probability","hmm_regime","hmm_crisis_indicator","hmm_crisis_probability",]


def load_connectedness_inputs(input_root: str | Path = DEFAULT_OUTPUT_ROOT, date_col: str = "Dates") -> tuple[pd.DataFrame, pd.DataFrame]:
    input_root = Path(input_root).expanduser()
    panel_path = input_root / CONNECTEDNESS_INPUT_PANEL_FILE.name
    manifest_path = input_root / CONNECTEDNESS_INPUT_MANIFEST_FILE.name

    if not panel_path.exists():
        raise FileNotFoundError(f"Could not find connectedness input panel: {panel_path}. Run build_connectedness_input_panel first.")

    if not manifest_path.exists():
        raise FileNotFoundError(f"Could not find connectedness input manifest: {manifest_path}. Run build_connectedness_input_panel first.")

    panel = pd.read_csv(panel_path)
    manifest = pd.read_csv(manifest_path)

    if date_col not in panel.columns:
        raise ValueError(f"Could not find date column in connectedness panel: {date_col}")

    panel[date_col] = pd.to_datetime(panel[date_col], errors="coerce")
    panel = panel[panel[date_col].notna()].copy()
    panel = panel.sort_values(date_col)

    print(f"Loaded connectedness input panel: {panel_path}")
    print(f"Loaded connectedness input manifest: {manifest_path}")

    return panel, manifest


def get_connectedness_columns(panel: pd.DataFrame, manifest: pd.DataFrame) -> list[str]:
    if "connectedness_column" not in manifest.columns:
        raise ValueError("Manifest must contain a connectedness_column field.")
    columns = [col for col in manifest["connectedness_column"].dropna().astype(str).tolist() if col in panel.columns]
    if not columns:
        raise ValueError("No connectedness input variables were found in the panel.")
    return columns


def get_node_labels(manifest: pd.DataFrame, connectedness_columns: list[str]) -> dict[str, str]:
    if "node_label" not in manifest.columns:
        return {col: col for col in connectedness_columns}
    label_map = {}
    for _, row in manifest.iterrows():
        col = row.get("connectedness_column")
        label = row.get("node_label")
        if col in connectedness_columns:
            label_map[col] = str(label)
    for col in connectedness_columns:
        label_map.setdefault(col, col)

    return label_map


def get_manifest_metadata(manifest: pd.DataFrame, connectedness_column: str) -> dict[str, object]:
    if "connectedness_column" not in manifest.columns:
        return {}
    
    local = manifest[manifest["connectedness_column"].astype(str).eq(connectedness_column)]
    
    if local.empty:
        return {}

    row = local.iloc[0]
    metadata_cols = ["node_name", "node_label", "agent_class", "balance_sheet_side", "liquidity_impact", "constraint_mapping", "behavioural_trigger", "abm_node_type"]

    return {col: row[col] for col in metadata_cols if col in row.index}


def build_var_design_matrix(values: np.ndarray, lag_order: int) -> tuple[np.ndarray, np.ndarray]:
    observations, _ = values.shape

    if observations <= lag_order:
        raise ValueError("Not enough observations to estimate the VAR.")

    y = values[lag_order:, :]
    x_rows = []

    for t in range(lag_order, observations):
        row = [1.0]
        for lag in range(1, lag_order + 1):
            row.extend(values[t - lag, :])
        x_rows.append(row)

    x = np.asarray(x_rows, dtype=float)
    return x, y


def build_companion_matrix(coefficient_matrices: np.ndarray) -> np.ndarray:
    lag_order, n_variables, _ = coefficient_matrices.shape
    companion = np.zeros((n_variables * lag_order, n_variables * lag_order), dtype=float)
    companion[:n_variables, :] = np.hstack(coefficient_matrices)
    if lag_order > 1:
        companion[n_variables:, :-n_variables] = np.eye(n_variables * (lag_order - 1))
    return companion


def calculate_stability_radius(coefficient_matrices: np.ndarray) -> float:
    companion = build_companion_matrix(coefficient_matrices)
    eigenvalues = np.linalg.eigvals(companion)
    radius = float(np.max(np.abs(eigenvalues)))
    return radius


def estimate_var_ridge(values: np.ndarray, lag_order: int = 1, ridge_alpha: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    x, y = build_var_design_matrix(values, lag_order=lag_order)

    if ridge_alpha <= 0:
        beta, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    else:
        penalty = np.eye(x.shape[1])
        penalty[0, 0] = 0.0
        lhs = x.T @ x + ridge_alpha * penalty
        rhs = x.T @ y
        beta = np.linalg.solve(lhs, rhs)

    residuals = y - x @ beta
    n_variables = y.shape[1]
    n_parameters = x.shape[1]
    degrees_of_freedom = max(len(y) - n_parameters, 1)
    sigma = residuals.T @ residuals / degrees_of_freedom
    coefficient_matrices = []

    for lag in range(lag_order):
        start = 1 + lag * n_variables
        end = start + n_variables
        coefficient_matrices.append(beta[start:end, :].T)

    return np.asarray(coefficient_matrices), sigma


def residual_covariance_for_coefficients(values: np.ndarray, coefficient_matrices: np.ndarray) -> np.ndarray:
    """Re-estimate the intercept and covariance for the supplied VAR slopes."""
    lag_order, n_variables, _ = coefficient_matrices.shape
    _, y = build_var_design_matrix(values, lag_order=lag_order)
    fitted_without_intercept = np.zeros_like(y, dtype=float)
    for row_index, t in enumerate(range(lag_order, len(values))):
        for lag in range(1, lag_order + 1):
            fitted_without_intercept[row_index] += (
                coefficient_matrices[lag - 1] @ values[t - lag]
            )
    intercept = np.mean(y - fitted_without_intercept, axis=0)
    residuals = y - fitted_without_intercept - intercept
    n_parameters = 1 + lag_order * n_variables
    degrees_of_freedom = max(len(y) - n_parameters, 1)
    return residuals.T @ residuals / degrees_of_freedom


def estimate_stable_var(values: np.ndarray, lag_order: int = 1, stability_threshold: float = 0.995, ridge_grid: tuple[float, ...] = (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    last_coefficients = None
    last_sigma = None
    last_radius = np.nan
    initial_radius = np.nan
    chosen_alpha = np.nan
    stability_method = "failed"

    for ridge_alpha in ridge_grid:
        coefficient_matrices, sigma = estimate_var_ridge(values=values, lag_order=lag_order, ridge_alpha=ridge_alpha)
        radius = calculate_stability_radius(coefficient_matrices)
        
        if ridge_alpha == ridge_grid[0]:
            initial_radius = radius
        
        last_coefficients = coefficient_matrices
        last_sigma = sigma
        last_radius = radius

        if np.isfinite(radius) and radius < stability_threshold:
            chosen_alpha = ridge_alpha
            stability_method = "ols" if ridge_alpha == 0 else "ridge"
            return coefficient_matrices, sigma, {"initial_stability_radius": initial_radius, "final_stability_radius": radius, "ridge_alpha": chosen_alpha, "stability_method": stability_method, "coefficient_shrinkage_scale": 1.0, "var_is_stable": True}
    
    if last_coefficients is None or last_sigma is None:
        raise RuntimeError("Stable VAR estimation failed before producing coefficients.")

    lower_scale, upper_scale = 0.0, 1.0
    for _ in range(50):
        trial_scale = (lower_scale + upper_scale) / 2.0
        trial_radius = calculate_stability_radius(last_coefficients * trial_scale)
        if np.isfinite(trial_radius) and trial_radius < stability_threshold:
            lower_scale = trial_scale
        else:
            upper_scale = trial_scale
            
    shrinkage_scale = lower_scale
    stable_coefficients = last_coefficients * shrinkage_scale
    stable_radius = calculate_stability_radius(stable_coefficients)
    stable_sigma = residual_covariance_for_coefficients(
        values=values,
        coefficient_matrices=stable_coefficients,
    )
    return stable_coefficients, stable_sigma, {"initial_stability_radius": initial_radius, "final_stability_radius": stable_radius, "ridge_alpha": ridge_grid[-1], "stability_method": "ridge_plus_coefficient_shrinkage", "coefficient_shrinkage_scale": shrinkage_scale, "var_is_stable": bool(np.isfinite(stable_radius) and stable_radius < stability_threshold)}


@njit(cache=True)
def compute_ma_matrices(coefficient_matrices: np.ndarray, forecast_horizon: int = 10) -> np.ndarray:
    lag_order, n_variables, _ = coefficient_matrices.shape
    phi = np.zeros((forecast_horizon, n_variables, n_variables), dtype=np.float64)
    phi[0] = np.eye(n_variables)
    for horizon in range(1, forecast_horizon):
        accumulator = np.zeros((n_variables, n_variables), dtype=np.float64)
        for lag in range(1, min(lag_order, horizon) + 1):
            accumulator += coefficient_matrices[lag - 1] @ phi[horizon - lag]
        phi[horizon] = accumulator
    return phi


@njit(cache=True)
def _compute_fevd_kernel(phi: np.ndarray, sigma: np.ndarray, sigma_diag: np.ndarray, forecast_horizon: int, n_variables: int) -> np.ndarray:
    theta = np.zeros((n_variables, n_variables), dtype=np.float64)
    for receiver in range(n_variables):
        denominator = 0.0
        for horizon in range(forecast_horizon):
            row = phi[horizon][receiver:receiver + 1, :]
            denominator += float((row @ sigma @ row.T)[0, 0])
        
        for transmitter in range(n_variables):
            numerator = 0.0
            for horizon in range(forecast_horizon):
                impact = (phi[horizon] @ sigma)[receiver, transmitter]
                numerator += impact ** 2
            theta[receiver, transmitter] = numerator / sigma_diag[transmitter] / denominator
    return theta


def compute_generalised_fevd(coefficient_matrices: np.ndarray, sigma: np.ndarray, forecast_horizon: int = 10, scale_to_percent: bool = True) -> np.ndarray:
    if not np.all(np.isfinite(sigma)):
        raise ValueError("Residual covariance contains non-finite values.")
    if not np.allclose(sigma, sigma.T, rtol=1e-8, atol=1e-10):
        raise ValueError("Residual covariance is not symmetric.")
    sigma_diag = np.diag(sigma).copy()
    if np.any(sigma_diag <= 0):
        raise ValueError("Residual variances must all be strictly positive.")
    minimum_eigenvalue = float(np.min(np.linalg.eigvalsh(sigma)))
    if minimum_eigenvalue < -1e-10:
        raise ValueError("Residual covariance is not positive semidefinite.")

    phi = compute_ma_matrices(coefficient_matrices=coefficient_matrices, forecast_horizon=forecast_horizon)
    n_variables = sigma.shape[0]
    
    theta = _compute_fevd_kernel(phi, sigma, sigma_diag, forecast_horizon, n_variables)

    if not np.all(np.isfinite(theta)):
        raise ValueError("FEVD contains non-finite variance shares.")
    row_sums = np.sum(theta, axis=1, keepdims=True)
    if np.any(~np.isfinite(row_sums)) or np.any(row_sums <= 0):
        raise ValueError("FEVD rows cannot be normalised.")

    theta_normalised = theta / row_sums

    if scale_to_percent:
        theta_normalised = theta_normalised * 100.0

    expected_row_sum = 100.0 if scale_to_percent else 1.0
    if not np.all(np.isfinite(theta_normalised)):
        raise ValueError("Normalised FEVD contains non-finite values.")
    if not np.allclose(
        theta_normalised.sum(axis=1),
        expected_row_sum,
        rtol=1e-7,
        atol=1e-7,
    ):
        raise ValueError("Normalised FEVD rows do not sum to the expected scale.")

    return theta_normalised


def summarise_connectedness_matrix(connectedness_matrix: np.ndarray, connectedness_columns: list[str], date_value: pd.Timestamp) -> tuple[dict, dict, dict, dict, list[tuple[pd.Timestamp, str, str, float]]]:
    n_variables = len(connectedness_columns)
    off_diagonal_matrix = connectedness_matrix.copy()
    np.fill_diagonal(off_diagonal_matrix, 0.0)
    total_connectedness = np.nansum(off_diagonal_matrix) / n_variables
    to_others = np.nansum(off_diagonal_matrix, axis=0) / n_variables
    from_others = np.nansum(off_diagonal_matrix, axis=1) / n_variables
    net_connectedness = to_others - from_others
    tci_row = {"Dates": date_value, "total_connectedness_index": total_connectedness}
    to_row = {"Dates": date_value}
    from_row = {"Dates": date_value}
    net_row = {"Dates": date_value}
    pairwise_rows = []

    for i, receiver_col in enumerate(connectedness_columns):
        from_row[receiver_col] = from_others[i]
        for j, transmitter_col in enumerate(connectedness_columns):
            if i == 0:
                to_row[transmitter_col] = to_others[j]
                net_row[transmitter_col] = net_connectedness[j]
            if receiver_col == transmitter_col:
                continue
            pairwise_rows.append((date_value, receiver_col, transmitter_col, float(connectedness_matrix[i, j])))
    return tci_row, to_row, from_row, net_row, pairwise_rows


def compute_non_overlapping_change(values: pd.Series, periods: int, tick_ids: pd.Series | None = None) -> pd.Series:
    numeric_values = pd.to_numeric(values, errors="coerce")
    output = pd.Series(np.nan, index=numeric_values.index, dtype=float)
    if periods <= 0:
        raise ValueError("Non-overlapping change periods must be positive.")

    if tick_ids is None:
        ticks = pd.Series(np.arange(len(numeric_values)), index=numeric_values.index)
    else:
        ticks = pd.to_numeric(tick_ids, errors="coerce")

    available = numeric_values.notna() & ticks.notna()
    if not available.any():
        return output

    first_tick = float(ticks.loc[available].iloc[0])
    block_end = available & (((ticks - first_tick + 1) % periods) == 0)
    selected = pd.DataFrame({"value": numeric_values[block_end], "tick": ticks[block_end]})
    if selected.empty:
        return output

    changes = selected["value"].diff()
    consecutive_blocks = selected["tick"].diff().eq(periods)
    output.loc[selected.index] = changes.where(consecutive_blocks)
    return output


def add_tci_velocity_and_triggers(total_connectedness: pd.DataFrame, date_col: str = "Dates", velocity_windows: tuple[int, ...] = (3, 5), trigger_window: int = 252, trigger_quantile: float = 0.95, fixed_velocity_trigger: float = 15.0) -> pd.DataFrame:
    output = total_connectedness.copy()
    output = output.sort_values(date_col)

    tci = pd.to_numeric(output["total_connectedness_index"], errors="coerce")
    daily_min_periods = min(
        trigger_window,
        max(20, min(60, trigger_window)),
    )

    for window in velocity_windows:
        velocity_col = f"tci_velocity_{window}d"
        threshold_col = f"tci_velocity_threshold_{window}d"
        trigger_col = f"tci_velocity_trigger_{window}d"
        score_col = f"tci_velocity_score_{window}d"
        if window == 5:
            output[velocity_col] = compute_non_overlapping_change(
                tci,
                periods=window,
                tick_ids=output["tick_id"] if "tick_id" in output.columns else None,
            )
            output[f"{velocity_col}_observation_indicator"] = output[velocity_col].notna().astype(int)
            output[f"{velocity_col}_sampling_method"] = "non_overlapping_tick_blocks"
            observed_velocity = output.loc[output[velocity_col].notna(), velocity_col]
            block_history = max(1, int(np.ceil(trigger_window / window)))
            block_min_periods = min(
                block_history,
                max(4, min(12, block_history)),
            )
            observed_threshold = observed_velocity.shift(1).rolling(
                window=block_history,
                min_periods=block_min_periods,
            ).quantile(trigger_quantile)
            output[threshold_col] = observed_threshold.reindex(output.index)
        else:
            output[velocity_col] = tci.diff(periods=window)
            historical_velocity = output[velocity_col].shift(1)
            output[threshold_col] = historical_velocity.rolling(window=trigger_window, min_periods=daily_min_periods).quantile(trigger_quantile)
        output[trigger_col] = ((output[velocity_col].gt(output[threshold_col]) & output[threshold_col].notna()) | output[velocity_col].ge(fixed_velocity_trigger)).astype(int)
        denominator = output[threshold_col].replace(0, np.nan)
        output[score_col] = (output[velocity_col] / denominator).replace([np.inf, -np.inf], np.nan).clip(lower=0)
        if window != 5:
            output[score_col] = output[score_col].fillna(0)
    historical_tci = tci.shift(1)

    output["tci_level_threshold"] = historical_tci.rolling(window=trigger_window, min_periods=daily_min_periods).quantile(trigger_quantile)
    output["tci_level_trigger"] = (tci.gt(output["tci_level_threshold"]) & output["tci_level_threshold"].notna()).astype(int)
    trigger_cols = [col for col in output.columns if col.startswith("tci_velocity_trigger_")] + ["tci_level_trigger"]
    output["systemic_contagion_trigger"] = (output[trigger_cols].sum(axis=1).gt(0).astype(int))
    output["contagion_velocity"] = output["tci_velocity_5d"]

    return output


def _process_single_window(end_index, window_size, lag_order, forecast_horizon, stability_threshold, use_valid_indicator, values, dates, tick_values, working_panel, connectedness_columns):
    window_values = values[end_index - window_size:end_index, :]
    window_panel = working_panel.iloc[end_index - window_size:end_index]
    date_value = pd.to_datetime(dates[end_index - 1])
    tick_value = int(tick_values[end_index - 1]) if tick_values is not None else np.nan

    base_model_row = {"Dates": date_value, "tick_id": tick_value, "window_size": window_size, "lag_order": lag_order, "forecast_horizon": forecast_horizon, "variables": len(connectedness_columns)}

    if not np.all(np.isfinite(window_values)):
        return None, {**base_model_row, "window_accepted": False, "rejection_reason": "missing_or_nonfinite_input"}
    if use_valid_indicator and "connectedness_valid_indicator" in window_panel.columns and not window_panel["connectedness_valid_indicator"].eq(1).all():
        return None, {**base_model_row, "window_accepted": False, "rejection_reason": "invalid_standardisation_history"}
    if tick_values is not None and not np.all(np.diff(window_panel["tick_id"].to_numpy(dtype=float)) == 1):
        return None, {**base_model_row, "window_accepted": False, "rejection_reason": "nonconsecutive_ticks"}

    try:
        coefficient_matrices, sigma, stability_diagnostics = estimate_stable_var(values=window_values, lag_order=lag_order, stability_threshold=stability_threshold)
        if not stability_diagnostics.get("var_is_stable", False):
            raise ValueError("VAR remains unstable after ridge and coefficient shrinkage.")
        
        connectedness_matrix = compute_generalised_fevd(coefficient_matrices=coefficient_matrices, sigma=sigma, forecast_horizon=forecast_horizon, scale_to_percent=True)
        tci_row, to_row, from_row, net_row, local_pairwise_rows = summarise_connectedness_matrix(connectedness_matrix=connectedness_matrix, connectedness_columns=connectedness_columns, date_value=date_value)
        
        for row in [tci_row, to_row, from_row, net_row]:
            row["tick_id"] = tick_value
            
        formatted_pairwise = [(pair_date, receiver, transmitter, connectedness, tick_value) for pair_date, receiver, transmitter, connectedness in local_pairwise_rows]
        
        sign, log_determinant = np.linalg.slogdet(sigma)
        effective_observations = window_size - lag_order
        total_parameters = len(connectedness_columns) * (1 + lag_order * len(connectedness_columns))
        aic = log_determinant + 2.0 * total_parameters / effective_observations if sign > 0 else np.nan
        bic = log_determinant + np.log(effective_observations) * total_parameters / effective_observations if sign > 0 else np.nan
        
        model_row = {**base_model_row, "window_accepted": True, "rejection_reason": "", "minimum_residual_variance": float(np.min(np.diag(sigma))), "maximum_residual_variance": float(np.max(np.diag(sigma))), "aic": aic, "bic": bic}
        model_row.update(stability_diagnostics)
        
        return (tci_row, to_row, from_row, net_row, formatted_pairwise, model_row), None

    except Exception as exc:
        return None, {**base_model_row, "window_accepted": False, "rejection_reason": str(exc)}


def estimate_rolling_connectedness(panel: pd.DataFrame, connectedness_columns: list[str], date_col: str = "Dates", window_size: int = 252, lag_order: int = 1, forecast_horizon: int = 10, min_window_observations: int | None = None, stability_threshold: float = 0.995, use_valid_indicator: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    if min_window_observations is None:
        min_window_observations = window_size

    keep_columns = [date_col] + connectedness_columns

    if "tick_id" in panel.columns:
        keep_columns.append("tick_id")

    if "connectedness_valid_indicator" in panel.columns:
        keep_columns.append("connectedness_valid_indicator")

    working_panel = panel[keep_columns].copy()
    working_panel[connectedness_columns] = working_panel[connectedness_columns].apply(pd.to_numeric, errors="coerce")

    working_panel = working_panel.sort_values(date_col)

    if len(working_panel) < min_window_observations:
        raise ValueError(f"Not enough observations for rolling connectedness. Need at least {min_window_observations}, found {len(working_panel)}.")

    values = working_panel[connectedness_columns].to_numpy(dtype=float)
    dates = working_panel[date_col].to_numpy()
    tick_values = working_panel["tick_id"].to_numpy() if "tick_id" in working_panel.columns else None

    start_index = window_size
    end_indices = list(range(start_index, len(working_panel) + 1))

    print(f"Parallelising {len(end_indices)} rolling connectedness windows across available CPU cores...")

    parallel_results = Parallel(n_jobs=-1)(
        delayed(_process_single_window)(
            end_index, window_size, lag_order, forecast_horizon, 
            stability_threshold, use_valid_indicator, values, dates, 
            tick_values, working_panel, connectedness_columns
        )
        for end_index in end_indices
    )

    tci_rows = []
    to_rows = []
    from_rows = []
    net_rows = []
    pairwise_rows = []
    model_rows = []

    for success_data, error_data in parallel_results:
        if error_data is not None:
            model_rows.append(error_data)
        if success_data is not None:
            tci_row, to_row, from_row, net_row, local_pairwise, model_row = success_data
            tci_rows.append(tci_row)
            to_rows.append(to_row)
            from_rows.append(from_row)
            net_rows.append(net_row)
            pairwise_rows.extend(local_pairwise)
            model_rows.append(model_row)

    total_connectedness = pd.DataFrame(tci_rows)
    directional_to = pd.DataFrame(to_rows)
    directional_from = pd.DataFrame(from_rows)
    net_connectedness = pd.DataFrame(net_rows)
    pairwise_connectedness = pd.DataFrame.from_records(pairwise_rows, columns=["Dates", "receiver", "transmitter", "connectedness", "tick_id"])
    model_summary = pd.DataFrame(model_rows)
    
    return (total_connectedness, directional_to, directional_from, net_connectedness, pairwise_connectedness, model_summary)

from pathlib import Path
from importlib import import_module

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import networkx as nx
from numba import njit, prange
from joblib import Parallel, delayed

core_fsi_inputs_module = import_module("03_funding_stress_index.01_get_FSI_core_inputs")
DEFAULT_OUTPUT_ROOT = core_fsi_inputs_module.DEFAULT_OUTPUT_ROOT
PROJECT_DIR = core_fsi_inputs_module.PROJECT_DIR


CONNECTEDNESS_INPUT_PANEL_FILE = DEFAULT_OUTPUT_ROOT / "25_connectedness_input_panel.csv"
CONNECTEDNESS_INPUT_MANIFEST_FILE = DEFAULT_OUTPUT_ROOT / "25_connectedness_input_manifest.csv"

TOTAL_CONNECTEDNESS_FILE = DEFAULT_OUTPUT_ROOT / "26_total_connectedness_index.csv"
DIRECTIONAL_TO_FILE = DEFAULT_OUTPUT_ROOT / "27_directional_connectedness_to.csv"
DIRECTIONAL_FROM_FILE = DEFAULT_OUTPUT_ROOT / "28_directional_connectedness_from.csv"
NET_CONNECTEDNESS_FILE = DEFAULT_OUTPUT_ROOT / "29_net_connectedness.csv"
PAIRWISE_CONNECTEDNESS_FILE = DEFAULT_OUTPUT_ROOT / "30_pairwise_connectedness_matrices.csv"
CONNECTEDNESS_REGIME_SUMMARY_FILE = DEFAULT_OUTPUT_ROOT / "31_connectedness_regime_summary.csv"
CONNECTEDNESS_MODEL_SUMMARY_FILE = DEFAULT_OUTPUT_ROOT / "32_connectedness_model_summary.csv"
ABM_NODE_RISK_WEIGHTS_FILE = DEFAULT_OUTPUT_ROOT / "33_connectedness_abm_node_risk_weights.csv"
ABM_PAIRWISE_RISK_LIMITS_FILE = DEFAULT_OUTPUT_ROOT / "34_connectedness_abm_pairwise_risk_limits.csv"
CONNECTEDNESS_SENSITIVITY_FILE = DEFAULT_OUTPUT_ROOT / "35_connectedness_specification_sensitivity.csv"

TOTAL_CONNECTEDNESS_GRAPH_FILE = PROJECT_DIR / "02_figures" / "16_total_connectedness_index.png"
DIRECTIONAL_CONNECTEDNESS_GRAPH_FILE = PROJECT_DIR / "02_figures" / "17_directional_connectedness.png"
NET_CONNECTEDNESS_GRAPH_FILE = PROJECT_DIR / "02_figures" / "18_net_connectedness.png"
CONNECTEDNESS_MATRIX_GRAPH_FILE = PROJECT_DIR / "02_figures" / "19_connectedness_matrix_snapshots.png"
CONNECTEDNESS_NETWORK_GRAPH_FILE = PROJECT_DIR / "02_figures" / "20_connectedness_network.png"
TCI_VELOCITY_GRAPH_FILE = PROJECT_DIR / "02_figures" / "23_tci_velocity.png"

REGIME_COLUMNS = ["threshold_regime","threshold_crisis_indicator","threshold_recovery_indicator","threshold_crisis_probability","hmm_regime","hmm_crisis_indicator","hmm_crisis_probability",]


def load_connectedness_inputs(input_root: str | Path = DEFAULT_OUTPUT_ROOT, date_col: str = "Dates") -> tuple[pd.DataFrame, pd.DataFrame]:
    input_root = Path(input_root).expanduser()
    panel_path = input_root / CONNECTEDNESS_INPUT_PANEL_FILE.name
    manifest_path = input_root / CONNECTEDNESS_INPUT_MANIFEST_FILE.name

    if not panel_path.exists():
        raise FileNotFoundError(f"Could not find connectedness input panel: {panel_path}. Run build_connectedness_input_panel first.")

    if not manifest_path.exists():
        raise FileNotFoundError(f"Could not find connectedness input manifest: {manifest_path}. Run build_connectedness_input_panel first.")

    panel = pd.read_csv(panel_path)
    manifest = pd.read_csv(manifest_path)

    if date_col not in panel.columns:
        raise ValueError(f"Could not find date column in connectedness panel: {date_col}")

    panel[date_col] = pd.to_datetime(panel[date_col], errors="coerce")
    panel = panel[panel[date_col].notna()].copy()
    panel = panel.sort_values(date_col)

    print(f"Loaded connectedness input panel: {panel_path}")
    print(f"Loaded connectedness input manifest: {manifest_path}")

    return panel, manifest


def get_connectedness_columns(panel: pd.DataFrame, manifest: pd.DataFrame) -> list[str]:
    if "connectedness_column" not in manifest.columns:
        raise ValueError("Manifest must contain a connectedness_column field.")
    columns = [col for col in manifest["connectedness_column"].dropna().astype(str).tolist() if col in panel.columns]
    if not columns:
        raise ValueError("No connectedness input variables were found in the panel.")
    return columns


def get_node_labels(manifest: pd.DataFrame, connectedness_columns: list[str]) -> dict[str, str]:
    if "node_label" not in manifest.columns:
        return {col: col for col in connectedness_columns}
    label_map = {}
    for _, row in manifest.iterrows():
        col = row.get("connectedness_column")
        label = row.get("node_label")
        if col in connectedness_columns:
            label_map[col] = str(label)
    for col in connectedness_columns:
        label_map.setdefault(col, col)

    return label_map


def get_manifest_metadata(manifest: pd.DataFrame, connectedness_column: str) -> dict[str, object]:
    if "connectedness_column" not in manifest.columns:
        return {}
    
    local = manifest[manifest["connectedness_column"].astype(str).eq(connectedness_column)]
    
    if local.empty:
        return {}

    row = local.iloc[0]
    metadata_cols = ["node_name", "node_label", "agent_class", "balance_sheet_side", "liquidity_impact", "constraint_mapping", "behavioural_trigger", "abm_node_type"]

    return {col: row[col] for col in metadata_cols if col in row.index}


def build_var_design_matrix(values: np.ndarray, lag_order: int) -> tuple[np.ndarray, np.ndarray]:
    observations, _ = values.shape

    if observations <= lag_order:
        raise ValueError("Not enough observations to estimate the VAR.")

    y = values[lag_order:, :]
    x_rows = []

    for t in range(lag_order, observations):
        row = [1.0]
        for lag in range(1, lag_order + 1):
            row.extend(values[t - lag, :])
        x_rows.append(row)

    x = np.asarray(x_rows, dtype=float)
    return x, y


def build_companion_matrix(coefficient_matrices: np.ndarray) -> np.ndarray:
    lag_order, n_variables, _ = coefficient_matrices.shape
    companion = np.zeros((n_variables * lag_order, n_variables * lag_order), dtype=float)
    companion[:n_variables, :] = np.hstack(coefficient_matrices)
    if lag_order > 1:
        companion[n_variables:, :-n_variables] = np.eye(n_variables * (lag_order - 1))
    return companion


def calculate_stability_radius(coefficient_matrices: np.ndarray) -> float:
    companion = build_companion_matrix(coefficient_matrices)
    eigenvalues = np.linalg.eigvals(companion)
    radius = float(np.max(np.abs(eigenvalues)))
    return radius


def estimate_var_ridge(values: np.ndarray, lag_order: int = 1, ridge_alpha: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    x, y = build_var_design_matrix(values, lag_order=lag_order)

    if ridge_alpha <= 0:
        beta, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    else:
        penalty = np.eye(x.shape[1])
        penalty[0, 0] = 0.0
        lhs = x.T @ x + ridge_alpha * penalty
        rhs = x.T @ y
        beta = np.linalg.solve(lhs, rhs)

    residuals = y - x @ beta
    n_variables = y.shape[1]
    n_parameters = x.shape[1]
    degrees_of_freedom = max(len(y) - n_parameters, 1)
    sigma = residuals.T @ residuals / degrees_of_freedom
    coefficient_matrices = []

    for lag in range(lag_order):
        start = 1 + lag * n_variables
        end = start + n_variables
        coefficient_matrices.append(beta[start:end, :].T)

    return np.asarray(coefficient_matrices), sigma


def residual_covariance_for_coefficients(values: np.ndarray, coefficient_matrices: np.ndarray) -> np.ndarray:
    lag_order, n_variables, _ = coefficient_matrices.shape
    _, y = build_var_design_matrix(values, lag_order=lag_order)
    fitted_without_intercept = np.zeros_like(y, dtype=float)
    for row_index, t in enumerate(range(lag_order, len(values))):
        for lag in range(1, lag_order + 1):
            fitted_without_intercept[row_index] += (
                coefficient_matrices[lag - 1] @ values[t - lag]
            )
    intercept = np.mean(y - fitted_without_intercept, axis=0)
    residuals = y - fitted_without_intercept - intercept
    n_parameters = 1 + lag_order * n_variables
    degrees_of_freedom = max(len(y) - n_parameters, 1)
    return residuals.T @ residuals / degrees_of_freedom


def estimate_stable_var(values: np.ndarray, lag_order: int = 1, stability_threshold: float = 0.995, ridge_grid: tuple[float, ...] = (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    last_coefficients = None
    last_sigma = None
    last_radius = np.nan
    initial_radius = np.nan
    chosen_alpha = np.nan
    stability_method = "failed"

    for ridge_alpha in ridge_grid:
        coefficient_matrices, sigma = estimate_var_ridge(values=values, lag_order=lag_order, ridge_alpha=ridge_alpha)
        radius = calculate_stability_radius(coefficient_matrices)
        
        if ridge_alpha == ridge_grid[0]:
            initial_radius = radius
        
        last_coefficients = coefficient_matrices
        last_sigma = sigma
        last_radius = radius

        if np.isfinite(radius) and radius < stability_threshold:
            chosen_alpha = ridge_alpha
            stability_method = "ols" if ridge_alpha == 0 else "ridge"
            return coefficient_matrices, sigma, {"initial_stability_radius": initial_radius, "final_stability_radius": radius, "ridge_alpha": chosen_alpha, "stability_method": stability_method, "coefficient_shrinkage_scale": 1.0, "var_is_stable": True}
    
    if last_coefficients is None or last_sigma is None:
        raise RuntimeError("Stable VAR estimation failed before producing coefficients.")

    lower_scale, upper_scale = 0.0, 1.0
    for _ in range(50):
        trial_scale = (lower_scale + upper_scale) / 2.0
        trial_radius = calculate_stability_radius(last_coefficients * trial_scale)
        if np.isfinite(trial_radius) and trial_radius < stability_threshold:
            lower_scale = trial_scale
        else:
            upper_scale = trial_scale
            
    shrinkage_scale = lower_scale
    stable_coefficients = last_coefficients * shrinkage_scale
    stable_radius = calculate_stability_radius(stable_coefficients)
    stable_sigma = residual_covariance_for_coefficients(
        values=values,
        coefficient_matrices=stable_coefficients,
    )
    return stable_coefficients, stable_sigma, {"initial_stability_radius": initial_radius, "final_stability_radius": stable_radius, "ridge_alpha": ridge_grid[-1], "stability_method": "ridge_plus_coefficient_shrinkage", "coefficient_shrinkage_scale": shrinkage_scale, "var_is_stable": bool(np.isfinite(stable_radius) and stable_radius < stability_threshold)}


@njit(cache=True)
def compute_ma_matrices(coefficient_matrices: np.ndarray, forecast_horizon: int = 10) -> np.ndarray:
    lag_order, n_variables, _ = coefficient_matrices.shape
    phi = np.zeros((forecast_horizon, n_variables, n_variables), dtype=np.float64)
    phi[0] = np.eye(n_variables)
    for horizon in range(1, forecast_horizon):
        accumulator = np.zeros((n_variables, n_variables), dtype=np.float64)
        for lag in range(1, min(lag_order, horizon) + 1):
            accumulator += coefficient_matrices[lag - 1] @ phi[horizon - lag]
        phi[horizon] = accumulator
    return phi


@njit(cache=True)
def _compute_fevd_kernel(phi: np.ndarray, sigma: np.ndarray, sigma_diag: np.ndarray, forecast_horizon: int, n_variables: int) -> np.ndarray:
    theta = np.zeros((n_variables, n_variables), dtype=np.float64)
    for receiver in range(n_variables):
        denominator = 0.0
        for horizon in range(forecast_horizon):
            row = phi[horizon][receiver:receiver + 1, :]
            denominator += float((row @ sigma @ row.T)[0, 0])
        
        for transmitter in range(n_variables):
            numerator = 0.0
            for horizon in range(forecast_horizon):
                impact = (phi[horizon] @ sigma)[receiver, transmitter]
                numerator += impact ** 2
            theta[receiver, transmitter] = numerator / sigma_diag[transmitter] / denominator
    return theta


def compute_generalised_fevd(coefficient_matrices: np.ndarray, sigma: np.ndarray, forecast_horizon: int = 10, scale_to_percent: bool = True) -> np.ndarray:
    if not np.all(np.isfinite(sigma)):
        raise ValueError("Residual covariance contains non-finite values.")
    if not np.allclose(sigma, sigma.T, rtol=1e-8, atol=1e-10):
        raise ValueError("Residual covariance is not symmetric.")
    sigma_diag = np.diag(sigma).copy()
    if np.any(sigma_diag <= 0):
        raise ValueError("Residual variances must all be strictly positive.")
    minimum_eigenvalue = float(np.min(np.linalg.eigvalsh(sigma)))
    if minimum_eigenvalue < -1e-10:
        raise ValueError("Residual covariance is not positive semidefinite.")

    phi = compute_ma_matrices(coefficient_matrices=coefficient_matrices, forecast_horizon=forecast_horizon)
    n_variables = sigma.shape[0]
    
    theta = _compute_fevd_kernel(phi, sigma, sigma_diag, forecast_horizon, n_variables)

    if not np.all(np.isfinite(theta)):
        raise ValueError("FEVD contains non-finite variance shares.")
    row_sums = np.sum(theta, axis=1, keepdims=True)
    if np.any(~np.isfinite(row_sums)) or np.any(row_sums <= 0):
        raise ValueError("FEVD rows cannot be normalised.")

    theta_normalised = theta / row_sums

    if scale_to_percent:
        theta_normalised = theta_normalised * 100.0

    expected_row_sum = 100.0 if scale_to_percent else 1.0
    if not np.all(np.isfinite(theta_normalised)):
        raise ValueError("Normalised FEVD contains non-finite values.")
    if not np.allclose(
        theta_normalised.sum(axis=1),
        expected_row_sum,
        rtol=1e-7,
        atol=1e-7,
    ):
        raise ValueError("Normalised FEVD rows do not sum to the expected scale.")

    return theta_normalised


def summarise_connectedness_matrix(connectedness_matrix: np.ndarray, connectedness_columns: list[str], date_value: pd.Timestamp) -> tuple[dict, dict, dict, dict, list[tuple[pd.Timestamp, str, str, float]]]:
    n_variables = len(connectedness_columns)
    off_diagonal_matrix = connectedness_matrix.copy()
    np.fill_diagonal(off_diagonal_matrix, 0.0)
    total_connectedness = np.nansum(off_diagonal_matrix) / n_variables
    to_others = np.nansum(off_diagonal_matrix, axis=0) / n_variables
    from_others = np.nansum(off_diagonal_matrix, axis=1) / n_variables
    net_connectedness = to_others - from_others
    tci_row = {"Dates": date_value, "total_connectedness_index": total_connectedness}
    to_row = {"Dates": date_value}
    from_row = {"Dates": date_value}
    net_row = {"Dates": date_value}
    pairwise_rows = []

    for i, receiver_col in enumerate(connectedness_columns):
        from_row[receiver_col] = from_others[i]
        for j, transmitter_col in enumerate(connectedness_columns):
            if i == 0:
                to_row[transmitter_col] = to_others[j]
                net_row[transmitter_col] = net_connectedness[j]
            if receiver_col == transmitter_col:
                continue
            pairwise_rows.append((date_value, receiver_col, transmitter_col, float(connectedness_matrix[i, j])))
    return tci_row, to_row, from_row, net_row, pairwise_rows


def compute_non_overlapping_change(values: pd.Series, periods: int, tick_ids: pd.Series | None = None) -> pd.Series:
    numeric_values = pd.to_numeric(values, errors="coerce")
    output = pd.Series(np.nan, index=numeric_values.index, dtype=float)
    if periods <= 0:
        raise ValueError("Non-overlapping change periods must be positive.")

    if tick_ids is None:
        ticks = pd.Series(np.arange(len(numeric_values)), index=numeric_values.index)
    else:
        ticks = pd.to_numeric(tick_ids, errors="coerce")

    available = numeric_values.notna() & ticks.notna()
    if not available.any():
        return output

    first_tick = float(ticks.loc[available].iloc[0])
    block_end = available & (((ticks - first_tick + 1) % periods) == 0)
    selected = pd.DataFrame({"value": numeric_values[block_end], "tick": ticks[block_end]})
    if selected.empty:
        return output

    changes = selected["value"].diff()
    consecutive_blocks = selected["tick"].diff().eq(periods)
    output.loc[selected.index] = changes.where(consecutive_blocks)
    return output


def add_tci_velocity_and_triggers(total_connectedness: pd.DataFrame, date_col: str = "Dates", velocity_windows: tuple[int, ...] = (3, 5), trigger_window: int = 252, trigger_quantile: float = 0.95, fixed_velocity_trigger: float = 15.0) -> pd.DataFrame:
    output = total_connectedness.copy()
    output = output.sort_values(date_col)

    tci = pd.to_numeric(output["total_connectedness_index"], errors="coerce")
    daily_min_periods = min(
        trigger_window,
        max(20, min(60, trigger_window)),
    )

    for window in velocity_windows:
        velocity_col = f"tci_velocity_{window}d"
        threshold_col = f"tci_velocity_threshold_{window}d"
        trigger_col = f"tci_velocity_trigger_{window}d"
        score_col = f"tci_velocity_score_{window}d"
        if window == 5:
            output[velocity_col] = compute_non_overlapping_change(
                tci,
                periods=window,
                tick_ids=output["tick_id"] if "tick_id" in output.columns else None,
            )
            output[f"{velocity_col}_observation_indicator"] = output[velocity_col].notna().astype(int)
            output[f"{velocity_col}_sampling_method"] = "non_overlapping_tick_blocks"
            observed_velocity = output.loc[output[velocity_col].notna(), velocity_col]
            block_history = max(1, int(np.ceil(trigger_window / window)))
            block_min_periods = min(
                block_history,
                max(4, min(12, block_history)),
            )
            observed_threshold = observed_velocity.shift(1).rolling(
                window=block_history,
                min_periods=block_min_periods,
            ).quantile(trigger_quantile)
            output[threshold_col] = observed_threshold.reindex(output.index)
        else:
            output[velocity_col] = tci.diff(periods=window)
            historical_velocity = output[velocity_col].shift(1)
            output[threshold_col] = historical_velocity.rolling(window=trigger_window, min_periods=daily_min_periods).quantile(trigger_quantile)
        output[trigger_col] = ((output[velocity_col].gt(output[threshold_col]) & output[threshold_col].notna()) | output[velocity_col].ge(fixed_velocity_trigger)).astype(int)
        denominator = output[threshold_col].replace(0, np.nan)
        output[score_col] = (output[velocity_col] / denominator).replace([np.inf, -np.inf], np.nan).clip(lower=0)
        if window != 5:
            output[score_col] = output[score_col].fillna(0)
    historical_tci = tci.shift(1)

    output["tci_level_threshold"] = historical_tci.rolling(window=trigger_window, min_periods=daily_min_periods).quantile(trigger_quantile)
    output["tci_level_trigger"] = (tci.gt(output["tci_level_threshold"]) & output["tci_level_threshold"].notna()).astype(int)
    trigger_cols = [col for col in output.columns if col.startswith("tci_velocity_trigger_")] + ["tci_level_trigger"]
    output["systemic_contagion_trigger"] = (output[trigger_cols].sum(axis=1).gt(0).astype(int))
    output["contagion_velocity"] = output["tci_velocity_5d"]

    return output


def _process_single_window(end_index, window_size, lag_order, forecast_horizon, stability_threshold, use_valid_indicator, values, dates, tick_values, working_panel, connectedness_columns):
    window_values = values[end_index - window_size:end_index, :]
    window_panel = working_panel.iloc[end_index - window_size:end_index]
    date_value = pd.to_datetime(dates[end_index - 1])
    tick_value = int(tick_values[end_index - 1]) if tick_values is not None else np.nan

    base_model_row = {"Dates": date_value, "tick_id": tick_value, "window_size": window_size, "lag_order": lag_order, "forecast_horizon": forecast_horizon, "variables": len(connectedness_columns)}

    if not np.all(np.isfinite(window_values)):
        return None, {**base_model_row, "window_accepted": False, "rejection_reason": "missing_or_nonfinite_input"}
    if use_valid_indicator and "connectedness_valid_indicator" in window_panel.columns and not window_panel["connectedness_valid_indicator"].eq(1).all():
        return None, {**base_model_row, "window_accepted": False, "rejection_reason": "invalid_standardisation_history"}
    if tick_values is not None and not np.all(np.diff(window_panel["tick_id"].to_numpy(dtype=float)) == 1):
        return None, {**base_model_row, "window_accepted": False, "rejection_reason": "nonconsecutive_ticks"}

    try:
        coefficient_matrices, sigma, stability_diagnostics = estimate_stable_var(values=window_values, lag_order=lag_order, stability_threshold=stability_threshold)
        if not stability_diagnostics.get("var_is_stable", False):
            raise ValueError("VAR remains unstable after ridge and coefficient shrinkage.")
        
        connectedness_matrix = compute_generalised_fevd(coefficient_matrices=coefficient_matrices, sigma=sigma, forecast_horizon=forecast_horizon, scale_to_percent=True)
        tci_row, to_row, from_row, net_row, local_pairwise_rows = summarise_connectedness_matrix(connectedness_matrix=connectedness_matrix, connectedness_columns=connectedness_columns, date_value=date_value)
        
        for row in [tci_row, to_row, from_row, net_row]:
            row["tick_id"] = tick_value
            
        formatted_pairwise = [(pair_date, receiver, transmitter, connectedness, tick_value) for pair_date, receiver, transmitter, connectedness in local_pairwise_rows]
        
        sign, log_determinant = np.linalg.slogdet(sigma)
        effective_observations = window_size - lag_order
        total_parameters = len(connectedness_columns) * (1 + lag_order * len(connectedness_columns))
        aic = log_determinant + 2.0 * total_parameters / effective_observations if sign > 0 else np.nan
        bic = log_determinant + np.log(effective_observations) * total_parameters / effective_observations if sign > 0 else np.nan
        
        model_row = {**base_model_row, "window_accepted": True, "rejection_reason": "", "minimum_residual_variance": float(np.min(np.diag(sigma))), "maximum_residual_variance": float(np.max(np.diag(sigma))), "aic": aic, "bic": bic}
        model_row.update(stability_diagnostics)
        
        return (tci_row, to_row, from_row, net_row, formatted_pairwise, model_row), None

    except Exception as exc:
        return None, {**base_model_row, "window_accepted": False, "rejection_reason": str(exc)}


def estimate_rolling_connectedness(panel: pd.DataFrame, connectedness_columns: list[str], date_col: str = "Dates", window_size: int = 252, lag_order: int = 1, forecast_horizon: int = 10, min_window_observations: int | None = None, stability_threshold: float = 0.995, use_valid_indicator: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    if min_window_observations is None:
        min_window_observations = window_size

    keep_columns = [date_col] + connectedness_columns

    if "tick_id" in panel.columns:
        keep_columns.append("tick_id")

    if "connectedness_valid_indicator" in panel.columns:
        keep_columns.append("connectedness_valid_indicator")

    working_panel = panel[keep_columns].copy()
    working_panel[connectedness_columns] = working_panel[connectedness_columns].apply(pd.to_numeric, errors="coerce")

    working_panel = working_panel.sort_values(date_col)

    if len(working_panel) < min_window_observations:
        raise ValueError(f"Not enough observations for rolling connectedness. Need at least {min_window_observations}, found {len(working_panel)}.")

    values = working_panel[connectedness_columns].to_numpy(dtype=float)
    dates = working_panel[date_col].to_numpy()
    tick_values = working_panel["tick_id"].to_numpy() if "tick_id" in working_panel.columns else None

    start_index = window_size
    end_indices = list(range(start_index, len(working_panel) + 1))

    print(f"Parallelising {len(end_indices)} rolling connectedness windows across available CPU cores...")

    parallel_results = Parallel(n_jobs=-1)(
        delayed(_process_single_window)(
            end_index, window_size, lag_order, forecast_horizon, 
            stability_threshold, use_valid_indicator, values, dates, 
            tick_values, working_panel, connectedness_columns
        )
        for end_index in end_indices
    )

    tci_rows = []
    to_rows = []
    from_rows = []
    net_rows = []
    pairwise_rows = []
    model_rows = []

    for success_data, error_data in parallel_results:
        if error_data is not None:
            model_rows.append(error_data)
        if success_data is not None:
            tci_row, to_row, from_row, net_row, local_pairwise, model_row = success_data
            tci_rows.append(tci_row)
            to_rows.append(to_row)
            from_rows.append(from_row)
            net_rows.append(net_row)
            pairwise_rows.extend(local_pairwise)
            model_rows.append(model_row)

    total_connectedness = pd.DataFrame(tci_rows)
    directional_to = pd.DataFrame(to_rows)
    directional_from = pd.DataFrame(from_rows)
    net_connectedness = pd.DataFrame(net_rows)
    pairwise_connectedness = pd.DataFrame.from_records(pairwise_rows, columns=["Dates", "receiver", "transmitter", "connectedness", "tick_id"])
    model_summary = pd.DataFrame(model_rows)
    
    return (total_connectedness, directional_to, directional_from, net_connectedness, pairwise_connectedness, model_summary)


def merge_regime_information(connectedness_df: pd.DataFrame, input_panel: pd.DataFrame, date_col: str = "Dates") -> pd.DataFrame:
    available_regime_columns = [col for col in REGIME_COLUMNS if col in input_panel.columns]
    passthrough_columns = []

    if "any_abm_shock_indicator" in input_panel.columns:
        passthrough_columns.append("any_abm_shock_indicator")

    if not available_regime_columns and not passthrough_columns:
        return connectedness_df

    keep_columns = [date_col] + available_regime_columns + passthrough_columns
    
    # accelerated polars merge
    p_conn = pl.from_pandas(connectedness_df)
    p_panel = pl.from_pandas(input_panel[keep_columns])
    
    if p_conn[date_col].dtype != p_panel[date_col].dtype:
        p_panel = p_panel.with_columns(pl.col(date_col).cast(p_conn[date_col].dtype))
        
    merged = p_conn.join(p_panel, on=date_col, how="left")
    return merged.to_pandas()


def build_connectedness_regime_summary(total_connectedness: pd.DataFrame) -> pd.DataFrame:
    p_df = pl.from_pandas(total_connectedness)
    rows = []

    for regime_type, col_name in [("threshold", "threshold_regime"), ("hmm", "hmm_regime")]:
        if col_name in p_df.columns:
            grouped = p_df.group_by(col_name).agg(
                observations=pl.len(),
                mean_total_connectedness=pl.col("total_connectedness_index").mean(),
                median_total_connectedness=pl.col("total_connectedness_index").median(),
                max_total_connectedness=pl.col("total_connectedness_index").max(),
                min_total_connectedness=pl.col("total_connectedness_index").min(),
                mean_tci_velocity_5d=pl.col("tci_velocity_5d").mean() if "tci_velocity_5d" in p_df.columns else pl.lit(None),
                systemic_contagion_trigger_share=pl.col("systemic_contagion_trigger").mean() if "systemic_contagion_trigger" in p_df.columns else pl.lit(None)
            )
            for row in grouped.iter_rows(named=True):
                rows.append({
                    "regime_type": regime_type,
                    "regime": row[col_name],
                    "observations": row["observations"],
                    "mean_total_connectedness": row["mean_total_connectedness"],
                    "median_total_connectedness": row["median_total_connectedness"],
                    "max_total_connectedness": row["max_total_connectedness"],
                    "min_total_connectedness": row["min_total_connectedness"],
                    "mean_tci_velocity_5d": row["mean_tci_velocity_5d"],
                    "systemic_contagion_trigger_share": row["systemic_contagion_trigger_share"]
                })

    return pd.DataFrame(rows)


@njit(cache=True)
def _compute_node_risk_kernel(to_vals, from_vals, net_vals, threshold_vals, fixed_toxic_threshold):
    n = len(to_vals)
    toxic_flags = np.empty(n, dtype=np.int64)
    risk_weights = np.empty(n, dtype=np.float64)
    transmitter_severities = np.empty(n, dtype=np.float64)
    lending_limit_multipliers = np.empty(n, dtype=np.float64)

    for i in range(n):
        t_val = to_vals[i]
        f_val = from_vals[i]
        n_val = net_vals[i]
        thresh = threshold_vals[i]

        is_toxic = 0
        if not np.isnan(thresh) and t_val > thresh and n_val > 0:
            is_toxic = 1
        elif t_val >= fixed_toxic_threshold and n_val > 0:
            is_toxic = 1
        toxic_flags[i] = is_toxic

        rw = t_val / 100.0
        if rw < 0.0:
            rw = 0.0
        elif rw > 1.0:
            rw = 1.0
        risk_weights[i] = rw

        sev = n_val
        if sev < 0.0:
            sev = 0.0
        transmitter_severities[i] = sev

        limit_mult = 1.0 - rw
        if limit_mult < 0.10:
            limit_mult = 0.10
        lending_limit_multipliers[i] = limit_mult

    return toxic_flags, risk_weights, transmitter_severities, lending_limit_multipliers


def build_abm_node_risk_weights(directional_to: pd.DataFrame, directional_from: pd.DataFrame, net_connectedness: pd.DataFrame, manifest: pd.DataFrame, connectedness_columns: list[str], date_col: str = "Dates", risk_threshold_window: int = 252, risk_threshold_quantile: float = 0.95, fixed_toxic_threshold: float = 40.0) -> pd.DataFrame:
    to_df = directional_to.copy()
    from_df = directional_from.copy()
    net_df = net_connectedness.copy()
    
    for df in [to_df, from_df, net_df]:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df.sort_values(date_col, inplace=True)

    rows = []
    min_periods_val = max(20, min(60, risk_threshold_window))

    for col in connectedness_columns:
        if col not in to_df.columns or col not in from_df.columns or col not in net_df.columns:
            continue
        to_values = pd.to_numeric(to_df[col], errors="coerce")
        from_values = pd.to_numeric(from_df[col], errors="coerce")
        net_values = pd.to_numeric(net_df[col], errors="coerce")
        
        to_normalised_values = to_values
        from_normalised_values = from_values
        net_normalised_values = to_normalised_values - from_normalised_values
        
        historical_to = to_normalised_values.shift(1)
        to_threshold = historical_to.rolling(window=risk_threshold_window, min_periods=min_periods_val).quantile(risk_threshold_quantile)

        metadata = get_manifest_metadata(manifest=manifest, connectedness_column=col)

        toxic_flags, risk_weights, transmitter_severities, lending_limit_multipliers = _compute_node_risk_kernel(
            to_normalised_values.to_numpy(dtype=np.float64),
            from_normalised_values.to_numpy(dtype=np.float64),
            net_normalised_values.to_numpy(dtype=np.float64),
            to_threshold.to_numpy(dtype=np.float64),
            fixed_toxic_threshold
        )

        for idx in range(len(to_df)):
            row = {
                "Dates": to_df[date_col].iloc[idx],
                "tick_id": to_df["tick_id"].iloc[idx] if "tick_id" in to_df.columns else np.nan,
                "node": col,
                "directional_to_others": to_values.iloc[idx],
                "directional_from_others": from_values.iloc[idx],
                "net_connectedness": net_values.iloc[idx],
                "directional_to_others_normalised": to_normalised_values.iloc[idx],
                "directional_from_others_normalised": from_normalised_values.iloc[idx],
                "net_connectedness_normalised": net_normalised_values.iloc[idx],
                "net_transmitter_severity": transmitter_severities[idx],
                "transmitter_threshold": to_threshold.iloc[idx],
                "toxic_counterparty_flag": int(toxic_flags[idx]),
                "counterparty_risk_weight": risk_weights[idx],
                "lending_limit_multiplier": lending_limit_multipliers[idx],
            }
            row.update(metadata)
            rows.append(row)
            
    return pd.DataFrame(rows)


def build_abm_pairwise_risk_limits(pairwise_connectedness: pd.DataFrame, manifest: pd.DataFrame, date_col: str = "Dates", risk_threshold_window: int = 252, risk_threshold_quantile: float = 0.95, fixed_pairwise_threshold: float = 20.0) -> pd.DataFrame:
    p_df = pl.from_pandas(pairwise_connectedness)
    min_periods_val = max(20, min(60, risk_threshold_window))

    p_df = p_df.with_columns(
        pl.col(date_col).str.to_datetime(strict=False) if p_df[date_col].dtype == pl.Utf8 else pl.col(date_col)
    ).sort(["receiver", "transmitter", date_col])

    # polars rolling quantile calculation for pairwise limits
    p_df = p_df.with_columns(
        pairwise_connectedness_threshold=pl.col("connectedness")
        .shift(1)
        .rolling_quantile(quantile=risk_threshold_quantile, window_size=risk_threshold_window, min_periods=min_periods_val)
        .over(["receiver", "transmitter"])
    )

    p_df = p_df.with_columns(
        toxic_link_flag=((pl.col("connectedness") > pl.col("pairwise_connectedness_threshold")) & pl.col("pairwise_connectedness_threshold").is_not_null()) | (pl.col("connectedness") >= fixed_pairwise_threshold),
        pairwise_risk_weight=(pl.col("connectedness") / 100.0).clip(0.0, 1.0),
    ).with_columns(
        connectedness_channel_multiplier=1.0 + pl.col("pairwise_risk_weight"),
        requires_bilateral_exposure=pl.lit(1)
    )

    output = p_df.to_pandas()

    unique_nodes = list(set(output["receiver"].unique()).union(set(output["transmitter"].unique())))
    label_map = get_node_labels(manifest=manifest, connectedness_columns=unique_nodes)

    output["receiver_label"] = output["receiver"].map(label_map)
    output["transmitter_label"] = output["transmitter"].map(label_map)

    transmitter_metadata = {}
    for transmitter in output["transmitter"].dropna().unique():
        metadata = get_manifest_metadata(manifest=manifest, connectedness_column=transmitter)
        transmitter_metadata[transmitter] = {
            "transmitter_agent_class": metadata.get("agent_class", "Unknown"),
            "transmitter_abm_node_type": metadata.get("abm_node_type", "Unknown"),
            "transmitter_constraint_mapping": metadata.get("constraint_mapping", "Unknown"),
        }

    output["transmitter_agent_class"] = output["transmitter"].map({k: v["transmitter_agent_class"] for k, v in transmitter_metadata.items()}).fillna("Unknown")
    output["transmitter_abm_node_type"] = output["transmitter"].map({k: v["transmitter_abm_node_type"] for k, v in transmitter_metadata.items()}).fillna("Unknown")
    output["transmitter_constraint_mapping"] = output["transmitter"].map({k: v["transmitter_constraint_mapping"] for k, v in transmitter_metadata.items()}).fillna("Unknown")

    return output


def plot_total_connectedness(total_connectedness: pd.DataFrame, output_path: str | Path = TOTAL_CONNECTEDNESS_GRAPH_FILE, date_col: str = "Dates", smoothing_window: int = 15) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_df = total_connectedness.copy()
    plot_df[date_col] = pd.to_datetime(plot_df[date_col], errors="coerce")
    plot_df = plot_df[plot_df[date_col].notna()].sort_values(date_col)

    smoothed = (plot_df["total_connectedness_index"].rolling(window=smoothing_window, min_periods=1).mean())

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.plot(plot_df[date_col], plot_df["total_connectedness_index"], linewidth=0.6, alpha=0.45, label="Raw rolling-window TCI")
    ax.plot(plot_df[date_col], smoothed, linewidth=1.5, color="black", label=f"TCI, {smoothing_window}-day smoothed")
    ax.set_title("Dynamic Total Connectedness Index")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total connectedness index")
    ax.legend(loc="upper left", frameon=False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()

    print(f"Generated PNG: {output_path.resolve()}")


def plot_tci_velocity(total_connectedness: pd.DataFrame, output_path: str | Path = TCI_VELOCITY_GRAPH_FILE, date_col: str = "Dates") -> None:
    if "tci_velocity_5d" not in total_connectedness.columns:
        return

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_df = total_connectedness.copy()
    plot_df[date_col] = pd.to_datetime(plot_df[date_col], errors="coerce")
    plot_df = plot_df[plot_df[date_col].notna()].sort_values(date_col)

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.plot(plot_df[date_col], plot_df["tci_velocity_5d"], linewidth=0.8, label="Raw 5-day TCI velocity")

    if "tci_velocity_threshold_5d" in plot_df.columns:
        ax.plot(plot_df[date_col], plot_df["tci_velocity_threshold_5d"], linewidth=1.2, color="black", label="Point-in-time 95th percentile threshold")
    if "tci_velocity_trigger_5d" in plot_df.columns:
        triggers = plot_df[plot_df["tci_velocity_trigger_5d"].eq(1)]
        if not triggers.empty:
            ax.scatter(triggers[date_col], triggers["tci_velocity_5d"], s=12, label="Velocity trigger")

    ax.axhline(0, linestyle="--", linewidth=0.8, color="black", alpha=0.7)
    ax.set_title("Velocity of Contagion")
    ax.set_xlabel("Date")
    ax.set_ylabel("5-day change in TCI")
    ax.legend(loc="upper left", frameon=False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()

    print(f"Generated PNG: {output_path.resolve()}")


def plot_directional_connectedness(directional_to: pd.DataFrame, directional_from: pd.DataFrame, node_labels: dict[str, str], output_path: str | Path = DIRECTIONAL_CONNECTEDNESS_GRAPH_FILE, date_col: str = "Dates", smoothing_window: int = 15) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    to_df = directional_to.copy()
    from_df = directional_from.copy()
    to_df[date_col] = pd.to_datetime(to_df[date_col], errors="coerce")
    from_df[date_col] = pd.to_datetime(from_df[date_col], errors="coerce")

    excluded = {date_col, "tick_id"}
    variable_columns = [col for col in to_df.columns if col not in excluded and col in from_df.columns]

    fig, (ax_to, ax_from) = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    for col in variable_columns:
        to_smoothed = (pd.to_numeric(to_df[col], errors="coerce").rolling(window=smoothing_window, min_periods=1).mean())
        from_smoothed = (pd.to_numeric(from_df[col], errors="coerce").rolling(window=smoothing_window, min_periods=1).mean())

        ax_to.plot(to_df[date_col], to_smoothed, linewidth=1.0, alpha=0.85, label=node_labels.get(col, col))
        ax_from.plot(from_df[date_col], from_smoothed, linewidth=1.0, alpha=0.85, label=node_labels.get(col, col))

    ax_to.set_title("Directional Connectedness Transmitted to Others")
    ax_to.set_ylabel("TO others")
    ax_from.set_title("Directional Connectedness Received from Others")
    ax_from.set_xlabel("Date")
    ax_from.set_ylabel("FROM others")
    ax_to.legend(loc="upper left", ncol=2, frameon=False, fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()

    print(f"Generated PNG: {output_path.resolve()}")


def plot_net_connectedness(net_connectedness: pd.DataFrame, node_labels: dict[str, str], output_path: str | Path = NET_CONNECTEDNESS_GRAPH_FILE, date_col: str = "Dates", smoothing_window: int = 15) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_df = net_connectedness.copy()
    plot_df[date_col] = pd.to_datetime(plot_df[date_col], errors="coerce")
    plot_df = plot_df[plot_df[date_col].notna()].sort_values(date_col)

    excluded = {date_col, "tick_id"}
    variable_columns = [col for col in plot_df.columns if col not in excluded]

    fig, ax = plt.subplots(figsize=(13, 6))

    for col in variable_columns:
        smoothed = (pd.to_numeric(plot_df[col], errors="coerce").rolling(window=smoothing_window, min_periods=1).mean())
        ax.plot(plot_df[date_col], smoothed, linewidth=1.0, alpha=0.85, label=node_labels.get(col, col))

    ax.axhline(0, linestyle="--", linewidth=0.8, color="black", alpha=0.7)
    ax.set_title("Net Connectedness")
    ax.set_xlabel("Date")
    ax.set_ylabel("TO others minus FROM others")
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()

    print(f"Generated PNG: {output_path.resolve()}")


def plot_connectedness_matrix_snapshots(pairwise_connectedness: pd.DataFrame, total_connectedness: pd.DataFrame, node_labels: dict[str, str], output_path: str | Path = CONNECTEDNESS_MATRIX_GRAPH_FILE, date_col: str = "Dates") -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if pairwise_connectedness.empty or total_connectedness.empty:
        return

    tci_df = total_connectedness.copy()
    tci_df[date_col] = pd.to_datetime(tci_df[date_col], errors="coerce")

    selected_dates = [tci_df[date_col].iloc[0], tci_df.loc[tci_df["total_connectedness_index"].idxmax(), date_col], tci_df[date_col].iloc[-1]]
    selected_titles = ["First window", "Peak TCI window", "Final window"]

    nodes = list(node_labels.keys())
    labels = [node_labels[node] for node in nodes]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)

    for ax, selected_date, title in zip(axes, selected_dates, selected_titles):
        local = pairwise_connectedness[pd.to_datetime(pairwise_connectedness[date_col]) == selected_date].copy()
        matrix = (local.pivot(index="receiver", columns="transmitter", values="connectedness").reindex(index=nodes, columns=nodes))
        image = ax.imshow(matrix.to_numpy(dtype=float), vmin=0, vmax=100, aspect="auto")

        ax.set_title(f"{title}\n{selected_date.date()}")
        ax.set_xticks(range(len(nodes)))
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(nodes)))
        ax.set_yticklabels(labels, fontsize=7)

    cbar = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.8)
    cbar.set_label("Variance share")

    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()

    print(f"Generated PNG: {output_path.resolve()}")


def plot_average_connectedness_network(pairwise_connectedness: pd.DataFrame, node_labels: dict[str, str], output_path: str | Path = CONNECTEDNESS_NETWORK_GRAPH_FILE, min_edge_weight: float = 5.0, edge_quantile: float = 0.70) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if pairwise_connectedness.empty:
        return

    mean_pairwise = pairwise_connectedness.groupby(["receiver", "transmitter"], as_index=False)["connectedness"].mean()
    threshold = max(min_edge_weight, mean_pairwise["connectedness"].quantile(edge_quantile))
    filtered = mean_pairwise[mean_pairwise["connectedness"] >= threshold]

    G = nx.DiGraph()
    for _, row in filtered.iterrows():
        G.add_edge(row["transmitter"], row["receiver"], weight=row["connectedness"])

    fig, ax = plt.subplots(figsize=(8, 8))
    pos = nx.spring_layout(G, seed=42)
    
    nodes = list(G.nodes())
    labels = {n: node_labels.get(n, n) for n in nodes}

    nx.draw_networkx_nodes(G, pos, node_size=700, node_color="lightblue", ax=ax)
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=8, ax=ax)
    
    edges = G.edges(data=True)
    weights = [d["weight"] / 10.0 for _, _, d in edges]
    nx.draw_networkx_edges(G, pos, width=weights, edge_color="gray", arrows=True, arrowsize=15, ax=ax)

    ax.set_title(f"Average Connectedness Network (Weight >= {threshold:.1f})")
    ax.axis("off")

    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Generated PNG: {output_path.resolve()}")


def build_connectedness_specification_sensitivity(panel: pd.DataFrame, manifest: pd.DataFrame, date_col: str = "Dates", window_sizes: tuple[int, ...] = (126, 252, 504), lag_orders: tuple[int, ...] = (1, 2, 5), forecast_horizons: tuple[int, ...] = (5, 10, 20), sampling_step: int = 21, stability_threshold: float = 0.995) -> pd.DataFrame:
    if sampling_step < 1:
        raise ValueError("sampling_step must be at least one observation.")

    ordered = panel.sort_values(date_col).reset_index(drop=True).copy()
    standardised_columns = get_connectedness_columns(ordered, manifest)
    delta_columns = [
        str(value) for value in manifest.get("delta_column", pd.Series(dtype=str))
        if str(value) in ordered.columns
    ]
    if len(delta_columns) != len(standardised_columns):
        raise ValueError("Manifest must provide one unstandardised delta column per connectedness node.")

    variants = {
        "rolling_standardised": standardised_columns,
        "unstandardised_stationary": delta_columns,
    }
    records = []
    n_variables = len(standardised_columns)

    for variant, columns in variants.items():
        values = ordered[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        for window_size in window_sizes:
            endpoints = list(range(window_size, len(ordered) + 1, sampling_step))
            if endpoints and endpoints[-1] != len(ordered):
                endpoints.append(len(ordered))
            for end_index in endpoints:
                window_values = values[end_index - window_size:end_index]
                window_panel = ordered.iloc[end_index - window_size:end_index]
                end_date = pd.to_datetime(ordered[date_col].iloc[end_index - 1])
                rejection_reason = ""
                if not np.all(np.isfinite(window_values)):
                    rejection_reason = "missing_or_nonfinite_input"
                elif "tick_id" in window_panel.columns and not np.all(
                    np.diff(window_panel["tick_id"].to_numpy(dtype=float)) == 1
                ):
                    rejection_reason = "nonconsecutive_ticks"
                elif variant == "rolling_standardised" and "connectedness_valid_indicator" in window_panel.columns and not window_panel["connectedness_valid_indicator"].eq(1).all():
                    rejection_reason = "invalid_standardisation_history"

                for lag_order in lag_orders:
                    base = {
                        "input_variant": variant,
                        "window_size": window_size,
                        "lag_order": lag_order,
                        "end_date": end_date,
                        "sampling_step": sampling_step,
                    }
                    if rejection_reason:
                        for horizon in forecast_horizons:
                            records.append({**base, "forecast_horizon": horizon, "window_accepted": False, "rejection_reason": rejection_reason})
                        continue
                    try:
                        coefficients, sigma, diagnostics = estimate_stable_var(
                            window_values,
                            lag_order=lag_order,
                            stability_threshold=stability_threshold,
                        )
                        if not diagnostics.get("var_is_stable", False):
                            raise ValueError("unstable_var")
                        sign, log_determinant = np.linalg.slogdet(sigma)
                        if sign <= 0 or not np.isfinite(log_determinant):
                            raise ValueError("invalid_covariance_determinant")
                        effective_observations = window_size - lag_order
                        total_parameters = n_variables * (1 + lag_order * n_variables)
                        aic = log_determinant + 2.0 * total_parameters / effective_observations
                        bic = log_determinant + np.log(effective_observations) * total_parameters / effective_observations
                        for horizon in forecast_horizons:
                            matrix = compute_generalised_fevd(
                                coefficients,
                                sigma,
                                forecast_horizon=horizon,
                                scale_to_percent=True,
                            )
                            off_diagonal = matrix.copy()
                            np.fill_diagonal(off_diagonal, 0.0)
                            records.append({
                                **base,
                                "forecast_horizon": horizon,
                                "window_accepted": True,
                                "rejection_reason": "",
                                "total_connectedness_index": float(off_diagonal.sum() / n_variables),
                                "aic": aic,
                                "bic": bic,
                                "stability_method": diagnostics["stability_method"],
                            })
                    except Exception as exc:
                        for horizon in forecast_horizons:
                            records.append({**base, "forecast_horizon": horizon, "window_accepted": False, "rejection_reason": str(exc)})

    detail = pd.DataFrame(records)
    if detail.empty:
        return detail

    detail["bic_selected"] = False
    detail["aic_selected"] = False
    accepted_ic = detail[
        detail["window_accepted"]
        & detail["aic"].notna()
        & detail["bic"].notna()
    ]
    selection_groups = ["input_variant", "window_size", "forecast_horizon", "end_date"]
    if not accepted_ic.empty:
        bic_indexes = accepted_ic.groupby(selection_groups)["bic"].idxmin()
        aic_indexes = accepted_ic.groupby(selection_groups)["aic"].idxmin()
        detail.loc[bic_indexes, "bic_selected"] = True
        detail.loc[aic_indexes, "aic_selected"] = True

    # polars optimized aggregation for sensitivity matrix
    p_detail = pl.from_pandas(detail)
    summary_p = p_detail.group_by(["input_variant", "window_size", "lag_order", "forecast_horizon", "sampling_step"]).agg(
        evaluated_windows=pl.col("window_accepted").len(),
        accepted_windows=pl.col("window_accepted").sum(),
        mean_total_connectedness=pl.col("total_connectedness_index").mean(),
        median_total_connectedness=pl.col("total_connectedness_index").median(),
        standard_deviation_total_connectedness=pl.col("total_connectedness_index").std(),
        mean_aic=pl.col("aic").mean(),
        mean_bic=pl.col("bic").mean(),
        aic_selection_count=pl.col("aic_selected").sum(),
        bic_selection_count=pl.col("bic_selected").sum(),
    )
    
    summary = summary_p.to_pandas()
    summary["rejected_windows"] = summary["evaluated_windows"] - summary["accepted_windows"]
    summary["acceptance_share"] = summary["accepted_windows"] / summary["evaluated_windows"]
    summary["aic_selection_share"] = summary["aic_selection_count"] / summary["accepted_windows"].replace(0, np.nan)
    summary["bic_selection_share"] = summary["bic_selection_count"] / summary["accepted_windows"].replace(0, np.nan)
    return summary


def build_dynamic_connectedness(input_root: str | Path = DEFAULT_OUTPUT_ROOT, date_col: str = "Dates", window_size: int = 252, lag_order: int = 1, forecast_horizon: int = 10, smoothing_window: int = 15, stability_threshold: float = 0.995, tci_velocity_trigger_window: int = 252, tci_velocity_trigger_quantile: float = 0.95, fixed_velocity_trigger: float = 15.0, risk_threshold_window: int = 252, risk_threshold_quantile: float = 0.95, fixed_toxic_threshold: float = 40.0, fixed_pairwise_threshold: float = 20.0, run_specification_sensitivity: bool = True, sensitivity_sampling_step: int = 21) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    input_root = Path(input_root).expanduser()
    input_panel, manifest = load_connectedness_inputs(input_root=input_root, date_col=date_col)
    connectedness_columns = get_connectedness_columns(panel=input_panel, manifest=manifest)
    node_labels = get_node_labels(manifest=manifest, connectedness_columns=connectedness_columns)

    (total_connectedness, directional_to, directional_from, net_connectedness, pairwise_connectedness, model_summary,) = estimate_rolling_connectedness(panel=input_panel, connectedness_columns=connectedness_columns, date_col=date_col, window_size=window_size, lag_order=lag_order, forecast_horizon=forecast_horizon, stability_threshold=stability_threshold)

    total_connectedness = add_tci_velocity_and_triggers(total_connectedness=total_connectedness, date_col=date_col, velocity_windows=(3, 5), trigger_window=tci_velocity_trigger_window, trigger_quantile=tci_velocity_trigger_quantile, fixed_velocity_trigger=fixed_velocity_trigger)
    total_connectedness = merge_regime_information(connectedness_df=total_connectedness, input_panel=input_panel, date_col=date_col)

    abm_node_risk_weights = build_abm_node_risk_weights(directional_to=directional_to, directional_from=directional_from, net_connectedness=net_connectedness, manifest=manifest, connectedness_columns=connectedness_columns, date_col=date_col, risk_threshold_window=risk_threshold_window, risk_threshold_quantile=risk_threshold_quantile, fixed_toxic_threshold=fixed_toxic_threshold)
    abm_pairwise_risk_limits = build_abm_pairwise_risk_limits(pairwise_connectedness=pairwise_connectedness, manifest=manifest, date_col=date_col, risk_threshold_window=risk_threshold_window, risk_threshold_quantile=risk_threshold_quantile, fixed_pairwise_threshold=fixed_pairwise_threshold)

    regime_summary = build_connectedness_regime_summary(total_connectedness=total_connectedness)
    sensitivity_summary = pd.DataFrame()
    if run_specification_sensitivity:
        sensitivity_summary = build_connectedness_specification_sensitivity(
            panel=input_panel,
            manifest=manifest,
            date_col=date_col,
            sampling_step=sensitivity_sampling_step,
            stability_threshold=stability_threshold,
        )

    total_connectedness.to_csv(input_root / TOTAL_CONNECTEDNESS_FILE.name, index=False)
    directional_to.to_csv(input_root / DIRECTIONAL_TO_FILE.name, index=False)
    directional_from.to_csv(input_root / DIRECTIONAL_FROM_FILE.name, index=False)
    net_connectedness.to_csv(input_root / NET_CONNECTEDNESS_FILE.name, index=False)
    pairwise_connectedness.to_csv(input_root / PAIRWISE_CONNECTEDNESS_FILE.name, index=False)
    regime_summary.to_csv(input_root / CONNECTEDNESS_REGIME_SUMMARY_FILE.name, index=False)
    model_summary.to_csv(input_root / CONNECTEDNESS_MODEL_SUMMARY_FILE.name, index=False)
    abm_node_risk_weights.to_csv(input_root / ABM_NODE_RISK_WEIGHTS_FILE.name, index=False)
    abm_pairwise_risk_limits.to_csv(input_root / ABM_PAIRWISE_RISK_LIMITS_FILE.name, index=False)
    if run_specification_sensitivity:
        sensitivity_summary.to_csv(input_root / CONNECTEDNESS_SENSITIVITY_FILE.name, index=False)

    plot_total_connectedness(total_connectedness=total_connectedness, output_path=TOTAL_CONNECTEDNESS_GRAPH_FILE, date_col=date_col, smoothing_window=smoothing_window)
    plot_tci_velocity(total_connectedness=total_connectedness, output_path=TCI_VELOCITY_GRAPH_FILE, date_col=date_col)
    plot_directional_connectedness(directional_to=directional_to, directional_from=directional_from, node_labels=node_labels, output_path=DIRECTIONAL_CONNECTEDNESS_GRAPH_FILE, date_col=date_col, smoothing_window=smoothing_window)
    plot_net_connectedness(net_connectedness=net_connectedness, node_labels=node_labels, output_path=NET_CONNECTEDNESS_GRAPH_FILE, date_col=date_col, smoothing_window=smoothing_window)
    plot_connectedness_matrix_snapshots(pairwise_connectedness=pairwise_connectedness, total_connectedness=total_connectedness, node_labels=node_labels, output_path=CONNECTEDNESS_MATRIX_GRAPH_FILE, date_col=date_col)
    plot_average_connectedness_network(pairwise_connectedness=pairwise_connectedness, node_labels=node_labels, output_path=CONNECTEDNESS_NETWORK_GRAPH_FILE, min_edge_weight=5.0, edge_quantile=0.70)

    print(f"Saved total connectedness index: {input_root / TOTAL_CONNECTEDNESS_FILE.name}")
    print(f"Saved directional connectedness TO others: {input_root / DIRECTIONAL_TO_FILE.name}")
    print(f"Saved directional connectedness FROM others: {input_root / DIRECTIONAL_FROM_FILE.name}")
    print(f"Saved net connectedness: {input_root / NET_CONNECTEDNESS_FILE.name}")
    print(f"Saved pairwise connectedness matrices: {input_root / PAIRWISE_CONNECTEDNESS_FILE.name}")
    print(f"Saved connectedness regime summary: {input_root / CONNECTEDNESS_REGIME_SUMMARY_FILE.name}")
    print(f"Saved connectedness model summary: {input_root / CONNECTEDNESS_MODEL_SUMMARY_FILE.name}")
    print(f"Saved ABM node risk weights: {input_root / ABM_NODE_RISK_WEIGHTS_FILE.name}")
    print(f"Saved ABM pairwise risk limits: {input_root / ABM_PAIRWISE_RISK_LIMITS_FILE.name}")
    if run_specification_sensitivity:
        print(f"Saved connectedness specification sensitivity: {input_root / CONNECTEDNESS_SENSITIVITY_FILE.name}")
    if not model_summary.empty:
        print("\nVAR stability method counts:")
        print(model_summary["stability_method"].value_counts())

    print("\nConnectedness regime summary:")
    print(regime_summary)

    return (total_connectedness, directional_to, directional_from, net_connectedness, pairwise_connectedness, abm_node_risk_weights, abm_pairwise_risk_limits)

import igraph as ig

def compute_fast_igraph_layout(G: nx.DiGraph, layout_seed: int = 42) -> dict:
    # convert networkx graph to an igraph instance
    edges = list(G.edges())
    weights = [G[u][v]["weight"] for u, v in edges]
    
    mapping = {node: i for i, node in enumerate(G.nodes())}
    inv_mapping = {i: node for node, i in mapping.items()}
    
    g_ig = ig.Graph(directed=True)
    g_ig.add_vertices(len(G.nodes()))
    g_ig.add_edges([(mapping[u], mapping[v]) for u, v in edges])
    g_ig.es["weight"] = weights
    
    # compute fast c++ fruchterman-reingold layout
    layout = g_ig.layout_fruchterman_reingold(
        weights=g_ig.es["weight"],
        seed=layout_seed
    )
    
    # map back to networkx position dictionary format {node: array([x, y])}
    pos = {}
    for i, coords in enumerate(layout):
        node = inv_mapping[i]
        pos[node] = np.array(coords, dtype=float)
        
    return pos

if __name__ == "__main__":
    build_dynamic_connectedness(input_root=DEFAULT_OUTPUT_ROOT,window_size=252,lag_order=1,forecast_horizon=10,smoothing_window=15,stability_threshold=0.995,tci_velocity_trigger_window=252,tci_velocity_trigger_quantile=0.95,fixed_velocity_trigger=15.0,risk_threshold_window=252,risk_threshold_quantile=0.95,fixed_toxic_threshold=40.0,fixed_pairwise_threshold=20.0,run_specification_sensitivity=True,sensitivity_sampling_step=21,)
