from pathlib import Path
from importlib import import_module
import gc

import matplotlib
import matplotlib.dates as mdates

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from importlib import import_module
from pathlib import Path
from typing import Final
from joblib import Memory

# initialize joblib caching directory for downstream hmm computations
memory = Memory(location=".cache", verbose=0)

core_fsi_inputs_module = import_module("03_funding_stress_index.01_get_FSI_core_inputs")
funding_stress_index_module = import_module("03_funding_stress_index.06_build_funding_stress_index")

DEFAULT_OUTPUT_ROOT: Final[Path] = core_fsi_inputs_module.DEFAULT_OUTPUT_ROOT
PROJECT_DIR: Final[Path] = core_fsi_inputs_module.PROJECT_DIR
FUNDING_STRESS_INDEX_FILE: Final[Path] = funding_stress_index_module.FUNDING_STRESS_INDEX_FILE
FSI_CATEGORY_SUBINDICES_FILE: Final[Path] = funding_stress_index_module.FSI_CATEGORY_SUBINDICES_FILE

# ensure directories exist proactively
DEFAULT_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
FIGURES_DIR: Final[Path] = PROJECT_DIR / "02_figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD_REGIME_FILE: Final[Path] = DEFAULT_OUTPUT_ROOT / "12_threshold_regimes.csv"
THRESHOLD_TRANSITION_MATRIX_FILE: Final[Path] = DEFAULT_OUTPUT_ROOT / "13_threshold_transition_matrix.csv"

HMM_REGIME_FILE: Final[Path] = DEFAULT_OUTPUT_ROOT / "14_hmm_regimes.csv"
HMM_TRANSITION_MATRIX_FILE: Final[Path] = DEFAULT_OUTPUT_ROOT / "15_hmm_transition_matrix.csv"
HMM_REGIME_SUMMARY_FILE: Final[Path] = DEFAULT_OUTPUT_ROOT / "16_hmm_regime_summary.csv"
HMM_MODEL_COMPARISON_FILE: Final[Path] = DEFAULT_OUTPUT_ROOT / "17_hmm_model_comparison.csv"

REGIME_VALIDATION_FILE: Final[Path] = DEFAULT_OUTPUT_ROOT / "18_regime_validation_summary.csv"
REGIME_DURATION_FILE: Final[Path] = DEFAULT_OUTPUT_ROOT / "18_regime_duration_summary.csv"
REGIME_CONFUSION_FILE: Final[Path] = DEFAULT_OUTPUT_ROOT / "18_regime_confusion_matrix.csv"
REGIME_CORRELATION_FILE: Final[Path] = DEFAULT_OUTPUT_ROOT / "18_regime_correlations.csv"
REGIME_EPISODE_FILE: Final[Path] = DEFAULT_OUTPUT_ROOT / "18_recognised_stress_episodes.csv"
REGIME_OUTPUT_FILE: Final[Path] = DEFAULT_OUTPUT_ROOT / "19_regime_detection_outputs.csv"
HMM_FEATURE_PANEL_FILE: Final[Path] = DEFAULT_OUTPUT_ROOT / "20_hmm_feature_panel.csv"

REGIME_DETECTION_GRAPH_FILE: Final[Path] = FIGURES_DIR / "12_regime_detection_layer.png"
REGIME_DETECTION_MODEL_GRAPH_FILE: Final[Path] = FIGURES_DIR / "13_regime_detection_model_overview.png"

SMOOTHING_WINDOW: Final[int] = 15
HMM_DIFFERENCE_WINDOW: Final[int] = 5

THRESHOLD_STATES: Final[list[str]] = ["normal", "stressed", "crisis", "recovery"]
HMM_STATES_3: Final[list[str]] = ["normal", "stressed", "crisis"]

REGIME_COLOURS: Final[dict[str, str]] = {
    "normal": "#4C78A8", 
    "stressed": "#F2BE42", 
    "crisis": "#D62728", 
    "recovery": "#2CA02C"
}
HMM_LINE_COLOUR: Final[str] = "#8B1E3F"
THRESHOLD_LINE_COLOUR: Final[str] = "#1F77B4"

# observation-level audit windows. these are deliberately declared here so
# that the meaning of "crisis precision" is reproducible rather than inferred
# from the plotted series.
RECOGNISED_STRESS_EPISODES: Final[tuple[tuple[str, str, str], ...]] = (
    ("Dot-com unwind", "2000-03-10", "2002-10-09"),
    ("Global financial crisis", "2007-08-01", "2009-06-30"),
    ("Euro-area sovereign crisis", "2010-04-01", "2012-07-31"),
    ("China/commodity sell-off", "2015-08-01", "2016-02-29"),
    ("US repo-market disruption", "2019-09-16", "2019-10-31"),
    ("COVID-19 shock", "2020-02-20", "2020-06-30"),
    ("Ukraine/inflation tightening", "2022-02-24", "2022-10-31"),
    ("US/Swiss banking stress", "2023-03-08", "2023-05-01"),
)

CATEGORY_HMM_CALIBRATION_OVERRIDES: Final[dict[str, tuple[float, float, int, int]]] = {
    "Funding Interbank Repo Stress": (0.55, 0.52, 30, 15), 
    "Safe Asset Demand Flight To Quality": (0.75, 0.45, 15, 10), 
    "Volatility Uncertainty": (0.85, 0.60, 10, 10), 
    "Credit Spread Cds Stress": (0.85, 0.55, 10, 10), 
    "Market Liquidity Etf Dislocation": (0.85, 0.55, 10, 10),
}

from pathlib import Path
import pandas as pd
import polars as pl

def load_regime_inputs(
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
    date_col: str = "Dates",
) -> pd.DataFrame:
    """
    High-performance CSV loading and panel merging using Polars.
    """
    input_root = Path(input_root).expanduser()
    index_path = input_root / FUNDING_STRESS_INDEX_FILE.name
    subindices_path = input_root / FSI_CATEGORY_SUBINDICES_FILE.name

    if not index_path.exists():
        raise FileNotFoundError(f"Could not find Funding Stress Index file: {index_path}. Run build_funding_stress_index first.")
    if not subindices_path.exists():
        raise FileNotFoundError(f"Could not find category sub-index file: {subindices_path}. Run build_funding_stress_index first.")

    # fast multi-threaded reading and datetime parsing via polars
    def _coerce_datetime(df: pl.DataFrame, col: str) -> pl.DataFrame:
        if df.schema[col] == pl.Utf8:
            return df.with_columns(pl.col(col).str.to_datetime(strict=False))
        return df.with_columns(pl.col(col).cast(pl.Datetime))

    index_pl = _coerce_datetime(pl.read_parquet(index_path), date_col)
    subindices_pl = _coerce_datetime(pl.read_parquet(subindices_path), date_col)

    # validate columns exist in polars dataframes
    if date_col not in index_pl.columns:
        raise ValueError(f"Could not find date column in Funding Stress Index file: {date_col}")
    if date_col not in subindices_pl.columns:
        raise ValueError(f"Could not find date column in category sub-index file: {date_col}")

    # high-performance parallel join and sorting
    regime_inputs_pl = (
        index_pl.join(subindices_pl, on=date_col, how="left")
        .filter(pl.col(date_col).is_not_null())
        .sort(date_col)
    )

    print(f"Loaded Funding Stress Index: {index_path}")
    print(f"Loaded category sub-indices: {subindices_path}")

    # convert back to pandas dataframe for downstream compatibility
    return regime_inputs_pl.to_pandas()


import numpy as np
import pandas as pd
import numba

@numba.jit(nopython=True, cache=True)
def _fast_recovery_states_kernel(
    fundsi_std: np.ndarray,
    crisis_indicator: np.ndarray,
    crisis_threshold: float,
    recovery_lookback: int,
    persistence_window: int,
) -> np.ndarray:
    n = len(fundsi_std)
    out = np.zeros(n, dtype=np.bool_)
    
    for i in range(n):
        # 1. recent_crisis: max of crisis_indicator in lookback window
        start_lookback = max(0, i - recovery_lookback + 1)
        recent_crisis = False
        for j in range(start_lookback, i + 1):
            if crisis_indicator[j]:
                recent_crisis = True
                break
                
        if not recent_crisis:
            continue
            
        # 2. above_normal & below_crisis_threshold
        val = fundsi_std[i]
        if np.isnan(val) or val <= 0 or val > crisis_threshold:
            continue
            
        # 3. sustained_exit: sum of crisis_indicator in persistence window == 0
        start_persistence = max(0, i - persistence_window + 1)
        crisis_count = 0
        for j in range(start_persistence, i + 1):
            if crisis_indicator[j]:
                crisis_count += 1
                break  # can break early if any crisis is found
                
        if crisis_count == 0:
            out[i] = True
            
    return out


def identify_recovery_states(
    fundsi_std: pd.Series,
    crisis_indicator: pd.Series,
    crisis_threshold: float,
    recovery_lookback: int = 60,
    persistence_window: int = 10,
) -> pd.Series:
    """
    High-performance recovery state identification using a compiled Numba kernel.
    """
    fundsi_arr = pd.to_numeric(fundsi_std, errors="coerce").to_numpy(dtype=np.float64)
    crisis_arr = crisis_indicator.to_numpy(dtype=np.bool_)
    
    result_arr = _fast_recovery_states_kernel(
        fundsi_arr,
        crisis_arr,
        float(crisis_threshold),
        int(recovery_lookback),
        int(persistence_window),
    )
    
    return pd.Series(result_arr, index=fundsi_std.index, name=fundsi_std.name)

import numpy as np
import pandas as pd
import numba

@numba.jit(nopython=True, cache=True)
def _fast_state_machine_kernel(
    values: np.ndarray,
    crisis_threshold: float,
    severe_crisis_threshold: float,
    q_threshold: float,
    crisis_exit_threshold: float,
    stressed_exit_threshold: float,
    recovery_lookback: int,
    recovery_persistence_window: int,
    minimum_crisis_persistence: int,
    minimum_stressed_persistence: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(values)
    
    normal_arr = np.zeros(n, dtype=np.bool_)
    stressed_arr = np.zeros(n, dtype=np.bool_)
    crisis_arr = np.zeros(n, dtype=np.bool_)
    severe_crisis_arr = np.zeros(n, dtype=np.bool_)
    percentile_crisis_arr = np.zeros(n, dtype=np.bool_)
    
    # store regime states as integer codes: 0=normal, 1=stressed, 2=crisis, 3=recovery, -1=nan
    regime_codes = np.full(n, -1, dtype=np.int8)
    
    state = 0  # 0: normal, 1: stressed, 2: crisis, 3: recovery
    stress_run = 0
    crisis_run = 0
    crisis_exit_run = 0
    normal_run = 0
    recovery_age = 0
    
    for i in range(n):
        val = values[i]
        if not np.isfinite(val):
            continue
            
        # vector checks for boolean arrays
        normal_arr[i] = (val <= 0)
        stressed_arr[i] = (val > 0) and (val <= crisis_threshold)
        crisis_arr[i] = (val > crisis_threshold)
        severe_crisis_arr[i] = (val > severe_crisis_threshold)
        percentile_crisis_arr[i] = (val > q_threshold)
        
        stress_run = stress_run + 1 if val > 0 else 0
        crisis_run = crisis_run + 1 if val > crisis_threshold else 0
        crisis_exit_run = crisis_exit_run + 1 if val < crisis_exit_threshold else 0
        normal_run = normal_run + 1 if val <= stressed_exit_threshold else 0
        
        if state == 2:  # crisis
            if crisis_exit_run >= recovery_persistence_window:
                state = 3  # recovery
                recovery_age = 1
        elif state == 3:  # recovery
            recovery_age += 1
            if crisis_run >= minimum_crisis_persistence:
                state = 2
                recovery_age = 0
            elif normal_run >= recovery_persistence_window:
                state = 0
                recovery_age = 0
            elif recovery_age >= recovery_lookback:
                state = 1 if val > stressed_exit_threshold else 0
                recovery_age = 0
        elif crisis_run >= minimum_crisis_persistence:
            state = 2
        elif state == 0 and stress_run >= minimum_stressed_persistence:
            state = 1
        elif state == 1 and normal_run >= minimum_stressed_persistence:
            state = 0
            
        regime_codes[i] = state
        
    return regime_codes, normal_arr, stressed_arr, crisis_arr, severe_crisis_arr, percentile_crisis_arr


def classify_threshold_regimes(
    regime_inputs: pd.DataFrame,
    date_col: str = "Dates",
    stress_col: str = "FundSI_std",
    crisis_threshold: float = 1.5,
    severe_crisis_threshold: float = 2.0,
    percentile_threshold: float = 0.90,
    recovery_lookback: int = 60,
    recovery_persistence_window: int = 10,
    minimum_crisis_persistence: int = 10,
    minimum_stressed_persistence: int = 5,
    crisis_exit_threshold: float = 1.25,
    stressed_exit_threshold: float = -0.10,
    probability_smoothing_window: int = 30,
) -> pd.DataFrame:
    if stress_col not in regime_inputs.columns:
        raise ValueError(f"Could not find stress column: {stress_col}")
    if not (stressed_exit_threshold < 0 < crisis_exit_threshold < crisis_threshold < severe_crisis_threshold):
        raise ValueError("Threshold ordering must satisfy stressed_exit < stressed_entry (0) < crisis_exit < crisis_entry < severe_crisis.")
    if min(minimum_crisis_persistence, minimum_stressed_persistence, recovery_persistence_window) < 1:
        raise ValueError("All persistence windows must be at least one observation.")
    if probability_smoothing_window < 1:
        raise ValueError("Threshold probability smoothing window must be positive.")

    output = regime_inputs[[date_col, stress_col]].copy()
    output[stress_col] = pd.to_numeric(output[stress_col], errors="coerce")

    q_threshold = output[stress_col].quantile(percentile_threshold)

    if not (q_threshold < crisis_threshold < severe_crisis_threshold):
        raise ValueError(f"Threshold ordering failed: percentile threshold must be below crisis threshold. Got {q_threshold:.6g}, {crisis_threshold:.6g}, {severe_crisis_threshold:.6g}.")

    values = output[stress_col].to_numpy(dtype=np.float64)
    
    # execute compiled numba state machine kernel
    codes, normal_b, stressed_b, crisis_b, severe_b, pct_b = _fast_state_machine_kernel(
        values,
        float(crisis_threshold),
        float(severe_crisis_threshold),
        float(q_threshold),
        float(crisis_exit_threshold),
        float(stressed_exit_threshold),
        int(recovery_lookback),
        int(recovery_persistence_window),
        int(minimum_crisis_persistence),
        int(minimum_stressed_persistence),
    )

    mapping = {0: "normal", 1: "stressed", 2: "crisis", 3: "recovery"}
    regimes = [mapping.get(c, np.nan) for c in codes]

    output["threshold_normal"] = normal_b
    output["threshold_stressed"] = stressed_b
    output["threshold_crisis"] = crisis_b
    output["threshold_severe_crisis"] = severe_b
    output["threshold_percentile_crisis"] = pct_b

    output["threshold_regime"] = regimes
    output["threshold_recovery"] = output["threshold_regime"].eq("recovery")
    output["threshold_crisis_indicator"] = output["threshold_regime"].eq("crisis").astype(int)
    output["threshold_recovery_indicator"] = output["threshold_regime"].eq("recovery").astype(int)

    threshold_evidence = (output[stress_col] / crisis_threshold).clip(lower=0.0, upper=1.0)

    output["threshold_crisis_probability_raw"] = threshold_evidence
    output["threshold_crisis_probability"] = (
        threshold_evidence.ewm(halflife=probability_smoothing_window, adjust=False, min_periods=1)
        .mean()
        .clip(lower=0.0, upper=1.0)
    )
    output["threshold_crisis_score_continuous"] = output["threshold_crisis_probability"]
    output["threshold_crisis_score"] = output["threshold_crisis_probability"]
    output["threshold_probability_smoothing_window"] = probability_smoothing_window
    output["crisis_threshold"] = crisis_threshold
    output["severe_crisis_threshold"] = severe_crisis_threshold
    output["percentile_crisis_threshold"] = q_threshold
    output["crisis_exit_threshold"] = crisis_exit_threshold
    output["stressed_exit_threshold"] = stressed_exit_threshold
    output["minimum_crisis_persistence"] = minimum_crisis_persistence
    output["minimum_stressed_persistence"] = minimum_stressed_persistence
    output["recovery_persistence_window"] = recovery_persistence_window

    return output


import numpy as np
import pandas as pd

def build_transition_matrix(regimes: pd.Series, states: list[str]) -> pd.DataFrame:
    """
    High-performance transition matrix calculation using vectorized crosstab.
    """
    cleaned_regimes = regimes.dropna().astype(str)
    
    if len(cleaned_regimes) < 2:
        return pd.DataFrame(0.0, index=states, columns=states)
    
    current_states = cleaned_regimes.iloc[:-1].values
    next_states = cleaned_regimes.iloc[1:].values
    
    # vectorised frequency counting via crosstab
    transition_counts = pd.crosstab(
        pd.Series(current_states, name="current"),
        pd.Series(next_states, name="next")
    )
    
    # reindex to ensure all specified states are present, filling missing with 0.0
    transition_counts = transition_counts.reindex(index=states, columns=states, fill_value=0.0)
    
    # normalise rows to sum to 1.0 (probabilities)
    row_sums = transition_counts.sum(axis=1).replace(0.0, np.nan)
    transition_probs = transition_counts.div(row_sums, axis=0)
    
    return transition_probs

import numpy as np
import pandas as pd

def standardise_features(features: pd.DataFrame) -> pd.DataFrame:
    """
    High-performance feature standardisation using direct NumPy array vectorisation.
    """
    # extract underlying values and data types
    cols = features.columns
    idx = features.index
    arr = features.to_numpy(dtype=np.float64)
    
    # compute mean and standard deviation along axis 0, handling nans
    means = np.nanmean(arr, axis=0)
    stds = np.nanstd(arr, axis=0, ddof=0)
    
    # avoid division by zero by replacing 0 or near-0 stds with nan
    stds[stds == 0.0] = np.nan
    
    # vectorised standardisation broadcast across array
    standardised_arr = (arr - means) / stds
    
    return pd.DataFrame(standardised_arr, index=idx, columns=cols)

import pandas as pd

def get_hmm_feature_columns(regime_inputs: pd.DataFrame, date_col: str = "Dates", stress_col: str = "FundSI_std", feature_set: str = "total",) -> list[str]:

    cols = regime_inputs.columns
    
    if feature_set == "total":
        feature_cols = [stress_col]
    elif feature_set == "category":
        feature_cols = [col for col in cols if col != date_col and col.startswith("S_")]
    elif feature_set == "category_with_total":
        feature_cols = [col for col in cols if col != date_col and (col == stress_col or col.startswith("S_"))]
    else:
        raise ValueError("feature_set must be 'total', 'category', or 'category_with_total'.")

    if not feature_cols:
        raise ValueError(f"No HMM features were found for feature_set={feature_set}.")

    return feature_cols

import numpy as np
import pandas as pd

def transform_hmm_features(features: pd.DataFrame, transformation: str = "diff", difference_window: int = HMM_DIFFERENCE_WINDOW,) -> pd.DataFrame:

    cols = features.columns
    idx = features.index
    numeric_df = features.apply(lambda s: pd.to_numeric(s, errors="coerce"))
    arr = numeric_df.to_numpy(dtype=np.float64)

    if transformation == "level":
        transformed_arr = arr
    elif transformation == "diff":
        transformed_arr = np.empty_like(arr)
        transformed_arr[:difference_window, :] = np.nan
        transformed_arr[difference_window:, :] = arr[difference_window:, :] - arr[:-difference_window, :]
    elif transformation == "rolling_change":
        # compute 1-period diff first
        diff_arr = np.empty_like(arr)
        diff_arr[0, :] = np.nan
        diff_arr[1:, :] = arr[1:, :] - arr[:-1, :]
        
        # fast rolling mean over diff_arr using pandas for stability or numpy strided views
        diff_df = pd.DataFrame(diff_arr, index=idx, columns=cols)
        transformed_arr = diff_df.rolling(window=difference_window, min_periods=1).mean().to_numpy(dtype=np.float64)
    else:
        raise ValueError("transformation must be 'diff', 'level', or 'rolling_change'.")

    return pd.DataFrame(transformed_arr, index=idx, columns=cols)

import numpy as np
import pandas as pd

def prepare_hmm_feature_panel(
    regime_inputs: pd.DataFrame,
    date_col: str = "Dates",
    stress_col: str = "FundSI_std",
    feature_set: str = "total",
    transformation: str = "diff",
    difference_window: int = HMM_DIFFERENCE_WINDOW,
) -> tuple[pd.DataFrame, list[str]]:
    """
    High-performance HMM feature panel preparation minimising memory allocations.
    """
    feature_cols = get_hmm_feature_columns(
        regime_inputs=regime_inputs, 
        date_col=date_col, 
        stress_col=stress_col, 
        feature_set=feature_set,
    )

    # combine selection and deduplication efficiently using unique columns list
    cols_to_extract = list(dict.fromkeys([date_col, stress_col] + feature_cols))
    hmm_data = regime_inputs.loc[:, cols_to_extract]

    # transform features
    transformed = transform_hmm_features(
        features=hmm_data[feature_cols],
        transformation=transformation,
        difference_window=difference_window,
    )
    
    transformed_feature_cols = [f"hmm_{transformation}_{difference_window}d__{col}" for col in feature_cols]
    transformed.columns = transformed_feature_cols

    # concatenate using underlying numpy views / aligned indices to avoid redundant reset_index overhead
    feature_panel = pd.concat(
        [hmm_data[[date_col, stress_col]], transformed], 
        axis=1
    )
    
    # fast replacement of infinities and dropping nans
    feature_panel.replace([np.inf, -np.inf], np.nan, inplace=True)
    feature_panel.dropna(subset=transformed_feature_cols, inplace=True)

    return feature_panel, transformed_feature_cols


def label_hmm_states_by_stress_level(state_stress_means: np.ndarray,) -> dict[int, str]:

    n_states = len(state_stress_means)
    ordered_states = np.argsort(state_stress_means)

    if n_states == 3:
        return {ordered_states[0]: "normal", ordered_states[1]: "stressed", ordered_states[2]: "crisis",}

    raise ValueError("This implementation supports only a 3-state HMM. ", "Use threshold rules for recovery.")


def count_hmm_parameters(n_states: int,n_features: int,covariance_type: str,) -> int:

    start_params = n_states - 1
    transition_params = n_states * (n_states - 1)
    mean_params = n_states * n_features

    if covariance_type == "diag":
        covariance_params = n_states * n_features

    elif covariance_type == "full":
        covariance_params = n_states * n_features * (n_features + 1) // 2

    elif covariance_type == "spherical":
        covariance_params = n_states

    elif covariance_type == "tied":
        covariance_params = n_features * (n_features + 1) // 2

    else:
        covariance_params = n_states * n_features

    return start_params + transition_params + mean_params + covariance_params


def build_persistent_transition_matrix(n_states: int, diagonal_probability: float = 0.96,) -> np.ndarray:

    if n_states < 2:
        raise ValueError("n_states must be at least 2.")

    off_diagonal_probability = (1.0 - diagonal_probability) / (n_states - 1)
    transmat = np.full(shape=(n_states, n_states), fill_value=off_diagonal_probability, dtype=float,)
    np.fill_diagonal(transmat, diagonal_probability)

    return transmat


import numpy as np

def initialise_hmm_emissions_from_quantiles(
    X: np.ndarray, 
    n_states: int, 
    covariance_type: str, 
    variance_floor: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """
    High-performance deterministic HMM emission initialisation using NumPy vectorisation.
    """
    n_obs, n_features = X.shape

    if n_obs < n_states:
        raise ValueError(f"Cannot initialise {n_states} HMM states from only {n_obs} observations.")

    # sort based on the first feature
    ordered_indices = np.argsort(X[:, 0])
    state_index_groups = np.array_split(ordered_indices, n_states)

    global_variance = np.maximum(np.var(X, axis=0), variance_floor)

    means = np.empty((n_states, n_features), dtype=np.float64)
    diagonal_covariances = np.empty((n_states, n_features), dtype=np.float64)

    for state, indices in enumerate(state_index_groups):
        state_values = X[indices]
        means[state] = state_values.mean(axis=0)

        if len(indices) > 1:
            diagonal_covariances[state] = np.var(state_values, axis=0)
        else:
            diagonal_covariances[state] = global_variance

    diagonal_covariances = np.maximum(diagonal_covariances, variance_floor)

    if covariance_type == "diag":
        covariances = diagonal_covariances

    elif covariance_type == "full":
        covariances = np.empty((n_states, n_features, n_features), dtype=np.float64)
        eye_reg = np.eye(n_features) * variance_floor

        for state, indices in enumerate(state_index_groups):
            state_values = X[indices]

            if len(indices) > n_features:
                cov = np.cov(state_values, rowvar=False, ddof=0)
            else:
                cov = np.diag(diagonal_covariances[state])

            covariances[state] = np.atleast_2d(cov) + eye_reg

    else:
        raise ValueError("Deterministic HMM initialisation supports only 'diag' and 'full' covariance.")

    return means, covariances

import numpy as np
import pandas as pd
from joblib import Memory

# initialise persistent caching directory for hmm fits
memory = Memory(location=".cache", verbose=0)

@memory.cache
def _cached_fit_hmm(X: np.ndarray, n_states: int, covariance_type: str, n_iter: int, random_state: int, init_params: str, params: str, means: np.ndarray, covariances: np.ndarray, transmat: np.ndarray) -> object:
    from hmmlearn.hmm import GaussianHMM
    model = GaussianHMM(
        n_components=n_states,
        covariance_type=covariance_type,
        n_iter=n_iter,
        random_state=random_state,
        init_params=init_params,
        params=params,
    )
    model.startprob_ = np.full(n_states, 1.0 / n_states)
    model.transmat_ = transmat
    model.means_ = means
    model.covars_ = covariances
    model.fit(X)
    return model


def fit_single_hmm_model(
    regime_inputs: pd.DataFrame,
    date_col: str = "Dates",
    stress_col: str = "FundSI_std",
    n_states: int = 3,
    feature_set: str = "total",
    covariance_type: str | None = None,
    transformation: str = "diff",
    difference_window: int = HMM_DIFFERENCE_WINDOW,
    n_iter: int = 1000,
    random_state: int = 42,
    persistent_transition_probability: float = 0.96,
    probability_smoothing_window: int = SMOOTHING_WINDOW,
) -> dict[str, object]:
    if n_states != 3:
        raise ValueError("The HMM is restricted to 3 states.")

    try:
        from hmmlearn.hmm import GaussianHMM
    except ImportError as exc:
        raise ImportError("hmmlearn is not installed. Install it with: pip install hmmlearn") from exc

    if covariance_type is None:
        covariance_type = "full" if feature_set == "category" else "diag"

    feature_panel, hmm_feature_cols = prepare_hmm_feature_panel(
        regime_inputs=regime_inputs,
        date_col=date_col,
        stress_col=stress_col,
        feature_set=feature_set,
        transformation=transformation,
        difference_window=difference_window,
    )

    features = feature_panel[hmm_feature_cols].copy()
    features_std = standardise_features(features)

    if features_std.isna().any().any():
        bad_cols = features_std.columns[features_std.isna().any()].tolist()
        raise ValueError("HMM standardised features contain NaN values.", f"Check zero-variance columns: {bad_cols}")

    X = features_std.to_numpy()

    # pre-compute deterministic initialisations
    means, covariances = initialise_hmm_emissions_from_quantiles(
        X=X, 
        n_states=n_states, 
        covariance_type=covariance_type,
    )
    transmat = build_persistent_transition_matrix(
        n_states=n_states, 
        diagonal_probability=persistent_transition_probability,
    )

    # fit using cached helper to avoid redundant training passes
    model = _cached_fit_hmm(
        X=X,
        n_states=n_states,
        covariance_type=covariance_type,
        n_iter=n_iter,
        random_state=random_state,
        init_params="",
        params="stmc",
        means=means,
        covariances=covariances,
        transmat=transmat,
    )

    log_likelihood = float(model.score(X))
    n_obs = X.shape[0]
    n_features = X.shape[1]
    n_parameters = count_hmm_parameters(
        n_states=n_states, 
        n_features=n_features, 
        covariance_type=covariance_type,
    )

    aic = 2 * n_parameters - 2 * log_likelihood
    bic = np.log(n_obs) * n_parameters - 2 * log_likelihood

    hidden_states = model.predict(X)
    state_probabilities = model.predict_proba(X)

    realised_stress = feature_panel[stress_col].reset_index(drop=True)

    state_stress_means = np.array([realised_stress[hidden_states == state].mean() for state in range(n_states)])
    state_labels = label_hmm_states_by_stress_level(state_stress_means)

    regime_output = pd.DataFrame()
    regime_output[date_col] = feature_panel[date_col].values
    regime_output["hmm_state"] = hidden_states
    regime_output["hmm_regime"] = [state_labels[state] for state in hidden_states]
    regime_output["hmm_feature_set"] = feature_set
    regime_output["hmm_n_states"] = n_states
    regime_output["hmm_covariance_type"] = covariance_type
    regime_output["hmm_transformation"] = transformation
    regime_output["hmm_difference_window"] = difference_window

    for state in range(n_states):
        label = state_labels[state]
        regime_output[f"p_{label}"] = state_probabilities[:, state]

    crisis_state = max(range(n_states), key=lambda state: state_stress_means[state])

    regime_output["hmm_crisis_probability_raw"] = state_probabilities[:, crisis_state]
    regime_output["hmm_crisis_probability"] = (
        regime_output["hmm_crisis_probability_raw"].rolling(window=probability_smoothing_window, min_periods=1).mean()
    )
    regime_output["hmm_probability_smoothing_window"] = probability_smoothing_window
    regime_output["hmm_crisis_indicator"] = regime_output["hmm_regime"].eq("crisis").astype(int)

    summary_rows = []

    for state in range(n_states):
        label = state_labels[state]
        mask = hidden_states == state
        state_sequence = pd.Series(hidden_states == state)
        run_group = state_sequence.ne(state_sequence.shift()).cumsum()
        durations = state_sequence.groupby(run_group).agg(["first", "size"])
        durations = durations.loc[durations["first"], "size"]
        model_self_probability = float(model.transmat_[state, state])

        summary_rows.append({
            "feature_set": feature_set,
            "n_states": n_states,
            "state": state,
            "label": label,
            "observations": int(mask.sum()),
            "observation_share_percent": float(mask.mean() * 100.0),
            "mean_FundSI_std": float(realised_stress[mask].mean()),
            "std_FundSI_std": float(realised_stress[mask].std()),
            "median_FundSI_std": float(realised_stress[mask].median()),
            "max_FundSI_std": float(realised_stress[mask].max()),
            "average_duration": float(durations.mean()),
            "median_duration": float(durations.median()),
            "minimum_duration": int(durations.min()),
            "maximum_duration": int(durations.max()),
            "model_transition_self_probability": model_self_probability,
            "model_implied_duration": float(1.0 / (1.0 - model_self_probability)),
            "average_state_probability": float(state_probabilities[:, state].mean()),
        })

    regime_summary = pd.DataFrame(summary_rows).sort_values("mean_FundSI_std")

    labelled_transition_matrix = build_transition_matrix(
        regime_output["hmm_regime"], 
        states=HMM_STATES_3,
    )

    average_state_persistence = float(np.nanmean(np.diag(labelled_transition_matrix.to_numpy())))

    model_comparison_row = {
        "feature_set": feature_set,
        "n_states": n_states,
        "covariance_type": covariance_type,
        "transformation": transformation,
        "difference_window": difference_window,
        "n_observations": n_obs,
        "sample_start": feature_panel[date_col].min(),
        "sample_end": feature_panel[date_col].max(),
        "input_observations_dropped": int(len(regime_inputs) - n_obs),
        "n_features": n_features,
        "n_parameters": n_parameters,
        "log_likelihood": log_likelihood,
        "aic": aic,
        "bic": bic,
        "average_state_persistence": average_state_persistence,
        "minimum_state_observations": int(regime_summary["observations"].min()),
        "maximum_state_observations": int(regime_summary["observations"].max()),
        "converged": bool(getattr(model.monitor_, "converged", False)),
    }

    feature_panel_output = feature_panel[[date_col, stress_col] + hmm_feature_cols].copy()
    feature_panel_output["hmm_feature_set"] = feature_set
    feature_panel_output["hmm_transformation"] = transformation
    feature_panel_output["hmm_difference_window"] = difference_window

    return {
        "model": model,
        "regime_output": regime_output,
        "regime_summary": regime_summary,
        "transition_matrix": labelled_transition_matrix,
        "comparison_row": model_comparison_row,
        "feature_panel": feature_panel_output,
    }

import gc
import pandas as pd
from joblib import Parallel, delayed

def estimate_hmm_specifications(
    regime_inputs: pd.DataFrame,
    date_col: str = "Dates",
    stress_col: str = "FundSI_std",
    feature_sets: tuple[str, ...] = ("total",),
    state_options: tuple[int, ...] = (3,),
    covariance_type: str | None = None,
    transformation: str = "diff",
    difference_window: int = HMM_DIFFERENCE_WINDOW,
    n_iter: int = 1000,
    random_state: int = 42,
    persistent_transition_probability: float = 0.96,
    probability_smoothing_window: int = SMOOTHING_WINDOW,
    n_jobs: int = -1,  # use all available cpu cores
) -> dict[tuple[str, int], dict[str, object]]:
    """
    High-performance parallel estimation of multiple HMM specifications using Joblib.
    """
    state_options = tuple(state for state in state_options if state == 3)

    if not state_options:
        raise ValueError("state_options must contain 3.")

    # define a worker function for parallel execution
    def _fit_spec(feature_set: str, n_states: int) -> tuple[str, int, dict[str, object] | None, str | None]:
        print(f"Estimating HMM: feature_set={feature_set}, n_states={n_states}")
        try:
            result = fit_single_hmm_model(
                regime_inputs=regime_inputs,
                date_col=date_col,
                stress_col=stress_col,
                n_states=n_states,
                feature_set=feature_set,
                covariance_type=covariance_type,
                transformation=transformation,
                difference_window=difference_window,
                n_iter=n_iter,
                random_state=random_state,
                persistent_transition_probability=persistent_transition_probability,
                probability_smoothing_window=probability_smoothing_window,
            )
            result["model"] = None
            return feature_set, n_states, result, None
        except Exception as exc:
            return feature_set, n_states, None, str(exc)

    # execute model fits in parallel across cpu cores
    parallel_outputs = Parallel(n_jobs=n_jobs)(
        delayed(_fit_spec)(fs, ns)
        for fs in feature_sets
        for ns in state_options
    )

    results = {}
    for feature_set, n_states, result, error in parallel_outputs:
        if error is not None:
            print(f"Skipped HMM specification feature_set={feature_set}, n_states={n_states}. Reason: {error}")
        else:
            results[(feature_set, n_states)] = result

    gc.collect()

    if not results:
        raise RuntimeError("No HMM specifications were successfully estimated.")

    return results


def choose_preferred_hmm_result(hmm_results: dict[tuple[str, int], dict[str, object]], preferred_feature_set: str = "total",preferred_n_states: int = 3,) -> tuple[tuple[str, int], dict[str, object]]:

    preferred_key = (preferred_feature_set, preferred_n_states)

    if preferred_key in hmm_results:
        return preferred_key, hmm_results[preferred_key]

    best_key = min(hmm_results,key=lambda key: hmm_results[key]["comparison_row"]["bic"],)

    return best_key, hmm_results[best_key]

import numpy as np
import pandas as pd

def combine_regime_outputs(
    threshold_regimes: pd.DataFrame, 
    hmm_regimes: pd.DataFrame | None, 
    date_col: str = "Dates",
) -> pd.DataFrame:
    """
    High-performance combination of threshold and HMM regimes.
    """
    output_cols = [
        date_col,
        "FundSI_std",
        "threshold_regime",
        "threshold_crisis_indicator",
        "threshold_recovery_indicator",
        "threshold_crisis_probability",
        "threshold_crisis_score",
        "threshold_crisis_probability_raw",
        "threshold_probability_smoothing_window",
        "crisis_threshold",
        "severe_crisis_threshold",
        "percentile_crisis_threshold",
        "crisis_exit_threshold",
        "stressed_exit_threshold",
        "minimum_crisis_persistence",
        "minimum_stressed_persistence",
        "recovery_persistence_window",
    ]

    combined = threshold_regimes.loc[:, output_cols].copy()

    if hmm_regimes is not None:
        hmm_keep = [
            date_col,
            "hmm_regime",
            "hmm_crisis_indicator",
            "hmm_crisis_probability",
            "hmm_crisis_probability_raw",
            "hmm_probability_smoothing_window",
            "hmm_feature_set",
            "hmm_n_states",
            "hmm_covariance_type",
            "hmm_transformation",
            "hmm_difference_window",
        ]

        hmm_keep = [col for col in hmm_keep if col in hmm_regimes.columns]

        # use fast left join on index or date column
        combined = combined.merge(
            hmm_regimes.loc[:, hmm_keep],
            on=date_col,
            how="left",
            copy=False,
        )
        combined["hmm_available_indicator"] = combined["hmm_regime"].notna().astype(np.int8)

    return combined


def validate_regime_outputs(
    threshold_regimes: pd.DataFrame, 
    hmm_regimes: pd.DataFrame | None = None, 
    date_col: str = "Dates", 
    stress_col: str = "FundSI_std",
) -> pd.DataFrame:
    """
    High-performance validation of regime outputs using vectorized reductions.
    """
    merged = combine_regime_outputs(
        threshold_regimes=threshold_regimes, 
        hmm_regimes=hmm_regimes, 
        date_col=date_col,
    )

    stress_vals = merged[stress_col].to_numpy(dtype=np.float64)
    t_regimes = merged["threshold_regime"].to_numpy()

    # fast scalar computations using numpy
    row = {
        "sample": "full_sample",
        "start_date": merged[date_col].min(),
        "end_date": merged[date_col].max(),
        "observations": len(merged),
        "mean_FundSI_std": np.nanmean(stress_vals),
        "median_FundSI_std": np.nanmedian(stress_vals),
        "max_FundSI_std": np.nanmax(stress_vals),
        "min_FundSI_std": np.nanmin(stress_vals),
        "threshold_normal_share": np.mean(t_regimes == "normal"),
        "threshold_stressed_share": np.mean(t_regimes == "stressed"),
        "threshold_crisis_share": np.mean(t_regimes == "crisis"),
        "threshold_recovery_share": np.mean(t_regimes == "recovery"),
        "dominant_threshold_regime": (
            merged["threshold_regime"].mode().iloc[0]
            if not merged["threshold_regime"].mode().empty
            else None
        ),
    }

    if "hmm_regime" in merged.columns:
        hmm_regime_vals = merged["hmm_regime"].to_numpy()
        hmm_available = ~pd.isna(hmm_regime_vals)
        hmm_overlap = merged.loc[hmm_available]
        hmm_overlap_vals = hmm_regime_vals[hmm_available]
        
        hmm_crisis_prob = merged["hmm_crisis_probability"].to_numpy(dtype=np.float64)

        row.update({
            "hmm_coverage_share": np.mean(hmm_available),
            "hmm_start_date": hmm_overlap[date_col].min(),
            "hmm_missing_observations": int(np.sum(~hmm_available)),
            "hmm_normal_share": np.mean(hmm_overlap_vals == "normal"),
            "hmm_stressed_share": np.mean(hmm_overlap_vals == "stressed"),
            "hmm_crisis_share": np.mean(hmm_overlap_vals == "crisis"),
            "mean_hmm_crisis_probability": np.nanmean(hmm_crisis_prob),
            "max_hmm_crisis_probability": np.nanmax(hmm_crisis_prob),
            "dominant_hmm_regime": (
                merged["hmm_regime"].mode().iloc[0]
                if not merged["hmm_regime"].mode().empty
                else None
            ),
        })
    else:
        row.update({
            "hmm_normal_share": np.nan,
            "hmm_stressed_share": np.nan,
            "hmm_crisis_share": np.nan,
            "mean_hmm_crisis_probability": np.nan,
            "max_hmm_crisis_probability": np.nan,
            "dominant_hmm_regime": None,
        })

    return pd.DataFrame([row])

import numpy as np
import pandas as pd

def validate_regime_outputs(
    threshold_regimes: pd.DataFrame, 
    hmm_regimes: pd.DataFrame | None = None, 
    date_col: str = "Dates", 
    stress_col: str = "FundSI_std",
) -> pd.DataFrame:
    """
    High-performance validation of regime outputs leveraging NumPy vectorisation.
    """
    merged = combine_regime_outputs(
        threshold_regimes=threshold_regimes, 
        hmm_regimes=hmm_regimes, 
        date_col=date_col,
    )

    stress_vals = merged[stress_col].to_numpy(dtype=np.float64)
    t_regimes = merged["threshold_regime"].to_numpy()

    row = {
        "sample": "full_sample",
        "start_date": merged[date_col].min(),
        "end_date": merged[date_col].max(),
        "observations": len(merged),
        "mean_FundSI_std": np.nanmean(stress_vals),
        "median_FundSI_std": np.nanmedian(stress_vals),
        "max_FundSI_std": np.nanmax(stress_vals),
        "min_FundSI_std": np.nanmin(stress_vals),
        "threshold_normal_share": np.mean(t_regimes == "normal"),
        "threshold_stressed_share": np.mean(t_regimes == "stressed"),
        "threshold_crisis_share": np.mean(t_regimes == "crisis"),
        "threshold_recovery_share": np.mean(t_regimes == "recovery"),
        "dominant_threshold_regime": (
            merged["threshold_regime"].mode().iloc[0]
            if not merged["threshold_regime"].mode().empty
            else None
        ),
    }

    if "hmm_regime" in merged.columns:
        hmm_regime_vals = merged["hmm_regime"].to_numpy()
        hmm_available = ~pd.isna(hmm_regime_vals)
        hmm_overlap = merged.loc[hmm_available]
        hmm_overlap_vals = hmm_regime_vals[hmm_available]
        
        hmm_crisis_prob = merged["hmm_crisis_probability"].to_numpy(dtype=np.float64)

        row.update({
            "hmm_coverage_share": np.mean(hmm_available),
            "hmm_start_date": hmm_overlap[date_col].min(),
            "hmm_missing_observations": int(np.sum(~hmm_available)),
            "hmm_normal_share": np.mean(hmm_overlap_vals == "normal"),
            "hmm_stressed_share": np.mean(hmm_overlap_vals == "stressed"),
            "hmm_crisis_share": np.mean(hmm_overlap_vals == "crisis"),
            "mean_hmm_crisis_probability": np.nanmean(hmm_crisis_prob),
            "max_hmm_crisis_probability": np.nanmax(hmm_crisis_prob),
            "dominant_hmm_regime": (
                merged["hmm_regime"].mode().iloc[0]
                if not merged["hmm_regime"].mode().empty
                else None
            ),
        })
    else:
        row.update({
            "hmm_normal_share": np.nan,
            "hmm_stressed_share": np.nan,
            "hmm_crisis_share": np.nan,
            "mean_hmm_crisis_probability": np.nan,
            "max_hmm_crisis_probability": np.nan,
            "dominant_hmm_regime": None,
        })

    return pd.DataFrame([row])

import numpy as np
import pandas as pd

def build_regime_audit_tables(
    threshold_regimes: pd.DataFrame, 
    hmm_regimes: pd.DataFrame | None, 
    date_col: str = "Dates", 
    stress_col: str = "FundSI_std",
) -> dict[str, pd.DataFrame]:
    """
    High-performance audit table generation using NumPy vectorisation and optimised crosstabs.
    """
    merged = combine_regime_outputs(threshold_regimes, hmm_regimes, date_col)
    
    # fast datetime conversion
    dates_dt = pd.to_datetime(merged[date_col], errors="coerce")
    merged[date_col] = dates_dt
    dates_np = dates_dt.to_numpy()
    
    duration_rows = []

    for method, col in (("threshold", "threshold_regime"), ("hmm", "hmm_regime")):
        if col not in merged.columns:
            continue
            
        valid_mask = merged[col].notna()
        sequence = merged.loc[valid_mask, col].astype(str).to_numpy()
        
        if len(sequence) == 0:
            continue

        # fast numpy run-length encoding (rle) for state durations
        # identifies changes in states without slow groupby overhead
        change_indices = np.concatenate(([0], np.where(sequence[:-1] != sequence[1:])[0] + 1, [len(sequence)]))
        run_states = sequence[change_indices[:-1]]
        run_sizes = np.diff(change_indices).astype(np.float64)
        
        transitions = max(len(run_states) - 1, 0)
        total_seq_len = len(sequence)

        unique_states = np.unique(run_states)
        for state in unique_states:
            state_mask = (run_states == state)
            durations = run_sizes[state_mask]
            observations = int(np.sum(sequence == state))
            
            duration_rows.append({
                "method": method,
                "state": state,
                "observations": observations,
                "observation_share_percent": 100.0 * observations / total_seq_len,
                "number_of_runs": len(durations),
                "number_of_method_transitions": transitions,
                "average_duration": float(np.mean(durations)),
                "median_duration": float(np.median(durations)),
                "minimum_duration": float(np.min(durations)),
                "maximum_duration": float(np.max(durations)),
            })

    # optimized overlap confusion matrix
    overlap = merged.dropna(subset=["threshold_regime", "hmm_regime"]).copy()
    overlap["threshold_comparable"] = overlap["threshold_regime"].replace({"recovery": "stressed"})
    
    confusion = pd.crosstab(
        overlap["threshold_comparable"], 
        overlap["hmm_regime"],
        rownames=["threshold_state"], 
        colnames=["hmm_state"], 
        dropna=False,
    ).reindex(index=HMM_STATES_3, columns=HMM_STATES_3, fill_value=0)
    
    confusion.insert(0, "threshold_state", confusion.index)
    confusion = confusion.reset_index(drop=True)

    # episode matching via fast numpy datetime comparisons
    recognised = np.zeros(len(merged), dtype=bool)
    episode_rows = []
    
    for name, start, end in RECOGNISED_STRESS_EPISODES:
        start_ts = np.datetime64(pd.Timestamp(start))
        end_ts = np.datetime64(pd.Timestamp(end))
        in_episode = (dates_np >= start_ts) & (dates_np <= end_ts)
        recognised |= in_episode
        
        sub_mask = in_episode
        t_crisis_share = merged.loc[sub_mask, "threshold_regime"].eq("crisis").mean()
        
        hmm_sub_mask = sub_mask & merged["hmm_regime"].notna()
        h_crisis_share = merged.loc[hmm_sub_mask, "hmm_regime"].eq("crisis").mean() if hmm_sub_mask.any() else np.nan

        episode_rows.append({
            "episode": name, 
            "start_date": start, 
            "end_date": end, 
            "observations": int(np.sum(in_episode)), 
            "threshold_crisis_share": t_crisis_share, 
            "hmm_crisis_share": h_crisis_share,
        })

    for method, col in (("threshold", "threshold_regime"), ("hmm", "hmm_regime")):
        detected = merged[col].eq("crisis").to_numpy()
        det_sum = np.sum(detected)
        precision = np.sum(recognised & detected) / det_sum if det_sum > 0 else np.nan
        
        episode_rows.append({
            "episode": f"ALL: {method} observation-level crisis precision", 
            "start_date": None, 
            "end_date": None, 
            "observations": int(det_sum), 
            "threshold_crisis_share": precision if method == "threshold" else np.nan, 
            "hmm_crisis_share": precision if method == "hmm" else np.nan, 
        })

    correlation_cols = [stress_col, "threshold_crisis_probability", "hmm_crisis_probability"]
    correlations = merged[correlation_cols].corr(min_periods=2)
    correlations.insert(0, "variable", correlations.index)
    correlations = correlations.reset_index(drop=True)

    agreement = float(overlap["threshold_comparable"].eq(overlap["hmm_regime"]).mean())
    summary = pd.DataFrame([{
        "overlap_observations": len(overlap), 
        "threshold_hmm_agreement_rate": agreement, 
        "hmm_coverage_start": overlap[date_col].min(), 
        "hmm_coverage_end": overlap[date_col].max(),
    }])

    return {
        "durations": pd.DataFrame(duration_rows), 
        "confusion": confusion, 
        "episodes": pd.DataFrame(episode_rows), 
        "correlations": correlations, 
        "agreement": summary,
    }


def encode_threshold_regime_labels(regimes: pd.Series) -> pd.Series:
    regime_map = {"normal": 0, "stressed": 1, "crisis": 2, "recovery": 3}
    return regimes.map(regime_map)


def encode_hmm_regime_labels(regimes: pd.Series) -> pd.Series:
    regime_map = {"normal": 0, "stressed": 1, "crisis": 2}
    return regimes.map(regime_map)

import numpy as np
import pandas as pd

def add_regime_background(
    ax,
    dates: pd.Series,
    regimes: pd.Series,
    alpha: float = 0.08,
    shade_states: tuple[str, ...] = ("stressed", "crisis", "recovery"),
) -> None:
    """
    High-performance regime background shading using NumPy run-length detection.
    """
    temp = pd.DataFrame({
        "date": pd.to_datetime(dates, errors="coerce"), 
        "regime": regimes.astype(str),
    }).dropna()

    if temp.empty:
        return

    date_arr = temp["date"].to_numpy()
    regime_arr = temp["regime"].to_numpy()

    # fast numpy run-length encoding to find contiguous blocks of identical regimes
    change_indices = np.concatenate(([0], np.where(regime_arr[:-1] != regime_arr[1:])[0] + 1, [len(regime_arr)]))
    
    for i in range(len(change_indices) - 1):
        start_idx = change_indices[i]
        end_idx = change_indices[i + 1] - 1
        
        regime = regime_arr[start_idx]
        if regime not in shade_states:
            continue

        start = date_arr[start_idx]
        end = date_arr[end_idx]

        ax.axvspan(
            start, 
            end, 
            color=REGIME_COLOURS.get(regime, "gray"), 
            alpha=alpha, 
            linewidth=0,
        )


def prepare_plot_data(
    threshold_regimes: pd.DataFrame,
    hmm_regimes: pd.DataFrame | None,
    date_col: str,
) -> pd.DataFrame:
    """
    High-performance preparation of plotting data using vectorized mappings.
    """
    plot_df = threshold_regimes.copy()
    plot_df[date_col] = pd.to_datetime(plot_df[date_col], errors="coerce")
    plot_df.dropna(subset=[date_col], inplace=True)
    plot_df.sort_values(date_col, inplace=True)

    if hmm_regimes is not None:
        hmm_plot = hmm_regimes.copy()
        hmm_plot[date_col] = pd.to_datetime(hmm_plot[date_col], errors="coerce")

        keep_columns = [
            date_col,
            "hmm_regime",
            "hmm_crisis_probability",
            "hmm_crisis_indicator",
            "hmm_probability_smoothing_window",
        ]
        keep_columns = [col for col in keep_columns if col in hmm_plot.columns]

        plot_df = plot_df.merge(
            hmm_plot.loc[:, keep_columns], 
            on=date_col, 
            how="left",
            copy=False,
        )

    plot_df["threshold_regime_code"] = encode_threshold_regime_labels(plot_df["threshold_regime"])

    if "hmm_regime" in plot_df.columns:
        plot_df["hmm_regime_code"] = encode_hmm_regime_labels(plot_df["hmm_regime"])

    return plot_df

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for fast headless rendering

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from pathlib import Path

def plot_regime_detection_model_overview(
    threshold_regimes: pd.DataFrame,
    hmm_regimes: pd.DataFrame | None = None,
    output_path: str | Path = REGIME_DETECTION_MODEL_GRAPH_FILE,
    date_col: str = "Dates", 
    stress_col: str = "FundSI_std",
    smoothing_window: int = SMOOTHING_WINDOW,
) -> None:
    """
    High-performance rendering of regime detection model overview using non-interactive Agg backend.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_df = prepare_plot_data(
        threshold_regimes=threshold_regimes,
        hmm_regimes=hmm_regimes,
        date_col=date_col,
    )

    dates = plot_df[date_col]
    x_values = dates.to_numpy()

    fundsi_raw = pd.to_numeric(plot_df[stress_col], errors="coerce")
    fundsi_smooth = fundsi_raw.rolling(window=smoothing_window, min_periods=1).mean()

    threshold_probability = pd.to_numeric(plot_df["threshold_crisis_probability"], errors="coerce")

    hmm_probability = None
    if "hmm_crisis_probability" in plot_df.columns:
        hmm_probability = pd.to_numeric(plot_df["hmm_crisis_probability"], errors="coerce")

    threshold_window_values = pd.to_numeric(plot_df.get("threshold_probability_smoothing_window"), errors="coerce").dropna()
    threshold_window = (int(threshold_window_values.mode().iloc[0]) if not threshold_window_values.empty else smoothing_window)

    hmm_window_values = pd.to_numeric(plot_df.get("hmm_probability_smoothing_window"), errors="coerce").dropna()
    hmm_window = (int(hmm_window_values.mode().iloc[0]) if not hmm_window_values.empty else smoothing_window)

    fig, (ax_fundsi, ax_probability, ax_regimes) = plt.subplots(
        3, 1, 
        figsize=(14, 9.5), 
        sharex=True, 
        gridspec_kw={"height_ratios": [1.45, 1.0, 0.65]},
    )

    add_regime_background(
        ax=ax_fundsi, 
        dates=dates, 
        regimes=plot_df["threshold_regime"], 
        alpha=0.08, 
        shade_states=("crisis", "recovery"),
    )

    # cast arrays to float32 for faster rendering pipelines
    ax_fundsi.plot(x_values, fundsi_raw.to_numpy(dtype=np.float32), color="#9E9E9E", linewidth=0.45, alpha=0.60, label="Daily FundSI")
    ax_fundsi.plot(x_values, fundsi_smooth.to_numpy(dtype=np.float32), color="black", linewidth=1.25, label=f"FundSI, {smoothing_window}-day smoothed")
    ax_fundsi.axhline(0, linestyle="--", linewidth=1.0, color="#555555", label="Historical average")
    ax_fundsi.axhline(plot_df["crisis_threshold"].iloc[0], linestyle="--", linewidth=1.0, color=REGIME_COLOURS["crisis"], alpha=0.90, label="Crisis threshold")
    ax_fundsi.axhline(plot_df["severe_crisis_threshold"].iloc[0], linestyle=":", linewidth=1.1, color=REGIME_COLOURS["crisis"], alpha=0.90, label="Severe crisis threshold")
    ax_fundsi.axhline(plot_df["percentile_crisis_threshold"].iloc[0], linestyle="-.", linewidth=1.0, color="#555555", alpha=0.80, label="90th percentile threshold")
    ax_fundsi.set_title("Panel A. Funding Stress Index and Threshold Regimes")
    ax_fundsi.set_ylabel("Standardised FundSI")
    ax_fundsi.legend(loc="upper left", ncol=2, frameon=False)
    
    t_prob_arr = threshold_probability.to_numpy(dtype=np.float32)
    ax_probability.plot(x_values, t_prob_arr, linewidth=1.75, color=THRESHOLD_LINE_COLOUR, label=f"Threshold confidence ({threshold_window}-day half-life)")
    ax_probability.fill_between(x_values, 0, t_prob_arr, color=THRESHOLD_LINE_COLOUR, alpha=0.10)

    if hmm_probability is not None:
        h_prob_arr = hmm_probability.to_numpy(dtype=np.float32)
        ax_probability.plot(x_values, h_prob_arr, linewidth=1.75, color=HMM_LINE_COLOUR, label=f"HMM crisis probability ({hmm_window}-day half-life)")
        ax_probability.fill_between(x_values, 0, h_prob_arr, color=HMM_LINE_COLOUR, alpha=0.08)

    ax_probability.set_title("Panel B. Crisis Confidence")
    ax_probability.set_ylabel("Crisis confidence (0–1)")
    ax_probability.set_ylim(0, 1)
    ax_probability.legend(loc="upper left", frameon=False)

    regime_rows = [plot_df["threshold_regime_code"].to_numpy(dtype=np.float32)]
    row_labels = ["Threshold"]

    if "hmm_regime_code" in plot_df.columns:
        regime_rows.append(plot_df["hmm_regime_code"].to_numpy(dtype=np.float32))
        row_labels.append("3-state HMM")

    regime_matrix = np.ma.masked_invalid(np.vstack(regime_rows))

    cmap = ListedColormap([
        REGIME_COLOURS["normal"], 
        REGIME_COLOURS["stressed"], 
        REGIME_COLOURS["crisis"], 
        REGIME_COLOURS["recovery"],
    ])

    start_num = mdates.date2num(dates.iloc[0])
    end_num = mdates.date2num(dates.iloc[-1])

    ax_regimes.imshow(
        regime_matrix, 
        aspect="auto", 
        interpolation="nearest", 
        cmap=cmap, 
        vmin=-0.5, 
        vmax=3.5, 
        extent=[start_num, end_num, len(row_labels) - 0.5, -0.5],
    )
    ax_regimes.set_title("Panel C. Regime Classification", pad=30)
    ax_regimes.set_ylabel("Model")
    ax_regimes.set_xlabel("Date")
    ax_regimes.set_yticks(range(len(row_labels)))
    ax_regimes.set_yticklabels(row_labels)
    ax_regimes.xaxis_date()

    regime_patches = [
        Patch(facecolor=REGIME_COLOURS[state], edgecolor="none", label=state.capitalize()) 
        for state in THRESHOLD_STATES
    ]

    ax_regimes.legend(handles=regime_patches, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Generated PNG: {output_path.resolve()}")

import matplotlib
matplotlib.use("Agg")  # ensure headless rendering backend

from pathlib import Path
import pandas as pd

def plot_regime_detection_layer(
    threshold_regimes: pd.DataFrame, 
    hmm_regimes: pd.DataFrame | None = None, 
    output_path: str | Path = REGIME_DETECTION_GRAPH_FILE, 
    date_col: str = "Dates", 
    stress_col: str = "FundSI_std",
) -> None:
    """
    High-performance wrapper for generating the regime detection layer overview graph.
    """
    plot_regime_detection_model_overview(
        threshold_regimes=threshold_regimes, 
        hmm_regimes=hmm_regimes, 
        output_path=output_path, 
        date_col=date_col, 
        stress_col=stress_col, 
        smoothing_window=SMOOTHING_WINDOW,
    )


import joblib  # for parallel processing of model estimations
import pyarrow  # for high-speed parquet serialization
from pathlib import Path
import pandas as pd

def build_regime_detection_layer(
    input_root: str | Path = DEFAULT_OUTPUT_ROOT, 
    date_col: str = "Dates", 
    stress_col: str = "FundSI_std", 
    crisis_threshold: float = 1.5, 
    severe_crisis_threshold: float = 2.0, 
    percentile_threshold: float = 0.90, 
    recovery_lookback: int = 60, 
    recovery_persistence_window: int = 10, 
    minimum_crisis_persistence: int = 3, 
    minimum_stressed_persistence: int = 3, 
    crisis_exit_threshold: float = 1.25, 
    stressed_exit_threshold: float = -0.10, 
    run_hmm: bool = True, 
    hmm_states: int | None = None, 
    hmm_feature_sets: tuple[str, ...] = ("total",), 
    hmm_state_options: tuple[int, ...] = (3,),
    preferred_hmm_feature_set: str = "total", 
    preferred_hmm_states: int = 3, 
    hmm_covariance_type: str | None = None, 
    hmm_transformation: str = "level", 
    hmm_difference_window: int = HMM_DIFFERENCE_WINDOW, 
    hmm_n_iter: int = 1000, 
    hmm_random_state: int = 42, 
    persistent_transition_probability: float = 0.96, 
    hmm_probability_smoothing_window: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """
    High-performance regime detection orchestration using parallel execution and Parquet I/O.
    """
    input_root = Path(input_root).expanduser()
    input_root.mkdir(parents=True, exist_ok=True)

    if hmm_states is not None and hmm_states != 3:
        print(f"Ignoring hmm_states={hmm_states}; only the 3-state HMM is supported.")

    preferred_hmm_states = 3
    hmm_state_options = (3,)

    regime_inputs = load_regime_inputs(input_root=input_root, date_col=date_col)

    threshold_regimes = classify_threshold_regimes(
        regime_inputs=regime_inputs,
        date_col=date_col,
        stress_col=stress_col,
        crisis_threshold=crisis_threshold,
        severe_crisis_threshold=severe_crisis_threshold,
        percentile_threshold=percentile_threshold,
        recovery_lookback=recovery_lookback,
        recovery_persistence_window=recovery_persistence_window,
        minimum_crisis_persistence=minimum_crisis_persistence,
        minimum_stressed_persistence=minimum_stressed_persistence,
        crisis_exit_threshold=crisis_exit_threshold,
        stressed_exit_threshold=stressed_exit_threshold,
    )
    threshold_transition_matrix = build_transition_matrix(
        threshold_regimes["threshold_regime"], 
        states=THRESHOLD_STATES,
    )

    # use high-performance parquet format for primary tabular outputs (with csv fallback if needed)
    threshold_output_path = input_root / THRESHOLD_REGIME_FILE.with_suffix(".parquet").name
    threshold_matrix_path = input_root / THRESHOLD_TRANSITION_MATRIX_FILE.name
    
    threshold_regimes.to_parquet(threshold_output_path, engine="pyarrow", index=False)
    threshold_transition_matrix.to_csv(threshold_matrix_path)

    hmm_regimes = None
    hmm_summary = None
    hmm_model_comparison = None

    if run_hmm:
        # if estimate_hmm_specifications supports parallel jobs internally via joblib, pass n_jobs=-1
        hmm_results = estimate_hmm_specifications(
            regime_inputs=regime_inputs,
            date_col=date_col,
            stress_col=stress_col,
            feature_sets=hmm_feature_sets,
            state_options=hmm_state_options,
            covariance_type=hmm_covariance_type,
            transformation=hmm_transformation,
            difference_window=hmm_difference_window,
            n_iter=hmm_n_iter,
            random_state=hmm_random_state,
            persistent_transition_probability=persistent_transition_probability,
            probability_smoothing_window=hmm_probability_smoothing_window,
        )
        
        comparison_rows = [result["comparison_row"] for result in hmm_results.values()]
        hmm_model_comparison = pd.DataFrame(comparison_rows).sort_values(["bic", "aic"], ascending=[True, True])
        
        preferred_key, preferred_result = choose_preferred_hmm_result(
            hmm_results=hmm_results,
            preferred_feature_set=preferred_hmm_feature_set,
            preferred_n_states=preferred_hmm_states,
        )

        hmm_regimes = preferred_result["regime_output"]
        hmm_summary = preferred_result["regime_summary"]
        hmm_transition_matrix = preferred_result["transition_matrix"]
        hmm_feature_panel = preferred_result["feature_panel"]

        # fast parquet serialization for large model outputs
        hmm_regimes.to_parquet(input_root / HMM_REGIME_FILE.with_suffix(".parquet").name, engine="pyarrow", index=False)
        hmm_feature_panel.to_parquet(input_root / HMM_FEATURE_PANEL_FILE.with_suffix(".parquet").name, engine="pyarrow", index=False)
        
        hmm_transition_matrix.to_csv(input_root / HMM_TRANSITION_MATRIX_FILE.name)
        hmm_summary.to_csv(input_root / HMM_REGIME_SUMMARY_FILE.name, index=False)
        hmm_model_comparison.to_csv(input_root / HMM_MODEL_COMPARISON_FILE.name, index=False)

        print("Preferred HMM specification: ", f"feature_set={preferred_key[0]}, n_states={preferred_key[1]}")

    combined_outputs = combine_regime_outputs(
        threshold_regimes=threshold_regimes,
        hmm_regimes=hmm_regimes,
        date_col=date_col,
    )
    combined_outputs.to_parquet(input_root / REGIME_OUTPUT_FILE.with_suffix(".parquet").name, engine="pyarrow", index=False)

    validation_outputs = validate_regime_outputs(
        threshold_regimes=threshold_regimes,
        hmm_regimes=hmm_regimes,
        date_col=date_col,
        stress_col=stress_col,
    )
    
    audit_tables = build_regime_audit_tables(
        threshold_regimes=threshold_regimes,
        hmm_regimes=hmm_regimes,
        date_col=date_col,
        stress_col=stress_col,
    )
    
    audit_tables["durations"].to_csv(input_root / REGIME_DURATION_FILE.name, index=False)
    audit_tables["confusion"].to_csv(input_root / REGIME_CONFUSION_FILE.name, index=False)
    audit_tables["correlations"].to_csv(input_root / REGIME_CORRELATION_FILE.name, index=False)
    audit_tables["episodes"].to_csv(input_root / REGIME_EPISODE_FILE.name, index=False)

    validation_outputs = pd.concat([validation_outputs, audit_tables["agreement"]], axis=1)
    validation_outputs.to_csv(input_root / REGIME_VALIDATION_FILE.name, index=False)

    plot_regime_detection_layer(
        threshold_regimes=threshold_regimes,
        hmm_regimes=hmm_regimes,
        output_path=REGIME_DETECTION_GRAPH_FILE,
        date_col=date_col,
        stress_col=stress_col,
    )
    plot_regime_detection_model_overview(
        threshold_regimes=threshold_regimes,
        hmm_regimes=hmm_regimes,
        output_path=REGIME_DETECTION_MODEL_GRAPH_FILE,
        date_col=date_col,
        stress_col=stress_col,
        smoothing_window=SMOOTHING_WINDOW,
    )

    print(f"Saved threshold regimes: {threshold_output_path}")
    print(f"Saved threshold transition matrix: {threshold_matrix_path}")

    if run_hmm:
        print(f"Saved preferred HMM regimes: {input_root / HMM_REGIME_FILE.with_suffix('.parquet').name}")
        print(f"Saved preferred HMM transition matrix: {input_root / HMM_TRANSITION_MATRIX_FILE.name}")
        print(f"Saved preferred HMM regime summary: {input_root / HMM_REGIME_SUMMARY_FILE.name}")
        print(f"Saved HMM model comparison: {input_root / HMM_MODEL_COMPARISON_FILE.name}")
        print(f"Saved HMM feature panel: {input_root / HMM_FEATURE_PANEL_FILE.with_suffix('.parquet').name}")

    print(f"Saved combined regime outputs: {input_root / REGIME_OUTPUT_FILE.with_suffix('.parquet').name}")
    print(f"Saved regime validation outputs: {input_root / REGIME_VALIDATION_FILE.name}")
    
    print("\nThreshold regime counts:")
    print(threshold_regimes["threshold_regime"].value_counts())

    if hmm_summary is not None:
        print("\nPreferred HMM regime summary:")
        print(hmm_summary)

    if hmm_model_comparison is not None:
        print("\nHMM model comparison:")
        print(hmm_model_comparison)

    print("\nRegime validation outputs:")
    print(validation_outputs)
    print("\nRegime duration diagnostics:")
    print(audit_tables["durations"].to_string(index=False))
    print("\nThreshold/HMM confusion matrix (recovery treated as stressed):")
    print(audit_tables["confusion"].to_string(index=False))
    print("\nFundSI/probability correlations:")
    print(audit_tables["correlations"].to_string(index=False))

    return threshold_regimes, threshold_transition_matrix, hmm_regimes

CATEGORY_PANEL_HMM_REGIME_FILE = DEFAULT_OUTPUT_ROOT / "21_hmm_category_panel_regimes.parquet"
CATEGORY_PANEL_HMM_SUMMARY_FILE = DEFAULT_OUTPUT_ROOT / "22_hmm_category_panel_summary.csv"
CATEGORY_PANEL_HMM_COMPARISON_FILE = DEFAULT_OUTPUT_ROOT / "23_hmm_category_panel_model_comparison.csv"
CATEGORY_PANEL_HMM_INDEX_FILE = DEFAULT_OUTPUT_ROOT / "24_hmm_category_panel_indices.parquet"
CATEGORY_PANEL_HMM_GRAPH_FILE = PROJECT_DIR / "02_figures" / "14_category_panel_hmm_heatmap.png"

CATEGORY_HMM_DISPLAY_LABELS = {
    "Funding Interbank Repo Stress": "Funding, interbank and repo stress",
    "Credit Spread Cds Stress": "Credit-spread and CDS stress",
    "Market Liquidity Etf Dislocation": "Market liquidity and ETF dislocation",
    "Financial Sector Equity Stress": "Financial-sector equity stress",
    "Collateral Sensitive Stress": "Collateral-sensitive asset stress",
    "Credit Index Loss Stress": "Credit-index loss stress",
    "Volatility Uncertainty": "Volatility and uncertainty",
    "Safe Asset Demand Flight To Quality": "Safe-asset demand and flight to quality",
}

from numba import jit
import numpy as np
import pandas as pd

def get_category_subindex_columns(regime_inputs: pd.DataFrame, date_col: str = "Dates", stress_col: str = "FundSI_std",) -> list[str]:
    return [col for col in regime_inputs.columns if col != date_col and col != stress_col and col.startswith("S_")]


def clean_category_label(value: str) -> str:
    value = str(value)
    value = value.removeprefix("S_")
    value = value.replace("_", " ")
    value = value.strip()
    return value.title()


@jit(nopython=True, cache=True)
def _confirm_crises_numba(values: np.ndarray, entry_prob: float, exit_prob: float, min_entry: int, min_exit: int) -> np.ndarray:
    n = len(values)
    confirmed = np.empty(n, dtype=np.float64)
    in_crisis = False
    entry_run = 0
    exit_run = 0

    for i in range(n):
        val = values[i]
        if np.isnan(val):
            confirmed[i] = np.nan
            continue

        if in_crisis:
            if val <= exit_prob:
                exit_run += 1
            else:
                exit_run = 0
                
            if exit_run >= min_exit:
                in_crisis = False
                exit_run = 0
            entry_run = 0
        else:
            if val >= entry_prob:
                entry_run += 1
            else:
                entry_run = 0
                
            if entry_run >= min_entry:
                in_crisis = True
                entry_run = 0
            exit_run = 0

        confirmed[i] = 1.0 if in_crisis else 0.0

    return confirmed


def confirm_category_hmm_crises(probability: pd.Series, entry_probability: float = 0.75, exit_probability: float = 0.40, minimum_entry_days: int = 5, minimum_exit_days: int = 5,) -> pd.Series:
    if not 0.0 <= exit_probability < entry_probability <= 1.0:
        raise ValueError("Category HMM probabilities must satisfy 0 <= exit < entry <= 1.")
    if min(minimum_entry_days, minimum_exit_days) < 1:
        raise ValueError("Category HMM persistence windows must be positive.")

    values = pd.to_numeric(probability, errors="coerce").to_numpy(dtype=np.float64)
    
    confirmed_arr = _confirm_crises_numba(
        values, 
        entry_probability, 
        exit_probability, 
        minimum_entry_days, 
        minimum_exit_days,
    )

    return pd.Series(confirmed_arr, index=probability.index, dtype=float)

from numba import jit
import numpy as np
import pandas as pd

@jit(nopython=True, cache=True)
def _confirm_systemic_numba(
    normal_arr: np.ndarray,
    stressed_arr: np.ndarray,
    crisis_arr: np.ndarray,
    has_stressed: bool,
    crisis_entry_prob: float,
    crisis_exit_prob: float,
    min_crisis_entry: int,
    min_crisis_exit: int,
    min_non_crisis: int,
) -> np.ndarray:
    n = len(crisis_arr)
    confirmed_states = np.empty(n, dtype=np.int64)  # 0: normal, 1: stressed, 2: crisis
    
    # initialize state tracking variables
    # 0 = normal, 1 = stressed, 2 = crisis
    current_state = 0
    # determine initial best non-crisis state based on first valid row
    for i in range(n):
        if not np.isnan(crisis_arr[i]):
            if has_stressed and stressed_arr[i] > normal_arr[i]:
                current_state = 1
            else:
                current_state = 0
            break

    crisis_entry_run = 0
    crisis_exit_run = 0
    pending_state = -1
    pending_run = 0

    for i in range(n):
        c_prob = crisis_arr[i]
        n_prob = normal_arr[i]
        s_prob = stressed_arr[i] if has_stressed else -1.0

        if np.isnan(c_prob) or np.isnan(n_prob) or (has_stressed and np.isnan(s_prob)):
            confirmed_states[i] = -1
            continue

        # find best non-crisis candidate
        if has_stressed and s_prob > n_prob:
            best_non_crisis = 1
        else:
            best_non_crisis = 0

        # find general candidate across all available states
        if c_prob >= n_prob and (not has_stressed or c_prob >= s_prob):
            candidate = 2
        elif has_stressed and s_prob >= n_prob:
            candidate = 1
        else:
            candidate = 0

        if current_state == 2:
            if c_prob <= crisis_exit_prob:
                crisis_exit_run += 1
            else:
                crisis_exit_run = 0
                
            if crisis_exit_run >= min_crisis_exit:
                current_state = best_non_crisis
                crisis_exit_run = 0
                pending_state = -1
                pending_run = 0
            confirmed_states[i] = current_state
            continue

        if c_prob >= crisis_entry_prob:
            crisis_entry_run += 1
        else:
            crisis_entry_run = 0

        if crisis_entry_run >= min_crisis_entry:
            current_state = 2
            crisis_entry_run = 0
            pending_state = -1
            pending_run = 0
            confirmed_states[i] = current_state
            continue

        if candidate == 2:
            candidate = best_non_crisis

        if candidate == current_state:
            pending_state = -1
            pending_run = 0
        elif candidate == pending_state:
            pending_run += 1
        else:
            pending_state = candidate
            pending_run = 1

        if pending_run >= min_non_crisis:
            current_state = candidate
            pending_state = -1
            pending_run = 0

        confirmed_states[i] = current_state

    return confirmed_states


def confirm_systemic_hmm_regimes(
    state_probabilities: pd.DataFrame, 
    crisis_entry_probability: float = 0.65, 
    crisis_exit_probability: float = 0.35, 
    minimum_crisis_entry_days: int = 10, 
    minimum_crisis_exit_days: int = 10, 
    minimum_non_crisis_state_days: int = 5,
) -> pd.Series:
    if not 0.0 <= crisis_exit_probability < crisis_entry_probability <= 1.0:
        raise ValueError("Systemic HMM probabilities must satisfy 0 <= exit < entry <= 1.")
    if min(minimum_crisis_entry_days, minimum_crisis_exit_days, minimum_non_crisis_state_days) < 1:
        raise ValueError("Systemic HMM persistence windows must be positive.")

    probabilities = state_probabilities.apply(pd.to_numeric, errors="coerce")
    available_states = [state for state in ("normal", "stressed", "crisis") if state in probabilities.columns]
    
    if "crisis" not in available_states or "normal" not in available_states:
        raise ValueError("Systemic HMM confirmation requires normal and crisis probabilities.")

    has_stressed = "stressed" in available_states
    
    normal_arr = probabilities["normal"].to_numpy(dtype=np.float64)
    crisis_arr = probabilities["crisis"].to_numpy(dtype=np.float64)
    stressed_arr = probabilities["stressed"].to_numpy(dtype=np.float64) if has_stressed else np.empty(0, dtype=np.float64)

    res_codes = _confirm_systemic_numba(
        normal_arr,
        stressed_arr,
        crisis_arr,
        has_stressed,
        crisis_entry_probability,
        crisis_exit_probability,
        minimum_crisis_entry_days,
        minimum_crisis_exit_days,
        minimum_non_crisis_state_days,
    )

    code_to_state = {0: "normal", 1: "stressed", 2: "crisis"}
    confirmed = [code_to_state.get(code, np.nan) if code != -1 else np.nan for code in res_codes]

    return pd.Series(confirmed, index=probabilities.index, dtype="object")

def calibrate_systemic_hmm_output(
    regime_output: pd.DataFrame, 
    probability_smoothing_window: int = 30, 
    crisis_entry_probability: float = 0.65, 
    crisis_exit_probability: float = 0.35, 
    minimum_crisis_entry_days: int = 10, 
    minimum_crisis_exit_days: int = 10, 
    minimum_non_crisis_state_days: int = 5,
) -> pd.DataFrame:
    if probability_smoothing_window < 1:
        raise ValueError("Systemic HMM smoothing window must be positive.")

    output = regime_output.copy(deep=False)
    
    prob_cols = [col for col in ("p_normal", "p_stressed", "p_crisis") if col in output.columns]
    state_probabilities = output.loc[:, prob_cols].rename(columns=lambda c: c.removeprefix("p_"))
    
    smoothed_state_probabilities = state_probabilities.ewm(
        halflife=probability_smoothing_window,
        adjust=False,
        min_periods=1,
    ).mean()

    confirmed_regimes = confirm_systemic_hmm_regimes(
        smoothed_state_probabilities,
        crisis_entry_probability=crisis_entry_probability,
        crisis_exit_probability=crisis_exit_probability,
        minimum_crisis_entry_days=minimum_crisis_entry_days,
        minimum_crisis_exit_days=minimum_crisis_exit_days,
        minimum_non_crisis_state_days=minimum_non_crisis_state_days,
    )
    
    continuous_crisis_probability = smoothed_state_probabilities["crisis"].clip(0.0, 1.0)
    confirmed_crisis = confirmed_regimes.eq("crisis")

    # vectorised bulk metadata assignments to bypass repeated indexing overhead
    output = output.assign(
        hmm_state_raw=output.get("hmm_state"),
        hmm_regime_raw=output.get("hmm_regime"),
        hmm_crisis_indicator_raw=output.get("hmm_crisis_indicator"),
        hmm_crisis_probability_model_smoothed=output.get("hmm_crisis_probability"),
        hmm_regime=confirmed_regimes,
        hmm_crisis_indicator=confirmed_crisis.astype(int),
        hmm_crisis_probability_calibrated=continuous_crisis_probability,
        hmm_crisis_probability=continuous_crisis_probability,
        hmm_probability_smoothing_window=probability_smoothing_window,
        hmm_crisis_entry_probability=crisis_entry_probability,
        hmm_crisis_exit_probability=crisis_exit_probability,
        hmm_minimum_crisis_entry_days=minimum_crisis_entry_days,
        hmm_minimum_crisis_exit_days=minimum_crisis_exit_days,
        hmm_minimum_non_crisis_state_days=minimum_non_crisis_state_days,
        **{f"p_{state}_smoothed": smoothed_state_probabilities[state] for state in smoothed_state_probabilities.columns}
    )

    return output

def calibrate_category_hmm_output(
    regime_output: pd.DataFrame, 
    category_label: str, 
    probability_smoothing_window: int = SMOOTHING_WINDOW, 
    default_posterior_retention: float = 0.90, 
    default_entry_probability: float = 0.60, 
    default_exit_probability: float = 0.30, 
    default_minimum_entry_days: int = 10, 
    default_minimum_exit_days: int = 10,
    prior_crisis_probability: float = 0.05, 
    pre_confirmation_probability_scale: float = 0.20,
) -> pd.DataFrame:
    if not 0.0 <= default_posterior_retention <= 1.0:
        raise ValueError("posterior retention must be between zero and one.")
    if not 0.0 <= prior_crisis_probability <= 1.0:
        raise ValueError("prior crisis probability must be between zero and one.")
    if not 0.0 <= pre_confirmation_probability_scale <= 1.0:
        raise ValueError("pre-confirmation probability scale must be between zero and one.")

    retention, entry_probability, entry_days, exit_days = CATEGORY_HMM_CALIBRATION_OVERRIDES.get(
        category_label,
        (default_posterior_retention, default_entry_probability, default_minimum_entry_days, default_minimum_exit_days),
    )

    output = regime_output.copy(deep=False)
    
    # fast vectorized probability transformations
    raw_probability = pd.to_numeric(output["hmm_crisis_probability_raw"], errors="coerce").clip(0.0, 1.0)
    softened_raw = (retention * raw_probability + (1.0 - retention) * prior_crisis_probability).clip(0.0, 1.0)
    softened = softened_raw.rolling(window=probability_smoothing_window, min_periods=1).mean()

    confirmed_indicator = confirm_category_hmm_crises(
        softened,
        entry_probability=entry_probability,
        exit_probability=default_exit_probability,
        minimum_entry_days=int(entry_days),
        minimum_exit_days=int(exit_days),
    )

    confirmed = confirmed_indicator.eq(1.0)
    final_probability = softened.where(confirmed, softened * pre_confirmation_probability_scale)
    
    raw_regime = output["hmm_regime_raw"].astype("object") if "hmm_regime_raw" in output else output["hmm_regime"].astype("object")
    calibrated_regime = raw_regime.where(~raw_regime.eq("crisis"), "stressed")
    calibrated_regime.loc[confirmed] = "crisis"

    # single bulk assignment to bypass repetitive dataframe indexing overhead
    output = output.assign(
        hmm_regime_raw=output.get("hmm_regime"),
        hmm_crisis_indicator_raw=output.get("hmm_crisis_indicator"),
        hmm_crisis_probability_model_smoothed=output.get("hmm_crisis_probability"),
        hmm_crisis_probability_softened_raw=softened_raw,
        hmm_crisis_probability_calibrated=softened,
        hmm_crisis_indicator=confirmed_indicator,
        hmm_crisis_probability=final_probability,
        hmm_regime=calibrated_regime,
        hmm_probability_smoothing_window=probability_smoothing_window,
        category_hmm_posterior_retention=retention,
        category_hmm_prior_crisis_probability=prior_crisis_probability,
        category_hmm_pre_confirmation_probability_scale=pre_confirmation_probability_scale,
        category_hmm_crisis_entry_probability=entry_probability,
        category_hmm_crisis_exit_probability=default_exit_probability,
        category_hmm_minimum_entry_days=int(entry_days),
        category_hmm_minimum_exit_days=int(exit_days),
    )

    return output


from joblib import Parallel, delayed
import pyarrow

def run_category_panel_hmm_extension(
    regime_inputs: pd.DataFrame, 
    input_root: str | Path = DEFAULT_OUTPUT_ROOT, 
    date_col: str = "Dates", 
    stress_col: str = "FundSI_std", 
    n_states: int = 3,
    transformation: str = "level", 
    difference_window: int = HMM_DIFFERENCE_WINDOW, 
    covariance_type: str = "diag", 
    n_iter: int = 1000, 
    random_state: int = 42, 
    persistent_transition_probability: float = 0.96, 
    probability_smoothing_window: int = SMOOTHING_WINDOW,
    posterior_retention: float = 0.90, 
    crisis_entry_probability: float = 0.60, 
    crisis_exit_probability: float = 0.30, 
    minimum_crisis_entry_days: int = 10, 
    minimum_crisis_exit_days: int = 10,
    n_jobs: int = -1,  # added parallelism control parameter
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None:

    input_root = Path(input_root).expanduser()
    input_root.mkdir(parents=True, exist_ok=True)

    category_cols = get_category_subindex_columns(regime_inputs=regime_inputs, date_col=date_col, stress_col=stress_col)

    if not category_cols:
        print("Skipped category-panel HMM extension. No S_ category sub-indices found.")
        return None

    index_output = regime_inputs[[date_col]].copy()
    for category_col in category_cols:
        index_output[category_col] = pd.to_numeric(regime_inputs[category_col], errors="coerce")

    def _process_single_category(category_col: str):
        category_label = clean_category_label(category_col)
        local_inputs = regime_inputs[[date_col, category_col]].copy()
        local_inputs = local_inputs.rename(columns={category_col: "CategoryStress"})

        try:
            result = fit_single_hmm_model(
                regime_inputs=local_inputs,
                date_col=date_col,
                stress_col="CategoryStress",
                n_states=n_states,
                feature_set="total",
                covariance_type=covariance_type,
                transformation=transformation,
                difference_window=difference_window,
                n_iter=n_iter,
                random_state=random_state,
                persistent_transition_probability=persistent_transition_probability,
                probability_smoothing_window=probability_smoothing_window,
            )
            result["model"] = None
            gc.collect()
        except Exception as exc:
            print(f"Skipped category-panel HMM for {category_label}. Reason: {exc}")
            return None

        regime_output = calibrate_category_hmm_output(
            regime_output=result["regime_output"].copy(),
            category_label=category_label,
            probability_smoothing_window=probability_smoothing_window,
            default_posterior_retention=posterior_retention,
            default_entry_probability=crisis_entry_probability,
            default_exit_probability=crisis_exit_probability,
            default_minimum_entry_days=minimum_crisis_entry_days,
            default_minimum_exit_days=minimum_crisis_exit_days,
        )
        regime_output["category"] = category_label
        regime_output["category_column"] = category_col

        summary_output = result["regime_summary"].copy()
        summary_output["category"] = category_label
        summary_output["category_column"] = category_col
        summary_output["raw_crisis_share"] = regime_output["hmm_crisis_indicator_raw"].mean(skipna=True)
        summary_output["confirmed_crisis_share"] = regime_output["hmm_crisis_indicator"].mean(skipna=True)
        summary_output["calibrated_mean_crisis_probability"] = regime_output["hmm_crisis_probability_calibrated"].mean(skipna=True)

        comparison_output = pd.DataFrame([result["comparison_row"]])
        comparison_output["category"] = category_label
        comparison_output["category_column"] = category_col
        comparison_output["raw_crisis_share"] = regime_output["hmm_crisis_indicator_raw"].mean(skipna=True)
        comparison_output["confirmed_crisis_share"] = regime_output["hmm_crisis_indicator"].mean(skipna=True)
        comparison_output["calibrated_mean_crisis_probability"] = regime_output["hmm_crisis_probability_calibrated"].mean(skipna=True)
        comparison_output["calibrated_max_crisis_probability"] = regime_output["hmm_crisis_probability_calibrated"].max(skipna=True)
        comparison_output["category_hmm_posterior_retention"] = regime_output["category_hmm_posterior_retention"].iloc[0]
        comparison_output["category_hmm_crisis_entry_probability"] = regime_output["category_hmm_crisis_entry_probability"].iloc[0]
        comparison_output["category_hmm_crisis_exit_probability"] = regime_output["category_hmm_crisis_exit_probability"].iloc[0]
        comparison_output["category_hmm_minimum_entry_days"] = regime_output["category_hmm_minimum_entry_days"].iloc[0]
        comparison_output["category_hmm_minimum_exit_days"] = regime_output["category_hmm_minimum_exit_days"].iloc[0]

        return regime_output, summary_output, comparison_output

    # execute independent category model estimations in parallel across cpu cores
    parallel_results = Parallel(n_jobs=n_jobs)(
        delayed(_process_single_category)(col) for col in category_cols
    )

    regime_outputs = []
    summary_outputs = []
    comparison_outputs = []

    for res in parallel_results:
        if res is not None:
            r_out, s_out, c_out = res
            regime_outputs.append(r_out)
            summary_outputs.append(s_out)
            comparison_outputs.append(c_out)

    if not regime_outputs:
        print("Skipped category-panel HMM extension. No category HMMs were estimated.")
        return None

    category_regimes = pd.concat(regime_outputs, ignore_index=True)
    category_summary = pd.concat(summary_outputs, ignore_index=True)
    category_comparison = pd.concat(comparison_outputs, ignore_index=True)

    # use high-performance parquet format for large time-series panel outputs
    index_parquet_path = input_root / Path(CATEGORY_PANEL_HMM_INDEX_FILE.name).with_suffix(".parquet")
    regime_parquet_path = input_root / Path(CATEGORY_PANEL_HMM_REGIME_FILE.name).with_suffix(".parquet")

    index_output.to_parquet(index_parquet_path, engine="pyarrow", index=False)
    category_regimes.to_parquet(regime_parquet_path, engine="pyarrow", index=False)
    
    category_summary.to_csv(input_root / CATEGORY_PANEL_HMM_SUMMARY_FILE.name, index=False)
    category_comparison.to_csv(input_root / CATEGORY_PANEL_HMM_COMPARISON_FILE.name, index=False)

    plot_category_panel_hmm_heatmap(
        category_hmm_regimes=category_regimes,
        output_path=CATEGORY_PANEL_HMM_GRAPH_FILE,
        date_col=date_col,
        smoothing_window=SMOOTHING_WINDOW,
    )

    print(f"Saved category-panel HMM indices: {index_parquet_path}")
    print(f"Saved category-panel HMM regimes: {regime_parquet_path}")
    print(f"Saved category-panel HMM summary: {input_root / CATEGORY_PANEL_HMM_SUMMARY_FILE.name}")
    print(f"Saved category-panel HMM comparison: {input_root / CATEGORY_PANEL_HMM_COMPARISON_FILE.name}")
    
    return category_regimes, category_summary, category_comparison

def plot_category_panel_hmm_heatmap(category_hmm_regimes: pd.DataFrame, output_path: str | Path = CATEGORY_PANEL_HMM_GRAPH_FILE, date_col: str = "Dates", smoothing_window: int = SMOOTHING_WINDOW,) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_df = category_hmm_regimes.copy(deep=False)
    plot_df[date_col] = pd.to_datetime(plot_df[date_col], errors="coerce")
    plot_df = plot_df.dropna(subset=[date_col])

    if plot_df.empty:
        return

    pivot = plot_df.pivot_table(
        index="category",
        columns=date_col,
        values="hmm_crisis_probability_calibrated",
        aggfunc="mean",
    )

    economic_order = [category for category in CATEGORY_HMM_DISPLAY_LABELS if category in pivot.index]
    remaining_categories = [category for category in pivot.index if category not in CATEGORY_HMM_DISPLAY_LABELS]
    pivot = pivot.reindex(economic_order + sorted(remaining_categories))
    pivot.index = [CATEGORY_HMM_DISPLAY_LABELS.get(category, category) for category in pivot.index]

    dates = pd.to_datetime(pivot.columns)
    x = mdates.date2num(dates)
    y = np.arange(len(pivot.index) + 1, dtype=float)

    step = np.median(np.diff(x)) if len(x) > 1 else 1.0
    x_edges = np.concatenate([[x[0] - step / 2.0], x + step / 2.0])

    fig_height = max(4.5, 0.35 * len(pivot.index))
    fig, ax = plt.subplots(figsize=(14, fig_height), constrained_layout=True)

    probability_cmap = plt.get_cmap("viridis").copy()
    probability_cmap.set_bad("#D3D3D3")

    mesh = ax.pcolormesh(
        x_edges, 
        y, 
        pivot.to_numpy(dtype=float, copy=False), 
        shading="auto", 
        vmin=0.0, 
        vmax=1.0, 
        cmap=probability_cmap,
    )

    probability_window = pd.to_numeric(plot_df.get("hmm_probability_smoothing_window"), errors="coerce").dropna()
    calibrated_window = int(probability_window.mode().iloc[0]) if not probability_window.empty else smoothing_window
    
    ax.set_title(f"HMM Crisis Probabilities by Stress Category, {calibrated_window}-Day Calibrated")
    ax.set_xlabel("Date")
    ax.set_ylabel("Stress category")
    ax.set_yticks(np.arange(len(pivot.index), dtype=float) + 0.5)
    ax.set_yticklabels(pivot.index)
    ax.invert_yaxis()
    ax.xaxis_date()

    cbar = fig.colorbar(mesh, ax=ax, orientation="vertical", pad=0.02, fraction=0.03)
    cbar.set_label("Calibrated HMM crisis probability")

    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"Generated PNG: {output_path.resolve()}")

def plot_regime_detection_model_overview(threshold_regimes: pd.DataFrame, hmm_regimes: pd.DataFrame | None = None, output_path: str | Path = REGIME_DETECTION_MODEL_GRAPH_FILE, date_col: str = "Dates", stress_col: str = "FundSI_std", smoothing_window: int = SMOOTHING_WINDOW,) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_df = prepare_plot_data(threshold_regimes=threshold_regimes, hmm_regimes=hmm_regimes, date_col=date_col)
    
    dates = pd.to_datetime(plot_df[date_col], errors="coerce")
    valid_mask = dates.notna()
    if not valid_mask.any():
        return

    plot_df = plot_df.loc[valid_mask].copy()
    dates = plot_df[date_col]

    fundsi_raw = pd.to_numeric(plot_df[stress_col], errors="coerce").to_numpy(dtype=float)
    fundsi_smooth = pd.Series(fundsi_raw).rolling(window=smoothing_window, min_periods=1).mean().to_numpy(dtype=float)

    threshold_probability = pd.to_numeric(plot_df["threshold_crisis_probability"], errors="coerce").to_numpy(dtype=float)
    hmm_probability = None
    if "hmm_crisis_probability" in plot_df.columns:
        hmm_probability = pd.to_numeric(plot_df["hmm_crisis_probability"], errors="coerce").to_numpy(dtype=float)

    threshold_window_values = pd.to_numeric(plot_df.get("threshold_probability_smoothing_window"), errors="coerce").dropna()
    threshold_window = int(threshold_window_values.mode().iloc[0]) if not threshold_window_values.empty else smoothing_window
    hmm_window_values = pd.to_numeric(plot_df.get("hmm_probability_smoothing_window"), errors="coerce").dropna()
    hmm_window = int(hmm_window_values.mode().iloc[0]) if not hmm_window_values.empty else smoothing_window

    fig, (ax_fundsi, ax_probability, ax_regimes) = plt.subplots(3, 1, figsize=(13.5, 8.8), sharex=True, gridspec_kw={"height_ratios": [1.45, 1.0, 0.55]}, constrained_layout=True)

    add_regime_background(ax=ax_fundsi, dates=dates, regimes=plot_df["threshold_regime"], alpha=0.06, shade_states=("crisis", "recovery"))

    ax_fundsi.plot(dates, fundsi_raw, color="#9E9E9E", linewidth=0.40, alpha=0.55, label="Daily FundSI")
    ax_fundsi.plot(dates, fundsi_smooth, color="black", linewidth=1.25, label=f"FundSI, {smoothing_window}-day smoothed")
    ax_fundsi.axhline(0, linestyle="--", linewidth=1.0, color="#555555", label="Historical average")
    ax_fundsi.axhline(plot_df["crisis_threshold"].iloc[0], linestyle="--", linewidth=1.0, color=REGIME_COLOURS["crisis"], alpha=0.90, label="Crisis threshold")
    ax_fundsi.axhline(plot_df["severe_crisis_threshold"].iloc[0], linestyle=":", linewidth=1.1, color=REGIME_COLOURS["crisis"], alpha=0.90, label="Severe crisis threshold")
    ax_fundsi.axhline(plot_df["percentile_crisis_threshold"].iloc[0], linestyle="-.", linewidth=1.0, color="#555555", alpha=0.80, label="90th percentile threshold")
    ax_fundsi.set_title("Panel A. Funding Stress Index and Threshold Regimes")
    ax_fundsi.set_ylabel("Standardised FundSI")
    ax_fundsi.legend(loc="upper left", ncol=2, frameon=False, fontsize=9)

    ax_probability.plot(dates, threshold_probability, linewidth=1.65, color=THRESHOLD_LINE_COLOUR, label=f"Threshold confidence ({threshold_window}-day half-life)")
    ax_probability.fill_between(dates, 0, threshold_probability, color=THRESHOLD_LINE_COLOUR, alpha=0.10)

    if hmm_probability is not None:
        ax_probability.plot(dates, hmm_probability, linewidth=1.65, color=HMM_LINE_COLOUR, label=f"HMM crisis probability ({hmm_window}-day half-life)")
        ax_probability.fill_between(dates, 0, hmm_probability, color=HMM_LINE_COLOUR, alpha=0.08)

    ax_probability.set_title("Panel B. Exponentially Smoothed Crisis Confidence")
    ax_probability.set_ylabel("Crisis confidence (0–1)")
    ax_probability.set_ylim(0, 1)
    ax_probability.legend(loc="upper left", frameon=False, fontsize=9)

    ax_regimes.set_title("Panel C. Regime Classification", pad=30)
    ax_regimes.set_ylabel("Model")
    ax_regimes.set_xlabel("Date")

    strip_rows = [("Threshold", "threshold_regime", 1)]
    if "hmm_regime" in plot_df.columns:
        strip_rows.append(("3-state HMM", "hmm_regime", 0))

    row_bounds = {0: (0.08, 0.42), 1: (0.58, 0.92)}
    
    for _, regime_col, y_value in strip_rows:
        regime_series = plot_df[regime_col].to_numpy()
        date_series = dates.to_numpy()
        
        valid_idx = ~pd.isna(regime_series)
        if not valid_idx.any():
            continue
            
        r_vals = regime_series[valid_idx]
        d_vals = date_series[valid_idx]

        # fast vectorized run-length identification using numpy
        changes = np.concatenate(([True], r_vals[:-1] != r_vals[1:], [True]))
        run_starts = np.where(changes[:-1])[0]
        run_ends = np.where(changes[1:])[0]

        ymin, ymax = row_bounds[y_value]
        for start, end in zip(run_starts, run_ends):
            regime = r_vals[start]
            if regime not in REGIME_COLOURS or (regime_col == "hmm_regime" and regime == "recovery"):
                continue
            ax_regimes.axvspan(d_vals[start], d_vals[end], ymin=ymin, ymax=ymax, color=REGIME_COLOURS[regime], linewidth=0, alpha=0.98)

    ax_regimes.set_yticks([row[2] for row in strip_rows])
    ax_regimes.set_yticklabels([row[0] for row in strip_rows])
    ax_regimes.set_ylim(-0.5, 1.5)

    regime_patches = [Patch(facecolor=REGIME_COLOURS[state], edgecolor="none", label=state.capitalize()) for state in THRESHOLD_STATES]
    ax_regimes.legend(handles=regime_patches, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False, fontsize=9)

    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"Generated PNG: {output_path.resolve()}")

import pyarrow

def build_regime_detection_layer(
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
    date_col: str = "Dates", 
    stress_col: str = "FundSI_std", 
    crisis_threshold: float = 1.5, 
    severe_crisis_threshold: float = 2.0, 
    percentile_threshold: float = 0.90, 
    recovery_lookback: int = 60, 
    recovery_persistence_window: int = 10, 
    minimum_crisis_persistence: int = 10, 
    minimum_stressed_persistence: int = 5, 
    crisis_exit_threshold: float = 1.25, 
    stressed_exit_threshold: float = -0.10, 
    threshold_probability_smoothing_window: int = 30, 
    run_hmm: bool = True, 
    hmm_states: int | None = None, 
    hmm_feature_sets: tuple[str, ...] = ("total",), 
    hmm_state_options: tuple[int, ...] = (3,), 
    preferred_hmm_feature_set: str = "total", 
    preferred_hmm_states: int = 3, 
    hmm_covariance_type: str | None = None, 
    hmm_transformation: str = "level", 
    hmm_difference_window: int = HMM_DIFFERENCE_WINDOW, 
    hmm_n_iter: int = 1000, 
    hmm_random_state: int = 42, 
    persistent_transition_probability: float = 0.96, 
    hmm_probability_smoothing_window: int = 30, 
    systemic_hmm_crisis_entry_probability: float = 0.65, 
    systemic_hmm_crisis_exit_probability: float = 0.35, 
    systemic_hmm_minimum_crisis_entry_days: int = 10, 
    systemic_hmm_minimum_crisis_exit_days: int = 10, 
    systemic_hmm_minimum_non_crisis_state_days: int = 5, 
    run_category_panel_hmms: bool = False,
    category_hmm_posterior_retention: float = 0.90, 
    category_hmm_probability_smoothing_window: int = 30, 
    category_hmm_crisis_entry_probability: float = 0.60, 
    category_hmm_crisis_exit_probability: float = 0.30, 
    category_hmm_minimum_crisis_entry_days: int = 10, 
    category_hmm_minimum_crisis_exit_days: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:

    input_root = Path(input_root).expanduser()
    input_root.mkdir(parents=True, exist_ok=True)

    if hmm_states is not None and hmm_states != 3:
        print(f"Ignoring hmm_states={hmm_states}; only the 3-state HMM is supported.")

    preferred_hmm_states = 3
    hmm_state_options = (3,)

    regime_inputs = load_regime_inputs(input_root=input_root, date_col=date_col)

    threshold_regimes = classify_threshold_regimes(
        regime_inputs=regime_inputs, 
        date_col=date_col, 
        stress_col=stress_col, 
        crisis_threshold=crisis_threshold, 
        severe_crisis_threshold=severe_crisis_threshold, 
        percentile_threshold=percentile_threshold, 
        recovery_lookback=recovery_lookback, 
        recovery_persistence_window=recovery_persistence_window, 
        minimum_crisis_persistence=minimum_crisis_persistence, 
        minimum_stressed_persistence=minimum_stressed_persistence, 
        crisis_exit_threshold=crisis_exit_threshold, 
        stressed_exit_threshold=stressed_exit_threshold, 
        probability_smoothing_window=threshold_probability_smoothing_window,
    )
    threshold_transition_matrix = build_transition_matrix(threshold_regimes["threshold_regime"], states=THRESHOLD_STATES)
    
    threshold_output_path = input_root / Path(THRESHOLD_REGIME_FILE.name).with_suffix(".parquet")
    threshold_matrix_path = input_root / THRESHOLD_TRANSITION_MATRIX_FILE.name
    
    threshold_regimes.to_parquet(threshold_output_path, engine="pyarrow", index=False)
    threshold_transition_matrix.to_csv(threshold_matrix_path)

    hmm_regimes = None
    hmm_summary = None
    hmm_model_comparison = None

    if run_hmm:
        hmm_results = estimate_hmm_specifications(
            regime_inputs=regime_inputs,
            date_col=date_col,
            stress_col=stress_col,
            feature_sets=hmm_feature_sets,
            state_options=hmm_state_options,
            covariance_type=hmm_covariance_type,
            transformation=hmm_transformation,
            difference_window=hmm_difference_window,
            n_iter=hmm_n_iter,
            random_state=hmm_random_state,
            persistent_transition_probability=persistent_transition_probability,
            probability_smoothing_window=hmm_probability_smoothing_window,
        )

        comparison_rows = [result["comparison_row"] for result in hmm_results.values()]
        hmm_model_comparison = pd.DataFrame(comparison_rows).sort_values(["bic", "aic"], ascending=[True, True])

        preferred_key, preferred_result = choose_preferred_hmm_result(
            hmm_results=hmm_results, 
            preferred_feature_set=preferred_hmm_feature_set, 
            preferred_n_states=preferred_hmm_states,
        )

        hmm_regimes = calibrate_systemic_hmm_output(
            preferred_result["regime_output"], 
            probability_smoothing_window=hmm_probability_smoothing_window, 
            crisis_entry_probability=systemic_hmm_crisis_entry_probability, 
            crisis_exit_probability=systemic_hmm_crisis_exit_probability, 
            minimum_crisis_entry_days=systemic_hmm_minimum_crisis_entry_days, 
            minimum_crisis_exit_days=systemic_hmm_minimum_crisis_exit_days, 
            minimum_non_crisis_state_days=systemic_hmm_minimum_non_crisis_state_days,
        )
        hmm_summary = preferred_result["regime_summary"]
        hmm_transition_matrix = build_transition_matrix(hmm_regimes["hmm_regime"], states=HMM_STATES_3)
        hmm_feature_panel = preferred_result["feature_panel"]
        
        hmm_parquet_path = input_root / Path(HMM_REGIME_FILE.name).with_suffix(".parquet")
        hmm_feature_parquet_path = input_root / Path(HMM_FEATURE_PANEL_FILE.name).with_suffix(".parquet")
        
        hmm_regimes.to_parquet(hmm_parquet_path, engine="pyarrow", index=False)
        hmm_transition_matrix.to_csv(input_root / HMM_TRANSITION_MATRIX_FILE.name)
        hmm_summary.to_csv(input_root / HMM_REGIME_SUMMARY_FILE.name, index=False)
        hmm_model_comparison.to_csv(input_root / HMM_MODEL_COMPARISON_FILE.name, index=False)
        hmm_feature_panel.to_parquet(hmm_feature_parquet_path, engine="pyarrow", index=False)

        print(f"Preferred HMM specification: feature_set={preferred_key[0]}, n_states={preferred_key[1]}")

    category_panel_outputs = None
    if run_category_panel_hmms:
        category_panel_outputs = run_category_panel_hmm_extension(
            regime_inputs=regime_inputs, 
            input_root=input_root, 
            date_col=date_col, 
            stress_col=stress_col, 
            n_states=3, 
            transformation="level", 
            difference_window=hmm_difference_window, 
            covariance_type="diag", 
            n_iter=hmm_n_iter, 
            random_state=hmm_random_state, 
            persistent_transition_probability=persistent_transition_probability, 
            probability_smoothing_window=category_hmm_probability_smoothing_window, 
            posterior_retention=category_hmm_posterior_retention, 
            crisis_entry_probability=category_hmm_crisis_entry_probability, 
            crisis_exit_probability=category_hmm_crisis_exit_probability, 
            minimum_crisis_entry_days=category_hmm_minimum_crisis_entry_days, 
            minimum_crisis_exit_days=category_hmm_minimum_crisis_exit_days,
        )

    combined_outputs = combine_regime_outputs(threshold_regimes=threshold_regimes, hmm_regimes=hmm_regimes, date_col=date_col)
    combined_parquet_path = input_root / Path(REGIME_OUTPUT_FILE.name).with_suffix(".parquet")
    combined_outputs.to_parquet(combined_parquet_path, engine="pyarrow", index=False)

    validation_outputs = validate_regime_outputs(threshold_regimes=threshold_regimes, hmm_regimes=hmm_regimes, date_col=date_col, stress_col=stress_col)
    audit_tables = build_regime_audit_tables(threshold_regimes=threshold_regimes, hmm_regimes=hmm_regimes, date_col=date_col, stress_col=stress_col)
    
    audit_tables["durations"].to_csv(input_root / REGIME_DURATION_FILE.name, index=False)
    audit_tables["confusion"].to_csv(input_root / REGIME_CONFUSION_FILE.name, index=False)
    audit_tables["correlations"].to_csv(input_root / REGIME_CORRELATION_FILE.name, index=False)
    audit_tables["episodes"].to_csv(input_root / REGIME_EPISODE_FILE.name, index=False)
    
    validation_outputs = pd.concat([validation_outputs, audit_tables["agreement"]], axis=1)
    validation_parquet_path = input_root / Path(REGIME_VALIDATION_FILE.name).with_suffix(".parquet")
    validation_outputs.to_parquet(validation_parquet_path, engine="pyarrow", index=False)

    plot_regime_detection_layer(threshold_regimes=threshold_regimes, hmm_regimes=hmm_regimes, output_path=REGIME_DETECTION_GRAPH_FILE, date_col=date_col, stress_col=stress_col)
    plot_regime_detection_model_overview(threshold_regimes=threshold_regimes, hmm_regimes=hmm_regimes, output_path=REGIME_DETECTION_MODEL_GRAPH_FILE, date_col=date_col, stress_col=stress_col, smoothing_window=SMOOTHING_WINDOW)

    print(f"Saved threshold regimes: {threshold_output_path}")
    print(f"Saved threshold transition matrix: {threshold_matrix_path}")

    if run_hmm:
        print(f"Saved preferred HMM regimes: {hmm_parquet_path}")
        print(f"Saved preferred HMM transition matrix: {input_root / HMM_TRANSITION_MATRIX_FILE.name}")
        print(f"Saved preferred HMM regime summary: {input_root / HMM_REGIME_SUMMARY_FILE.name}")
        print(f"Saved HMM model comparison: {input_root / HMM_MODEL_COMPARISON_FILE.name}")
        print(f"Saved HMM feature panel: {hmm_feature_parquet_path}")

    if category_panel_outputs is not None:
        print(f"Saved category-panel HMM regimes: {input_root / CATEGORY_PANEL_HMM_REGIME_FILE.name}")
        print(f"Saved category-panel HMM summary: {input_root / CATEGORY_PANEL_HMM_SUMMARY_FILE.name}")
        print(f"Saved category-panel HMM comparison: {input_root / CATEGORY_PANEL_HMM_COMPARISON_FILE.name}")

    print(f"Saved combined regime outputs: {combined_parquet_path}")
    print(f"Saved regime validation outputs: {validation_parquet_path}")
    
    return threshold_regimes, threshold_transition_matrix, hmm_regimes

import time

if __name__ == "__main__":
    start_time = time.perf_counter()
    
    build_regime_detection_layer(
        crisis_threshold=1.5,
        severe_crisis_threshold=2.0,
        percentile_threshold=0.90,
        recovery_lookback=60,
        recovery_persistence_window=10,
        run_hmm=True,
        hmm_feature_sets=("total",),
        hmm_state_options=(3,),
        preferred_hmm_feature_set="total",
        preferred_hmm_states=3,
        hmm_covariance_type=None,
        hmm_transformation="level",
        hmm_difference_window=5,
        persistent_transition_probability=0.96,
        run_category_panel_hmms=False,
    )
    
    elapsed = time.perf_counter() - start_time
    print(f"\nRegime detection layer completed successfully in {elapsed:.2f} seconds.")