from pathlib import Path
from importlib import import_module
from datetime import datetime, timezone
import gc
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


core_fsi_inputs_module = import_module("03_funding_stress_index.01_get_FSI_core_inputs")
DEFAULT_OUTPUT_ROOT = core_fsi_inputs_module.DEFAULT_OUTPUT_ROOT
PROJECT_DIR = core_fsi_inputs_module.PROJECT_DIR


EXPERIMENT_INDEX_FILE = DEFAULT_OUTPUT_ROOT / "54_abm_experiment_index.csv"
EXPERIMENT_RAW_METRICS_FILE = DEFAULT_OUTPUT_ROOT / "54_abm_experiment_raw_metrics.csv"
EXPERIMENT_COMPARISON_FILE = DEFAULT_OUTPUT_ROOT / "55_abm_experiment_comparison.csv"
EXPERIMENT_METRIC_MATRIX_FILE = DEFAULT_OUTPUT_ROOT / "55_abm_experiment_metric_matrix.csv"

SCENARIO_KEY_METRICS_FILE = DEFAULT_OUTPUT_ROOT / "56_abm_scenario_key_metrics.csv"
SCENARIO_RANKINGS_FILE = DEFAULT_OUTPUT_ROOT / "56_abm_scenario_rankings.csv"
SCENARIO_INTERPRETATION_TABLE_FILE = DEFAULT_OUTPUT_ROOT / "56_abm_scenario_interpretation_table.csv"
EXPERIMENT_SUMMARY_DATABASE_FILE = DEFAULT_OUTPUT_ROOT / "57_abm_experiment_comparison.sqlite"

SCENARIO_DEFAULT_GRAPH_NAME = "34_abm_scenario_default_comparison.png"
SCENARIO_FORCED_SALE_GRAPH_NAME = "35_abm_scenario_forced_sale_comparison.png"
SCENARIO_LOSS_GRAPH_NAME = "36_abm_scenario_loss_comparison.png"
SCENARIO_LIQUIDITY_GRAPH_NAME = "37_abm_scenario_liquidity_comparison.png"
SCENARIO_HEATMAP_GRAPH_NAME = "38_abm_scenario_metric_heatmap.png"


KEY_METRICS = [
    "total_submitted_forced_sale_value",
    "maximum_submitted_forced_sale_value",
    "total_executed_forced_sale_value",
    "forced_sale_value_fill_rate",
    "worst_price_impact_return",
    "maximum_market_depth_deterioration",
    "total_agent_spillover_losses",
    "final_default_count",
    "total_new_defaults",
    "maximum_defaults_in_one_tick",
    "maximum_default_cascade_round",
    "aggregate_equity_loss_from_first_recorded_tick",
    "final_aggregate_equity",
    "maximum_aggregate_leverage",
    "total_agent_tick_cash_buffer_shortfall",
    "maximum_aggregate_unpaid_margin",
    "total_agent_tick_unpaid_margin",
    "maximum_aggregate_funding_shortfall",
    "total_agent_tick_funding_shortfall",
    "margin_payment_rate",
    "final_cumulative_direct_bilateral_default_loss",
    "total_realised_bilateral_default_loss",
    "maximum_bilateral_funding_withdrawal",
    "final_bilateral_exposure",
    "final_remaining_stabilising_capacity",
    "days_from_empirical_stress_to_forced_sales",
    "days_from_empirical_stress_to_defaults",
]

HEADLINE_METRICS = [
    "total_submitted_forced_sale_value",
    "total_executed_forced_sale_value",
    "worst_price_impact_return",
    "maximum_market_depth_deterioration",
    "total_agent_spillover_losses",
    "final_default_count",
    "aggregate_equity_loss_from_first_recorded_tick",
    "total_agent_tick_cash_buffer_shortfall",
    "maximum_aggregate_unpaid_margin",
    "maximum_aggregate_funding_shortfall",
    "final_cumulative_direct_bilateral_default_loss",
]

FALLBACK_METRIC_DIRECTIONS = {
    "total_submitted_forced_sale_value": "lower",
    "maximum_submitted_forced_sale_value": "lower",
    "total_executed_forced_sale_value": "lower",
    "forced_sale_value_fill_rate": "higher",
    "worst_price_impact_return": "higher",
    "maximum_market_depth_deterioration": "lower",
    "total_agent_spillover_losses": "lower",
    "final_default_count": "lower",
    "total_new_defaults": "lower",
    "maximum_defaults_in_one_tick": "lower",
    "maximum_default_cascade_round": "lower",
    "aggregate_equity_loss_from_first_recorded_tick": "lower",
    "final_aggregate_equity": "higher",
    "maximum_aggregate_leverage": "lower",
    "total_agent_tick_cash_buffer_shortfall": "lower",
    "maximum_aggregate_unpaid_margin": "lower",
    "total_agent_tick_unpaid_margin": "lower",
    "maximum_aggregate_funding_shortfall": "lower",
    "total_agent_tick_funding_shortfall": "lower",
    "margin_payment_rate": "higher",
    "final_cumulative_direct_bilateral_default_loss": "lower",
    "total_realised_bilateral_default_loss": "lower",
    "final_remaining_stabilising_capacity": "higher",
    # funding withdrawal, exposure levels and event timing are descriptive.
    "maximum_bilateral_funding_withdrawal": "descriptive",
    "final_bilateral_exposure": "descriptive",
    "days_from_empirical_stress_to_forced_sales": "descriptive",
    "days_from_empirical_stress_to_defaults": "descriptive",
}


def read_csv_resilient(input_path: str | Path) -> pd.DataFrame:
    input_path = Path(input_path)
    gc.collect()
    try:
        return pd.read_csv(input_path, engine="pyarrow")
    except Exception:
        gc.collect()
        return pd.read_csv(input_path, engine="python")


def write_csv_chunked(
    df: pd.DataFrame,
    output_path: str | Path,
    chunksize: int = 500,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, chunksize=chunksize)


def load_experiment_results(
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the revised runner's index, raw metrics and paired comparisons."""

    input_root = Path(input_root).expanduser()
    paths = {
        "index": input_root / EXPERIMENT_INDEX_FILE.name,
        "raw": input_root / EXPERIMENT_RAW_METRICS_FILE.name,
        "comparison": input_root / EXPERIMENT_COMPARISON_FILE.name,
        "matrix": input_root / EXPERIMENT_METRIC_MATRIX_FILE.name,
    }
    missing = [str(path) for name, path in paths.items() if name != "matrix" and not path.exists()]
    if missing:
        raise FileNotFoundError(
            "The revised experiment reporting inputs are incomplete:\n- " + "\n- ".join(missing)
        )

    experiment_index = read_csv_resilient(paths["index"])
    raw_metrics = read_csv_resilient(paths["raw"])
    comparison = read_csv_resilient(paths["comparison"])
    matrix = read_csv_resilient(paths["matrix"]) if paths["matrix"].exists() else pd.DataFrame()

    print(f"Loaded experiment index: {paths['index']}")
    print(f"Loaded raw experiment metrics: {paths['raw']}")
    print(f"Loaded paired experiment comparison: {paths['comparison']}")
    return experiment_index, raw_metrics, comparison, matrix


def select_experiment_batch(
    experiment_index: pd.DataFrame,
    batch_id: str | None = None,
    baseline_name: str = "baseline",
) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    """Select one batch, retain completed runs and validate paired baselines."""

    required = {"batch_id", "run_id", "scenario_name", "status", "random_seed", "replicate_id"}
    missing = sorted(required.difference(experiment_index.columns))
    if missing:
        raise ValueError(f"Experiment index is missing revised-runner columns: {missing}")

    local = experiment_index.copy()
    if batch_id is None:
        completed = local[local["status"].astype(str).eq("completed")].copy()
        if completed.empty:
            raise ValueError("No completed experiment batch is available.")
        time_col = "completed_at" if "completed_at" in completed.columns else "started_at"
        if time_col in completed.columns:
            completed["_selection_time"] = pd.to_datetime(completed[time_col], errors="coerce", utc=True)
            batch_times = completed.groupby("batch_id")["_selection_time"].max()
            batch_id = str(batch_times.sort_values().index[-1])
        else:
            batch_id = str(completed["batch_id"].iloc[-1])

    selected = local[local["batch_id"].astype(str).eq(str(batch_id))].copy()
    if selected.empty:
        raise ValueError(f"Experiment batch not found: {batch_id}")
    completed = selected[selected["status"].astype(str).eq("completed")].copy()
    if completed.empty:
        raise ValueError(f"Experiment batch {batch_id} has no completed runs.")

    baseline = completed[completed["scenario_name"].astype(str).eq(baseline_name)]
    if baseline.empty:
        raise ValueError(f"Batch {batch_id} has no completed baseline runs.")
    pair_keys = ["random_seed", "replicate_id"]
    if baseline.duplicated(pair_keys).any():
        raise ValueError("Baseline contains duplicate seed/replicate pairs.")

    return str(batch_id), selected, completed


def filter_results_to_completed_runs(
    df: pd.DataFrame,
    completed_index: pd.DataFrame,
    batch_id: str,
) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    if "run_id" not in df.columns:
        raise ValueError("Experiment metric data is missing run_id.")
    completed_ids = set(completed_index["run_id"].astype(str))
    local = df[df["run_id"].astype(str).isin(completed_ids)].copy()
    local["batch_id"] = batch_id
    return local


def metric_direction(metric: str, supplied) -> str:
    supplied = str(supplied) if pd.notna(supplied) else ""
    if supplied in {"lower", "higher", "descriptive"}:
        return supplied
    return FALLBACK_METRIC_DIRECTIONS.get(str(metric), "descriptive")


def paired_confidence_interval(mean: float, std: float, count: int) -> tuple[float, float]:
    if count < 2 or pd.isna(mean) or pd.isna(std):
        return np.nan, np.nan
    half_width = 1.96 * float(std) / np.sqrt(count)
    return float(mean - half_width), float(mean + half_width)


def classify_scenario_effect(row: pd.Series, baseline_name: str = "baseline") -> str:
    if str(row.get("scenario_name")) == baseline_name:
        return "baseline reference"
    if str(row.get("preferred_direction")) == "descriptive":
        return "descriptive metric; no welfare direction assigned"
    if not bool(row.get("complete_pairing", False)):
        return "insufficient comparison; paired runs are incomplete"
    if int(row.get("paired_observations", 0)) < 2:
        return "insufficient comparison; fewer than two paired runs"
    low = pd.to_numeric(row.get("ci95_low_improvement"), errors="coerce")
    high = pd.to_numeric(row.get("ci95_high_improvement"), errors="coerce")
    if pd.isna(low) or pd.isna(high):
        return "inconclusive; uncertainty interval unavailable"
    if low > 0:
        return "evidence of improvement relative to baseline"
    if high < 0:
        return "evidence of deterioration relative to baseline"
    return "inconclusive; paired interval includes zero"


def prepare_key_metric_table(
    comparison: pd.DataFrame,
    completed_index: pd.DataFrame,
    batch_id: str,
    baseline_name: str = "baseline",
) -> pd.DataFrame:
    """Aggregate paired run-level results into scenario distributions."""

    required = {
        "run_id", "scenario_name", "scenario_type", "metric", "value",
        "random_seed", "replicate_id",
    }
    missing = sorted(required.difference(comparison.columns))
    if missing:
        raise ValueError(f"Experiment comparison is missing required columns: {missing}")

    local = filter_results_to_completed_runs(comparison, completed_index, batch_id)
    local = local[local["metric"].astype(str).isin(KEY_METRICS)].copy()
    if "metric_status" in local.columns:
        local = local[local["metric_status"].astype(str).eq("available")].copy()
    local["value_numeric"] = pd.to_numeric(local["value"], errors="coerce")
    local = local[local["value_numeric"].notna()].copy()
    if local.empty:
        raise ValueError("No revised key metrics are available for the selected batch.")

    pair_keys = ["metric", "random_seed", "replicate_id"]
    baseline = local[local["scenario_name"].astype(str).eq(baseline_name)][
        pair_keys + ["value_numeric"]
    ].copy()
    if baseline.empty or baseline.duplicated(pair_keys).any():
        raise ValueError("Baseline key metrics are missing or duplicated by seed/replicate.")
    baseline = baseline.rename(columns={"value_numeric": "paired_baseline_value"})
    local = local.drop(columns=["baseline_value"], errors="ignore").merge(
        baseline, on=pair_keys, how="left", validate="many_to_one"
    )
    local["delta_vs_baseline"] = local["value_numeric"] - local["paired_baseline_value"]
    local["preferred_direction"] = [
        metric_direction(metric, supplied)
        for metric, supplied in zip(
            local["metric"],
            local.get("preferred_direction", pd.Series("", index=local.index)),
        )
    ]
    local["improvement_vs_baseline"] = np.select(
        [local["preferred_direction"].eq("lower"), local["preferred_direction"].eq("higher")],
        [-local["delta_vs_baseline"], local["delta_vs_baseline"]],
        default=np.nan,
    )
    local["normalised_improvement_vs_baseline"] = np.where(
        local["paired_baseline_value"].abs().gt(0),
        local["improvement_vs_baseline"] / local["paired_baseline_value"].abs(),
        np.nan,
    )

    expected_by_metric = baseline.groupby("metric")["paired_baseline_value"].count().to_dict()
    rows = []
    group_cols = ["scenario_name", "scenario_type", "metric"]
    for keys, group in local.groupby(group_cols, dropna=False):
        scenario_name, scenario_type, metric = keys
        values = group["value_numeric"].dropna()
        improvements = group["improvement_vs_baseline"].dropna()
        normalised = group["normalised_improvement_vs_baseline"].dropna()
        value_mean = values.mean()
        value_std = values.std(ddof=1)
        value_ci_low, value_ci_high = paired_confidence_interval(value_mean, value_std, len(values))
        improvement_mean = improvements.mean()
        improvement_std = improvements.std(ddof=1)
        improvement_ci_low, improvement_ci_high = paired_confidence_interval(
            improvement_mean, improvement_std, len(improvements)
        )
        expected = int(expected_by_metric.get(metric, 0))
        paired_count = int(group["paired_baseline_value"].notna().sum())
        supplied_direction = group["preferred_direction"].iloc[0]
        rows.append({
            "batch_id": batch_id,
            "scenario_name": scenario_name,
            "scenario_type": scenario_type,
            "metric": metric,
            "category": group["category"].iloc[0] if "category" in group.columns else np.nan,
            "source": group["source"].iloc[0] if "source" in group.columns else np.nan,
            "preferred_direction": supplied_direction,
            "mean_value": value_mean,
            "median_value": values.median(),
            "std_value": value_std,
            "q05_value": values.quantile(0.05),
            "q95_value": values.quantile(0.95),
            "ci95_low_value": value_ci_low,
            "ci95_high_value": value_ci_high,
            "value_observations": len(values),
            "mean_baseline_value": group["paired_baseline_value"].mean(),
            "mean_delta_vs_baseline": group["delta_vs_baseline"].mean(),
            "mean_improvement_vs_baseline": improvement_mean,
            "median_improvement_vs_baseline": improvements.median(),
            "std_improvement_vs_baseline": improvement_std,
            "q05_improvement_vs_baseline": improvements.quantile(0.05),
            "q95_improvement_vs_baseline": improvements.quantile(0.95),
            "ci95_low_improvement": improvement_ci_low,
            "ci95_high_improvement": improvement_ci_high,
            "mean_normalised_improvement_vs_baseline": normalised.mean(),
            "paired_observations": paired_count,
            "expected_paired_observations": expected,
            "complete_pairing": bool(expected > 0 and paired_count == expected),
            "description": group["description"].iloc[0] if "description" in group.columns else np.nan,
        })

    output = pd.DataFrame(rows)
    output["interpretation"] = output.apply(
        classify_scenario_effect, axis=1, baseline_name=baseline_name
    )
    return output.sort_values(["metric", "scenario_name"]).reset_index(drop=True)


def build_scenario_rankings(
    key_metrics: pd.DataFrame,
    minimum_metric_coverage: float = 0.80,
) -> pd.DataFrame:
    """Rank scenario-level mean severity with coverage and pairing safeguards."""

    if key_metrics.empty:
        return pd.DataFrame()
    if not 0.0 < minimum_metric_coverage <= 1.0:
        raise ValueError("minimum_metric_coverage must be in (0, 1].")

    directional = key_metrics[
        key_metrics["preferred_direction"].isin(["lower", "higher"])
        & key_metrics["mean_value"].notna()
    ].copy()
    scoring_rows = []
    discriminating_metrics = []
    for metric, group in directional.groupby("metric"):
        values = pd.to_numeric(group["mean_value"], errors="coerce")
        if values.notna().sum() < 2 or np.isclose(values.max(), values.min()):
            continue
        discriminating_metrics.append(metric)
        direction = str(group["preferred_direction"].iloc[0])
        severity = values if direction == "lower" else -values
        normalised = (severity - severity.min()) / (severity.max() - severity.min())
        for index, row in group.iterrows():
            scoring_rows.append({
                "scenario_name": row["scenario_name"],
                "scenario_type": row["scenario_type"],
                "metric": metric,
                "normalised_severity": normalised.loc[index],
                "complete_pairing": bool(row["complete_pairing"]),
            })

    scenario_base = key_metrics[["scenario_name", "scenario_type"]].drop_duplicates()
    expected = len(discriminating_metrics)
    scores = pd.DataFrame(scoring_rows)
    rows = []
    for _, scenario in scenario_base.iterrows():
        name = scenario["scenario_name"]
        scenario_scores = scores[scores["scenario_name"].eq(name)] if not scores.empty else pd.DataFrame()
        available = int(scenario_scores["metric"].nunique()) if not scenario_scores.empty else 0
        complete = int(scenario_scores.loc[scenario_scores["complete_pairing"], "metric"].nunique()) if not scenario_scores.empty else 0
        coverage = available / expected if expected else 0.0
        pairing_share = complete / expected if expected else 0.0
        eligible = bool(expected > 0 and coverage >= minimum_metric_coverage and pairing_share >= minimum_metric_coverage)
        rows.append({
            "scenario_name": name,
            "scenario_type": scenario["scenario_type"],
            "mean_normalised_severity": scenario_scores["normalised_severity"].mean() if available else np.nan,
            "max_normalised_severity": scenario_scores["normalised_severity"].max() if available else np.nan,
            "metrics_available": available,
            "metrics_expected": expected,
            "metric_coverage": coverage,
            "complete_pairing_share": pairing_share,
            "ranking_eligible": eligible,
        })

    ranking = pd.DataFrame(rows)
    eligible = ranking[ranking["ranking_eligible"] & ranking["mean_normalised_severity"].notna()].copy()
    eligible["severity_rank"] = eligible["mean_normalised_severity"].rank(
        method="dense", ascending=True
    ).astype("Int64")
    ranking = ranking.merge(
        eligible[["scenario_name", "severity_rank"]], on="scenario_name", how="left"
    )
    is_best = ranking["severity_rank"].eq(1).fillna(False)
    ranking["ranking_interpretation"] = np.where(
        ~ranking["ranking_eligible"],
        "not ranked; insufficient metric coverage or pairing",
        np.where(
            is_best,
            "lowest simulated severity among eligible scenarios",
            "higher simulated severity than the best eligible scenario",
        ),
    )
    return ranking.sort_values(
        ["ranking_eligible", "severity_rank", "scenario_name"],
        ascending=[False, True, True],
        na_position="last",
    )


def build_interpretation_table(
    key_metrics: pd.DataFrame,
    rankings: pd.DataFrame,
    baseline_name: str = "baseline",
) -> pd.DataFrame:
    if key_metrics.empty:
        return pd.DataFrame()

    local = key_metrics[key_metrics["metric"].isin(HEADLINE_METRICS)].copy()
    rows = []
    for scenario_name, group in local.groupby("scenario_name"):
        if scenario_name == baseline_name:
            continue
        interpretations = group["interpretation"].astype(str)
        improved = int(interpretations.str.startswith("evidence of improvement").sum())
        worsened = int(interpretations.str.startswith("evidence of deterioration").sum())
        inconclusive = int(interpretations.str.startswith("inconclusive").sum())
        incomplete = int(interpretations.str.startswith("insufficient comparison").sum())
        descriptive = int(interpretations.str.startswith("descriptive metric").sum())
        rank_row = rankings[rankings["scenario_name"].eq(scenario_name)]
        eligible = bool(rank_row["ranking_eligible"].iloc[0]) if not rank_row.empty else False
        if not eligible:
            headline = "insufficient coverage for an overall scenario conclusion"
        elif improved > worsened and improved > 0:
            headline = "evidence favours lower simulated stress relative to baseline"
        elif worsened > improved and worsened > 0:
            headline = "evidence favours higher simulated stress relative to baseline"
        else:
            headline = "paired evidence is mixed or inconclusive"
        rows.append({
            "scenario_name": scenario_name,
            "scenario_type": group["scenario_type"].iloc[0],
            "headline_interpretation": headline,
            "metrics_with_improvement_evidence": improved,
            "metrics_with_deterioration_evidence": worsened,
            "inconclusive_metrics": inconclusive,
            "incompletely_paired_metrics": incomplete,
            "descriptive_metrics": descriptive,
            "severity_rank": rank_row["severity_rank"].iloc[0] if not rank_row.empty else pd.NA,
            "metric_coverage": rank_row["metric_coverage"].iloc[0] if not rank_row.empty else np.nan,
            "complete_pairing_share": rank_row["complete_pairing_share"].iloc[0] if not rank_row.empty else np.nan,
        })
    return pd.DataFrame(rows).sort_values(["severity_rank", "scenario_name"], na_position="last")


def sqlite_safe_frame(df: pd.DataFrame) -> pd.DataFrame:
    def safe(value):
        if isinstance(value, (pd.Timestamp, datetime)):
            return value.isoformat()
        if isinstance(value, np.generic):
            return value.item()
        return value
    return df.map(safe)


def save_experiment_summary_database(
    database_path: str | Path,
    batch_id: str,
    experiment_index: pd.DataFrame,
    raw_metrics: pd.DataFrame,
    comparison: pd.DataFrame,
    key_metrics: pd.DataFrame,
    rankings: pd.DataFrame,
    interpretation_table: pd.DataFrame,
) -> None:
    """Upsert one batch while preserving all earlier experiment batches."""

    database_path = Path(database_path)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = pd.DataFrame([
        {"batch_id": batch_id, "field": "created_utc", "value": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        {"batch_id": batch_id, "field": "purpose", "value": "Paired stochastic ABM experiment comparison."},
    ])

    tables = {
        "ExperimentMetadata": metadata,
        "ExperimentIndex": experiment_index,
        "RawRunMetrics": raw_metrics,
        "PairedComparison": comparison,
        "ScenarioMetricAggregates": key_metrics,
        "ScenarioRankings": rankings,
        "InterpretationTable": interpretation_table,
    }

    def sqlite_type(series: pd.Series) -> str:
        if pd.api.types.is_bool_dtype(series) or pd.api.types.is_integer_dtype(series):
            return "INTEGER"
        if pd.api.types.is_numeric_dtype(series):
            return "REAL"
        return "TEXT"

    def upsert(conn: sqlite3.Connection, table: str, frame: pd.DataFrame) -> None:
        frame = frame.copy()
        if "batch_id" not in frame.columns:
            frame.insert(0, "batch_id", batch_id)
        frame = sqlite_safe_frame(frame)
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone() is not None
        if not exists:
            frame.to_sql(table, conn, if_exists="fail", index=False)
            return
        existing = {row[1] for row in conn.execute(f'SELECT * FROM pragma_table_info("{table}")')}
        for column in frame.columns:
            if column not in existing:
                escaped = column.replace('"', '""')
                conn.execute(f'ALTER TABLE "{table}" ADD COLUMN "{escaped}" {sqlite_type(frame[column])}')
        conn.execute(f'DELETE FROM "{table}" WHERE batch_id = ?', (batch_id,))
        frame.to_sql(table, conn, if_exists="append", index=False)

    with sqlite3.connect(database_path) as conn:
        conn.execute("BEGIN")
        for table, frame in tables.items():
            upsert(conn, table, frame)
        conn.commit()
    print(f"Saved batch-preserving experiment database: {database_path}")


def plot_metric_bar(
    key_metrics: pd.DataFrame,
    metric: str,
    title: str,
    ylabel: str,
    output_path: str | Path,
) -> None:
    subset = key_metrics[key_metrics["metric"].eq(metric)].copy()
    subset = subset[subset["mean_value"].notna()].sort_values("mean_value")
    if subset.empty:
        print(f"Metric not available for plot: {metric}")
        return
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lower = (subset["mean_value"] - subset["ci95_low_value"]).clip(lower=0).fillna(0)
    upper = (subset["ci95_high_value"] - subset["mean_value"]).clip(lower=0).fillna(0)
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(
        subset["scenario_name"], subset["mean_value"],
        yerr=np.vstack([lower, upper]), capsize=4,
    )
    ax.tick_params(axis="x", rotation=35)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Generated PNG: {output_path.resolve()}")


def plot_liquidity_comparison(
    key_metrics: pd.DataFrame,
    output_path: str | Path,
) -> None:
    metrics = [
        ("maximum_market_depth_deterioration", "Market-depth deterioration", "Ratio"),
        ("total_agent_tick_cash_buffer_shortfall", "Cash-buffer shortfall", "Value"),
        ("maximum_aggregate_unpaid_margin", "Unpaid margin", "Value"),
        ("maximum_aggregate_funding_shortfall", "Funding shortfall", "Value"),
        ("margin_payment_rate", "Margin-payment rate", "Rate"),
    ]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(15, 14))
    plotted = False
    for ax, (metric, title, ylabel) in zip(axes.flat, metrics):
        subset = key_metrics[key_metrics["metric"].eq(metric)].copy()
        subset = subset[subset["mean_value"].notna()]
        if subset.empty:
            ax.set_axis_off()
            continue
        plotted = True
        lower = (subset["mean_value"] - subset["ci95_low_value"]).clip(lower=0).fillna(0)
        upper = (subset["ci95_high_value"] - subset["mean_value"]).clip(lower=0).fillna(0)
        ax.bar(subset["scenario_name"], subset["mean_value"], yerr=np.vstack([lower, upper]), capsize=3)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=0.2)
    axes.flat[-1].set_axis_off()
    if not plotted:
        plt.close(fig)
        print("No liquidity metrics available.")
        return
    fig.suptitle("ABM Scenario Comparison: Liquidity and Funding Outcomes")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Generated PNG: {output_path.resolve()}")


def plot_metric_heatmap(
    key_metrics: pd.DataFrame,
    rankings: pd.DataFrame,
    baseline_name: str,
    output_path: str | Path,
) -> None:
    local = key_metrics[
        key_metrics["preferred_direction"].isin(["lower", "higher"])
        & key_metrics["scenario_name"].ne(baseline_name)
    ].copy()
    local.loc[~local["complete_pairing"].astype(bool), "mean_normalised_improvement_vs_baseline"] = np.nan
    heatmap = local.pivot_table(
        index="scenario_name",
        columns="metric",
        values="mean_normalised_improvement_vs_baseline",
        aggfunc="first",
    )
    if heatmap.empty:
        print("No directional scenario effects are available for the heatmap.")
        return
    if not rankings.empty:
        order = rankings["scenario_name"].tolist()
        heatmap = heatmap.reindex([name for name in order if name in heatmap.index])

    values = heatmap.to_numpy(dtype=float)
    masked = np.ma.masked_invalid(values)
    finite = np.abs(values[np.isfinite(values)])
    limit = max(float(finite.max()) if finite.size else 0.0, 0.01)
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad(color="#d9d9d9")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(15, 8))
    image = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=-limit, vmax=limit)
    ax.set_xticks(np.arange(len(heatmap.columns)))
    ax.set_yticks(np.arange(len(heatmap.index)))
    ax.set_xticklabels(heatmap.columns, rotation=35, ha="right")
    ax.set_yticklabels(heatmap.index)
    ax.set_title("Mean Normalised Improvement Relative to Paired Baseline")
    fig.colorbar(image, ax=ax, label="Improvement (>0) / deterioration (<0)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Generated PNG: {output_path.resolve()}")


def plot_abm_experiment_results(
    input_root: str | Path = DEFAULT_OUTPUT_ROOT,
    batch_id: str | None = None,
    baseline_name: str = "baseline",
    minimum_metric_coverage: float = 0.80,
    report_root: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build one batch-specific paired stochastic experiment report."""

    input_root = Path(input_root).expanduser()
    experiment_index, raw_metrics, comparison, metric_matrix = load_experiment_results(input_root)
    batch_id, selected_index, completed_index = select_experiment_batch(
        experiment_index, batch_id=batch_id, baseline_name=baseline_name
    )
    raw_metrics = filter_results_to_completed_runs(raw_metrics, completed_index, batch_id)
    comparison = filter_results_to_completed_runs(comparison, completed_index, batch_id)

    key_metrics = prepare_key_metric_table(
        comparison=comparison,
        completed_index=completed_index,
        batch_id=batch_id,
        baseline_name=baseline_name,
    )
    rankings = build_scenario_rankings(
        key_metrics, minimum_metric_coverage=minimum_metric_coverage
    )
    interpretation_table = build_interpretation_table(
        key_metrics, rankings, baseline_name=baseline_name
    )

    if report_root is None:
        report_root = input_root / "experiment_reports" / batch_id
    else:
        report_root = Path(report_root).expanduser() / batch_id
    report_root = Path(report_root)
    report_root.mkdir(parents=True, exist_ok=True)
    figure_root = PROJECT_DIR / "02_figures" / "experiment_comparisons" / batch_id

    write_csv_chunked(key_metrics, report_root / SCENARIO_KEY_METRICS_FILE.name)
    write_csv_chunked(rankings, report_root / SCENARIO_RANKINGS_FILE.name)
    write_csv_chunked(interpretation_table, report_root / SCENARIO_INTERPRETATION_TABLE_FILE.name)

    save_experiment_summary_database(
        database_path=input_root / EXPERIMENT_SUMMARY_DATABASE_FILE.name,
        batch_id=batch_id,
        experiment_index=selected_index,
        raw_metrics=raw_metrics,
        comparison=comparison,
        key_metrics=key_metrics,
        rankings=rankings,
        interpretation_table=interpretation_table,
    )

    plot_metric_bar(
        key_metrics, "final_default_count",
        "ABM Scenario Comparison: Final Default Count", "Default count",
        figure_root / SCENARIO_DEFAULT_GRAPH_NAME,
    )
    plot_metric_bar(
        key_metrics, "total_submitted_forced_sale_value",
        "ABM Scenario Comparison: Submitted Forced-Sale Value", "Submitted value",
        figure_root / SCENARIO_FORCED_SALE_GRAPH_NAME,
    )
    plot_metric_bar(
        key_metrics, "aggregate_equity_loss_from_first_recorded_tick",
        "ABM Scenario Comparison: Aggregate Equity Loss", "Equity loss",
        figure_root / SCENARIO_LOSS_GRAPH_NAME,
    )
    plot_liquidity_comparison(
        key_metrics, figure_root / SCENARIO_LIQUIDITY_GRAPH_NAME
    )
    plot_metric_heatmap(
        key_metrics, rankings, baseline_name,
        figure_root / SCENARIO_HEATMAP_GRAPH_NAME,
    )

    failed_runs = int(selected_index["status"].astype(str).eq("failed").sum())
    print(f"Selected experiment batch: {batch_id}")
    print(f"Completed runs: {len(completed_index)}; failed runs: {failed_runs}")
    print(f"Saved batch report tables: {report_root}")
    print(f"Saved batch report figures: {figure_root}")
    return key_metrics, rankings, interpretation_table


if __name__ == "__main__":
    plot_abm_experiment_results(
        input_root=DEFAULT_OUTPUT_ROOT,
        batch_id=None,
        baseline_name="baseline",
        minimum_metric_coverage=0.80,
    )