from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from importlib import import_module
from pathlib import Path
import os
import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


INPUT_FILES = [
    "40_abm_master_state_panel.csv",
    "42_initial_agent_balance_sheets.csv",
    "44_initial_asset_market_state.csv",
    "40_abm_connectedness_matrix_lookup.csv",
    "40_abm_agent_class_constraint_lookup.csv",
    "40_abm_asset_class_constraint_lookup.csv",
    "40_abm_counterparty_constraint_lookup.csv",
    "45_agent_bilateral_exposure_network.csv",
    "45_agent_bilateral_exposure_validation.csv",
]


def _prepare_seed_root(source_root: Path, seed_root: Path) -> None:
    seed_root.mkdir(parents=True, exist_ok=True)
    for filename in INPUT_FILES:
        source = source_root / filename
        destination = seed_root / filename
        if destination.exists():
            continue
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)


def _run_seed(
    source_root: str,
    experiment_root: str,
    seed: int,
    start_date: str,
    end_date: str,
) -> str:
    source = Path(source_root)
    seed_root = Path(experiment_root) / f"seed_{seed}"
    _prepare_seed_root(source, seed_root)
    simulation_outputs = [
        seed_root / "47_abm_asset_state_history.csv",
        seed_root / "48_abm_system_state_history.csv",
        seed_root / "50_abm_simulation_summary.csv",
    ]
    if not all(path.exists() for path in simulation_outputs):
        abm = import_module("07_ABM.05_build_balance_sheet")
        with open(os.devnull, "w", encoding="utf-8") as sink, redirect_stdout(sink):
            with redirect_stderr(sink):
                abm.build_balance_sheet_abm(
                    input_root=seed_root,
                    start_date=start_date,
                    end_date=end_date,
                    scenario_name=f"recovery_stochastic_seed_{seed}",
                    scenario_type="stochastic_recovery_validation",
                    random_seed=seed,
                    stochastic_return_scale=1.0,
                    stochastic_depth_scale=1.0,
                    record_agent_frequency=21,
                )
    analysis = import_module("07_ABM.09_analyse_recovery")
    metrics_output = seed_root / "recovery_diagnostics" / "54_abm_recovery_metrics.csv"
    if not metrics_output.exists():
        analysis.analyse_recovery(seed_root)
    return str(seed_root)


def _summarise_seed(seed_root: Path, seed: int) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    metrics = pd.read_csv(seed_root / "recovery_diagnostics" / "54_abm_recovery_metrics.csv")
    metrics.insert(0, "seed", seed)
    asset_columns = [
        "Dates", "asset_id", "price", "total_agent_holdings", "initial_agent_holdings",
        "remaining_stabilising_capacity_value", "initial_stabilising_capacity_value",
        "stabilising_capacity_replenishment_value", "stabilising_inventory_quantity",
        "aggregate_forced_sales", "Depth_j_t", "base_market_depth",
    ]
    available = pd.read_csv(seed_root / "47_abm_asset_state_history.csv", nrows=0).columns
    asset_columns = [column for column in asset_columns if column in available]
    assets = pd.read_csv(seed_root / "47_abm_asset_state_history.csv", usecols=asset_columns)
    assets["Dates"] = pd.to_datetime(assets["Dates"])
    assets["seed"] = seed
    system = pd.read_csv(seed_root / "48_abm_system_state_history.csv")
    system_metrics = {
        "seed": seed,
        "maximum_defaults": float(pd.to_numeric(system["default_count"], errors="coerce").max()),
        "total_new_defaults": float(pd.to_numeric(system["new_defaults"], errors="coerce").sum()),
        "forced_sale_days": int(
            pd.to_numeric(system["aggregate_forced_sales"], errors="coerce").fillna(0.0).gt(1e-8).sum()
        ),
        "maximum_aggregate_forced_sales": float(
            pd.to_numeric(system["aggregate_forced_sales"], errors="coerce").max()
        ),
    }
    return metrics, system_metrics, assets


def _plot_price_bands(price_bands: pd.DataFrame, output_path: Path) -> None:
    asset_ids = list(price_bands["asset_id"].drop_duplicates())
    figure, axes = plt.subplots(3, 2, figsize=(17, 13))
    for axis, asset_id in zip(axes.flat, asset_ids):
        rows = price_bands.loc[price_bands["asset_id"].eq(asset_id)]
        dates = pd.to_datetime(rows["Dates"])
        axis.fill_between(
            dates, rows["price_p05"].to_numpy(), rows["price_p95"].to_numpy(),
            alpha=0.25, label="5th–95th percentile",
        )
        axis.plot(dates, rows["price_median"], linewidth=1.4, label="median")
        axis.set_title(asset_id.replace("_", " "))
        axis.grid(alpha=0.25)
    for axis in axes.flat[len(asset_ids):]:
        axis.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    figure.suptitle("Stochastic recovery price paths across seeds", fontsize=15)
    figure.tight_layout(rect=(0.0, 0.05, 1.0, 0.97))
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def validate_stochastic_recovery(
    source_root: str | Path,
    experiment_root: str | Path,
    seeds: list[int] | None = None,
    workers: int = 1,
    start_date: str = "2007-01-01",
    end_date: str = "2011-12-31",
) -> dict[str, Path]:
    source_root = Path(source_root).expanduser().resolve()
    experiment_root = Path(experiment_root).expanduser().resolve()
    experiment_root.mkdir(parents=True, exist_ok=True)
    seeds = seeds or list(range(1001, 1021))
    roots: dict[int, Path] = {}
    if workers <= 1:
        for seed in seeds:
            roots[seed] = Path(_run_seed(
                str(source_root), str(experiment_root), seed, start_date, end_date
            ))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    _run_seed, str(source_root), str(experiment_root), seed,
                    start_date, end_date,
                ): seed
                for seed in seeds
            }
            for future in as_completed(futures):
                seed = futures[future]
                roots[seed] = Path(future.result())

    recovery_frames, system_rows, asset_frames = [], [], []
    for seed in seeds:
        recovery, system, assets = _summarise_seed(roots[seed], seed)
        recovery_frames.append(recovery)
        system_rows.append(system)
        asset_frames.append(assets)
    recovery_metrics = pd.concat(recovery_frames, ignore_index=True)
    system_metrics = pd.DataFrame(system_rows)
    assets = pd.concat(asset_frames, ignore_index=True)
    price_bands = assets.groupby(["Dates", "asset_id"])["price"].agg(
        price_median="median",
        price_p05=lambda values: values.quantile(0.05),
        price_p95=lambda values: values.quantile(0.95),
    ).reset_index()

    recovery_path = experiment_root / "55_stochastic_recovery_metrics.csv"
    system_path = experiment_root / "55_stochastic_system_metrics.csv"
    bands_path = experiment_root / "55_stochastic_price_bands.csv"
    figure_path = experiment_root / "37_stochastic_recovery_price_bands.png"
    recovery_metrics.to_csv(recovery_path, index=False)
    system_metrics.to_csv(system_path, index=False)
    price_bands.to_csv(bands_path, index=False)
    _plot_price_bands(price_bands, figure_path)
    return {
        "recovery_metrics": recovery_path,
        "system_metrics": system_path,
        "price_bands": bands_path,
        "figure": figure_path,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description="Run and summarise stochastic ABM recovery seeds.")
    parser.add_argument("source_root", type=Path)
    parser.add_argument("experiment_root", type=Path)
    parser.add_argument("--seed-count", type=int, default=20)
    parser.add_argument("--first-seed", type=int, default=1001)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--start-date", default="2007-01-01")
    parser.add_argument("--end-date", default="2011-12-31")
    args = parser.parse_args()
    seed_values = list(range(args.first_seed, args.first_seed + args.seed_count))
    print(validate_stochastic_recovery(
        args.source_root,
        args.experiment_root,
        seeds=seed_values,
        workers=args.workers,
        start_date=args.start_date,
        end_date=args.end_date,
    ))
