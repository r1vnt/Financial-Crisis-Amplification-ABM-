from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ASSET_HISTORY_FILE = "47_abm_asset_state_history.csv"
RETURN_SUMMARY_FILE = "54_abm_return_component_summary.csv"
RECOVERY_METRICS_FILE = "54_abm_recovery_metrics.csv"
RETURN_COMPONENT_FIGURE = "34_abm_cumulative_return_components.png"
INVENTORY_FIGURE = "35_abm_market_inventory_and_capacity.png"
FUNDAMENTAL_COMPONENT_FIGURE = "36_abm_cumulative_fundamental_components.png"

RETURN_COMPONENTS = [
    "fundamental_return",
    "price_impact_return",
    "Shock_spillover_j_t",
    "background_return_innovation",
    "unclipped_total_return",
    "price_return",
]
SUMMARY_COMPONENTS = [
    "fundamental_return",
    "price_impact_return",
    "Shock_spillover_j_t",
    "background_return_innovation",
    "price_return",
]
INVENTORY_COMPONENTS = [
    "external_market_inventory_quantity",
    "stabilising_inventory_quantity",
    "remaining_stabilising_capacity_value",
    "stabilising_capacity_replenishment_value",
    "external_buy_filled_quantity",
    "external_sell_filled_quantity",
    "stabilising_buy_filled_quantity",
    "stabilising_sell_filled_quantity",
]
FUNDAMENTAL_COMPONENTS = [
    "crisis_entry_return",
    "stressed_daily_return",
    "mean_reversion_return",
    "recovery_return",
    "fundamental_return",
]


def _load_asset_history(input_root: str | Path) -> pd.DataFrame:
    path = Path(input_root).expanduser() / ASSET_HISTORY_FILE
    history = pd.read_csv(path)
    required = {"Dates", "asset_id", "price", *RETURN_COMPONENTS}
    missing = sorted(required.difference(history.columns))
    if missing:
        raise ValueError(f"Asset history is missing recovery diagnostics: {missing}")
    history["Dates"] = pd.to_datetime(history["Dates"], errors="raise")
    for column in set(
        RETURN_COMPONENTS + INVENTORY_COMPONENTS + FUNDAMENTAL_COMPONENTS
    ).intersection(history.columns):
        history[column] = pd.to_numeric(history[column], errors="coerce").fillna(0.0)
    return history.sort_values(["asset_id", "Dates"])


def build_return_summary(asset_history: pd.DataFrame) -> pd.DataFrame:
    """Return the requested per-asset mean, sum, minimum and maximum table."""

    return asset_history.groupby("asset_id")[SUMMARY_COMPONENTS].agg(
        ["mean", "sum", "min", "max"]
    )


def build_recovery_metrics(asset_history: pd.DataFrame) -> pd.DataFrame:
    """Summarise drawdown, trough timing, recovery and holdings restoration."""

    rows: list[dict] = []
    for asset_id, asset_rows in asset_history.groupby("asset_id", sort=True):
        asset_rows = asset_rows.sort_values("Dates")
        price = asset_rows["price"].astype(float)
        initial_price = float(asset_rows.iloc[0].get("initial_price", price.iloc[0]))
        trough_position = int(price.to_numpy().argmin())
        trough_row = asset_rows.iloc[trough_position]
        trough_price = float(trough_row["price"])
        fundamental_at_trough = float(
            trough_row.get("fundamental_price", initial_price)
        )
        halfway_price = trough_price + 0.5 * max(
            fundamental_at_trough - trough_price, 0.0
        )
        post_trough = asset_rows.iloc[trough_position:]
        recovered = post_trough.loc[post_trough["price"].ge(halfway_price)]
        half_life_days = (
            int((recovered.iloc[0]["Dates"] - trough_row["Dates"]).days)
            if not recovered.empty and halfway_price > trough_price
            else pd.NA
        )
        initial_holdings = float(asset_rows.iloc[0].get("total_agent_holdings", float("nan")))
        final_holdings = float(asset_rows.iloc[-1].get("total_agent_holdings", float("nan")))
        rows.append({
            "asset_id": asset_id,
            "initial_price": initial_price,
            "trough_price": trough_price,
            "trough_date": trough_row["Dates"],
            "maximum_drawdown": trough_price / max(initial_price, 1e-12) - 1.0,
            "final_price": float(price.iloc[-1]),
            "fundamental_price_at_trough": fundamental_at_trough,
            "final_fundamental_price": float(
                asset_rows.iloc[-1].get("fundamental_price", float("nan"))
            ),
            "recovery_half_life_days": half_life_days,
            "initial_agent_holdings": initial_holdings,
            "final_agent_holdings": final_holdings,
            "holdings_recovery_ratio": final_holdings / max(initial_holdings, 1e-12),
            "crisis_entry_count": float(
                asset_rows.get("shock_entry_indicator", pd.Series(0.0, index=asset_rows.index)).sum()
            ),
        })
    return pd.DataFrame(rows)


def plot_cumulative_return_components(
    asset_history: pd.DataFrame,
    output_path: str | Path,
) -> None:
    asset_ids = list(asset_history["asset_id"].drop_duplicates())
    figure, axes = plt.subplots(3, 2, figsize=(17, 13), sharex=False)
    for axis, asset_id in zip(axes.flat, asset_ids):
        rows = asset_history.loc[asset_history["asset_id"].eq(asset_id)]
        cumulative = rows[RETURN_COMPONENTS].cumsum()
        for component in RETURN_COMPONENTS:
            axis.plot(rows["Dates"], cumulative[component], label=component, linewidth=1.2)
        axis.axhline(0.0, color="black", linewidth=0.7)
        axis.set_title(asset_id.replace("_", " "))
        axis.set_ylabel("Cumulative arithmetic return")
        axis.grid(alpha=0.25)
    for axis in axes.flat[len(asset_ids):]:
        axis.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    figure.suptitle("ABM cumulative asset-return components", fontsize=15)
    figure.tight_layout(rect=(0.0, 0.06, 1.0, 0.97))
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_market_inventories(asset_history: pd.DataFrame, output_path: str | Path) -> bool:
    available = [column for column in INVENTORY_COMPONENTS if column in asset_history.columns]
    if not available:
        return False
    asset_ids = list(asset_history["asset_id"].drop_duplicates())
    figure, axes = plt.subplots(3, 2, figsize=(17, 13), sharex=False)
    for axis, asset_id in zip(axes.flat, asset_ids):
        rows = asset_history.loc[asset_history["asset_id"].eq(asset_id)]
        for component in available:
            axis.plot(rows["Dates"], rows[component], label=component, linewidth=1.1)
        axis.set_title(asset_id.replace("_", " "))
        axis.grid(alpha=0.25)
    for axis in axes.flat[len(asset_ids):]:
        axis.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    figure.suptitle("ABM external and stabilising market inventories", fontsize=15)
    figure.tight_layout(rect=(0.0, 0.06, 1.0, 0.97))
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return True


def plot_fundamental_components(asset_history: pd.DataFrame, output_path: str | Path) -> bool:
    if not set(FUNDAMENTAL_COMPONENTS).issubset(asset_history.columns):
        return False
    asset_ids = list(asset_history["asset_id"].drop_duplicates())
    figure, axes = plt.subplots(3, 2, figsize=(17, 13), sharex=False)
    for axis, asset_id in zip(axes.flat, asset_ids):
        rows = asset_history.loc[asset_history["asset_id"].eq(asset_id)]
        cumulative = rows[FUNDAMENTAL_COMPONENTS].cumsum()
        for component in FUNDAMENTAL_COMPONENTS:
            axis.plot(rows["Dates"], cumulative[component], label=component, linewidth=1.2)
        axis.axhline(0.0, color="black", linewidth=0.7)
        axis.set_title(asset_id.replace("_", " "))
        axis.grid(alpha=0.25)
    for axis in axes.flat[len(asset_ids):]:
        axis.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    figure.suptitle("ABM cumulative fundamental-return components", fontsize=15)
    figure.tight_layout(rect=(0.0, 0.06, 1.0, 0.97))
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return True


def analyse_recovery(
    input_root: str | Path,
    diagnostics_root: str | Path | None = None,
    figure_root: str | Path | None = None,
) -> pd.DataFrame:
    input_root = Path(input_root).expanduser()
    diagnostics_root = (
        Path(diagnostics_root).expanduser()
        if diagnostics_root is not None
        else input_root / "recovery_diagnostics"
    )
    diagnostics_root.mkdir(parents=True, exist_ok=True)
    figure_root = (
        Path(figure_root).expanduser()
        if figure_root is not None
        else Path(__file__).resolve().parents[1] / "02_figures" / "recovery_diagnostics"
        / input_root.name
    )
    figure_root.mkdir(parents=True, exist_ok=True)
    asset_history = _load_asset_history(input_root)
    summary = build_return_summary(asset_history)
    flattened = summary.copy()
    flattened.columns = [f"{component}_{statistic}" for component, statistic in summary.columns]
    flattened.reset_index().to_csv(diagnostics_root / RETURN_SUMMARY_FILE, index=False)
    build_recovery_metrics(asset_history).to_csv(
        diagnostics_root / RECOVERY_METRICS_FILE, index=False
    )
    plot_cumulative_return_components(asset_history, figure_root / RETURN_COMPONENT_FIGURE)
    plot_market_inventories(asset_history, figure_root / INVENTORY_FIGURE)
    plot_fundamental_components(
        asset_history, figure_root / FUNDAMENTAL_COMPONENT_FIGURE
    )
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description="Create ABM recovery return and inventory diagnostics.")
    parser.add_argument("input_root", type=Path)
    parser.add_argument("--diagnostics-root", type=Path, default=None)
    parser.add_argument("--figure-root", type=Path, default=None)
    args = parser.parse_args()
    print(analyse_recovery(args.input_root, args.diagnostics_root, args.figure_root))
