from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "01_data" / "funding_stress_index_inputs"
TARGET_ROOT = DATA_ROOT / "empirical_calibration" / "targets"
FIGURE_ROOT = ROOT / "02_figures" / "empirical_calibration"
WINDOW_CONFIG = Path(__file__).with_name("empirical_calibration_windows.json")


BLOCK_COLOURS = {
    "asset_market": "#2f6fbb",
    "timing_recovery": "#2f9c5a",
    "balance_sheet_funding": "#c47a2c",
    "systemic_damage": "#9a4aa0",
}


def load_windows() -> dict:
    return json.loads(WINDOW_CONFIG.read_text(encoding="utf-8"))["windows"]


def save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def calibration_flowchart(output: Path) -> Path:
    labels = [
        "Freeze provisional\nCPU-derived baseline",
        "Fix empirical\nwindows",
        "Build targets\nand uncertainty",
        "Screen\nidentifiability",
        "Stagewise\nCMA-ES",
        "Fresh-seed\nre-evaluation",
        "Out-of-sample\nvalidation",
        "Ablations and\nnetwork extension",
    ]
    fig, ax = plt.subplots(figsize=(14, 3.2))
    ax.axis("off")
    xs = np.linspace(0.06, 0.94, len(labels))
    for i, (x, label) in enumerate(zip(xs, labels)):
        ax.text(x, 0.55, label, ha="center", va="center", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.35", fc="#f7f7f7", ec="#4a4a4a", lw=1.0))
        if i < len(labels) - 1:
            ax.annotate("", xy=(xs[i + 1] - 0.055, 0.55), xytext=(x + 0.055, 0.55),
                        arrowprops=dict(arrowstyle="->", color="#4a4a4a", lw=1.2))
    ax.set_title("Fixed-network empirical calibration workflow", fontsize=13, pad=18)
    return save(fig, output / "01_calibration_process_flowchart.png")


def empirical_target_overview(targets: pd.DataFrame, output: Path) -> Path:
    panels = [
        ("A. Asset-class maximum drawdowns", targets["target_name"].str.startswith("drawdown_") & targets["target_block"].eq("asset_market")),
        ("B. Volatility, flight-to-safety and correlation", targets["target_name"].isin([
            "peak_20d_realised_volatility_risky_basket",
            "safe_minus_risky_return_acute",
            "cross_asset_loss_correlation_increase",
        ])),
        ("C. Deleveraging and funding contraction", targets["target_block"].eq("balance_sheet_funding")),
        ("D. Timing, recovery and defaults", targets["target_block"].isin(["timing_recovery", "systemic_damage"])),
    ]
    fig, axes = plt.subplots(4, 1, figsize=(12, 13))
    for ax, (title, mask) in zip(axes, panels):
        rows = targets.loc[mask].copy()
        rows = rows.sort_values(["target_block", "target_name"])
        y = np.arange(len(rows))
        values = pd.to_numeric(rows["observed_value"], errors="coerce")
        lower = pd.to_numeric(rows["lower_bound"], errors="coerce")
        upper = pd.to_numeric(rows["upper_bound"], errors="coerce")
        colours = ["#4c78a8" if inc else "#a7a7a7" for inc in rows["included_in_loss"]]
        ax.hlines(y, lower, upper, color="#888888", lw=2)
        ax.scatter(values, y, c=colours, s=34, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels(rows["target_name"].str.replace("_", " "), fontsize=8)
        ax.axvline(0, color="#dddddd", lw=0.8)
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="x", alpha=0.22)
    fig.suptitle("Empirical target overview with uncertainty or tolerance bands", fontsize=14)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    return save(fig, output / "02_empirical_target_overview.png")


def cma_convergence(output: Path) -> Path | None:
    path = DATA_ROOT / "cuda_recovery_calibration" / "pilot" / "candidates.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    gen_loss = df.groupby(["generation", "candidate"], as_index=False)["loss"].mean()
    stats = gen_loss.groupby("generation")["loss"].agg(
        best="min",
        median="median",
        q25=lambda s: s.quantile(0.25),
        q75=lambda s: s.quantile(0.75),
    ).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
    axes[0].plot(stats["generation"], stats["best"], marker="o", label="best")
    axes[0].plot(stats["generation"], stats["median"], marker="o", label="population median")
    axes[0].fill_between(stats["generation"], stats["q25"], stats["q75"], alpha=0.25, label="IQR")
    axes[0].set_yscale("log")
    axes[0].set_title("A. Total loss")
    axes[0].set_xlabel("Generation")
    axes[0].set_ylabel("Loss, log scale")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.25)
    axes[1].plot(stats["generation"], stats["best"], marker="o", color="#2f6fbb")
    axes[1].set_title("B. Block loss not yet logged")
    axes[1].set_xlabel("Generation")
    axes[1].set_ylabel("Current provisional total loss")
    axes[1].grid(alpha=0.25)
    axes[1].text(0.03, 0.95, "Final empirical run should log block losses here.",
                 transform=axes[1].transAxes, va="top", fontsize=9)
    fig.suptitle("CMA-ES convergence: provisional CPU-derived target run", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return save(fig, output / "04_cma_es_convergence_provisional_cpu_derived.png")


def observed_vs_simulated(output: Path) -> list[Path]:
    path = DATA_ROOT / "cuda_recovery_calibration" / "validation_untouched_seeds.json"
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    names = [
        "crisis_drawdown", "time_to_trough", "recovery_half_life",
        "post_crisis_return", "depth_recovery", "forced_sale_duration",
        "holdings_recovery",
    ]
    target = np.asarray(payload["target_moments"], dtype=float)
    mean = np.asarray(payload["mean_moments"], dtype=float)
    std = np.maximum(np.asarray(payload["std_moments"], dtype=float), 1e-6)
    z = (mean - target) / std
    y = np.arange(len(names))
    paths = []
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.errorbar(target, y - 0.12, xerr=std, fmt="o", color="black", ecolor="#888888", label="target +/- 1 sd")
    ax.errorbar(mean, y + 0.12, xerr=1.645 * std, fmt="o", color="#2f6fbb", ecolor="#9ecae1", label="simulated mean +/- 90%")
    ax.set_yticks(y)
    ax.set_yticklabels([name.replace("_", " ") for name in names])
    ax.set_title("Observed versus simulated fit: provisional CPU-derived targets")
    ax.legend(frameon=False)
    ax.grid(axis="x", alpha=0.25)
    paths.append(save(fig, output / "05_observed_vs_simulated_fit_provisional.png"))

    fig, ax = plt.subplots(figsize=(9, 4.8))
    colours = ["#2f6fbb" if value >= 0 else "#c44e52" for value in z]
    ax.barh(y, z, color=colours)
    for x in (-2, -1, 0, 1, 2):
        ax.axvline(x, color="#777777" if x == 0 else "#dddddd", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([name.replace("_", " ") for name in names])
    ax.set_xlabel("Standardised error")
    ax.set_title("Standardised target errors: provisional CPU-derived targets")
    ax.grid(axis="x", alpha=0.2)
    paths.append(save(fig, output / "06_standardised_target_errors_provisional.png"))
    return paths


def crisis_trajectory(output: Path) -> Path | None:
    root = DATA_ROOT / "recovery_final_deterministic_v2_2007_2011"
    asset_path = root / "47_abm_asset_state_history.csv"
    system_path = root / "48_abm_system_state_history.csv"
    master_path = root / "40_abm_master_state_panel.csv"
    if not asset_path.exists() or not system_path.exists() or not master_path.exists():
        return None
    assets = pd.read_csv(asset_path, usecols=["Dates", "asset_id", "price"])
    system = pd.read_csv(system_path)
    master = pd.read_csv(master_path, usecols=["Dates", "FundSI_std", "hmm_regime"])
    for df in (assets, system, master):
        df["Dates"] = pd.to_datetime(df["Dates"])
    start_date = assets["Dates"].min()
    end_date = assets["Dates"].max()
    system = system.loc[system["Dates"].between(start_date, end_date)]
    master = master.loc[master["Dates"].between(start_date, end_date)]
    risky = assets.loc[assets["asset_id"].eq("broad_risky_asset")].set_index("Dates")["price"]
    safe = assets.loc[assets["asset_id"].eq("safe_asset")].set_index("Dates")["price"]
    system = system.set_index("Dates")
    master = master.set_index("Dates")
    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
    axes[0].plot(master.index, master["FundSI_std"], color="black", lw=1.1)
    axes[0].set_title("A. FundSI")
    axes[1].plot(risky.index, risky / risky.iloc[0] * 100, label="risky", color="#2f6fbb")
    axes[1].plot(safe.index, safe / safe.iloc[0] * 100, label="safe", color="#2f9c5a")
    axes[1].set_title("B. Asset-price indices")
    axes[1].legend(frameon=False)
    axes[2].plot(system.index, system["aggregate_leverage"], label="leverage", color="#c47a2c")
    axes[2].plot(system.index, system["aggregate_equity"] / system["aggregate_equity"].iloc[0] * 100, label="equity index", color="#2f6fbb")
    axes[2].plot(system.index, system["aggregate_bilateral_funding_withdrawal"], label="funding withdrawal", color="#9a4aa0")
    axes[2].set_title("C. Leverage, equity and short-term funding")
    axes[2].legend(frameon=False, ncol=3)
    axes[3].plot(system.index, system["aggregate_forced_sales"].cumsum(), label="cumulative forced sales", color="#c44e52")
    axes[3].plot(system.index, system["default_count"], label="defaults", color="black")
    axes[3].set_title("D. Forced sales and defaults")
    axes[3].legend(frameon=False)
    windows = load_windows()
    spans = [
        (windows["crisis_buildup"], "#f2b447", 0.16),
        (windows["acute_crisis"], "#d95f5f", 0.16),
        (windows["recovery"], "#6abf69", 0.13),
    ]
    for ax in axes:
        for window, colour, alpha in spans:
            ax.axvspan(pd.Timestamp(window["start"]), pd.Timestamp(window["end"]), color=colour, alpha=alpha, lw=0)
        ax.grid(alpha=0.22)
    fig.suptitle("GFC crisis mechanism trajectory: deterministic CPU reference", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return save(fig, output / "07_crisis_trajectory_deterministic_cpu_reference.png")


def recovery_figure(output: Path) -> Path | None:
    path = DATA_ROOT / "recovery_final_deterministic_v2_2007_2011" / "47_abm_asset_state_history.csv"
    if not path.exists():
        return None
    cols = [
        "Dates", "asset_id", "price", "initial_price", "fundamental_price",
        "stabilising_buy_order_quantity", "stabilising_sell_order_quantity",
        "aggregate_forced_sales",
    ]
    df = pd.read_csv(path, usecols=[column for column in cols if column in pd.read_csv(path, nrows=0).columns])
    df["Dates"] = pd.to_datetime(df["Dates"])
    risky = df.loc[df["asset_id"].eq("broad_risky_asset")].set_index("Dates").copy()
    trough = risky["price"].idxmin()
    pre = risky["initial_price"].iloc[0]
    trough_price = risky.loc[trough, "price"]
    recovery_ratio = (risky["price"] - trough_price) / (pre - trough_price)
    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
    axes[0].plot(risky.index, risky["price"] / pre - 1.0, color="#2f6fbb")
    axes[0].set_title("A. Asset drawdown from pre-crisis level")
    axes[1].plot(risky.index, recovery_ratio, color="#2f9c5a")
    axes[1].set_title("B. Recovery ratio from crisis trough")
    axes[2].plot(risky.index, risky["price"], label="actual", color="#2f6fbb")
    if "fundamental_price" in risky:
        axes[2].plot(risky.index, risky["fundamental_price"], label="fundamental", color="black", ls="--")
    axes[2].set_title("C. Fundamental price and actual simulated price")
    axes[2].legend(frameon=False)
    axes[3].plot(risky.index, risky.get("stabilising_buy_order_quantity", 0), label="stabilising buys", color="#2f9c5a")
    axes[3].plot(risky.index, risky.get("stabilising_sell_order_quantity", 0), label="stabilising sells", color="#c47a2c")
    axes[3].plot(risky.index, risky.get("aggregate_forced_sales", 0), label="forced sales", color="#c44e52")
    axes[3].set_title("D. Stabilising demand, sales and forced sales")
    axes[3].legend(frameon=False, ncol=3)
    for ax in axes:
        ax.axvline(trough, color="black", lw=1.0, alpha=0.75)
        for horizon in (60, 120, 252):
            if len(risky.index[risky.index >= trough]) > horizon:
                ax.axvline(risky.index[risky.index >= trough][horizon], color="#777777", lw=0.8, ls=":")
        ax.grid(alpha=0.22)
    fig.suptitle("Recovery mechanics: deterministic CPU reference", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return save(fig, output / "08_recovery_mechanics_deterministic_cpu_reference.png")


def stochastic_stability(output: Path) -> Path | None:
    paths = {
        "32 fresh seeds": DATA_ROOT / "cuda_recovery_calibration" / "reevaluation_additional_seeds.csv",
        "64 untouched seeds": DATA_ROOT / "cuda_recovery_calibration" / "validation_untouched_seeds.csv",
        "unseen window": DATA_ROOT / "cuda_recovery_calibration" / "validation_unseen_2001_03_02.csv",
    }
    frames = []
    for label, path in paths.items():
        if path.exists():
            frame = pd.read_csv(path)
            frame["evaluation"] = label
            frames.append(frame)
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    labels = list(paths)
    data = [df.loc[df["evaluation"].eq(label), "loss"].dropna() for label in labels]
    axes[0].boxplot(data, tick_labels=labels, showfliers=False)
    axes[0].set_title("A. Fresh-seed loss stability")
    axes[0].tick_params(axis="x", rotation=20)
    failed = df.groupby("evaluation")[["failed", "violations"]].sum(numeric_only=True).reindex(labels).fillna(0)
    axes[1].bar(np.arange(len(labels)) - 0.18, failed["failed"], width=0.36, label="failed")
    axes[1].bar(np.arange(len(labels)) + 0.18, failed["violations"], width=0.36, label="invariant violations")
    axes[1].set_xticks(np.arange(len(labels)))
    axes[1].set_xticklabels(labels, rotation=20)
    axes[1].set_title("B. Failures and invariant violations")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    return save(fig, output / "09_stochastic_seed_stability.png")


def appendix_figures(output: Path) -> list[Path]:
    paths = []
    benchmark = DATA_ROOT / "cuda_recovery_calibration" / "batch_benchmark.json"
    if benchmark.exists():
        rows = pd.DataFrame(json.loads(benchmark.read_text(encoding="utf-8")))
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.plot(rows["batch_size"], rows["simulations_per_hour"], marker="o", color="#2f6fbb")
        ax.set_xlabel("Batch size")
        ax.set_ylabel("Simulations per hour")
        ax.set_title("CUDA throughput by batch size")
        ax.grid(alpha=0.25)
        paths.append(save(fig, output / "appendix_cuda_throughput_by_batch_size.png"))
    corr = TARGET_ROOT / "empirical_target_correlations.csv"
    if corr.exists():
        matrix = pd.read_csv(corr, index_col=0)
        fig, ax = plt.subplots(figsize=(8, 6))
        image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks(np.arange(len(matrix.columns)))
        ax.set_xticklabels([c.replace("drawdown_", "").replace("_", " ") for c in matrix.columns], rotation=45, ha="right", fontsize=7)
        ax.set_yticks(np.arange(len(matrix.index)))
        ax.set_yticklabels([c.replace("drawdown_", "").replace("_", " ") for c in matrix.index], fontsize=7)
        fig.colorbar(image, ax=ax, label="Return correlation")
        ax.set_title("Target correlation heatmap")
        paths.append(save(fig, output / "appendix_target_correlation_heatmap.png"))
    return paths


def build_figures(output_root: Path = FIGURE_ROOT) -> dict:
    output_root.mkdir(parents=True, exist_ok=True)
    produced: list[str] = []
    skipped: list[dict] = []
    produced.append(str(calibration_flowchart(output_root)))
    target_path = TARGET_ROOT / "empirical_calibration_targets.csv"
    if target_path.exists():
        targets = pd.read_csv(target_path)
        produced.append(str(empirical_target_overview(targets, output_root)))
    else:
        skipped.append({"figure": "empirical_target_overview", "reason": "Run 12_build_empirical_calibration_targets.py first."})
    for result in [cma_convergence(output_root), crisis_trajectory(output_root), recovery_figure(output_root), stochastic_stability(output_root)]:
        if result is not None:
            produced.append(str(result))
    produced.extend(str(path) for path in observed_vs_simulated(output_root))
    produced.extend(str(path) for path in appendix_figures(output_root))
    sensitivity_heatmap = (
        FIGURE_ROOT / "sensitivity" / "parameter_target_sensitivity_heatmap.png"
    )
    if sensitivity_heatmap.exists():
        produced.append(str(sensitivity_heatmap))
    else:
        skipped.append({"figure": "parameter_target_sensitivity_heatmap", "reason": "Requires a completed Latin-hypercube/Sobol sensitivity matrix."})
    skipped.extend([
        {"figure": "parameter_uncertainty_forest_plot", "reason": "Requires near-optimal candidate set or target bootstrap recalibrations."},
        {"figure": "benchmark_ablation_comparison", "reason": "Requires final benchmark and ablation experiment outputs."},
        {"figure": "network_calibration_figures", "reason": "Deferred until fixed-network empirical validation passes."},
    ])
    manifest = {"produced": produced, "skipped": skipped}
    (output_root / "figure_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build calibration and dissertation evidence figures.")
    parser.add_argument("--output-root", type=Path, default=FIGURE_ROOT)
    args = parser.parse_args()
    print(json.dumps(build_figures(args.output_root), indent=2))


if __name__ == "__main__":
    main()
