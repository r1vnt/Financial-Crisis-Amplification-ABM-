from __future__ import annotations

import ast
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_DIR = REPO_ROOT  # matches 01_get_fsi_core_inputs.py's own project_dir definition

FSI_BUILDER_SOURCE = REPO_ROOT / "03_funding_stress_index" / "06_build_funding_stress_index.py"
MANIFEST_PATH = REPO_ROOT / "01_data" / "funding_stress_index_inputs" / "06_stress_signal_manifest.csv"
OUTPUT_PATH = PROJECT_DIR / "02_figures" / "12_fundsi_aggregation_architecture.png"


def load_fsi_category_map() -> dict[str, str]:
    source = FSI_BUILDER_SOURCE.read_text(encoding="utf-8")
    match = re.search(r"FSI_CATEGORY_MAP\s*=\s*(\{.*?\})\s*\n\n", source, flags=re.DOTALL)
    if not match:
        raise RuntimeError(f"Could not locate FSI_CATEGORY_MAP in {FSI_BUILDER_SOURCE}")
    return ast.literal_eval(match.group(1))

BUCKET_LABELS = {
    "bank_equity_stress": "Bank equity",
    "collateral_sensitive_assets": "Collateral-sensitive\nassets",
    "credit_default_swap": "CDS",
    "credit_etf_dislocation": "Credit-ETF\ndislocation",
    "credit_index_loss_stress": "Credit-index\nloss",
    "credit_stress": "Credit spreads",
    "financial_equity_stress": "Financial equity",
    "funding_market_stress": "Funding markets",
    "interbank_funding_stress": "Interbank funding",
    "market_liquidity": "Market liquidity",
    "repo_collateral_pressure": "Repo/collateral\nconditions",
    "safe_asset_demand": "Safe-asset demand",
    "volatility_stress": "Volatility",
}
CATEGORY_LABELS = {
    "funding_interbank_repo_stress": "Funding, interbank\n& repo stress",
    "credit_spread_cds_stress": "Credit-spread\n& CDS stress",
    "credit_index_loss_stress": "Credit-index loss",
    "volatility_uncertainty": "Volatility &\nuncertainty",
    "market_liquidity_etf_dislocation": "Market liquidity &\nETF dislocation",
    "financial_sector_equity_stress": "Financial-sector\nequity stress",
    "collateral_sensitive_stress": "Collateral-sensitive\nstress",
    "safe_asset_demand_flight_to_quality": "Safe-asset demand &\nflight-to-quality",
}
# fixed left-to-right order (matches the dissertation text's enumeration).
CATEGORY_ORDER = [
    "funding_interbank_repo_stress",
    "credit_spread_cds_stress",
    "credit_index_loss_stress",
    "volatility_uncertainty",
    "market_liquidity_etf_dislocation",
    "financial_sector_equity_stress",
    "collateral_sensitive_stress",
    "safe_asset_demand_flight_to_quality",
]

ELIGIBLE_COLOR = "#3B6FA0"
ABSENT_COLOR = "#B0B0B0"
CATEGORY_COLOR = "#2E5C3E"
COMPOSITE_COLOR = "#8A2E2E"


def load_eligible_buckets() -> set[str]:
    manifest = pd.read_csv(MANIFEST_PATH)
    return set(manifest["bucket"].dropna().unique())


def _box(ax, x, y, width, height, text, facecolor, textcolor="white", linestyle="solid", alpha=1.0, fontsize=7.5):
    box = FancyBboxPatch(
        (x - width / 2, y - height / 2), width, height,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        linewidth=1.2, edgecolor="black", facecolor=facecolor,
        linestyle=linestyle, alpha=alpha, zorder=3,
    )
    ax.add_patch(box)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=textcolor,
             zorder=4, linespacing=1.2)


def main() -> None:
    fsi_category_map = load_fsi_category_map()
    eligible = load_eligible_buckets()
    defined_buckets = list(fsi_category_map.keys())
    missing = sorted(set(defined_buckets) - eligible)
    print(f"Defined buckets: {len(defined_buckets)}")
    print(f"Eligible buckets in current data vintage: {len(eligible & set(defined_buckets))}")
    print(f"Absent buckets: {missing}")
    buckets_by_category: dict[str, list[str]] = {cat: [] for cat in CATEGORY_ORDER}
    for bucket, category in fsi_category_map.items():
        buckets_by_category[category].append(bucket)

    bucket_x: dict[str, float] = {}
    category_x: dict[str, float] = {}
    cursor = 0.0
    bucket_gap, category_gap = 1.25, 1.85
    for category in CATEGORY_ORDER:
        start = cursor
        for bucket in buckets_by_category[category]:
            bucket_x[bucket] = cursor
            cursor += bucket_gap
        end = cursor - bucket_gap
        category_x[category] = (start + end) / 2
        cursor += (category_gap - bucket_gap)

    total_width = cursor - (category_gap - bucket_gap)
    composite_x = total_width / 2

    y_bucket, y_category, y_composite = 0.0, 1.6, 3.2
    fig_width = max(14, total_width * 0.9)
    fig, ax = plt.subplots(figsize=(fig_width, 6.5))

    # connecting lines: bucket -> category -> composite.
    for bucket, x in bucket_x.items():
        category = fsi_category_map[bucket]
        is_missing = bucket in missing
        ax.plot(
            [x, category_x[category]], [y_bucket, y_category],
            color=ABSENT_COLOR if is_missing else "#888888",
            linewidth=1.0, linestyle="dashed" if is_missing else "solid",
            zorder=1, alpha=0.9,
        )
    for category, x in category_x.items():
        ax.plot([x, composite_x], [y_category, y_composite],
                color="#888888", linewidth=1.2, zorder=1, alpha=0.9)

    # bucket nodes.
    for bucket, x in bucket_x.items():
        is_missing = bucket in missing
        _box(
            ax, x, y_bucket, 1.15, 0.68,
            BUCKET_LABELS[bucket] + ("\n(absent)" if is_missing else ""),
            facecolor=ABSENT_COLOR if is_missing else ELIGIBLE_COLOR,
            textcolor="black" if is_missing else "white",
            linestyle="dashed" if is_missing else "solid",
            alpha=0.6 if is_missing else 1.0,
            fontsize=7.0,
        )

    # category nodes.
    for category, x in category_x.items():
        _box(ax, x, y_category, 1.35, 0.7, CATEGORY_LABELS[category], facecolor=CATEGORY_COLOR)

    # composite node.
    _box(ax, composite_x, y_composite, 2.2, 0.85, "FundSI\n(composite index)", facecolor=COMPOSITE_COLOR)

    ax.set_xlim(-1, total_width + 1)
    ax.set_ylim(-0.7, 4.1)
    ax.axis("off")
    ax.set_title(
        "FundSI aggregation architecture: "
        f"{len(defined_buckets)} defined buckets $\\rightarrow$ {len(CATEGORY_ORDER)} categories $\\rightarrow$ composite\n"
        r"$B_{b,t}=\frac{1}{n_{b,t}}\sum_{r\in b}z^{\mathrm{sig}}_{r,t}\ ,\quad$"
        r"$S_{k,t}=\frac{1}{m_{k,t}}\sum_{b\in k}B_{b,t}\ ,\quad$"
        r"$\operatorname{FundSI}_t=\frac{1}{K_t}\sum_{k=1}^{K_t}S_{k,t}$",
        fontsize=10.5, pad=14,
    )
    legend_handles = [
        plt.Line2D([0], [0], marker="s", linestyle="", markersize=10,
                   markerfacecolor=ELIGIBLE_COLOR, markeredgecolor="black",
                   label=f"Eligible bucket ({len(eligible & set(defined_buckets))} of {len(defined_buckets)})"),
        plt.Line2D([0], [0], marker="s", linestyle="", markersize=10,
                   markerfacecolor=ABSENT_COLOR, markeredgecolor="black", alpha=0.6,
                   label=f"Defined but absent in current vintage ({len(missing)})"),
    ]
    ax.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.12),
              ncol=2, frameon=False, fontsize=9)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Generated PNG: {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
