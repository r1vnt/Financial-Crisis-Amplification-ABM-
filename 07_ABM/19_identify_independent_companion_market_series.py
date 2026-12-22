from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "01_data" / "funding_stress_index_inputs"
OUTPUT_ROOT = DATA_ROOT / "empirical_calibration" / "companion_market_series"

ASSET_CLASS_HINTS = {
    "broad_risky_asset": ("market_liquidity", "equity_market", "financial_equity"),
    "financial_sector_equity_asset": ("financial_equity", "bank_equity"),
    "credit_sensitive_asset": ("credit_stress", "credit_index", "credit_default_swap"),
    "real_estate_collateral_sensitive_asset": ("collateral_sensitive_assets", "repo_collateral"),
    "safe_asset": ("safe_asset_demand",),
    "liquidity_sensitive_etf_market_dislocation_asset": ("credit_etf_dislocation", "market_liquidity"),
}


def columns_from_csv(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {column for column in pd.read_csv(path, nrows=0).columns if column != "Dates"}


def connectedness_columns(path: Path) -> set[str]:
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    columns = set()
    for column in ("original_column", "level_column", "delta_column", "connectedness_column", "shock_column"):
        if column in df:
            columns.update(df[column].dropna().astype(str))
    return columns


def cuda_supplied_sources(target_audit: Path) -> set[str]:
    if not target_audit.exists():
        return set()
    df = pd.read_csv(target_audit)
    supplied = df.loc[df.get("used_as_cuda_input", False).astype(bool)]
    return set(supplied.get("source_column", pd.Series(dtype=str)).dropna().astype(str))


def infer_asset_class(column: str) -> str:
    text = column.lower()
    scores = {
        asset: sum(1 for hint in hints if hint in text)
        for asset, hints in ASSET_CLASS_HINTS.items()
    }
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else ""


def selected_by_bucket_files(root: Path) -> list[Path]:
    selected_root = root / "03_selected_by_bucket_region"
    if not selected_root.exists():
        return []
    return sorted(selected_root.glob("*/*/variables.csv"))


def build_candidates(output_root: Path = OUTPUT_ROOT) -> dict[str, str]:
    output_root.mkdir(parents=True, exist_ok=True)
    fsi_columns = columns_from_csv(DATA_ROOT / "03_selected_core_fsi_inputs.csv")
    connected_columns = connectedness_columns(DATA_ROOT / "25_connectedness_input_manifest.csv")
    cuda_columns = cuda_supplied_sources(DATA_ROOT / "empirical_calibration" / "targets" / "empirical_target_audit.csv")
    rows = []
    for file in selected_by_bucket_files(DATA_ROOT):
        rel = file.relative_to(ROOT)
        parts = file.relative_to(DATA_ROOT / "03_selected_by_bucket_region").parts
        bucket, region = parts[0], parts[1]
        for column in columns_from_csv(file):
            used_in_fsi = column in fsi_columns
            used_in_connectedness = column in connected_columns
            used_as_cuda_input = column in cuda_columns
            field = column.split("|")[-1].strip() if "|" in column else ""
            price_like = field in {"PX_LAST", "TOT_RETURN_INDEX_GROSS_DVDS", "FUND_NET_ASSET_VAL", "PX_MID"}
            rows.append({
                "candidate_column": column,
                "source_file": str(rel),
                "bucket": bucket,
                "region": region,
                "field": field,
                "asset_class_hint": infer_asset_class(column),
                "used_in_fsi": used_in_fsi,
                "used_in_connectedness": used_in_connectedness,
                "used_as_cuda_input": used_as_cuda_input,
                "derived_from_abm": False,
                "external_observation": True,
                "price_like": price_like,
                "eligible_companion_market_series": bool(
                    price_like
                    and not used_in_fsi
                    and not used_in_connectedness
                    and not used_as_cuda_input
                    and infer_asset_class(column)
                ),
                "exclusion_reason": ";".join(
                    reason for reason, flag in {
                        "not_price_like": not price_like,
                        "used_in_fsi": used_in_fsi,
                        "used_in_connectedness": used_in_connectedness,
                        "used_as_cuda_input": used_as_cuda_input,
                        "no_asset_class_hint": not infer_asset_class(column),
                    }.items() if flag
                ),
            })
    candidates = pd.DataFrame(rows)
    audit_path = output_root / "independent_companion_market_series_audit.csv"
    shortlist_path = output_root / "independent_companion_market_series_shortlist.csv"
    manifest_path = output_root / "companion_market_series_manifest.json"
    candidates.to_csv(audit_path, index=False)
    candidates.loc[candidates["eligible_companion_market_series"]].to_csv(shortlist_path, index=False)
    manifest = {
        "purpose": "Identify independent companion market series for price-impact/recovery calibration targets.",
        "inclusion_rule": "A companion series must not be used in the FSI, CUDA market tensor, connectedness input, or ABM outputs.",
        "automatic_loss_inclusion": False,
        "candidate_count": int(len(candidates)),
        "eligible_count": int(candidates["eligible_companion_market_series"].sum()) if not candidates.empty else 0,
        "next_step": "Manually select economically representative companion series, then build external market targets from the shortlist.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"audit": str(audit_path), "shortlist": str(shortlist_path), "manifest": str(manifest_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Identify independent companion market series candidates.")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    print(json.dumps(build_candidates(args.output_root), indent=2))


if __name__ == "__main__":
    main()
