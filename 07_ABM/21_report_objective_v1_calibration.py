from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "01_data" / "funding_stress_index_inputs"
DEFAULT_CANDIDATES = DATA_ROOT / "empirical_calibration" / "cuda_calibration" / "objective_v1" / "restart_01" / "candidates.csv"
OUTPUT_ROOT = DATA_ROOT / "empirical_calibration" / "objective_v1" / "reports"


def boundary_hit_rate(frame: pd.DataFrame, tolerance: float = 1e-3) -> pd.DataFrame:
    columns = [c for c in frame.columns if c.startswith("normalised_")]
    rows = []
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        rows.append({
            "parameter": column.removeprefix("normalised_"),
            "lower_boundary_hit_rate": float(values.le(tolerance).mean()),
            "upper_boundary_hit_rate": float(values.ge(1.0 - tolerance).mean()),
            "near_boundary_hit_rate": float((values.le(tolerance) | values.ge(1.0 - tolerance)).mean()),
            "mean_normalised_value": float(values.mean()),
            "std_normalised_value": float(values.std(ddof=0)),
        })
    return pd.DataFrame(rows)


def loss_uncertainty(frame: pd.DataFrame) -> pd.DataFrame:
    loss = pd.to_numeric(frame["loss"], errors="coerce")
    by_generation = (
        frame.assign(loss=loss)
        .groupby("generation", dropna=False)["loss"]
        .agg(["count", "mean", "std", "min", "median", "max"])
        .reset_index()
    )
    by_generation["std"] = by_generation["std"].fillna(0.0)
    return by_generation


def best_candidate_summary(frame: pd.DataFrame) -> dict:
    clean = frame.copy()
    clean["loss"] = pd.to_numeric(clean["loss"], errors="coerce")
    ok = clean.loc[clean["status"].astype(str).eq("ok") & clean["loss"].notna()]
    if ok.empty:
        return {"status": "no_ok_candidates"}
    grouped = ok.groupby(["generation", "candidate"], dropna=False)["loss"].agg(["mean", "std", "count"]).reset_index()
    best = grouped.sort_values(["mean", "std"]).iloc[0].to_dict()
    rows = ok.loc[(ok["generation"].eq(best["generation"])) & (ok["candidate"].eq(best["candidate"]))]
    params = {
        column.removeprefix("normalised_"): float(pd.to_numeric(rows[column], errors="coerce").iloc[0])
        for column in rows.columns if column.startswith("normalised_")
    }
    return {
        "status": "ok",
        "generation": int(best["generation"]),
        "candidate": int(best["candidate"]),
        "mean_loss": float(best["mean"]),
        "std_loss_across_logged_seeds": float(0.0 if np.isnan(best["std"]) else best["std"]),
        "seed_count": int(best["count"]),
        "normalised_parameters": params,
    }


def report(candidates_csv: Path, output_root: Path = OUTPUT_ROOT) -> dict[str, str]:
    output_root.mkdir(parents=True, exist_ok=True)
    if not candidates_csv.exists():
        manifest = {
            "status": "missing_candidate_log",
            "message": "Run objective-v1 CMA after eligible funding/deleveraging parameters are exposed, then rerun this report.",
            "candidates_csv": str(candidates_csv),
        }
        path = output_root / "objective_v1_calibration_report_manifest.json"
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return {"manifest": str(path)}
    frame = pd.read_csv(candidates_csv)
    loss_path = output_root / "objective_v1_loss_uncertainty_by_generation.csv"
    boundary_path = output_root / "objective_v1_boundary_hit_report.csv"
    summary_path = output_root / "objective_v1_best_candidate_summary.json"
    loss_uncertainty(frame).to_csv(loss_path, index=False)
    boundary_hit_rate(frame).to_csv(boundary_path, index=False)
    summary_path.write_text(json.dumps(best_candidate_summary(frame), indent=2), encoding="utf-8")
    return {
        "loss_uncertainty": str(loss_path),
        "boundary_hits": str(boundary_path),
        "best_candidate_summary": str(summary_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Report objective-v1 calibration uncertainty and boundary hits.")
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    print(json.dumps(report(args.candidates, args.output_root), indent=2))


if __name__ == "__main__":
    main()
