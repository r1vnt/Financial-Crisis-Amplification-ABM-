from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "01_data" / "funding_stress_index_inputs"
SENSITIVITY_ROOT = DATA_ROOT / "empirical_calibration" / "sensitivity"
OUTPUT_ROOT = DATA_ROOT / "empirical_calibration" / "objective_v1"

TARGETS = [
    "secured_financing_contraction",
    "aggregate_asset_contraction",
    "equity_depletion",
    "leverage_contraction",
]

PARAMETER_METADATA = {
    "secured_funding_withdrawal_sensitivity": {
        "equation": "rollover_probability = base_probability * rollover_multiplier - edge_rollover_sensitivity * parameter * stress",
        "lower": 0.25,
        "central": 1.0,
        "upper": 3.0,
        "transform": "linear multiplier",
        "primary_identifying_target": "secured_financing_contraction",
        "justification": "Institutional rollover stress sensitivity; wider bounds allow muted-to-severe funding withdrawal responses.",
    },
    "target_leverage_adjustment_speed": {
        "equation": "max_leverage_t = max_leverage_{t-1} + clamp(base_adjustment_speed * parameter, 0, 1) * (target_max_leverage - max_leverage_{t-1})",
        "lower": 0.25,
        "central": 1.0,
        "upper": 3.0,
        "transform": "linear speed multiplier",
        "primary_identifying_target": "leverage_contraction",
        "justification": "Institutional deleveraging/friction speed around regulatory or internal leverage targets.",
    },
    "forced_liquidation_intensity": {
        "equation": "forced_sale_value = (leverage_repayment + liquidity_shortfall) * clamp(agent_liquidation_sensitivity * parameter * (1 + 0.25 * perceived_crisis), 0.02, 0.75)",
        "lower": 0.25,
        "central": 1.0,
        "upper": 3.0,
        "transform": "linear intensity multiplier",
        "primary_identifying_target": "aggregate_asset_contraction",
        "justification": "Fire-sale intensity conditional on leverage/liquidity shortfalls.",
    },
    "equity_buffer_sensitivity": {
        "equation": "solvency_default = equity <= parameter * total_assets; default cascade and distress begin before zero book equity when parameter > 0",
        "lower": 0.0,
        "central": 0.0,
        "upper": 0.05,
        "transform": "linear equity/assets threshold",
        "primary_identifying_target": "equity_depletion",
        "justification": "Loss-absorption buffer threshold; 0 preserves accounting insolvency default, upper bound allows distress before book equity is exhausted.",
    },
}


def safe_corr(a: pd.Series, b: pd.Series) -> float:
    a = pd.to_numeric(a, errors="coerce")
    b = pd.to_numeric(b, errors="coerce")
    if a.std(ddof=0) == 0 or b.std(ddof=0) == 0:
        return 0.0
    value = a.corr(b)
    return float(value) if np.isfinite(value) else 0.0


def monotonicity_score(parameter: pd.Series, target: pd.Series) -> float:
    order = np.argsort(pd.to_numeric(parameter, errors="coerce").to_numpy())
    values = pd.to_numeric(target, errors="coerce").to_numpy()[order]
    diffs = np.diff(values)
    diffs = diffs[np.isfinite(diffs)]
    if diffs.size == 0:
        return 0.0
    pos = np.mean(diffs >= 0)
    neg = np.mean(diffs <= 0)
    return float(max(pos, neg))


def build_table(
    sampled_parameters: Path = SENSITIVITY_ROOT / "screen_sampled_parameters.csv",
    simulated_moments: Path = SENSITIVITY_ROOT / "screen_simulated_moments.csv",
    output_root: Path = OUTPUT_ROOT,
) -> dict[str, str]:
    params = pd.read_csv(sampled_parameters)
    moments = pd.read_csv(simulated_moments)
    missing_targets = [target for target in TARGETS if target not in moments.columns]
    if missing_targets:
        raise ValueError(f"Screen output is missing objective-v1 targets: {missing_targets}")
    rows = []
    effect_profiles = {}
    for name, meta in PARAMETER_METADATA.items():
        if name not in params.columns:
            rows.append({**{"parameter": name}, **meta, "final_status": "not_exposed_in_cuda"})
            continue
        effects = {
            target: safe_corr(params[name].rank(), moments[target].rank())
            for target in TARGETS
        }
        effect_profiles[name] = pd.Series(effects)
        primary = meta["primary_identifying_target"]
        max_abs_effect = max(abs(value) for value in effects.values())
        monotonicity = monotonicity_score(params[name], moments[primary])
        cross_effect_count = int(sum(abs(value) >= 0.10 for value in effects.values()))
        status = "calibrated_candidate"
        if max_abs_effect < 0.10:
            status = "fixed_low_sensitivity"
        elif monotonicity < 0.65:
            status = "fixed_unstable_monotonicity"
        rows.append({
            "parameter": name,
            **meta,
            **{f"standardised_effect_on_{target}": effects[target] for target in TARGETS},
            "max_abs_standardised_effect": max_abs_effect,
            "primary_target_monotonicity": monotonicity,
            "target_cross_effect_count_abs_ge_0p10": cross_effect_count,
            "seed_stability": "pending_multi_seed_full_window_screen",
            "collinearity_diagnostic": "pending",
            "final_status": status,
        })
    table = pd.DataFrame(rows)
    eligible = table.loc[table["final_status"].eq("calibrated_candidate"), "parameter"].tolist()
    collinearity_rows = []
    for i, left in enumerate(eligible):
        for right in eligible[i + 1:]:
            corr = safe_corr(effect_profiles[left], effect_profiles[right])
            collinearity_rows.append({
                "parameter_a": left,
                "parameter_b": right,
                "effect_profile_correlation": corr,
                "nearly_proportional_abs_ge_0p90": abs(corr) >= 0.90,
            })
            if abs(corr) >= 0.90:
                table.loc[table["parameter"].eq(right), "final_status"] = "fixed_collinear_with_" + left
                table.loc[table["parameter"].eq(right), "collinearity_diagnostic"] = f"effect_profile_corr_with_{left}={corr:.3f}"
    output_root.mkdir(parents=True, exist_ok=True)
    table_path = output_root / "objective_v1_parameter_identification_table.csv"
    collinearity_path = output_root / "objective_v1_parameter_collinearity_diagnostics.csv"
    manifest_path = output_root / "objective_v1_identification_manifest.json"
    table.to_csv(table_path, index=False)
    pd.DataFrame(collinearity_rows).to_csv(collinearity_path, index=False)
    final_calibrated = table.loc[table["final_status"].eq("calibrated_candidate"), "parameter"].tolist()
    manifest = {
        "status": "supports_cma" if len(final_calibrated) >= 2 else "calibration_remains_blocked",
        "calibrated_candidate_count": len(final_calibrated),
        "calibrated_candidates": final_calibrated,
        "rule": "Objective-v1 CMA may begin only when at least two eligible controls have stable independent influence.",
        "limitations": "This table uses the available screen output; rerun with broad LHS/Sobol samples and multiple seeds before substantive CMA.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"table": str(table_path), "collinearity": str(collinearity_path), "manifest": str(manifest_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build objective-v1 parameter identification table.")
    parser.add_argument("--sampled-parameters", type=Path, default=SENSITIVITY_ROOT / "screen_sampled_parameters.csv")
    parser.add_argument("--simulated-moments", type=Path, default=SENSITIVITY_ROOT / "screen_simulated_moments.csv")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    print(json.dumps(build_table(args.sampled_parameters, args.simulated_moments, args.output_root), indent=2))


if __name__ == "__main__":
    main()
