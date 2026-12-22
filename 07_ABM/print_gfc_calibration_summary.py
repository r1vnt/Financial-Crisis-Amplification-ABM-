"""Live viva demo: loads restart 51's actual, committed calibration output
from disk (not a hardcoded number) and prints the headline GFC result.

Run from the repository root:
    python 07_ABM/print_gfc_calibration_summary.py
"""
import math
from pathlib import Path

import pandas as pd

RESTART_DIR = (
    Path(__file__).resolve().parents[1]
    / "01_data" / "funding_stress_index_inputs" / "empirical_calibration"
    / "cuda_calibration" / "exploratory_all_targets" / "restart_51"
)


def main() -> None:
    fit_path = RESTART_DIR / "calibration_target_fit.csv"
    gen_path = RESTART_DIR / "generation_summary.csv"
    print(f"Loading: {fit_path}")
    print(f"Loading: {gen_path}\n")

    fit = pd.read_csv(fit_path)
    fit["z"] = fit["normalised_residual"]
    fit["magnitude_fit_pct"] = 100.0 * (-fit["z"].abs()).apply(math.exp)

    print("=" * 72)
    print("RESTART 51 -- GFC CALIBRATION TARGET FIT (12 calibration seeds)")
    print("=" * 72)
    for _, row in fit.iterrows():
        print(
            f"  {row['target_name']:<32} observed={row['observed_value']:+.6f}  "
            f"simulated={row['simulated_mean']:+.6f}  "
            f"z={row['z']:+.3f}  magnitude_fit={row['magnitude_fit_pct']:.2f}%  "
            f"in_bounds={row['within_empirical_bounds']}"
        )
    balanced_nrmse = math.sqrt((fit["z"] ** 2).mean())
    print(f"\n  Balanced NRMSE = {balanced_nrmse:.4f}")
    print(f"  Mean magnitude fit = {fit['magnitude_fit_pct'].mean():.2f}%")
    print(f"  Minimum magnitude fit = {fit['magnitude_fit_pct'].min():.2f}% "
          f"({fit.loc[fit['magnitude_fit_pct'].idxmin(), 'target_name']})")

    gens = pd.read_csv(gen_path)
    first, last = gens.iloc[0], gens.iloc[-1]
    print("\n" + "=" * 72)
    print("CMA-ES CONVERGENCE (restart 51)")
    print("=" * 72)
    print(f"  Generations run: {len(gens)} (of 110 requested)")
    print(f"  Population per generation: {int(first['population'])}, "
          f"seeds per candidate: {int(first['seed_count'])}, "
          f"replicas/generation: {int(first['replicas'])}")
    print(f"  Generation 0:   leader NRMSE={first['leader_normalised_rmse']:.4f}, "
          f"leader mean accuracy={first['leader_average_accuracy']:.2f}%")
    print(f"  Final generation ({int(last['generation'])}): "
          f"leader NRMSE={last['leader_normalised_rmse']:.4f}, "
          f"leader mean accuracy={last['leader_average_accuracy']:.2f}%")
    print(f"  Failed replicas across the run: {int(gens['failed_replicas'].sum())}")


if __name__ == "__main__":
    main()
