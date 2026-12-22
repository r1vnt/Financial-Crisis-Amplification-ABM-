"""Live viva demo: loads the actual external-validation scorecard from disk.

Note on provenance, worth saying out loud in the demo: restart 51 (the
archived GFC candidate used throughout this dissertation) was never itself
run through the formal `final-freeze` external-validation gate, so there is
no restart-51-specific certificate file. This loads restart 45's own
NOT_FROZEN certificate instead -- the closest real, formally-produced
scorecard -- which is why these numbers (~68.7% / 67.5% / 15.5%) are close
to, but not bit-identical to, the abstract's restart-51-reproduced numbers
(67.38% / 67.67% / 15.91%). Say this proactively; don't let it look like a
discrepancy discovered on the spot.

Run from the repository root:
    python 07_ABM/print_external_validation_summary.py
"""
from pathlib import Path

import pandas as pd

SCORECARD_PATH = (
    Path(__file__).resolve().parents[1]
    / "01_data" / "funding_stress_index_inputs" / "empirical_calibration"
    / "cuda_calibration" / "exploratory_all_targets" / "restart_45"
    / "final_dissertation_freeze" / "external_validation"
    / "external_validation_scorecard.csv"
)


def main() -> None:
    print(f"Loading: {SCORECARD_PATH}")
    print("(restart 45's NOT_FROZEN certificate -- see module docstring for why)\n")

    df = pd.read_csv(SCORECARD_PATH)
    print("=" * 72)
    print("EXTERNAL-EVENT SCORECARD (held-fixed GFC parameters, disjoint seeds)")
    print("=" * 72)
    for _, row in df.iterrows():
        print(
            f"  {row['event']:<12} mean_fit={row['mean_accuracy_percent']:.2f}%  "
            f"min_fit={row['minimum_accuracy_percent']:.2f}%  "
            f"crisis_recall={row['crisis_recall_percent']:.2f}%  "
            f"event_gate_passed={row['event_gate_passed']}"
        )
    print(f"\n  All events pass the complete gate: {df['event_gate_passed'].all()}")


if __name__ == "__main__":
    main()
