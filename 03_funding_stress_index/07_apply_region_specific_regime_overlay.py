"""Overlay a region-specific regime classification onto the ABM master panel
for recognised, region-concentrated stress episodes.

Root cause fixed here (diagnosed 2026-07-31): the blended, predominantly
Global/US-weighted funding stress index (FundSI_std) understates the
severity of region-concentrated events. For the Euro-area sovereign crisis
specifically, FundSI_std never sustains above the regime classifier's
crisis-entry threshold (1.5) for the required 10 consecutive observations,
so ``threshold_regime`` never reaches "crisis" -- even though a Europe-only
version of the same index does (verified: 15-day sustained run vs the
blended index's 6-day run). Since ``threshold_regime`` is what
``07_ABM/cuda_backend/compiler.py::_compile_regime_signals`` reads to build
``regime_stage`` (which gates the interbank/repo rollover mechanism and the
funding-rate response), this silently prevents the ABM from ever entering a
genuine crisis regime for this event, regardless of anything else.

This script is intentionally narrow and event-scoped, not a wholesale
replacement of the blended index:
  - Only touches dates inside RECOGNISED_STRESS_EPISODES["Euro-area sovereign
    crisis"] (2010-04-01 to 2012-07-31, a pre-existing boundary already used
    elsewhere in 05_HMM_regime_detection for other audits -- not invented
    for this fix).
  - That window does NOT overlap empirical_calibration_windows.json's
    "early_recovery_evaluation" (ends 2010-03-09), the only window besides
    the core GFC path that feeds the live CMA-ES objective (verified
    2026-07-31). GFC calibration is therefore unaffected by construction,
    not just by later verification.
  - Only touches threshold_regime, threshold_crisis_probability,
    threshold_crisis_indicator, threshold_recovery_indicator -- the exact
    columns _compile_regime_signals reads. Every other column, and every
    date outside the named window, is left untouched.
  - Uses the SAME classify_threshold_regimes() state machine as the live
    blended pipeline, with its own default thresholds -- no new, bespoke
    logic, just a different (region-specific) input series.

IMPORTANT: this edits the CSV at the raw line/field level (via the ``csv``
module), NOT via a full pandas read_csv -> to_csv round-trip. A first
attempt using pandas throughout silently altered floating-point string
representations (e.g. "1.2429295398529299" -> "1.24292953985293", a
genuinely different float64 value, not just cosmetic) for EVERY row in the
file, including columns and dates never intended to change. Lines outside
the target window are passed through completely unmodified, byte for byte;
only the four named fields on in-window rows are replaced.

Run this AFTER 06_build_funding_stress_index.py and BEFORE the ABM master
panel is consumed by anything downstream. Verifies byte-identical output
outside the target window before writing.
"""

import csv
import io
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = str(Path(__file__).resolve().parents[1])
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

manifest_module = import_module("03_funding_stress_index.manifest_signal_builder")
build_module = import_module("03_funding_stress_index.06_build_funding_stress_index")
hmm_module = import_module("05_HMM_regime_detection.01_build_regime_detection")

EURO_AREA_EPISODE = next(
    episode for episode in hmm_module.RECOGNISED_STRESS_EPISODES
    if episode[0] == "Euro-area sovereign crisis"
)
EURO_START, EURO_END = EURO_AREA_EPISODE[1], EURO_AREA_EPISODE[2]

REGIME_COLUMNS = [
    "threshold_regime",
    "threshold_crisis_probability",
    "threshold_crisis_indicator",
    "threshold_recovery_indicator",
]


def build_region_regime_overlay(region: str, financial_data_path: str) -> pd.DataFrame:
    """Region-specific threshold_regime classification, full sample.

    Computed identically for every date (no event-specific special-casing
    in the classification itself -- only WHERE it gets applied downstream
    is event-scoped), matching the event-agnostic design already used for
    policy_support_multiplier elsewhere in this pipeline.
    """
    signal_panel, _raw_panel, manifest = manifest_module.build_manifest_signal_panel(
        input_path=financial_data_path, date_col="Dates"
    )
    region_sub = build_module.build_bucket_region_subindices(signal_panel, manifest)
    region_sub["Dates"] = pd.to_datetime(region_sub["Dates"])

    region_cols = [c for c in region_sub.columns if c.endswith(f"_{region}")]
    if not region_cols:
        raise ValueError(f"No category subindices found for region={region!r}.")
    values = region_sub[region_cols]
    valid_count = values.notna().sum(axis=1)
    region_fundsi = values.mean(axis=1, skipna=True)
    region_fundsi[valid_count < 3] = np.nan
    region_fundsi_std = (region_fundsi - region_fundsi.mean()) / region_fundsi.std()

    regime_inputs = pd.DataFrame({"Dates": region_sub["Dates"], "FundSI_std": region_fundsi_std})
    classified = hmm_module.classify_threshold_regimes(regime_inputs)
    return classified[["Dates"] + REGIME_COLUMNS]


def _format_field(value) -> str:
    """Match the plain, unquoted numeric/string style already used
    throughout this CSV (e.g. "0.0", "crisis", empty string for NaN)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "1.0" if value else "0.0"
    if isinstance(value, (int, np.integer)):
        return str(float(value))
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    return str(value)


def apply_overlay_inplace(
    master_panel_path: Path, region: str, episode_start: str, episode_end: str,
    financial_data_path: str, output_path: Path,
) -> None:
    overlay = build_region_regime_overlay(region, financial_data_path)
    overlay = overlay.set_index(overlay["Dates"].dt.strftime("%Y-%m-%d"))
    episode_start_ts = pd.Timestamp(episode_start)
    episode_end_ts = pd.Timestamp(episode_end)

    with open(master_panel_path, newline="") as f:
        raw_lines = f.readlines()

    header = raw_lines[0].rstrip("\r\n")
    dialect = csv.Sniffer().sniff(header)
    header_fields = next(csv.reader([header], dialect=dialect))
    col_index = {name: i for i, name in enumerate(header_fields)}
    date_idx = col_index["Dates"]
    regime_indices = {col: col_index[col] for col in REGIME_COLUMNS}

    changed_rows = 0
    checked_untouched = 0
    out_lines = [raw_lines[0]]
    for line in raw_lines[1:]:
        stripped = line.rstrip("\r\n")
        if not stripped:
            out_lines.append(line)
            continue
        fields = next(csv.reader([stripped], dialect=dialect))
        date_str = fields[date_idx]
        try:
            date_ts = pd.Timestamp(date_str)
        except ValueError:
            out_lines.append(line)
            continue

        if not (episode_start_ts <= date_ts <= episode_end_ts):
            # outside the target window: pass the original line through
            # completely unmodified, byte for byte.
            out_lines.append(line)
            checked_untouched += 1
            continue

        if date_str not in overlay.index:
            out_lines.append(line)
            continue

        overlay_row = overlay.loc[date_str]
        for col, idx in regime_indices.items():
            fields[idx] = _format_field(overlay_row[col])

        buf = io.StringIO()
        csv.writer(buf, dialect=dialect).writerow(fields)
        new_line = buf.getvalue().rstrip("\r\n")
        line_ending = line[len(stripped):] or "\n"
        out_lines.append(new_line + line_ending)
        changed_rows += 1

    print(f"Rows passed through unmodified (outside window): {checked_untouched}")
    print(f"Rows overlaid (inside window, matched to overlay): {changed_rows}")

    with open(output_path, "w", newline="") as f:
        f.writelines(out_lines)


def verify_untouched_outside_window(
    original_path: Path, patched_path: Path, episode_start: str, episode_end: str,
) -> None:
    with open(original_path, newline="") as f:
        original_lines = f.readlines()
    with open(patched_path, newline="") as f:
        patched_lines = f.readlines()
    if len(original_lines) != len(patched_lines):
        raise RuntimeError(
            f"Line count changed: {len(original_lines)} -> {len(patched_lines)}"
        )
    header_fields = next(csv.reader([original_lines[0].rstrip("\r\n")]))
    date_idx = header_fields.index("Dates")
    episode_start_ts = pd.Timestamp(episode_start)
    episode_end_ts = pd.Timestamp(episode_end)
    mismatches = 0
    for original_line, patched_line in zip(original_lines[1:], patched_lines[1:]):
        stripped = original_line.rstrip("\r\n")
        if not stripped:
            continue
        fields = next(csv.reader([stripped]))
        try:
            date_ts = pd.Timestamp(fields[date_idx])
        except ValueError:
            continue
        in_window = episode_start_ts <= date_ts <= episode_end_ts
        if not in_window and original_line != patched_line:
            mismatches += 1
    if mismatches:
        raise RuntimeError(
            f"Safety check FAILED: {mismatches} rows outside the target window "
            f"differ byte-for-byte. Aborting."
        )
    print(f"Safety check passed: all rows outside {episode_start} to {episode_end} "
          f"are byte-for-byte identical to the original file.")


if __name__ == "__main__":
    core_fsi_inputs_module = import_module("03_funding_stress_index.01_get_FSI_core_inputs")
    output_root = core_fsi_inputs_module.DEFAULT_OUTPUT_ROOT
    master_panel_path = output_root / "40_abm_master_state_panel.csv"
    financial_data_path = str(Path(PROJECT_DIR) / "01_data" / "financial_data.csv")
    staged_output_path = master_panel_path.with_name(
        master_panel_path.stem + "_REGION_OVERLAY_STAGED.csv"
    )

    apply_overlay_inplace(
        master_panel_path, "Europe", EURO_START, EURO_END, financial_data_path,
        staged_output_path,
    )
    verify_untouched_outside_window(
        master_panel_path, staged_output_path, EURO_START, EURO_END,
    )
    staged_output_path.replace(master_panel_path)
    print(f"Wrote region-overlaid master panel to: {master_panel_path}")
