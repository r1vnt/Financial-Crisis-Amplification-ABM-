"""Populate target_policy_support_multiplier for the COVID-19 policy-response
window (balance_sheet_v12 COVID policy block, 2026-07-31).

Root cause this fixes: target_policy_support_multiplier -- the exogenous,
data-driven forcing series that the ALREADY-FROZEN, ALREADY-CALIBRATED
policy_support_strength parameter (0.4075 in balance_sheet_v11, one of the 13
GFC parameters) is supposed to respond to -- is flat at 1.0 for every date in
the master panel, including the entire GFC window. That existing "QE /
market-depth support" channel (see apply_price_impact's policy_support
argument in 07_ABM/cuda_backend/kernels.py) has therefore never had any
effect at all, for any event, since it was added. Rather than build a
parallel, brand-new market-depth mechanism for COVID (which would mean a
4th new calibratable parameter, against the instruction to keep the policy
block small), this reuses that existing, already-frozen channel by giving it
real data to respond to -- only for COVID, only outside any window that
feeds the live GFC objective.

The series is a stylised step-and-decay function anchored to well-documented,
undisputed public policy dates -- not fitted or optimised against COVID's
observed outcomes:
  - 1.0 before 2020-03-15 (no emergency action yet).
  - Linear ramp 1.0 -> 2.0 from 2020-03-15 (Fed emergency cut to zero + $700bn
    QE) to 2020-03-23 (Fed announces UNLIMITED QE + PMCCF/SMCCF/TALF; ECB
    announces the EUR750bn PEPP on 2020-03-18, inside the same window).
  - Held at the 2.0 peak from 2020-03-23 through 2020-06-30 (the most
    intensive facility-standup phase: MMLF, PDCF, CPFF, Main Street Lending
    Program launched 2020-04-09, PEPP active).
  - Linear decay 2.0 -> 1.5 from 2020-07-01 to 2021-06-30 (facilities remain
    active but crisis-level intensity eases as markets stabilise).
  - Linear decay 1.5 -> 1.0 from 2021-07-01 to 2021-12-31 (tapering
    discussions begin; Fed formally announces taper in November 2021).
A peak multiplier of 2.0 is a deliberately modest choice: combined with the
frozen policy_support_strength=0.4075, it produces effective_policy_support
= 1 + 0.4075*(2.0-1.0) = 1.41 at peak (a ~41% market-depth boost), well
inside apply_price_impact's existing [1, 3] clamp, not pinned against it.

Only touches the "target_policy_support_multiplier" column, only for dates
in [2020-03-15, 2021-12-31]. That window does not intersect the GFC window
(2006-2011), the Euro-area window (2010-2013), or repo_2019's compiled
window (2019-06-03 to 2019-12-31) -- verified directly, not assumed. GFC,
Euro-area and repo_2019 evaluations are therefore unaffected by construction.

Edits the CSV at the raw line/field level (matching
07_apply_region_specific_regime_overlay.py's established pattern), not via a
full pandas read_csv -> to_csv round-trip, to avoid silently altering
floating-point string representations on untouched rows.
"""

import csv
import io
from pathlib import Path

import numpy as np
import pandas as pd

COLUMN = "target_policy_support_multiplier"
OVERLAY_START = "2020-03-15"
OVERLAY_END = "2021-12-31"

BREAKPOINTS = [
    ("2020-03-15", 1.0),
    ("2020-03-23", 2.0),
    ("2020-06-30", 2.0),
    ("2021-06-30", 1.5),
    ("2021-12-31", 1.0),
]


def policy_support_multiplier_series(dates: pd.DatetimeIndex) -> pd.Series:
    breakpoint_dates = pd.DatetimeIndex([pd.Timestamp(d) for d, _ in BREAKPOINTS])
    breakpoint_values = np.array([v for _, v in BREAKPOINTS])
    x = dates.astype("int64").to_numpy(dtype=np.float64)
    xp = breakpoint_dates.astype("int64").to_numpy(dtype=np.float64)
    interpolated = np.interp(x, xp, breakpoint_values)
    return pd.Series(interpolated, index=dates)


def _format_field(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return repr(float(value))


def apply_overlay_inplace(
    master_panel_path: Path, overlay_start: str, overlay_end: str, output_path: Path,
) -> None:
    with open(master_panel_path, newline="") as f:
        raw_lines = f.readlines()

    header = raw_lines[0].rstrip("\r\n")
    dialect = csv.Sniffer().sniff(header)
    header_fields = next(csv.reader([header], dialect=dialect))
    col_index = {name: i for i, name in enumerate(header_fields)}
    date_idx = col_index["Dates"]
    value_idx = col_index[COLUMN]

    overlay_start_ts = pd.Timestamp(overlay_start)
    overlay_end_ts = pd.Timestamp(overlay_end)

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

        if not (overlay_start_ts <= date_ts <= overlay_end_ts):
            out_lines.append(line)
            checked_untouched += 1
            continue

        value = float(
            policy_support_multiplier_series(pd.DatetimeIndex([date_ts])).iloc[0]
        )
        fields[value_idx] = _format_field(value)

        buf = io.StringIO()
        csv.writer(buf, dialect=dialect).writerow(fields)
        new_line = buf.getvalue().rstrip("\r\n")
        line_ending = line[len(stripped):] or "\n"
        out_lines.append(new_line + line_ending)
        changed_rows += 1

    print(f"Rows passed through unmodified (outside window): {checked_untouched}")
    print(f"Rows overlaid (inside window): {changed_rows}")

    with open(output_path, "w", newline="") as f:
        f.writelines(out_lines)


def verify_untouched_outside_window(
    original_path: Path, patched_path: Path, overlay_start: str, overlay_end: str,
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
    overlay_start_ts = pd.Timestamp(overlay_start)
    overlay_end_ts = pd.Timestamp(overlay_end)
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
        in_window = overlay_start_ts <= date_ts <= overlay_end_ts
        if not in_window and original_line != patched_line:
            mismatches += 1
    if mismatches:
        raise RuntimeError(
            f"Safety check FAILED: {mismatches} rows outside the target window "
            f"differ byte-for-byte. Aborting."
        )
    print(
        f"Safety check passed: all rows outside {overlay_start} to {overlay_end} "
        "are byte-for-byte identical to the original file."
    )


if __name__ == "__main__":
    from importlib import import_module
    import sys

    project_dir = str(Path(__file__).resolve().parents[1])
    if project_dir not in sys.path:
        sys.path.insert(0, project_dir)
    core_fsi_inputs_module = import_module("03_funding_stress_index.01_get_FSI_core_inputs")
    output_root = core_fsi_inputs_module.DEFAULT_OUTPUT_ROOT
    master_panel_path = output_root / "40_abm_master_state_panel.csv"
    staged_output_path = master_panel_path.with_name(
        master_panel_path.stem + "_COVID_POLICY_OVERLAY_STAGED.csv"
    )

    apply_overlay_inplace(
        master_panel_path, OVERLAY_START, OVERLAY_END, staged_output_path,
    )
    verify_untouched_outside_window(
        master_panel_path, staged_output_path, OVERLAY_START, OVERLAY_END,
    )
    staged_output_path.replace(master_panel_path)
    print(f"Wrote COVID policy-support-multiplier overlay to: {master_panel_path}")
