"""Produce Apr-01--Sep-01 high-value boundary raw/climatology figures.

Uses an isolated intermediate directory so audited event-period products stay
unchanged.  The producers retain their established file schema while the
directory and figure filename carry the expanded window.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
WINDOW = pd.date_range("2025-04-01", "2025-09-01", freq="D")
DATA = HERE / "intermediate" / "apr01_sep01"

import calc

calc.EVENT_DATES = WINDOW
calc.OUT = DATA
calc.main()

import calc_climatology_anomaly as clim

clim.calc.EVENT_DATES = WINDOW
clim.OUT = DATA
clim.RAW_DAILY = DATA / "high_value_box_boundary_transport_daily_20250618_20250901.csv"
clim.SAMPLES_PARTIAL = DATA / "high_value_box_boundary_baseline_samples_1994_2023.partial.csv"
clim.SAMPLES = DATA / "high_value_box_boundary_baseline_samples_1994_2023.csv"
clim.CLIM_DAILY = (
    DATA / "high_value_box_boundary_transport_daily_raw_climatology_anomaly_20250618_20250901.csv"
)
clim.QC = DATA / "high_value_box_boundary_climatology_qc.json"
clim.PROGRESS = DATA / "high_value_box_boundary_climatology_progress.json"
clim.main()

import verify_climatology_anomaly as verify

verify.DATA = DATA
verify.SAMPLES = DATA / "high_value_box_boundary_baseline_samples_1994_2023.csv"
verify.DAILY = (
    DATA / "high_value_box_boundary_transport_daily_raw_climatology_anomaly_20250618_20250901.csv"
)
verify.OUT = DATA / "high_value_box_boundary_climatology_verification.json"
verify.EXPECTED_DATES = WINDOW
verify.main()


import shutil

shutil.copy2(verify.DAILY, DATA / "daily_raw_clim.csv")
shutil.copy2(
    DATA / "high_value_box_boundary_geometry.csv",
    HERE / "intermediate/high_value_box_boundary_geometry.csv",
)
