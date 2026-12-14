"""Verify complete baseline samples and derived high-value boundary anomalies."""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "intermediate"
SAMPLES = DATA / "high_value_box_boundary_baseline_samples_1994_2023.csv"
DAILY = (
    DATA / "high_value_box_boundary_transport_daily_raw_climatology_anomaly_20250618_20250901.csv"
)
OUT = DATA / "high_value_box_boundary_climatology_verification.json"

EXPECTED_DATES = pd.date_range("2025-06-18", "2025-09-01")


def main() -> None:
    samples = pd.read_csv(SAMPLES)
    daily = pd.read_csv(DAILY, parse_dates=["date"])
    counts = samples.groupby(["calendar_date", "box_id", "boundary"]).size()
    if len(samples) != 30 * 8 * len(EXPECTED_DATES) or counts.min() != 30 or counts.max() != 30:
        raise RuntimeError("Historical baseline is incomplete")
    if len(daily) != 8 * len(EXPECTED_DATES) or daily.missing_cell_fraction.max() != 0:
        raise RuntimeError("Anomaly daily product is incomplete")
    if not pd.DatetimeIndex(sorted(daily.date.unique())).equals(EXPECTED_DATES):
        raise RuntimeError("Daily calendar differs from requested window")
    if daily.groupby(["date", "box_id", "boundary"]).size().ne(1).any():
        raise RuntimeError("Duplicate daily boundaries")
    ovt_rhs = daily.OVT_signed_Sv - daily.OVT_signed_clim_Sv
    oht_rhs = daily.OHT_signed_PW - daily.OHT_signed_clim_PW
    e1 = (daily.OVT_anomaly_Sv - ovt_rhs).abs()
    e2 = (daily.OHT_anomaly_PW - oht_rhs).abs()
    # CSV decimal serialisation can change the final binary bit.  Bound the
    # comparison by IEEE-754 round-off at the magnitude of each subtraction;
    # this is not a scientific tolerance.
    b1 = (
        16
        * np.finfo(float).eps
        * np.maximum(1.0, np.maximum(daily.OVT_signed_Sv.abs(), daily.OVT_signed_clim_Sv.abs()))
    )
    b2 = (
        16
        * np.finfo(float).eps
        * np.maximum(1.0, np.maximum(daily.OHT_signed_PW.abs(), daily.OHT_signed_clim_PW.abs()))
    )
    if bool((e1 > b1).any()) or bool((e2 > b2).any()):
        raise RuntimeError("Anomaly arithmetic exceeds CSV floating-point round-off")
    result = {
        "status": "PASS",
        "baseline_samples": int(len(samples)),
        "daily_rows": int(len(daily)),
        "max_abs_ovt_anomaly_error_Sv": float(e1.max()),
        "max_abs_oht_anomaly_error_PW": float(e2.max()),
        "max_ovt_roundoff_bound_Sv": float(b1.max()),
        "max_oht_roundoff_bound_PW": float(b2.max()),
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
