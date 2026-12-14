"""Make the event-period two-region plot input from saved daily anomalies.

Inputs are the standardized high-value and non-high-value daily heat-budget
anomaly tables, with columns date, TENDENCY, QFLUX, HADV, RES_recomputed.
The 76 daily rates (°C day-1) are summed with one-day time steps. RES is the
existing reduced-budget residual, TENDENCY - QFLUX - HADV. No raw source data,
mixed-layer-depth calculation, or heat-budget production is run here.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EVENT_START = "2025-06-18"
EVENT_END = "2025-09-01"
COMPONENTS = ("TENDENCY", "QFLUX", "HADV", "RES")


def read_daily(path: Path) -> pd.DataFrame:
    daily = pd.read_csv(path, parse_dates=["date"]).rename(columns={"RES_recomputed": "RES"})
    required = {"date", *COMPONENTS}
    if not required.issubset(daily.columns):
        raise ValueError(f"{path} lacks required columns: {required - set(daily.columns)}")
    event = daily.loc[daily.date.between(EVENT_START, EVENT_END)].copy()
    expected = pd.date_range(EVENT_START, EVENT_END, freq="D")
    if not pd.DatetimeIndex(event.date).equals(expected):
        raise ValueError(f"{path} must contain every event day exactly once in date order")
    if not np.isfinite(event[list(COMPONENTS)].to_numpy(dtype=float)).all():
        raise ValueError(f"{path} contains a missing or nonfinite anomaly")
    if not np.allclose(event.RES, event.TENDENCY - event.QFLUX - event.HADV, rtol=0, atol=1e-10):
        raise ValueError(f"{path} does not satisfy the reduced heat-budget closure")
    return event


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--high-daily", type=Path, required=True)
    parser.add_argument("--non-high-daily", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for region, path in [("high-value", args.high_daily), ("non-high-value", args.non_high_daily)]:
        event = read_daily(path)
        for component in COMPONENTS:
            rows.append(
                {
                    "region": region,
                    "component": component,
                    "cumulative_anomaly_degC": float(event[component].sum()),
                    "start_date": EVENT_START,
                    "end_date": EVENT_END,
                }
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(args.output)


if __name__ == "__main__":
    main()
