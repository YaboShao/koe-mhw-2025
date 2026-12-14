"""Figure 3c · Integrate the four daily anomalies for 1 April–17 June 2025."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
HEAT_BUDGET = ROOT / "01_Data" / "Heat_budget"
sys.path.insert(0, str(ROOT / "common"))
sys.path.insert(0, str(HEAT_BUDGET))

import numpy as np
import pandas as pd
from config import DATA_ROOT
from cumulative_comparison import read_frozen_daily, pre_event_cumulative


def main():
    # Eq. 3 is applied daily before writing each series at 12 significant digits.
    # Integrate that saved daily residual alongside the other three components.
    daily = {}
    for region in ["high-value", "non-high-value"]:
        path = HEAT_BUDGET / "regional_tables" / f"{region}_daily.csv"
        daily[region] = read_frozen_daily(path, region)
    totals = pre_event_cumulative(daily)

    source = DATA_ROOT / "F3C_high_vs_nonhigh_pre_event_cumulative_HB_anomaly_values.csv"
    displayed = pd.read_csv(source)
    key = ["region", "component"]
    actual = totals.set_index(key).cumulative_anomaly_degC
    expected = displayed.set_index(key).cumulative_anomaly_degC
    np.testing.assert_allclose(actual, expected.loc[actual.index], rtol=0, atol=1e-12)
    print(actual.unstack("component")[["TENDENCY", "QFLUX", "HADV", "RES"]])


if __name__ == "__main__":
    main()
