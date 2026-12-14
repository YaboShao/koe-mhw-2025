"""Figure 1b,d · JJAS activity, area fraction and the reported residual (Eqs. 1 and 3)."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "common"))
sys.path.insert(0, str(ROOT / "02_Equations"))

import numpy as np
import pandas as pd
from config import DATA_ROOT
from figure_values import annual
from eq03_heat_budget import combined_residual


def main():
    # Panel b uses units of 10⁸ °C km² day for activity and % for area fraction.
    annual(
        "Figure1c_annual_cumulative_MHW_activity_1994_2025.csv",
        "JJAS_cumulative_MHW_activity_degC_km2_day",
        factor=1e-8,
    )
    annual(
        "Figure1c_annual_MHW_area_fraction_1994_2025_glorys.csv",
        "JJAS_mean_daily_MHW_area_fraction",
        factor=100,
    )

    # Panel d groups COV, HDIF, VDIF, ENT and RES after each regional mean.
    # The valid ocean area can differ between terms in daily_budget.py.
    source = ROOT / "01_Data/Heat_budget/regional_tables/stage_means.csv"
    means = pd.read_csv(source)
    display = pd.read_csv(DATA_ROOT / "Figure1d_MLHB_display_values.csv")
    target = display.set_index(["quantity", "stage_id", "term"]).mean_degC_day
    for (quantity, stage), group in means.groupby(["quantity", "stage_id"], sort=False):
        value = combined_residual(group.set_index("term"))
        shown = target.at[(quantity, stage, "RES_star")]
        np.testing.assert_allclose(value, shown, rtol=0, atol=1e-12)
        print(quantity, stage, "RES (°C/day)", value)


if __name__ == "__main__":
    main()
