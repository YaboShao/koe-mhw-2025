"""Figure 6 · Seasonal PDO index and March, pre-event and event current speeds."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "common"))

import numpy as np
import pandas as pd
from config import DATA_ROOT
from figure_values import current_speed


def main():
    pdo = pd.read_csv(DATA_ROOT / "pdo_jjas_lm_1994_2026.csv").set_index("year")
    months = ["pdo_jun", "pdo_jul", "pdo_aug", "pdo_sep"]
    jjas = pdo[months].mean(axis=1, skipna=False)
    np.testing.assert_allclose(jjas, pdo.pdo_jjas, rtol=0, atol=1e-12)
    print("2025 JJAS PDO", jjas.at[2025])

    periods = ["month_03", "pre_event", "event"]
    current_speed("surface_current_pre_event_event_Jan_Aug_2025.nc", "panel", periods, "uo_mean", "vo_mean")


if __name__ == "__main__":
    main()
