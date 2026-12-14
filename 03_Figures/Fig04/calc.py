"""Fig04 · Reconstruct cumulative horizontal advection for 1 April–17 June 2025 (Eq. 8)."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "common"))
sys.path.insert(0, str(ROOT / "02_Equations"))

import numpy as np
from figure_values import contributions
from eq08_advection_anomaly import contribution_anomaly


def main():
    bars = contributions("cumulative_hadv_attribution.csv")
    # Compare the direct anomaly with the sum of the four physical contributions.
    anomaly = contribution_anomaly(bars.HADV_2025, bars.HADV_clim)
    total = bars.BASE + bars.DYN + bars.THERM + bars.NONLINEAR
    np.testing.assert_allclose(anomaly, bars.HADV_anom, rtol=0, atol=1e-12)
    np.testing.assert_allclose(total, bars.HADV_anom, rtol=0, atol=1e-12)
    print(bars[["HADV_anom", "BASE", "DYN", "THERM", "NONLINEAR"]])


if __name__ == "__main__":
    main()
