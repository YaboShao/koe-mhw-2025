"""FigS04 · Split the dynamic contribution for 1 April–17 June 2025 (Eq. S1)."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "common"))

import numpy as np
from figure_values import contributions


def main():
    bars = contributions("cumulative_hadv_attribution.csv")
    # Zonal and meridional contributions have already been integrated over depth and time.
    dynamic = bars.DYN_X + bars.DYN_Y
    np.testing.assert_allclose(dynamic, bars.DYN, rtol=0, atol=1e-12)
    print(bars[["DYN", "DYN_X", "DYN_Y"]])


if __name__ == "__main__":
    main()
