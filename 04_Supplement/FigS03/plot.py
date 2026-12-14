# Figure S03: Event-period total-cloud-cover anomaly
#
# Direct standardized inputs:
# - TCC_interannual_event_20250618_20250901.csv
#
# Plotting only; no raw-data preprocessing.
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[1] / "common"))
import config
from word_style import apply_word_style
from annual_history_tcc_with2026 import _annual

INPUT = config.DATA_ROOT / "TCC_interannual_event_20250618_20250901.csv"
OUTPUT = config.OUTPUT_ROOT / "FigS03"


def main() -> None:
    if not INPUT.is_file():
        raise FileNotFoundError(f"Required standardized input: {INPUT}")
    apply_word_style()
    data = pd.read_csv(INPUT)
    _annual(
        data,
        "event_mean_tcc_anomaly_percentage_points",
        "TCC anomaly (percentage points)",
        "Event-period total-cloud-cover anomaly",
        "black",
        OUTPUT,
        legend_location="lower left",
        shade_sd=False,
        legend_ncol=1,
        legend_clearance=False,
    )


if __name__ == "__main__":
    main()
