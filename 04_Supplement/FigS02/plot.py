# Figure S02: Mean daily positive Z500 anomaly coverage
#
# Direct standardized inputs:
# - Z500_interannual_event_20250618_20250901.csv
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
from annual_history import _annual

INPUT = config.DATA_ROOT / "Z500_interannual_event_20250618_20250901.csv"
OUTPUT = config.OUTPUT_ROOT / "FigS02"


def main() -> None:
    if not INPUT.is_file():
        raise FileNotFoundError(f"Required standardized input: {INPUT}")
    apply_word_style()
    data = pd.read_csv(INPUT)
    _annual(
        data,
        "event_mean_daily_positive_anomaly_coverage_pct",
        ">0 Z500 anomaly coverage (%)",
        "Mean daily positive Z500 anomaly coverage",
        "#2171b5",
        OUTPUT,
        legend_location="lower right",
        shade_sd=False,
        legend_ncol=1,
        legend_clearance=False,
        end_year=2026,
    )


if __name__ == "__main__":
    main()
