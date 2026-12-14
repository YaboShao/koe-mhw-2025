# Figure S01: Event-calendar mean SW
#
# Direct standardized inputs:
# - S1_SW_event_calendar_1994_2026.csv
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

INPUT = config.DATA_ROOT / "S1_SW_event_calendar_1994_2026.csv"
OUTPUT = config.OUTPUT_ROOT / "FigS01"


def main() -> None:
    if not INPUT.is_file():
        raise FileNotFoundError(f"Required standardized input: {INPUT}")
    apply_word_style()
    data = pd.read_csv(INPUT)
    _annual(
        data,
        "QSRF_minus_Qz_mean",
        "SW (°C/day)",
        "Event-calendar mean SW",
        "#d97706",
        OUTPUT,
        legend_location="upper left",
        shade_sd=True,
        legend_ncol=2,
        legend_clearance=True,
        end_year=2026,
    )


if __name__ == "__main__":
    main()
