# Figure S7: January–August surface current maps
#
# Direct standardized inputs:
# - surface_current_pre_event_event_Jan_Aug_2025.nc
#
# Plotting only; no raw-data preprocessing.
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[1] / "common"))
import config
from paper_style import apply_paper_style
from current_maps import load_current, render_support


def main() -> None:
    apply_paper_style()
    data, lon, lat, land, coast = load_current()
    config.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(
        {
            "font.family": "Arial",
            "font.size": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.labelsize": 8,
            "axes.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    ):
        render_support(data, lon, lat, land, coast)


if __name__ == "__main__":
    main()
