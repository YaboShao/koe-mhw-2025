"""Figure S7 · Speed of the monthly mean surface flow from January through August."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "common"))

from figure_values import current_speed


def main():
    months = [f"month_{number:02d}" for number in range(1, 9)]
    current_speed("surface_current_pre_event_event_Jan_Aug_2025.nc", "panel", months, "uo_mean", "vo_mean")


if __name__ == "__main__":
    main()
