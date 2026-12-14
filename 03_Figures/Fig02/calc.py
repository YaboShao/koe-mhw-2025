"""Figure 2a · Event-calendar surface shortwave radiation (W/m²)."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "common"))

from figure_values import annual


def main():
    values = annual("QSRF_raw_Wm2_same_calendar_window_1994_2025.csv", "QSRF_raw_Wm2_mean")
    print("2025 departure from the 1994–2023 mean", values.at[2025] - values.loc[1994:2023].mean())


if __name__ == "__main__":
    main()
