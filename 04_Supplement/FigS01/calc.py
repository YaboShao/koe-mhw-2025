"""Figure S1 · Shortwave warming retained in the mixed layer (°C/day, Eqs. 5–6)."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "common"))

from figure_values import annual


def main():
    values = annual("S1_SW_event_calendar_1994_2026.csv", "QSRF_minus_Qz_mean")
    print("2025 departure from the 1994–2023 mean", values.at[2025] - values.loc[1994:2023].mean())


if __name__ == "__main__":
    main()
