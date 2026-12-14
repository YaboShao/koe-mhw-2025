"""Figure S3 · Total cloud cover anomaly (percentage points)."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "common"))

from figure_values import annual


def main():
    values = annual("TCC_interannual_event_20250618_20250901.csv", "event_mean_tcc_anomaly_percentage_points")
    print("2025 departure from the 1994–2023 mean", values.at[2025] - values.loc[1994:2023].mean())


if __name__ == "__main__":
    main()
