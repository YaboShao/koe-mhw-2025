"""Figure S2 · Mean daily area with positive Z500 anomalies (%)."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "common"))

from figure_values import annual


def main():
    values = annual("Z500_interannual_event_20250618_20250901.csv", "event_mean_daily_positive_anomaly_coverage_pct")
    print("2025 departure from the 1994–2023 mean", values.at[2025] - values.loc[1994:2023].mean())


if __name__ == "__main__":
    main()
