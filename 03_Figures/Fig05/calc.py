"""Figure 5 · Magnitude of the mean velocity before and during the event."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "common"))

from figure_values import current_speed


def main():
    periods = ["pre_event_full", "event_full"]
    current_speed("mean_current_full_pre_event_and_event.nc", "window", periods, "u_mean", "v_mean")


if __name__ == "__main__":
    main()
