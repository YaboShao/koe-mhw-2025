"""Fig.S5 · 18 June–1 September 2025. Read the cumulative regional contributions."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
import config
from plot_attribution import plot_attribution

if __name__ == "__main__":
    source = config.DATA_ROOT / "event_hadv_attribution.csv"
    plot_attribution(source, config.OUTPUT_ROOT, "FigS05")
