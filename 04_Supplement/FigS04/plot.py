"""Fig.S4 · 1 April–17 June 2025. Read the cumulative regional contributions."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
import config
from plot_directions import plot_directions

if __name__ == "__main__":
    source = config.DATA_ROOT / "cumulative_hadv_attribution.csv"
    plot_directions(source, config.OUTPUT_ROOT, "FigS04")
