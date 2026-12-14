"""Shared figure typography and heat-budget colours."""
from __future__ import annotations

import matplotlib as mpl
from paper_style import apply_paper_style


COLORS = {
    "TENDENCY": "#1b1b1b",
    "QFLUX": "#e68600",
    "HADV": "#008b8b",
    "RES_recomputed": "#6f6f6f",
    "SST": "#171717",
    "CLIMATOLOGY": "#25894b",
    "THRESHOLD": "#ef9200",
    "EVENT_SHADE": "#9ecae1",
}


def apply_word_style() -> None:
    """Apply the manuscript-wide 9/8 pt style to the supporting plots."""
    apply_paper_style()
    mpl.rcParams["axes.unicode_minus"] = False
