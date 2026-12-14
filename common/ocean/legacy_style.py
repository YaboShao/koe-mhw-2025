"""Shared figure typography and heat-budget colours."""

from __future__ import annotations

import matplotlib as mpl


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
    """Use 16-cm-ready typography; CJK falls back to SimSun when available."""

    mpl.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.family": ["Times New Roman", "SimSun", "DejaVu Serif"],
            "font.size": 12,
            "axes.titlesize": 15,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.framealpha": 1.0,
            "axes.unicode_minus": False,
            "axes.linewidth": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
