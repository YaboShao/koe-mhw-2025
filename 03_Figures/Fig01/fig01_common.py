"""Shared paths and panel-canvas helpers for the final Fig. 1 plotting layer."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


HERE = Path(__file__).resolve().parent
MANUSCRIPT_FIGURES_ROOT = HERE.parents[1] / "common"
CURRENT_PAPER_ROOT = HERE.parents[1]
sys.path.insert(0, str(CURRENT_PAPER_ROOT))
sys.path.insert(0, str(CURRENT_PAPER_ROOT / "common"))
import config  # noqa: E402

DATA_ROOT = config.DATA_ROOT

if str(MANUSCRIPT_FIGURES_ROOT) not in sys.path:
    sys.path.insert(0, str(MANUSCRIPT_FIGURES_ROOT))

from paper_style import (  # noqa: E402
    apply_paper_style,
    cm_to_inch,
    style_colorbar,
    style_legend,
)


PANEL_CANVAS_WIDTH_CM = 7.8
PANEL_CANVAS_HEIGHT_CM = 6.5
INTER_PANEL_GAP_CM = 0.4
PREVIEW_ROW_GAP_CM = 0.25


def finish_axes(ax: plt.Axes) -> None:
    """Apply the shared thin-spine/tick treatment after panel construction."""
    for spine in ax.spines.values():
        spine.set_linewidth(mpl.rcParams["axes.linewidth"])
    ax.tick_params(which="both", direction="out")


__all__ = [
    "CURRENT_PAPER_ROOT",
    "DATA_ROOT",
    "HERE",
    "INTER_PANEL_GAP_CM",
    "PANEL_CANVAS_HEIGHT_CM",
    "PANEL_CANVAS_WIDTH_CM",
    "PREVIEW_ROW_GAP_CM",
    "apply_paper_style",
    "cm_to_inch",
    "config",
    "finish_axes",
    "style_colorbar",
    "style_legend",
]
