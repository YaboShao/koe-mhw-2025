"""Render Fig. 1d from the formal user-selected MLHB display table."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fig01_common import (
    DATA_ROOT,
    finish_axes,
)
import matplotlib.pyplot as plt


SOURCE = DATA_ROOT / "Figure1d_MLHB_display_values.csv"
ORDER = (
    "TENDENCY",
    "QFLUX",
    "QSRF_minus_Qz",
    "QLRF",
    "QLHF",
    "QSHF",
    "HADV",
    "RES_star",
)
LABELS = ("TENDENCY", "QFLUX", "SW", "LW", "LH", "SH", "HADV", "RES")
TERM_COLORS = (
    "#1b1b1b",
    "#e68600",
    "#eeb000",
    "#55a630",
    "#3366cc",
    "#7b2cbf",
    "#008b8b",
    "#6f6f6f",
)


def _read_formal_display_values() -> np.ndarray:
    table = pd.read_csv(SOURCE)
    selected = table.loc[table.quantity.eq("anomaly") & table.stage_id.eq("event")].set_index(
        "term"
    )
    if set(selected.index) != set(ORDER):
        raise RuntimeError("Unexpected MLHB display terms")
    if selected.loc["RES_star", "definition"] != "COV + HDIF + VDIF + ENT + RES":
        raise RuntimeError("Unexpected RES* definition")
    return selected.loc[list(ORDER), "mean_degC_day"].to_numpy(dtype=float)


def draw_panel_d(
    ax: plt.Axes,
    *,
    ylabels_inside_left: bool = False,
    final_canvas: bool = False,
) -> dict[str, plt.Axes]:
    """Draw the formal event-period anomaly bars into supplied main axes."""
    vector = _read_formal_display_values() * 100.0
    y = np.arange(len(ORDER))
    bars = ax.barh(
        y,
        vector,
        height=0.70,
        color=TERM_COLORS,
        edgecolor="0.18",
        linewidth=0.35,
        zorder=3,
    )
    limit = max(0.5, float(np.abs(vector).max()) * 1.40)
    if final_canvas:
        ax.set_xlim(-5.5, 5.5)
        ax.set_xticks([-4.0, -2.0, 0.0, 2.0, 4.0])
    elif ylabels_inside_left:
        ax.set_xlim(-8.0, 5.3)
    else:
        ax.set_xlim(-limit, limit)
    ax.axvline(0.0, color="0.18", linewidth=0.85, zorder=4)
    ax.grid(axis="x", color="0.88", linewidth=0.55, zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels(LABELS)
    if ylabels_inside_left:
        ax.tick_params(axis="y", labelleft=True, pad=-4)
        for tick_label in ax.get_yticklabels():
            tick_label.set_horizontalalignment("left")
    ax.set_xlabel(r"$10^{-2}$ °C day$^{-1}$", labelpad=1)
    ax.set_title("")
    ax.invert_yaxis()
    finish_axes(ax)
    if final_canvas:
        ax.tick_params(axis="y", which="both", direction="in")

    offset = (0.005 if final_canvas else 0.045) * (5.0 if final_canvas else limit)
    for bar, value in zip(bars, vector, strict=True):
        label_x = value + offset if value >= 0 else value - offset
        ax.text(
            label_x,
            bar.get_y() + bar.get_height() / 2,
            f"{value:+.2f}",
            ha="left" if value >= 0 else "right",
            va="center",
            fontsize=7.5,
            clip_on=False,
        )
    return {"mlhb": ax}
