"""Render Fig. 1b from the formal JJAS activity and area-fraction tables."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator

from fig01_common import (
    DATA_ROOT,
    finish_axes,
    style_legend,
)
import matplotlib.pyplot as plt


ACTIVITY_SOURCE = DATA_ROOT / "Figure1c_annual_cumulative_MHW_activity_1994_2025.csv"
AREA_SOURCE = DATA_ROOT / "Figure1c_annual_MHW_area_fraction_1994_2025_glorys.csv"
BAR_COLOR = "#285f8f"
LINE_COLOR = "#e68600"
HIGHLIGHT_COLOR = "#c83e3a"


def _read_formal_history() -> pd.DataFrame:
    activity = pd.read_csv(ACTIVITY_SOURCE)
    area = pd.read_csv(AREA_SOURCE)
    expected_years = pd.Index(range(1994, 2027), name="year")
    if not pd.Index(activity.year).equals(expected_years):
        raise RuntimeError("Activity intermediate must contain exactly 1994--2025")
    if not pd.Index(area.year).equals(expected_years):
        raise RuntimeError("Area-fraction intermediate must contain exactly 1994--2025")
    merged = activity.merge(area, on="year", how="inner", validate="one_to_one")
    if len(merged) != 33:
        raise RuntimeError("Historical MHW merge is incomplete")
    return merged


def draw_panel_b(
    ax: plt.Axes, *, label_in_column_gap: bool = False, use_formal_legend: bool = False
) -> dict[str, object]:
    """Draw the dual-axis history panel into its supplied main axes."""
    ax2 = ax.twinx()
    data = _read_formal_history()
    years = data.year.to_numpy()
    activity = data.JJAS_cumulative_MHW_activity_degC_km2_day.to_numpy() / 1e8
    area_fraction = data.JJAS_mean_daily_MHW_area_fraction.to_numpy() * 100.0

    bar_colors = np.where(years == 2025, HIGHLIGHT_COLOR, BAR_COLOR)
    ax.bar(
        years,
        activity,
        width=0.72,
        color=bar_colors,
        edgecolor="none",
        zorder=2,
    )
    ax2.plot(
        years,
        area_fraction,
        color=LINE_COLOR,
        marker="o",
        markersize=2.6,
        linewidth=1.25,
        zorder=4,
    )
    highlight = years == 2025
    ax2.scatter(
        years[highlight],
        area_fraction[highlight],
        color=HIGHLIGHT_COLOR,
        edgecolor="white",
        linewidth=0.6,
        s=34,
        zorder=5,
    )
    if label_in_column_gap:
        # Keep the established compact display ticks without changing either
        # data series or their automatically determined view limits.
        ax.yaxis.set_major_locator(FixedLocator([0, 2, 4, 6, 8]))
        ax2.yaxis.set_major_locator(FixedLocator([0, 10, 20, 30, 40, 50, 60]))

    ax.set_xlim(1993.5, 2026.7)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Year")
    final_labelpad_pt = 8.0 if label_in_column_gap else 4.0
    ax.set_ylabel(r"$10^8$ °C km$^2$ day", color=BAR_COLOR, labelpad=final_labelpad_pt)
    if label_in_column_gap:
        # Keep the unit title beyond the left tick labels, inside the enlarged
        # column gap, rather than pulling either text layer into the data box.
        ax.yaxis.set_label_coords(-0.055, 0.5)
    else:
        ax.yaxis.set_label_coords(0.04, 0.5)
    ax2.set_ylabel("%", color=LINE_COLOR, labelpad=final_labelpad_pt)
    if label_in_column_gap:
        # Put the percent title beyond the right tick labels and outside B.
        ax2.yaxis.set_label_coords(1.11, 0.5)
    else:
        ax2.yaxis.set_label_coords(0.94, 0.5)
    ax.set_title("")
    ax.set_xticks([1994, 2000, 2005, 2010, 2015, 2020, 2025])
    ax.grid(axis="y", color="0.88", linewidth=0.55, zorder=0)
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax.spines["left"].set_color(BAR_COLOR)
    ax2.spines["right"].set_color(LINE_COLOR)
    ax2.spines["left"].set_visible(False)
    ax.tick_params(
        axis="y",
        colors=BAR_COLOR,
        labelcolor=BAR_COLOR,
        pad=3.5,
    )
    ax2.tick_params(
        axis="y",
        colors=LINE_COLOR,
        labelcolor=LINE_COLOR,
        pad=3.5 if label_in_column_gap else -3.5,
    )
    finish_axes(ax)
    finish_axes(ax2)
    if use_formal_legend:
        legend = ax.legend(
            handles=[
                Patch(facecolor=BAR_COLOR, edgecolor="none", label="Cumulative activity"),
                Line2D([], [], color=LINE_COLOR, linewidth=1.25, label="Mean area fraction"),
            ],
            loc="upper left",
            borderpad=0.22,
            labelspacing=0.22,
            handlelength=1.3,
            handletextpad=0.35,
            borderaxespad=0.3,
        )
        style_legend(legend)
    else:
        ax.text(
            0.025,
            0.97,
            "Bars | activity\nLine | area fraction",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=6.2,
            color="0.40",
            linespacing=1.1,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.1},
        )
        legend = None
    return {"bars": ax, "line": ax2, "legend": legend}
