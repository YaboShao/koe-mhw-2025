"""Render Fig. 1c from the formal regional SST/climatology/threshold table."""

from __future__ import annotations

import matplotlib.dates as mdates
import pandas as pd

from fig01_common import (
    DATA_ROOT,
    config,
    finish_axes,
    style_legend,
)
import matplotlib.pyplot as plt


SOURCE = DATA_ROOT / "Figure1b_regional_SST_20241201_20250930.csv"
DISPLAY_START = pd.Timestamp("2025-04-01")
DISPLAY_END = pd.Timestamp("2025-09-30")
EVENT_START = pd.Timestamp(config.EVENT_START)
EVENT_END = pd.Timestamp(config.EVENT_END)


def _read_formal_sst() -> pd.DataFrame:
    data = pd.read_csv(SOURCE, parse_dates=["date"])
    data = data.loc[data.date.between(DISPLAY_START, DISPLAY_END)].copy()
    expected = pd.date_range(DISPLAY_START, DISPLAY_END, freq="D")
    if not pd.DatetimeIndex(data.date).equals(expected):
        raise RuntimeError("Regional SST intermediate lacks the complete Apr--Sep window")
    return data


def draw_panel_c(ax: plt.Axes) -> dict[str, plt.Axes]:
    """Draw the April-starting regional SST panel into its supplied axes."""
    data = _read_formal_sst()

    ax.axvspan(
        EVENT_START,
        EVENT_END,
        color="#cfe5f1",
        alpha=0.75,
        linewidth=0,
        label="MHW event",
        zorder=0,
    )
    event_exceedance = data.date.between(EVENT_START, EVENT_END) & (
        data.sst_2025_degC > data.threshold_90th_1994_2023_degC
    )
    ax.fill_between(
        data.date,
        data.threshold_90th_1994_2023_degC,
        data.sst_2025_degC,
        where=event_exceedance,
        color="#f2a7b5",
        alpha=0.70,
        interpolate=True,
        zorder=1,
    )
    ax.plot(
        data.date,
        data.sst_2025_degC,
        color="#171717",
        linewidth=1.35,
        label="2025 SST",
        zorder=4,
    )
    ax.plot(
        data.date,
        data.climatology_1994_2023_degC,
        color="#25894b",
        linewidth=1.25,
        label="Climatology",
        zorder=3,
    )
    ax.plot(
        data.date,
        data.threshold_90th_1994_2023_degC,
        color="#ef9200",
        linewidth=1.25,
        linestyle="--",
        label="90th percentile",
        zorder=3,
    )
    ax.set_xlim(DISPLAY_START, DISPLAY_END)
    ax.set_ylabel("°C", labelpad=0)
    ax.set_xlabel("Date")
    ax.set_title("")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.grid(axis="y", color="0.88", linewidth=0.55, zorder=0)
    finish_axes(ax)
    handles, labels = ax.get_legend_handles_labels()
    order = [
        labels.index(name)
        for name in (
            "2025 SST",
            "Climatology",
            "90th percentile",
            "MHW event",
        )
    ]
    legend = ax.legend(
        [handles[index] for index in order],
        [labels[index] for index in order],
        loc="lower right",
        ncol=1,
        borderpad=0.35,
        labelspacing=0.3,
        columnspacing=0.8,
        handlelength=1.8,
        borderaxespad=0.12,
    )
    style_legend(legend)
    return {"sst": ax}
