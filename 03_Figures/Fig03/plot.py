# Figure 3: pre-event excess and high-value regions
#
# Direct standardized inputs:
# - pre_event_mean_sst_minus_threshold_20250401_20250617.nc
# - pre_event_mean_sst_minus_threshold_summary.json
# - mean_mhw_intensity_event_20250618_20250901.nc
# - box_sst_20241201_20250930.csv
# - F3C_high_vs_nonhigh_pre_event_cumulative_HB_anomaly_values.csv
#
# Plotting only; no raw-data preprocessing.
"""Render Fig. 3 from standardized SST, MHW and heat-budget products.

One Matplotlib canvas renders all five panels.  This script reads packaged
calculation products only; it performs no MHW detection or heat-budget work.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapefile
import xarray as xr
from matplotlib.collections import PatchCollection
from matplotlib.colorbar import Colorbar
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import FixedLocator, MultipleLocator


HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]
PAPER = PACKAGE
sys.path.insert(0, str(PAPER))
sys.path.insert(0, str(PAPER / "common"))
import config  # noqa: E402

INTERMEDIATE = config.DATA_ROOT
OUTPUT = config.OUTPUT_ROOT / "Fig03.png"
# The cartographic asset used by the existing formal map scripts is read-only.
LAND = config.NATURAL_EARTH_10M_LAND
sys.path.insert(0, str(PAPER / "common"))
from paper_style import apply_paper_style, cm_to_inch, style_colorbar, style_legend  # noqa: E402


def _require(path: Path) -> Path:
    if path is None or not path.is_file():
        raise FileNotFoundError(f"Required formal input is missing: {path}")
    return path


def _load_products():
    margin_path = _require(INTERMEDIATE / "pre_event_mean_sst_minus_threshold_20250401_20250617.nc")
    summary_path = _require(INTERMEDIATE / "pre_event_mean_sst_minus_threshold_summary.json")
    intensity_path = _require(INTERMEDIATE / "mean_mhw_intensity_event_20250618_20250901.nc")
    series_path = _require(INTERMEDIATE / "box_sst_20241201_20250930.csv")
    bars_path = _require(
        INTERMEDIATE / "F3C_high_vs_nonhigh_pre_event_cumulative_HB_anomaly_values.csv"
    )
    _require(LAND)

    with xr.open_dataset(margin_path) as ds:
        if (str(ds.attrs.get("period_start")), str(ds.attrs.get("period_end"))) != (
            config.PRE_EVENT_START,
            config.PRE_EVENT_END,
        ):
            raise ValueError("Pre-event map dates disagree with formal config")
        margin = ds["mean_sst_minus_threshold_degC"].load()
    with xr.open_dataset(intensity_path) as ds:
        if ds.attrs.get("period") != f"{config.EVENT_START}/{config.EVENT_END}":
            raise ValueError("MHW intensity dates disagree with formal config")
        intensity = ds["mean_mhw_intensity_eventnorm_degC"].load()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary["period"] != [config.PRE_EVENT_START, config.PRE_EVENT_END]:
        raise ValueError("Pre-event map summary dates disagree with formal config")

    series = pd.read_csv(series_path, parse_dates=["date"])
    expected_columns = {"date"} | {
        f"box_{region}_{variable}_degC"
        for region in ("high_value", "non_high_value")
        for variable in ("sst", "climatology", "threshold")
    }
    if set(series) != expected_columns:
        raise ValueError(f"Unexpected SST series columns: {list(series)}")
    expected_dates = pd.date_range("2024-12-01", "2025-09-30", freq="D")
    if not series.date.equals(pd.Series(expected_dates)) or series.isna().any().any():
        raise ValueError("SST series has missing dates or values")

    bars = pd.read_csv(bars_path)
    components = ("TENDENCY", "QFLUX", "HADV", "RES")
    expected_pairs = {
        (region, component)
        for region in ("high-value", "non-high-value")
        for component in components
    }
    if set(zip(bars.region, bars.component)) != expected_pairs or len(bars) != 8:
        raise ValueError("Heat-budget bar intermediate does not contain the formal eight values")
    if not (
        (bars.start_date == config.PRE_EVENT_START) & (bars.end_date == config.PRE_EVENT_END)
    ).all():
        raise ValueError("Heat-budget bar dates disagree with formal config")
    if bars.cumulative_anomaly_degC.isna().any():
        raise ValueError("Heat-budget bar values contain missing values")
    return margin, intensity, summary, series, bars


def _land_patches(wide: bool) -> list[Polygon]:
    patches: list[Polygon] = []
    lon_min, lon_max, lat_min, lat_max = (120, 240, 20, 60) if wide else (145, 180, 32, 45)
    for shape in shapefile.Reader(str(LAND)).shapes():
        x0, y0, x1, y1 = shape.bbox
        if y1 < lat_min or y0 > lat_max:
            continue
        parts = list(shape.parts) + [len(shape.points)]
        for start, end in zip(parts[:-1], parts[1:]):
            if end - start < 3:
                continue
            points = np.asarray(shape.points[start:end], dtype=float)
            for candidate in (points, np.column_stack((points[:, 0] + 360, points[:, 1]))):
                if candidate[:, 0].max() >= lon_min and candidate[:, 0].min() <= lon_max:
                    patches.append(Polygon(candidate, closed=True))
    return patches


def _title(ax, value: str) -> None:
    ax.set_title(value, loc="left", pad=3, fontsize=9, fontweight="bold")


def _map_axes(ax, *, wide: bool) -> None:
    ax.add_collection(
        PatchCollection(
            _land_patches(wide), facecolor="#b8b8b8", edgecolor="#505050", linewidth=0.25, zorder=3
        )
    )
    if wide:
        ax.set_xlim(config.DISPLAY_LON_MIN, config.DISPLAY_LON_MAX)
        ax.set_ylim(config.DISPLAY_LAT_MIN, config.DISPLAY_LAT_MAX)
        longitudes = np.arange(120, 241, 20)
        ax.set_xticks(
            longitudes,
            [
                f"{value}°E" if value < 180 else "180°" if value == 180 else f"{360 - value}°W"
                for value in longitudes
            ],
        )
        ax.set_yticks([20, 30, 40, 50, 60], ["20°N", "30°N", "40°N", "50°N", "60°N"])
        ax.set_xticks([130, 150, 170, 190, 210, 230], minor=True)
        ax.set_yticks([25, 35, 45, 55], minor=True)
    else:
        ax.set_xlim(config.REGION_LON_MIN, config.REGION_LON_MAX)
        ax.set_ylim(config.REGION_LAT_MIN, config.REGION_LAT_MAX)
        xticks = [150, 160, 170, 180]
        ax.set_xticks(xticks, [f"{value}°E" if value < 180 else "180°" for value in xticks])
        ax.set_xticks([145, 155, 165, 175], minor=True)
        yticks = [32, 35, 40, 45]
        ax.set_yticks(yticks, [f"{value}°N" for value in yticks])
        ax.set_yticks([37.5, 42.5], minor=True)
    ax.tick_params(pad=2)


def _draw_a(fig, ax, cax, margin, summary) -> Colorbar:
    limit = max(
        0.5, np.ceil(max(abs(summary["field_p01_degC"]), abs(summary["field_p99_degC"])) * 2) / 2
    )
    # Fine, symmetric classes follow the reference colourbar.  The two bins
    # straddling zero are pure white without changing any mapped values.
    levels = np.linspace(-limit, limit, 21)
    colours = plt.get_cmap("RdBu_r", len(levels) - 1)(np.arange(len(levels) - 1))
    colours[len(colours) // 2 - 1 : len(colours) // 2 + 1] = (1, 1, 1, 1)
    cmap = ListedColormap(colours)
    cmap.set_under("#053061")
    cmap.set_over("#67001f")
    mesh = ax.pcolormesh(
        margin.lon,
        margin.lat,
        np.ma.masked_invalid(margin.values),
        cmap=cmap,
        norm=BoundaryNorm(levels, cmap.N),
        shading="nearest",
        zorder=1,
    )
    _map_axes(ax, wide=True)
    box = Rectangle(
        (config.REGION_LON_MIN, config.REGION_LAT_MIN),
        config.REGION_LON_MAX - config.REGION_LON_MIN,
        config.REGION_LAT_MAX - config.REGION_LAT_MIN,
        fill=False,
        edgecolor="#d62e2e",
        linewidth=1.3,
        zorder=5,
        label="Study region",
    )
    ax.add_patch(box)
    style_legend(ax.legend(handles=[box], loc="upper right", borderpad=0.3, handlelength=1.5))
    _title(ax, "(a) Pre-event SST − 90th threshold")
    ticks = [-limit, -limit / 2, 0, limit / 2, limit]
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=ticks, extend="both")
    cb.set_ticklabels([f"{value:g}" for value in ticks])
    style_colorbar(cb)
    cb.ax.xaxis.set_minor_locator(FixedLocator(levels[1:-1]))
    cb.ax.tick_params(axis="x", which="minor", length=1.1, width=0.4)
    return cb


def _draw_b(fig, ax, cax, intensity) -> Colorbar:
    levels = np.arange(0, 5.5, 0.5)
    cmap = ListedColormap(
        [
            "#ffffff",
            "#fff8de",
            "#fff3c4",
            "#fee3a0",
            "#fdca77",
            "#fcb05b",
            "#f58b43",
            "#e66b2d",
            "#cf4f20",
            "#b83d18",
        ]
    )
    cmap.set_over("#8f2d12")
    mesh = ax.pcolormesh(
        intensity.lon,
        intensity.lat,
        np.ma.masked_invalid(intensity.values),
        cmap=cmap,
        norm=BoundaryNorm(levels, cmap.N),
        shading="nearest",
        zorder=1,
    )
    _map_axes(ax, wide=False)
    for (name, lon0, lon1, lat0, lat1), color in zip(
        config.HIGH_VALUE_BOXES, ("#7b1fa2", "#00838f")
    ):
        box = Rectangle(
            (lon0, lat0),
            lon1 - lon0,
            lat1 - lat0,
            fill=False,
            edgecolor=color,
            linewidth=1.5,
            zorder=5,
            label=name.split("_")[0].title(),
        )
        ax.add_patch(box)
    _title(ax, "(b) Event-mean MHW intensity")
    cb = fig.colorbar(
        mesh, cax=cax, orientation="horizontal", ticks=[0, 1, 2, 3, 4, 5], extend="max"
    )
    cb.set_ticklabels(["0", "1", "2", "3", "4", "5"])
    style_colorbar(cb)
    cb.ax.xaxis.set_minor_locator(FixedLocator([0.5, 1.5, 2.5, 3.5, 4.5]))
    cb.ax.tick_params(axis="x", which="minor", length=1.1, width=0.4)
    return cb


def _append_colorbar_unit(fig, cb: Colorbar) -> None:
    """Put the temperature unit on the final numeric tick's baseline."""
    from paper_style import append_unit_to_tick

    append_unit_to_tick(fig, cb.ax.get_xticklabels()[-1], "°C", gap_points=2.0)


def _draw_series(ax, series, prefix: str, title: str, show_region_labels: bool, y_limits) -> None:
    pre_start = pd.Timestamp(config.PRE_EVENT_START)
    event_start = pd.Timestamp(config.EVENT_START)
    event_end = pd.Timestamp(config.EVENT_END)
    ax.axvspan(pre_start, event_start, facecolor="0.75", alpha=0.22, zorder=0, label="Pre-event")
    ax.axvspan(
        event_start,
        event_end + pd.Timedelta(days=1),
        facecolor="#9ecae1",
        alpha=0.25,
        zorder=0,
        label="MHW event",
    )
    sst = series[f"{prefix}_sst_degC"]
    threshold = series[f"{prefix}_threshold_degC"]
    ax.fill_between(
        series.date,
        threshold,
        sst,
        where=series.date.between(event_start, event_end) & (sst > threshold),
        color="#E86A92",
        alpha=0.58,
        linewidth=0,
        zorder=1,
        label="SST > 90th",
    )
    ax.plot(series.date, sst, color="#1b1b1b", linewidth=0.9, label="Daily SST", zorder=3)
    ax.plot(
        series.date,
        series[f"{prefix}_climatology_degC"],
        color="#238b45",
        linewidth=0.9,
        label="Climatology",
        zorder=2,
    )
    ax.plot(
        series.date,
        threshold,
        color="#f39c12",
        linestyle="--",
        linewidth=0.9,
        label="90th threshold",
        zorder=2,
    )
    for boundary in (pre_start, event_start, event_end + pd.Timedelta(days=1)):
        ax.axvline(boundary, color="#666666", linestyle=(0, (4, 3)), linewidth=0.65, zorder=4)
    ax.set_xlim(pd.Timestamp("2024-12-01"), pd.Timestamp("2025-09-30"))
    ax.set_ylim(*y_limits)
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.yaxis.set_minor_locator(MultipleLocator(2.5))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.set_ylabel("°C", labelpad=1)
    ax.tick_params(pad=2)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.45)
    _title(ax, title)
    if show_region_labels:
        pre_middle = pre_start + (event_start - pre_start) / 2
        event_middle = event_start + (event_end + pd.Timedelta(days=1) - event_start) / 2
        ax.text(
            pre_middle,
            0.57,
            "Pre-event",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="center",
            fontsize=8,
            linespacing=0.9,
            color="#606060",
        )
        ax.text(
            event_middle,
            0.20,
            "MHW\nevent",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="center",
            fontsize=8,
            linespacing=0.9,
            color="#2171b5",
        )


def _draw_e(ax, bars) -> None:
    components = ("TENDENCY", "QFLUX", "HADV", "RES")
    x = np.arange(len(components))
    width = 0.37
    for index, (region, color) in enumerate(
        (("high-value", "#e7b88e"), ("non-high-value", "#9ecae1"))
    ):
        values = (
            bars.loc[bars.region == region]
            .set_index("component")
            .loc[list(components), "cumulative_anomaly_degC"]
        )
        drawn = ax.bar(
            x + (index - 0.5) * width,
            values.to_numpy(),
            width=width,
            color=color,
            edgecolor="#555555",
            linewidth=0.35,
            label=region,
            zorder=2,
        )
        for component, rect, value in zip(components, drawn, values):
            center = rect.get_x() + rect.get_width() / 2
            label_x = center
            if component == "TENDENCY" and region == "non-high-value":
                label_x += 0.05
            elif component == "QFLUX" and region == "high-value":
                label_x -= 0.05
            label_y = value + 0.045 if value >= 0 else value - 0.05
            ax.text(
                label_x,
                label_y,
                f"{value:#.2g}",
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=8,
            )
    ax.axhline(0, color="0.15", linewidth=0.9, zorder=3)
    ax.grid(axis="y", color="0.88", linewidth=0.5, zorder=0)
    ax.set_ylim(
        min(-0.8, float(bars.cumulative_anomaly_degC.min()) - 0.3),
        max(1.12, float(bars.cumulative_anomaly_degC.max()) + 0.34),
    )
    ax.set_xlim(-0.58, len(components) - 0.42)
    ax.set_xticks(x, components)
    ax.set_ylabel("Cumulative (°C)", labelpad=1)
    ax.tick_params(pad=2)
    _title(ax, "(e) Pre-event MLHB anomalies")
    style_legend(ax.legend(loc="lower left", borderpad=0.3, handlelength=1.5))


def main() -> None:
    margin, intensity, summary, series, bars = _load_products()
    apply_paper_style()
    plt.rcParams["font.family"] = "Arial"
    fig = plt.figure(figsize=cm_to_inch(16, 10.6), dpi=180, facecolor="white")
    # The 16 cm canvas is fixed.  All main axes and colorbars are 2.5% wider
    # around the canvas centre to balance the outer margins without cropping.
    # Vertical panel sizes and the c/d spacing are retained.
    axes = {
        "a": fig.add_axes([0.06950, 0.72552, 0.410, 0.22928]),
        "b": fig.add_axes([0.59225, 0.72552, 0.369, 0.22928]),
        "c": fig.add_axes([0.06950, 0.36260, 0.410, 0.19484]),
        "d": fig.add_axes([0.06950, 0.11768, 0.410, 0.19484]),
        "e": fig.add_axes([0.59225, 0.11768, 0.369, 0.43976]),
    }
    colorbar_height = 0.16 / 10.6
    cbar_a = fig.add_axes([0.06950, 0.66075, 0.410, colorbar_height])
    cbar_b = fig.add_axes([0.59225, 0.66075, 0.369, colorbar_height])
    colorbar_a = _draw_a(fig, axes["a"], cbar_a, margin, summary)
    colorbar_b = _draw_b(fig, axes["b"], cbar_b, intensity)
    series_values = series[[column for column in series if column.endswith("_degC")]].to_numpy(
        dtype=float
    )
    low, high = float(np.nanmin(series_values)), float(np.nanmax(series_values))
    padding = (high - low) * 0.07
    y_limits = (low - padding, high + padding)
    _draw_series(axes["c"], series, "box_high_value", "(c) High-value region SST", True, y_limits)
    _draw_series(
        axes["d"], series, "box_non_high_value", "(d) Non-high-value region SST", True, y_limits
    )
    axes["c"].sharex(axes["d"])
    axes["c"].tick_params(axis="x", labelbottom=False)
    axes["d"].set_xticks(
        pd.to_datetime(
            [
                "2024-12-01",
                "2025-02-01",
                "2025-04-01",
                "2025-06-01",
                "2025-08-01",
            ]
        )
    )
    axes["d"].xaxis.set_minor_locator(mdates.MonthLocator())
    axes["d"].set_xlabel("Date", labelpad=1)
    _draw_e(axes["e"], bars)
    fig.canvas.draw()
    _append_colorbar_unit(fig, colorbar_a)
    _append_colorbar_unit(fig, colorbar_b)
    OUTPUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT, dpi=180, bbox_inches=None, facecolor="white")
    fig.savefig(OUTPUT.with_suffix(".pdf"), bbox_inches=None, facecolor="white")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
