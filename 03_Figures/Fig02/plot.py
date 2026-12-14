# Figure 2: QSRF, Z500 and TCC
#
# Direct standardized inputs:
# - QSRF_raw_Wm2_same_calendar_window_1994_2025.csv
# - QSRF_event_mean_anomaly_20250618_20250901_vs_1994_2023.nc
# - Z500_map_field_JJAS_2025.nc
# - TCC_map_field_event_2025_large_domain.nc
#
# Plotting only; no raw-data preprocessing.
"""Render Fig. 2 on one canvas from existing standardized intermediates.

The large-domain TCC field is required. This script never substitutes the
regional TCC field or reads raw meteorological data.
"""

from __future__ import annotations

from pathlib import Path
import sys

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io import shapereader
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
import xarray as xr


HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
sys.path.insert(0, str(PAPER))
sys.path.insert(0, str(PAPER / "common"))

import config  # noqa: E402
from paper_style import (  # noqa: E402
    COLORBAR_TICK_SIZE_PT,
    MINOR_TICK_LENGTH_PT,
    MINOR_TICK_WIDTH_PT,
    TITLE_SIZE_PT,
    apply_paper_style,
    cm_to_inch,
    style_colorbar,
    style_legend,
)


DATA = config.DATA_ROOT
OUTPUT = config.OUTPUT_ROOT / "Fig02.png"
HISTORY = DATA / "QSRF_raw_Wm2_same_calendar_window_1994_2025.csv"
Z500 = DATA / "Z500_map_field_JJAS_2025.nc"
TCC = DATA / "TCC_map_field_event_2025_large_domain.nc"
QSRF = DATA / "QSRF_event_mean_anomaly_20250618_20250901_vs_1994_2023.nc"

WIDTH_CM = 16.0
# Crop below the raised (c) legend while retaining the existing top margin.
TOP_CROP_CM = 0.30
BOTTOM_CROP_CM = 0.50
HEIGHT_CM = 10.0 - TOP_CROP_CM - BOTTOM_CROP_CM
PANEL_WIDTH_CM = 6.35
PANEL_HEIGHT_CM = PANEL_WIDTH_CM / 3.0
LEFT_X_CM, RIGHT_X_CM = 1.30, 8.85
TOP_BOTTOM_CM, LOWER_BOTTOM_CM = 6.82, 2.25
CBAR_HEIGHT_CM = 0.16
B_COLORBAR_BOTTOM_CM = 6.38
LOWER_COLORBAR_BOTTOM_CM = 1.50
C_LEGEND_CENTER_Y_CM = 0.81
DATA_CRS = ccrs.PlateCarree()
MAP_CRS = ccrs.PlateCarree(central_longitude=180)
EXTENT = (
    config.DISPLAY_LON_MIN,
    config.DISPLAY_LON_MAX,
    config.DISPLAY_LAT_MIN,
    config.DISPLAY_LAT_MAX,
)
STUDY_BOX = (
    config.REGION_LON_MIN,
    config.REGION_LAT_MIN,
    config.REGION_LON_MAX - config.REGION_LON_MIN,
    config.REGION_LAT_MAX - config.REGION_LAT_MIN,
)


def add_axes_cm(fig, x, y, width, height, *, projection=None):
    return fig.add_axes(
        [x / WIDTH_CM, (y - BOTTOM_CROP_CM) / HEIGHT_CM, width / WIDTH_CM, height / HEIGHT_CM],
        projection=projection,
    )


def read_inputs():
    for path in (HISTORY, Z500, TCC, QSRF):
        if not path.is_file():
            raise FileNotFoundError(f"Required Fig. 2 intermediate is missing: {path}")
    annual = pd.read_csv(HISTORY)
    if annual.year.astype(int).tolist() != list(range(1994, 2027)):
        raise ValueError("Fig. 2a must contain 1994 through 2025 once each")
    if annual.QSRF_raw_Wm2_mean.isna().any():
        raise ValueError("Fig. 2a QSRF history contains missing values")
    datasets = []
    for path in (Z500, TCC, QSRF):
        with xr.open_dataset(path) as source:
            datasets.append(source.load())
    z500, tcc, qsrf = datasets
    fields = (
        (
            z500,
            (
                "z500_anomaly_event_mean_m",
                "z500_2025_event_mean_m",
                "z500_1994_2023_same_calendar_day_climatology_event_mean_m",
            ),
        ),
        (tcc, ("tcc_anomaly_event_mean_percentage_points",)),
        (qsrf, ("QSRF_event_mean_anomaly",)),
    )
    for ds, names in fields:
        bounds = (
            float(ds.lon.min()),
            float(ds.lon.max()),
            float(ds.lat.min()),
            float(ds.lat.max()),
        )
        if ds is z500:
            # CORe native Gaussian map includes real neighbouring source cells
            # around the viewport. No coordinate relabelling or extrapolation.
            if "CORe" not in str(ds.attrs):
                raise ValueError("Fig. 2c requires the verified CORe standardized map")
            west, east, south, north = bounds
            if not (
                0 <= EXTENT[0] - west < 1
                and 0 <= east - EXTENT[1] < 1
                and 0 <= EXTENT[2] - south < 1
                and 0 <= north - EXTENT[3] < 1
            ):
                raise ValueError(f"CORe native halo does not bracket the viewport: {bounds}")
            if not (np.diff(ds.lon.values) == 0.703125).all():
                raise ValueError("Unexpected CORe native longitude grid")
            if not (np.diff(ds.lat.values) > 0).all():
                raise ValueError("CORe latitude coordinates must be ascending")
        elif bounds != EXTENT:
            raise ValueError(f"Fig. 2 map extent {bounds} differs from config {EXTENT}")
        for name in names:
            if name not in ds or not np.isfinite(ds[name].values).any():
                raise ValueError(f"Fig. 2 map field missing or invalid: {name}")
    return annual, z500, tcc, qsrf


def draw_panel_a(ax, annual):
    year = annual.year.to_numpy()
    value = annual.QSRF_raw_Wm2_mean.to_numpy()
    reference = annual.loc[
        annual.year.between(config.CLIM_START_YEAR, config.CLIM_END_YEAR),
        "QSRF_raw_Wm2_mean",
    ]
    mean, sd = float(reference.mean()), float(reference.std(ddof=0))
    ax.fill_between(
        year, mean - sd, mean + sd, color="#9ca3af", alpha=0.25, label="1994–2023 ±1 SD", zorder=1
    )
    ax.axhline(mean, color="#5e6670", ls="--", lw=0.9, label="1994–2023 mean", zorder=2)
    ax.plot(
        year, value, color="#d97706", marker="o", ms=2.3, lw=1.05, label="Annual value", zorder=3
    )
    ax.scatter(
        [2025],
        [value[year == 2025][0]],
        color="#c83e3a",
        edgecolor="white",
        linewidth=0.55,
        s=34,
        label="2025",
        zorder=5,
    )
    ax.set_xlim(1993.4, 2026.7)
    ax.set_ylim(float(value.min()) - 3.0, float(value.max()) + 4.0)
    ax.set_xticks([1994, 2000, 2005, 2010, 2015, 2020, 2025])
    ax.set_xlabel("Year", labelpad=1)
    ax.set_ylabel("W/m²", labelpad=2)
    ax.grid(axis="y", color="0.86", lw=0.45)
    ax.spines[["top", "right"]].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    order = [2, 3, 1, 0]
    legend = ax.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(0, -0.41, 1, 0),
        mode="expand",
        handlelength=1.5,
        columnspacing=0.9,
        labelspacing=0.25,
        borderpad=0.35,
        borderaxespad=0.0,
    )
    style_legend(legend)


def decorate_map(ax, land):
    ax.set_extent(EXTENT, crs=DATA_CRS)
    ax.add_feature(land, zorder=8)
    ax.coastlines(resolution="10m", linewidth=0.4, color="0.20", zorder=9)
    ax.add_patch(
        Rectangle(
            STUDY_BOX[:2],
            STUDY_BOX[2],
            STUDY_BOX[3],
            fill=False,
            edgecolor="#c51b29",
            lw=1.35,
            transform=DATA_CRS,
            zorder=10,
        )
    )
    ax.set_xticks(np.arange(120, 241, 20), crs=DATA_CRS)
    ax.set_xticks(np.arange(130, 240, 20), minor=True, crs=DATA_CRS)
    ax.set_yticks(np.arange(20, 61, 10), crs=DATA_CRS)
    ax.set_yticks(np.arange(25, 60, 10), minor=True, crs=DATA_CRS)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(axis="both", pad=1)
    ax.tick_params(
        axis="both",
        which="minor",
        direction="out",
        length=MINOR_TICK_LENGTH_PT,
        width=MINOR_TICK_WIDTH_PT,
    )
    ax.gridlines(crs=DATA_CRS, color="0.70", linewidth=0.35, draw_labels=False)


def draw_panel_b(ax, ds, land):
    field = ds.QSRF_event_mean_anomaly
    # Use the requested rounded display limit; values beyond it use end arrows.
    limit = 35.0
    cmap = plt.get_cmap("RdBu_r", 16)
    levels = np.linspace(-limit, limit, 17)
    lon, lat = field.lon.to_numpy(), field.lat.to_numpy()
    lon_display = np.linspace(lon[0], lon[-1], (len(lon) - 1) * 5 + 1)
    lat_display = np.linspace(lat[0], lat[-1], (len(lat) - 1) * 5 + 1)
    anomaly_lon = PchipInterpolator(lon, field.to_numpy(), axis=1)(lon_display)
    anomaly_display = PchipInterpolator(lat, anomaly_lon, axis=0)(lat_display)
    mesh = ax.contourf(
        lon_display,
        lat_display,
        anomaly_display,
        levels=levels,
        cmap=cmap,
        norm=BoundaryNorm(levels, cmap.N, clip=False),
        extend="both",
        transform=DATA_CRS,
        zorder=1,
    )
    decorate_map(ax, land)
    ax.tick_params(axis="x", labelbottom=False)
    region_legend = ax.legend(
        handles=[
            Rectangle(
                (0, 0), 1, 1, fill=False, edgecolor="#c51b29", linewidth=1.35, label="Study region"
            )
        ],
        loc="upper right",
        fontsize=8,
        borderaxespad=0.3,
        borderpad=0.3,
        handlelength=1.5,
    )
    style_legend(region_legend)
    region_legend.set_zorder(20)
    return mesh


def draw_panel_c(ax, ds, land):
    # Display-only PCHIP interpolation of the native ~0.7-degree CORe grid.
    # Both 5880 m contours use original native-grid values and real source halo.
    lon, lat = ds.lon.to_numpy(), ds.lat.to_numpy()
    lon_display = np.linspace(lon[0], lon[-1], (len(lon) - 1) * 5 + 1)
    lat_display = np.linspace(lat[0], lat[-1], (len(lat) - 1) * 5 + 1)
    anomaly_lon = PchipInterpolator(
        lon,
        ds.z500_anomaly_event_mean_m.to_numpy(),
        axis=1,
    )(lon_display)
    anomaly_display = PchipInterpolator(lat, anomaly_lon, axis=0)(lat_display)
    mesh = ax.contourf(
        lon_display,
        lat_display,
        anomaly_display,
        levels=np.arange(-50, 55, 5),
        cmap="RdBu_r",
        extend="both",
        transform=DATA_CRS,
        zorder=1,
    )
    ax.contour(
        ds.lon,
        ds.lat,
        ds.z500_2025_event_mean_m,
        levels=[5880],
        colors="black",
        linewidths=1.0,
        transform=DATA_CRS,
        zorder=5,
    )
    ax.contour(
        ds.lon,
        ds.lat,
        ds.z500_1994_2023_same_calendar_day_climatology_event_mean_m,
        levels=[5880],
        colors="0.35",
        linestyles="--",
        linewidths=0.9,
        transform=DATA_CRS,
        zorder=5,
    )
    decorate_map(ax, land)
    return mesh


def draw_panel_d(ax, ds, land):
    mesh = ax.contourf(
        ds.lon,
        ds.lat,
        ds.tcc_anomaly_event_mean_percentage_points,
        levels=np.arange(-20, 22.5, 2.5),
        cmap="RdBu_r",
        extend="both",
        transform=DATA_CRS,
        zorder=1,
    )
    decorate_map(ax, land)
    ax.tick_params(axis="y", labelleft=False)
    return mesh


def add_colorbar(
    fig, mesh, x, y, label=None, ticks=None, ticklabels=None, minor_ticks=None, extend=None
):
    cax = add_axes_cm(fig, x, y, PANEL_WIDTH_CM, CBAR_HEIGHT_CM)
    colorbar = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=ticks, extend=extend)
    if ticklabels is not None:
        colorbar.set_ticklabels(ticklabels)
    if label is not None:
        colorbar.set_label(label, labelpad=1)
    style_colorbar(colorbar)
    colorbar.ax.tick_params(axis="x", which="major", length=2.0, width=0.5)
    # Explicit minor locations mark colour-class boundaries without labels.
    colorbar.ax.xaxis.set_minor_locator(
        FixedLocator(
            minor_ticks if minor_ticks is not None else [],
        )
    )
    colorbar.ax.tick_params(axis="x", which="minor", length=1.0, width=0.45)
    return colorbar


def add_colorbar_unit_suffix(
    fig, colorbar, unit, renderer, *, font_size=COLORBAR_TICK_SIZE_PT, gap_points=2.0
):
    """Align the unit with the final tick using the active Arial font metrics."""
    from paper_style import append_unit_to_tick

    return append_unit_to_tick(
        fig, colorbar.ax.get_xticklabels()[-1], unit, gap_points=gap_points, fontsize=font_size
    )


def main():
    annual, z500, tcc, qsrf = read_inputs()
    apply_paper_style()
    # Figure 2 typography only; leave the paper-wide style and Fig. 1 unchanged.
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.fallback": "stixsans",
        }
    )
    fig = plt.figure(figsize=cm_to_inch(WIDTH_CM, HEIGHT_CM), facecolor="white")
    land = cfeature.ShapelyFeature(
        shapereader.Reader(
            shapereader.natural_earth(
                resolution="10m",
                category="physical",
                name="land",
            )
        ).geometries(),
        DATA_CRS,
        facecolor="0.88",
        edgecolor="none",
    )
    ax_a = add_axes_cm(fig, LEFT_X_CM, TOP_BOTTOM_CM, PANEL_WIDTH_CM, PANEL_HEIGHT_CM)
    ax_b = add_axes_cm(
        fig, RIGHT_X_CM, TOP_BOTTOM_CM, PANEL_WIDTH_CM, PANEL_HEIGHT_CM, projection=MAP_CRS
    )
    ax_c = add_axes_cm(
        fig, LEFT_X_CM, LOWER_BOTTOM_CM, PANEL_WIDTH_CM, PANEL_HEIGHT_CM, projection=MAP_CRS
    )
    ax_d = add_axes_cm(
        fig, RIGHT_X_CM, LOWER_BOTTOM_CM, PANEL_WIDTH_CM, PANEL_HEIGHT_CM, projection=MAP_CRS
    )
    draw_panel_a(ax_a, annual)
    mesh_b = draw_panel_b(ax_b, qsrf, land)
    mesh_c = draw_panel_c(ax_c, z500, land)
    mesh_d = draw_panel_d(ax_d, tcc, land)
    for x, y, title in (
        (LEFT_X_CM, TOP_BOTTOM_CM + PANEL_HEIGHT_CM + 0.18, "(a) Event-calendar mean QSRF"),
        (RIGHT_X_CM, TOP_BOTTOM_CM + PANEL_HEIGHT_CM + 0.18, "(b) QSRF anomaly"),
        (LEFT_X_CM, LOWER_BOTTOM_CM + PANEL_HEIGHT_CM + 0.18, "(c) Z500 anomaly"),
        (RIGHT_X_CM, LOWER_BOTTOM_CM + PANEL_HEIGHT_CM + 0.18, "(d) TCC anomaly"),
    ):
        fig.text(
            x / WIDTH_CM,
            (y - BOTTOM_CROP_CM) / HEIGHT_CM,
            title,
            ha="left",
            va="bottom",
            fontsize=TITLE_SIZE_PT,
            fontweight="bold",
        )
    b_boundaries = mesh_b.norm.boundaries
    b_major = b_boundaries[::4]
    b_minor = np.delete(b_boundaries, np.arange(0, len(b_boundaries), 4))
    colorbar_b = add_colorbar(
        fig,
        mesh_b,
        RIGHT_X_CM,
        B_COLORBAR_BOTTOM_CM,
        ticks=b_major,
        ticklabels=[f"{value:g}" for value in b_major],
        minor_ticks=b_minor,
        extend="both",
    )
    c_boundaries = mesh_c.levels
    colorbar_c = add_colorbar(
        fig,
        mesh_c,
        LEFT_X_CM,
        LOWER_COLORBAR_BOTTOM_CM,
        ticks=np.arange(-50, 51, 25),
        ticklabels=["-50", "-25", "0", "25", "50"],
        minor_ticks=[value for value in c_boundaries if value % 25 != 0],
    )
    d_boundaries = mesh_d.levels
    colorbar_d = add_colorbar(
        fig,
        mesh_d,
        RIGHT_X_CM,
        LOWER_COLORBAR_BOTTOM_CM,
        ticks=np.arange(-20, 21, 10),
        ticklabels=["-20", "-10", "0", "10", "20"],
        minor_ticks=[value for value in d_boundaries if value % 10 != 0],
    )
    legend_c = fig.legend(
        handles=[
            Line2D([0], [0], color="black", lw=1.0, label="5880 m: 2025"),
            Line2D([0], [0], color="0.35", lw=0.9, ls="--", label="5880 m: climatology"),
        ],
        loc="center",
        bbox_to_anchor=(
            LEFT_X_CM / WIDTH_CM,
            (C_LEGEND_CENTER_Y_CM - BOTTOM_CROP_CM) / HEIGHT_CM,
            PANEL_WIDTH_CM / WIDTH_CM,
            0,
        ),
        mode="expand",
        ncol=2,
        fontsize=8,
        handlelength=1.4,
        columnspacing=0.8,
        borderaxespad=0.0,
        borderpad=0.25,
        labelspacing=0.2,
    )
    style_legend(legend_c)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for colorbar, unit, font_size, gap_points in (
        (colorbar_b, "W/m²", 8.0, 2.0),
        (colorbar_c, "m", COLORBAR_TICK_SIZE_PT, 2.0),
        (colorbar_d, "pp", COLORBAR_TICK_SIZE_PT, 2.0),
    ):
        add_colorbar_unit_suffix(
            fig, colorbar, unit, renderer, font_size=font_size, gap_points=gap_points
        )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=180, bbox_inches=None, facecolor="white")
    fig.savefig(OUTPUT.with_suffix(".pdf"), bbox_inches=None, facecolor="white")
    plt.close(fig)
    print(f"Saved figure: {OUTPUT}")


if __name__ == "__main__":
    main()
