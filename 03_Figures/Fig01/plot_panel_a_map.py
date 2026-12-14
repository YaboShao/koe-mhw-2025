"""Render Fig. 1a from the formal event-mean MHW-intensity intermediate."""

from __future__ import annotations

from pathlib import Path

from matplotlib.collections import PatchCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import MultipleLocator
from matplotlib.transforms import ScaledTranslation
from cartopy.io import shapereader
import netCDF4
import numpy as np
import shapefile

from fig01_common import (
    DATA_ROOT,
    PANEL_CANVAS_HEIGHT_CM,
    PANEL_CANVAS_WIDTH_CM,
    finish_axes,
    style_colorbar,
    style_legend,
)
import matplotlib.pyplot as plt


SOURCE = DATA_ROOT / "Figure1a_event_mean_MHW_intensity.nc"
FIELD_NAME = "mean_mhw_intensity_eventnorm_degC"

# Fractions of the complete 7.8 x 6.5 cm panel canvas.  The map and colourbar
# share exactly the same left edge and width.  Both colourbar height and gap
# are 4.5% of the map-axes height.
MAP_LEFT = 0.14
MAP_BOTTOM = 0.15
MAP_WIDTH = 0.80
MAP_HEIGHT = 0.58
COLORBAR_TO_MAP_HEIGHT = 0.045
COLORBAR_HEIGHT = MAP_HEIGHT * COLORBAR_TO_MAP_HEIGHT
MAP_COLORBAR_GAP = 0.4 / PANEL_CANVAS_HEIGHT_CM
COLORBAR_BOTTOM = MAP_BOTTOM - MAP_COLORBAR_GAP - COLORBAR_HEIGHT


def _land_patches() -> list[Polygon]:
    """Reuse the formal plot's Natural Earth polygon treatment."""
    land_path = shapereader.natural_earth(resolution="50m", category="physical", name="land")
    patches: list[Polygon] = []
    for shape in shapefile.Reader(str(land_path)).iterShapes():
        _, y0, _, y1 = shape.bbox
        if y1 < 20 or y0 > 60:
            continue
        parts = list(shape.parts) + [len(shape.points)]
        for start, end in zip(parts[:-1], parts[1:], strict=True):
            if end - start <= 2:
                continue
            points = np.asarray(shape.points[start:end], dtype=float)
            raw_lon = points[:, 0]
            if raw_lon.max() >= 120 and raw_lon.min() <= 240:
                patches.append(Polygon(points, closed=True))
            if raw_lon.max() <= 0:
                shifted = points.copy()
                shifted[:, 0] = raw_lon + 360
                if shifted[:, 0].max() >= 120 and shifted[:, 0].min() <= 240:
                    patches.append(Polygon(shifted, closed=True))
    return patches


def _read_formal_field(path: Path) -> tuple[np.ndarray, np.ndarray, np.ma.MaskedArray]:
    """Read only the saved NetCDF field and its existing valid-ocean mask."""
    with netCDF4.Dataset(path) as dataset:
        if dataset.getncattr("period") != "2025-06-18/2025-09-01":
            raise RuntimeError("Unexpected event period in Fig. 1a intermediate")
        if int(dataset.getncattr("event_days")) != 76:
            raise RuntimeError("Unexpected event length in Fig. 1a intermediate")
        lon = np.asarray(dataset.variables["lon"][:], dtype=float)
        lat = np.asarray(dataset.variables["lat"][:], dtype=float)
        field = np.asarray(dataset.variables[FIELD_NAME][:], dtype=float)
        valid = np.asarray(dataset.variables["valid_ocean_mask"][:], dtype=bool)
    masked = np.ma.masked_where((~valid) | (~np.isfinite(field)), field)
    return lon, lat, masked


def draw_panel_a(map_ax: plt.Axes, colorbar_ax: plt.Axes) -> dict[str, plt.Axes]:
    """Draw panel (a) directly into supplied map and colourbar axes."""
    figure = map_ax.figure
    lon, lat, field = _read_formal_field(SOURCE)
    # The approved scale uses equal 0.5 °C bins. White covers 0–0.5 °C;
    # Colours for values of 1 °C and above follow the fixed intensity palette.
    levels = np.arange(0.0, 4.5, 0.5)
    cmap = ListedColormap(
        [
            "#ffffff",
            "#fff7bc",
            "#fee391",
            "#fec44f",
            "#fe9929",
            "#ec7014",
            "#cc4c02",
            "#993404",
        ]
    )
    cmap.set_over("#662506")
    mesh = map_ax.pcolormesh(
        lon,
        lat,
        field,
        cmap=cmap,
        norm=BoundaryNorm(levels, cmap.N, clip=False),
        shading="nearest",
        zorder=1,
    )
    map_ax.add_collection(
        PatchCollection(
            _land_patches(),
            facecolor="#b8b8b8",
            edgecolor="#505050",
            linewidth=0.25,
            zorder=3,
        )
    )
    map_ax.add_patch(
        Rectangle(
            (145, 32),
            35,
            13,
            fill=False,
            edgecolor="#d62e2e",
            linewidth=1.1,
            label="145–180°E, 32–45°N",
            zorder=4,
        )
    )
    map_ax.set_xlim(120, 240)
    map_ax.set_ylim(20, 60)
    map_ax.set_title("")
    map_ax.set_xticks(np.arange(120, 241, 20))
    map_ax.set_xticklabels(
        [
            f"{value}°E" if value < 180 else "180°" if value == 180 else f"{360 - value}°W"
            for value in range(120, 241, 20)
        ]
    )
    map_ax.set_yticks(np.arange(20, 61, 10))
    map_ax.set_yticklabels([f"{value}°N" for value in range(20, 61, 10)])
    map_ax.xaxis.set_minor_locator(MultipleLocator(10))
    map_ax.yaxis.set_minor_locator(MultipleLocator(5))
    finish_axes(map_ax)
    # Put longitude ticks and labels below the map; the internal gap is sized
    # to keep them clear of the panel-owned horizontal colourbar.
    map_ax.tick_params(axis="x", which="major", direction="out", pad=1)
    map_ax.tick_params(axis="x", which="minor", direction="out")
    legend = map_ax.legend(
        loc="upper right",
        handlelength=1.05,
        borderpad=0.12,
        labelspacing=0.16,
        handletextpad=0.22,
        borderaxespad=0.2,
    )
    style_legend(legend)

    colorbar = figure.colorbar(
        mesh,
        cax=colorbar_ax,
        orientation="horizontal",
        ticks=levels,
        extend="max",
    )
    colorbar.ax.set_aspect("auto")
    colorbar.ax.set_xticklabels(["0", "0.5", "1", "1.5", "2", "2.5", "3", "3.5", "4"])
    style_colorbar(colorbar)
    # Keep the final numeral centered under its tick; append the unit as a
    # separate artist using the exact tick-label baseline and a small offset.
    final_tick = colorbar.ax.get_xticklabels()[-1]
    colorbar.ax.text(
        *final_tick.get_position(),
        "°C",
        transform=final_tick.get_transform()
        + ScaledTranslation(4.5 / 72.0, 0, figure.dpi_scale_trans),
        ha="left",
        va=final_tick.get_va(),
        fontsize=final_tick.get_fontsize(),
        color=final_tick.get_color(),
        clip_on=False,
    )
    return {"map": map_ax, "colorbar": colorbar_ax}


def geometry_cm() -> dict[str, float]:
    """Report the fixed physical geometry of the standalone A panel."""
    return {
        "map_width": PANEL_CANVAS_WIDTH_CM * MAP_WIDTH,
        "map_height": PANEL_CANVAS_HEIGHT_CM * MAP_HEIGHT,
        "colorbar_width": PANEL_CANVAS_WIDTH_CM * MAP_WIDTH,
        "colorbar_height": PANEL_CANVAS_HEIGHT_CM * COLORBAR_HEIGHT,
        "map_colorbar_gap": PANEL_CANVAS_HEIGHT_CM * MAP_COLORBAR_GAP,
    }
