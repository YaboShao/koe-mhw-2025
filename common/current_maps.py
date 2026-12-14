# Shared plotting for Figure 6 and Figure S7
#
#
# Direct standardized inputs:
# - surface_current_pre_event_event_Jan_Aug_2025.nc
# - pdo_jjas_lm_1994_2026.csv (Fig.6 only)
#
# Plotting only; no raw-data preprocessing.
from __future__ import annotations
import sys
from pathlib import Path
import cartopy.crs as ccrs
from cartopy.io import shapereader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import xarray as xr
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "common"))
import config
CURRENT = config.DATA_ROOT / "surface_current_pre_event_event_Jan_Aug_2025.nc"
PDO = config.DATA_ROOT / "pdo_jjas_lm_1994_2026.csv"
OUTPUT = config.OUTPUT_ROOT

EXTENT = (132.0, 142.0, 29.5, 36.0)
SPEED_RANGE = (0.0, 1.2)
CMAP = LinearSegmentedColormap.from_list(
    "current_speed_reference_cream_teal_navy",
    [(0.00, "#ffffd9"), (0.10, "#e9f7bd"),
     (0.20, "#bfebbc"), (0.32, "#79cbca"),
     (0.46, "#3baac6"), (0.62, "#237caa"),
     (0.80, "#224889"), (1.00, "#071e5c")],
    N=256,
)
CMAP.set_under("#ffffd9")
CMAP.set_over("#071e5c")
MAP_ASPECT = 1.0 / np.cos(np.deg2rad(32.75))
WIDTH_CM = 16.0
MAIN_HEIGHT_CM = 8.4
SUPPORT_HEIGHT_CM = 7.7
LM_COLOR = "#8FAFC5"
NON_LM_COLOR = "#D9D9D9"



def panel_title(ax, letter: str, title: str, font_size: float = 9) -> None:
    label = ax.text(0, 1.018, f"({letter})", transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=font_size,
                    fontweight="bold", clip_on=False)
    # Measure the current font's actual panel-letter width, then leave 2 pt.
    # A fixed offset tuned for Times makes short Arial headings look detached.
    renderer = ax.figure.canvas.get_renderer()
    letter_width_pt = label.get_window_extent(renderer).width * 72 / ax.figure.dpi
    ax.annotate(title, (0, 1.018), xycoords="axes fraction",
                xytext=(letter_width_pt + 2.0, 0), textcoords="offset points",
                ha="left", va="bottom", fontsize=font_size, annotation_clip=False)


def draw_map(fig, pos, speed, lon, lat, land, coast,
             letter: str, title: str, show_lon: bool, show_lat: bool,
             support: bool = False):
    crs = ccrs.PlateCarree()
    ax = fig.add_axes(pos, projection=crs)
    mesh = ax.pcolormesh(lon, lat, speed, cmap=CMAP,
                         vmin=SPEED_RANGE[0],
                         vmax=SPEED_RANGE[1], shading="nearest",
                         rasterized=True, transform=crs, zorder=1)
    ax.add_geometries(land, crs=crs, facecolor="#dedede", edgecolor="none", zorder=3)
    ax.add_geometries(coast, crs=crs, facecolor="none", edgecolor="black",
                      linewidth=.38, zorder=4)
    ax.set_extent(EXTENT, crs=crs)
    ax.set_aspect(MAP_ASPECT, adjustable="box")
    if support:
        xs = [132, 136, 140]
    elif show_lat:
        xs = [132, 134, 136, 138, 140]
    else:
        xs = [134, 136, 138, 140, 142]
    ys = [30, 32, 34, 36] if support else [30, 31, 32, 33, 34, 35, 36]
    ax.set_xticks(xs, crs=crs)
    ax.set_yticks(ys, crs=crs)
    ax.set_xticklabels([f"{v}°E" for v in xs] if show_lon else [])
    ax.set_yticklabels([f"{v}°N" for v in ys] if show_lat else [])
    ax.tick_params(length=2.2, width=.5, pad=1.8, labelsize=8)
    panel_title(ax, letter, title, 9)
    return ax, mesh


def add_colorbar(fig, axes, mesh, y: float) -> list[float]:
    fig.canvas.draw()
    left = min(ax.get_position().x0 for ax in axes)
    right = max(ax.get_position().x1 for ax in axes)
    # The full colorbar spans the same left/right edges as the map block.
    x0, width = left, right - left
    thickness = (0.16 / 2.54) / fig.get_figheight()
    cax = fig.add_axes([x0, y, width, thickness])
    bar = fig.colorbar(mesh, cax=cax, orientation="horizontal", extend="max")
    bar.set_ticks(np.arange(0, 1.201, .2))
    bar.ax.tick_params(labelsize=8, length=2, width=.5, pad=1.5)
    fig.canvas.draw()
    labels = [label for label in bar.ax.get_xticklabels()
              if label.get_visible() and label.get_text() == "1.2"]
    if len(labels) != 1:
        raise AssertionError("Expected one anchored 1.2 colorbar tick")
    from paper_style import append_unit_to_tick
    unit = append_unit_to_tick(fig, labels[0], "m/s", gap_points=5.0)
    fig.canvas.draw()
    if unit.get_window_extent(fig.canvas.get_renderer()).x1 > fig.bbox.x1:
        raise AssertionError("Current-speed colorbar unit exceeds canvas")
    return [float(x0), float(x0+width)]


def check_aspect(fig, axes) -> list[float]:
    fig.canvas.draw()
    actual = [ax.get_position().width * fig.get_figwidth() /
              (ax.get_position().height * fig.get_figheight()) for ax in axes]
    expected = (EXTENT[1]-EXTENT[0])/(EXTENT[3]-EXTENT[2])/MAP_ASPECT
    if not np.allclose(actual, expected, atol=.002):
        raise AssertionError(f"Incorrect ground-distance aspect: {actual}, expected {expected}")
    return [float(v) for v in actual]


def draw_pdo(ax, pdo: pd.DataFrame) -> None:
    years = pdo.year.to_numpy(dtype=int)
    values = pdo.pdo_jjas.to_numpy(dtype=float)
    lm = pdo.lm_related_flag.to_numpy(dtype=int) == 1
    colors = np.where(lm, LM_COLOR, NON_LM_COLOR)
    edges = np.where(years == 2025, "#27343F", "#5D6468")
    widths = np.where(years == 2025, 1.1, .4)
    ax.bar(years, values, width=.73, color=colors, edgecolor=edges,
           linewidth=widths, zorder=3)
    ax.axhline(0, color="#4F5961", linewidth=.75, zorder=4)
    ax.set_xlim(1993.45, 2026.65)
    lo, hi = min(float(values.min()), 0), max(float(values.max()), 0)
    pad = max(.20, .12*(hi-lo))
    ax.set_ylim(lo-pad, hi+pad)
    ax.set_xticks([1994, 2000, 2005, 2010, 2015, 2020, 2025])
    for label in ax.get_xticklabels():
        if label.get_text() == "2025":
            label.set_fontweight("bold")
    ax.set_yticks([-3, -2, -1, 0, 1, 2])
    ax.tick_params(length=2.2, width=.5, pad=1.8, labelsize=8)
    ax.grid(axis="y", color="#E5E9EC", linewidth=.4, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylabel("PDO index", fontsize=8, labelpad=2)
    panel_title(ax, "a", "JJAS PDO index")
    ax.legend(handles=[Patch(facecolor=LM_COLOR, edgecolor="#5D6468",
                             linewidth=.4, label="LM-related year"),
                       Patch(facecolor=NON_LM_COLOR, edgecolor="#5D6468",
                             linewidth=.4, label="Non-LM-related year")],
              loc="lower left", borderaxespad=.12, ncol=2, fontsize=8, frameon=True,
              facecolor="white", framealpha=1, edgecolor="#C7CDD1",
              borderpad=.25, handlelength=1.0, columnspacing=.8,
              handletextpad=.35)


def render_main(data, lon, lat, pdo, land, coast) -> dict:
    fig = plt.figure(figsize=(WIDTH_CM/2.54, MAIN_HEIGHT_CM/2.54), facecolor="white")
    left, span, gap = .0665875, .893, .030
    panel_width = (span - 2*gap)/3
    ratio = (EXTENT[1]-EXTENT[0])/(EXTENT[3]-EXTENT[2])/MAP_ASPECT
    panel_height_cm = panel_width*WIDTH_CM/ratio
    pdo_ax = fig.add_axes([left, (MAIN_HEIGHT_CM-2.56)/MAIN_HEIGHT_CM, span, 1.90/MAIN_HEIGHT_CM])
    draw_pdo(pdo_ax, pdo)
    axes = []
    for i, (key, title) in enumerate(zip(["month_03", "pre_event", "event"], ["March", "Pre-event", "Event"])):
        pos = [left+i*(panel_width+gap), 1.29/MAIN_HEIGHT_CM, panel_width, panel_height_cm/MAIN_HEIGHT_CM]
        ax, mesh = draw_map(fig, pos, data[key], lon, lat, land, coast,
                            chr(98+i), title+" current speed", True, i == 0, support=True)
        axes.append(ax)
    cbar = add_colorbar(fig, axes, mesh, .59 / MAIN_HEIGHT_CM)
    ratios = check_aspect(fig, axes)
    stem = "Fig06"
    fig.savefig(OUTPUT / f"{stem}.png", dpi=600)
    fig.savefig(OUTPUT / f"{stem}.pdf")
    plt.close(fig)
    return {"layout": "PDO top; March, pre-event and event current maps below", "figure_cm": [WIDTH_CM, MAIN_HEIGHT_CM],
            "pdo_form": "1994-2026 annual bars using the original LM grouping rule; 2026 ordinary_non_LM gray; zero line; 2025 outlined with bold year tick",
            "current_panels": ["month_03", "pre_event", "event"], "colorbar_span": cbar,
            "map_ground_ratios": ratios,
            "png": str(OUTPUT / f"{stem}.png"), "pdf": str(OUTPUT / f"{stem}.pdf")}


def render_support(data, lon, lat, land, coast) -> dict:
    fig = plt.figure(figsize=(WIDTH_CM/2.54, SUPPORT_HEIGHT_CM/2.54), facecolor="white")
    left = .095 - .21 / WIDTH_CM
    fig.text(left, 7.46 / SUPPORT_HEIGHT_CM, "Surface current speed", ha="left", va="top",
             fontsize=9, fontweight="bold")
    axes = []
    mesh = None
    titles = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug"]
    for i, title in enumerate(titles):
        row, col = divmod(i, 4)
        pos = [left + col*.2185,
               (4.18 if row == 0 else 1.28) / SUPPORT_HEIGHT_CM,
               .200, 2.47 / SUPPORT_HEIGHT_CM]
        ax, mesh = draw_map(fig, pos, data[f"month_{i+1:02d}"], lon, lat,
                            land, coast, chr(97+i), title,
                            show_lon=row == 1, show_lat=col == 0, support=True)
        axes.append(ax)
    cbar = add_colorbar(fig, axes, mesh, .59 / SUPPORT_HEIGHT_CM)
    ratios = check_aspect(fig, axes)
    stem = "FigS07"
    fig.savefig(OUTPUT / f"{stem}.png", dpi=600)
    fig.savefig(OUTPUT / f"{stem}.pdf")
    plt.close(fig)
    return {"layout": "2x4, January-August in reading order",
            "figure_cm": [WIDTH_CM, SUPPORT_HEIGHT_CM],
            "panel_titles": titles, "colorbar_span": cbar,
            "map_ground_ratios": ratios,
            "png": str(OUTPUT / f"{stem}.png"), "pdf": str(OUTPUT / f"{stem}.pdf")}

def load_current():
    if not CURRENT.is_file():
        raise FileNotFoundError(f"Required standardized input: {CURRENT}")
    if config.NATURAL_EARTH_10M_LAND is None or config.NATURAL_EARTH_10M_COASTLINE is None:
        raise FileNotFoundError("Set PAPER_NATURAL_EARTH_10M_LAND and PAPER_NATURAL_EARTH_10M_COASTLINE")
    land = tuple(shapereader.Reader(str(config.NATURAL_EARTH_10M_LAND)).geometries())
    coast = tuple(shapereader.Reader(str(config.NATURAL_EARTH_10M_COASTLINE)).geometries())
    with xr.open_dataset(CURRENT) as ds:
        lon = ds.longitude.values.astype(float)
        lat = ds.latitude.values.astype(float)
        mask = ds.common_ocean_mask.values.astype(bool)
        if not np.allclose([lon.min(), lon.max(), lat.min(), lat.max()], EXTENT):
            raise ValueError("Prepared current extent changed")
        data = {}
        for key in ["pre_event", "event"] + [f"month_{i:02d}" for i in range(1, 9)]:
            u = ds.uo_mean.sel(panel=key).values.astype(float)
            v = ds.vo_mean.sel(panel=key).values.astype(float)
            speed = ds.speed_of_mean_vector.sel(panel=key).values.astype(float)
            if not np.array_equal(np.isfinite(u) & np.isfinite(v), mask):
                raise ValueError(f"Mask differs for {key}")
            if not np.allclose(speed, np.hypot(u, v), rtol=2e-6, atol=2e-7, equal_nan=True):
                raise ValueError(f"Speed definition differs for {key}")
            if float(np.nanmin(speed)) < 0:
                raise ValueError(f"Negative current speed in {key}")
            data[key] = speed
    return data, lon, lat, land, coast

def load_pdo():
    if not PDO.is_file():
        raise FileNotFoundError(f"Required standardized input: {PDO}")
    pdo = pd.read_csv(PDO, dtype={"lm_related_flag": "Int64"})
    if pdo.year.tolist() != list(range(1994, 2027)):
        raise ValueError("PDO annual coverage changed")
    values = pdo[["pdo_jun", "pdo_jul", "pdo_aug", "pdo_sep", "pdo_jjas"]]
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("PDO intermediate has missing index values")
    if pdo.lm_related_flag.isna().any() or not pdo.lm_related_flag.isin([0, 1]).all():
        raise ValueError("LM classes changed or are missing")
    if pdo.loc[pdo.year == 2026, "lm_related_flag"].item() != 0:
        raise ValueError("2026 must follow the original ordinary_non_LM grouping rule")
    if not np.allclose(values.iloc[:, :4].mean(axis=1), pdo.pdo_jjas, rtol=0, atol=1e-12):
        raise ValueError("PDO values do not equal the complete four-month JJAS mean")
    return pdo
