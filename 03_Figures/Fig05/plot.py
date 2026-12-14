# Figure 5: pre-event and event mean surface current
#
# Direct standardized inputs:
# - mean_current_full_pre_event_and_event.nc
#
# Plotting only; no raw-data preprocessing.
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, NullFormatter
import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[1] / "common"))
import config
from paper_style import (
    TITLE_SIZE_PT,
    apply_paper_style,
    cm_to_inch,
    save_paper_figure,
    style_colorbar,
)

PRODUCT = config.DATA_ROOT / "mean_current_full_pre_event_and_event.nc"
OUT = config.OUTPUT_ROOT
TICK_LABELS = ("0.0", "0.2", "0.4", "0.6", "0.8", "1.0", "1.2")
UNIT = "m/s"
WIDTH_CM = 16.0
MAP_RATIO = (
    (config.REGION_LON_MAX - config.REGION_LON_MIN)
    * np.cos(np.deg2rad((config.REGION_LAT_MIN + config.REGION_LAT_MAX) / 2))
    / (config.REGION_LAT_MAX - config.REGION_LAT_MIN)
)
TITLES = (
    ("pre_event_full", "(a) Pre-event mean current"),
    ("event_full", "(b) MHW-event mean current"),
)
BAR_TICKS = (0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2)
BAR_MINOR_TICKS = (0.1, 0.3, 0.5, 0.7, 0.9, 1.1)

VMAX = 1.2
QUIVER_STEP = 16
QUIVER_SCALE = 17.5
QUIVER_WIDTH = 0.0021
BOX_COLORS = {
    "western_high_value_box": "#8735BC",
    "eastern_high_value_box": "#14954A",
}
COLOR_STOPS = (
    (0.00, "#ffffff"),
    (0.14, "#ffffff"),
    (0.18, "#f6f7e9"),
    (0.24, "#dbe9ab"),
    (0.32, "#85cc8e"),
    (0.40, "#2fb9ab"),
    (0.45, "#1f9fb6"),
    (0.60, "#2c79b7"),
    (0.80, "#31549e"),
    (1.20, "#192d69"),
)


def color_scale() -> tuple[LinearSegmentedColormap, Normalize]:
    cmap = LinearSegmentedColormap.from_list(
        "fig5_white_low_speed_enhanced_0p2_0p45",
        [(value / VMAX, color) for value, color in COLOR_STOPS],
        N=4096,
    )
    cmap.set_bad("#d9d9d9")
    cmap.set_over(COLOR_STOPS[-1][1])
    return cmap, Normalize(vmin=0, vmax=VMAX)


def add_map(
    ax: plt.Axes,
    ds: xr.Dataset,
    window: str,
    title: str,
    cmap: LinearSegmentedColormap,
    norm: Normalize,
):
    field = ds.sel(window=window)
    lon, lat = field.lon.values, field.lat.values
    ax.set_facecolor("#d9d9d9")
    image = ax.pcolormesh(
        lon,
        lat,
        field.speed_of_mean_vector.values,
        shading="auto",
        cmap=cmap,
        norm=norm,
        rasterized=True,
        zorder=1,
    )
    step = slice(None, None, QUIVER_STEP)
    u_map = field.u_mean.values / np.cos(np.deg2rad(lat))[:, None]
    ax.quiver(
        lon[step],
        lat[step],
        u_map[step, step],
        field.v_mean.values[step, step],
        color="#111111",
        edgecolor="white",
        linewidth=0.15,
        scale=QUIVER_SCALE,
        width=QUIVER_WIDTH,
        zorder=4,
    )
    for box_id, x0, x1, y0, y1 in config.HIGH_VALUE_BOXES:
        for width, color, zorder in (
            (3.1, "white", 5),
            (1.65, BOX_COLORS[box_id], 6),
        ):
            ax.add_patch(
                Rectangle(
                    (x0, y0),
                    x1 - x0,
                    y1 - y0,
                    fill=False,
                    edgecolor=color,
                    linewidth=width,
                    zorder=zorder,
                )
            )
    ax.set_xlim(config.REGION_LON_MIN, config.REGION_LON_MAX)
    ax.set_ylim(config.REGION_LAT_MIN, config.REGION_LAT_MAX)
    mid_lat = (config.REGION_LAT_MIN + config.REGION_LAT_MAX) / 2
    ax.set_aspect(1 / np.cos(np.deg2rad(mid_lat)), adjustable="box")
    ax.set_xticks([150, 160, 170, 180])
    ax.set_xticklabels(["150°E", "160°E", "170°E", "180°"])
    ax.set_xticks([145, 155, 165, 175], minor=True)
    ax.set_yticks([32, 35, 40, 45])
    ax.set_yticklabels(["32°N", "35°N", "40°N", "45°N"])
    ax.set_yticks([37.5, 42.5], minor=True)
    ax.tick_params(pad=2)
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold", pad=4)
    return image


def assert_text_within_canvas(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    for item in fig.findobj(match=Text):
        if not item.get_visible() or not item.get_text():
            continue
        box = item.get_window_extent(renderer=renderer)
        if box.x0 < -1 or box.y0 < -1 or box.x1 > bounds.width + 1 or box.y1 > bounds.height + 1:
            raise AssertionError(f"Text extends beyond figure: {item.get_text()!r}")


def map_panel(fig, rect_cm, figure_height_cm, ds, tag, title, cmap, norm):
    x, y, w, h = rect_cm
    ax = fig.add_axes((x / WIDTH_CM, y / figure_height_cm, w / WIDTH_CM, h / figure_height_cm))
    image = add_map(ax, ds, tag, title, cmap, norm)
    ax.title.set_fontsize(TITLE_SIZE_PT)
    return ax, image


def draw(ds):
    width_cm, height_cm = 16.0, 4.5
    map_width_cm = 6.45
    map_height_cm = map_width_cm / MAP_RATIO
    fig = plt.figure(figsize=cm_to_inch(width_cm, height_cm), facecolor="white")
    cmap, norm = color_scale()
    ax_a, _ = map_panel(
        fig,
        (1.16, 0.75, map_width_cm, map_height_cm),
        height_cm,
        ds,
        *TITLES[0],
        cmap,
        norm,
    )
    ax_b, image = map_panel(
        fig,
        (7.91, 0.75, map_width_cm, map_height_cm),
        height_cm,
        ds,
        *TITLES[1],
        cmap,
        norm,
    )
    ax_b.tick_params(labelleft=False)
    fig.canvas.draw()
    position = ax_b.get_position()
    cax = fig.add_axes(
        (
            14.66 / width_cm,
            position.y0,
            0.16 / width_cm,
            position.height,
        )
    )
    bar = fig.colorbar(image, cax=cax, orientation="vertical", extend="max")
    bar.set_ticks(BAR_TICKS)
    bar.set_ticklabels(TICK_LABELS)
    style_colorbar(bar)
    bar.ax.yaxis.set_minor_locator(FixedLocator(BAR_MINOR_TICKS))
    bar.ax.yaxis.set_minor_formatter(NullFormatter())
    bar.ax.tick_params(axis="y", which="minor", length=2.0, width=0.5)
    fig.canvas.draw()
    top_label = next(
        label
        for label in bar.ax.get_yticklabels()
        if label.get_visible() and label.get_text() == "1.2"
    )
    label_box = top_label.get_window_extent(renderer=fig.canvas.get_renderer())
    one_point_px = fig.dpi / 72.0
    unit = fig.text(
        (label_box.x0 + label_box.x1) / (2 * fig.bbox.width),
        (label_box.y1 + one_point_px) / fig.bbox.height,
        UNIT,
        ha="center",
        va="bottom",
        fontsize=8.0,
    )
    assert_text_within_canvas(fig)
    assert ax_a.title.get_fontsize() == ax_b.title.get_fontsize() == TITLE_SIZE_PT
    assert abs(ax_a.get_position().width - position.width) < 1e-12
    assert abs(cax.get_position(original=True).height - position.height) < 1e-12
    assert unit.get_text() == UNIT
    OUT.mkdir(parents=True, exist_ok=True)
    paths = save_paper_figure(
        fig,
        OUT / "Fig05",
    )
    plt.close(fig)
    return paths


def main() -> None:
    if not PRODUCT.is_file():
        raise FileNotFoundError(f"Required standardized input: {PRODUCT}")
    with xr.open_dataset(PRODUCT) as source:
        ds = source.load()
    if list(ds.window.values) != [row[0] for row in TITLES]:
        raise ValueError("Unexpected pre-event/event windows")
    apply_paper_style()
    if not any(font.name == "Arial" for font in font_manager.fontManager.ttflist):
        raise RuntimeError("Arial is required for this typography variant")
    matplotlib.rcParams["font.family"] = "Arial"
    draw(ds)


if __name__ == "__main__":
    main()
