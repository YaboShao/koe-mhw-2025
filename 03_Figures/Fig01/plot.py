# Figure 1: event intensity, history, SST and MLHB
#
# Direct standardized inputs:
# - Figure1a_event_mean_MHW_intensity.nc
# - Figure1c_annual_cumulative_MHW_activity_1994_2025.csv
# - Figure1c_annual_MHW_area_fraction_1994_2025_glorys.csv
# - Figure1b_regional_SST_20241201_20250930.csv
# - Figure1d_MLHB_display_values.csv
#
# Plotting only; no raw-data preprocessing.
"""Draw Fig. 1 directly on one geometry-controlled manuscript canvas."""

from __future__ import annotations

from math import cos, radians

import matplotlib.pyplot as plt

from fig01_common import apply_paper_style, cm_to_inch, config
from paper_style import PNG_DPI, TITLE_SIZE_PT
from plot_panel_a_map import draw_panel_a
from plot_panel_b_history import draw_panel_b
from plot_panel_c_sst import draw_panel_c
from plot_panel_d_mlhb import draw_panel_d


FIGURE_WIDTH_CM = 16.0
PREVIOUS_FIGURE_HEIGHT_CM = 12.45
OUTER_PADDING_SHIFT_CM = 0.35
TOP_ROW_LOCAL_SHIFT_CM = 0.30

# A common, slightly reduced width opens both column gaps and outer margins.
# The wider left/right lanes also retain B's explicitly external y-axis labels.
TOP_ROW_AXES_WIDTH_CM = 6.30
BOTTOM_ROW_AXES_WIDTH_CM = 6.30
PREVIOUS_TOP_ROW_AXES_HEIGHT_CM = 4.110
# Approximate equal ground-distance scale at the display domain's midlatitude.
# Keep the two top-row axes equal, and leave the bottom row at its prior size.
MAP_REFERENCE_LAT_DEG = (config.DISPLAY_LAT_MIN + config.DISPLAY_LAT_MAX) / 2.0
MAP_GROUND_WIDTH_HEIGHT_RATIO = (
    (config.DISPLAY_LON_MAX - config.DISPLAY_LON_MIN)
    * cos(radians(MAP_REFERENCE_LAT_DEG))
    / (config.DISPLAY_LAT_MAX - config.DISPLAY_LAT_MIN)
)
TOP_ROW_AXES_HEIGHT_CM = TOP_ROW_AXES_WIDTH_CM / MAP_GROUND_WIDTH_HEIGHT_RATIO
TOP_ROW_HEIGHT_REDUCTION_CM = PREVIOUS_TOP_ROW_AXES_HEIGHT_CM - TOP_ROW_AXES_HEIGHT_CM
# Move the complete top row toward the bottom row, then shorten the canvas by
# the same amount so the top and bottom outer padding do not grow.
ROW_GAP_REDUCTION_CM = 0.30
FIGURE_HEIGHT_CM = PREVIOUS_FIGURE_HEIGHT_CM - TOP_ROW_HEIGHT_REDUCTION_CM - ROW_GAP_REDUCTION_CM
LEFT_AXES_X_CM = 1.15
TOP_ROW_COLUMN_GAP_CM = 1.00
BOTTOM_ROW_COLUMN_GAP_CM = 1.00
TOP_ROW_RIGHT_AXES_X_CM = LEFT_AXES_X_CM + TOP_ROW_AXES_WIDTH_CM + TOP_ROW_COLUMN_GAP_CM
BOTTOM_ROW_RIGHT_AXES_X_CM = LEFT_AXES_X_CM + BOTTOM_ROW_AXES_WIDTH_CM + BOTTOM_ROW_COLUMN_GAP_CM

TOP_ROW_AXES_TOP_CM = (
    10.85
    + OUTER_PADDING_SHIFT_CM
    + TOP_ROW_LOCAL_SHIFT_CM
    - TOP_ROW_HEIGHT_REDUCTION_CM
    - ROW_GAP_REDUCTION_CM
)
BOTTOM_ROW_AXES_BOTTOM_CM = 0.75 + OUTER_PADDING_SHIFT_CM
BOTTOM_ROW_AXES_HEIGHT_CM = 4.0

TITLE_X_LEFT_CM = LEFT_AXES_X_CM
TITLE_X_TOP_RIGHT_CM = TOP_ROW_RIGHT_AXES_X_CM
TITLE_X_BOTTOM_RIGHT_CM = BOTTOM_ROW_RIGHT_AXES_X_CM
TITLE_TO_AXES_GAP_REDUCTION_CM = 0.15
TOP_ROW_TITLE_TOP_CM = (
    11.55
    + OUTER_PADDING_SHIFT_CM
    + TOP_ROW_LOCAL_SHIFT_CM
    - TITLE_TO_AXES_GAP_REDUCTION_CM
    - TOP_ROW_HEIGHT_REDUCTION_CM
    - ROW_GAP_REDUCTION_CM
)
BOTTOM_ROW_TITLE_TOP_CM = 5.45 + OUTER_PADDING_SHIFT_CM - TITLE_TO_AXES_GAP_REDUCTION_CM

MAP_COLORBAR_GAP_CM = 0.45
COLORBAR_HEIGHT_CM = 0.16


def _add_axes_cm(
    figure: plt.Figure, left: float, bottom: float, width: float, height: float
) -> plt.Axes:
    """Add axes using physical centimetres measured from the canvas origin."""
    return figure.add_axes(
        [
            left / FIGURE_WIDTH_CM,
            bottom / FIGURE_HEIGHT_CM,
            width / FIGURE_WIDTH_CM,
            height / FIGURE_HEIGHT_CM,
        ]
    )


def _add_title(figure: plt.Figure, x_cm: float, top_cm: float, label: str, title: str):
    return figure.text(
        x_cm / FIGURE_WIDTH_CM,
        top_cm / FIGURE_HEIGHT_CM,
        f"({label}) {title}",
        ha="left",
        va="top",
        fontsize=TITLE_SIZE_PT,
        fontweight="bold",
        color="black",
    )


def _axes_geometry_cm(ax: plt.Axes) -> dict[str, float]:
    position = ax.get_position()
    left = position.x0 * FIGURE_WIDTH_CM
    bottom = position.y0 * FIGURE_HEIGHT_CM
    width = position.width * FIGURE_WIDTH_CM
    height = position.height * FIGURE_HEIGHT_CM
    return {
        "left": left,
        "bottom": bottom,
        "width": width,
        "height": height,
        "top": bottom + height,
    }


def create_final_canvas() -> (
    tuple[plt.Figure, dict[str, plt.Axes], plt.Axes, dict[str, object], dict[str, object]]
):
    apply_paper_style()
    figure = plt.figure(figsize=cm_to_inch(FIGURE_WIDTH_CM, FIGURE_HEIGHT_CM), facecolor="white")

    top_bottom = TOP_ROW_AXES_TOP_CM - TOP_ROW_AXES_HEIGHT_CM
    ax_a = _add_axes_cm(
        figure, LEFT_AXES_X_CM, top_bottom, TOP_ROW_AXES_WIDTH_CM, TOP_ROW_AXES_HEIGHT_CM
    )
    ax_b = _add_axes_cm(
        figure,
        TOP_ROW_RIGHT_AXES_X_CM,
        top_bottom,
        TOP_ROW_AXES_WIDTH_CM,
        TOP_ROW_AXES_HEIGHT_CM,
    )

    # A's map aspect reproduces the established standalone map axes ratio.
    colorbar_top = top_bottom - MAP_COLORBAR_GAP_CM
    cax_a = _add_axes_cm(
        figure,
        LEFT_AXES_X_CM,
        colorbar_top - COLORBAR_HEIGHT_CM,
        TOP_ROW_AXES_WIDTH_CM,
        COLORBAR_HEIGHT_CM,
    )

    ax_c = _add_axes_cm(
        figure,
        LEFT_AXES_X_CM,
        BOTTOM_ROW_AXES_BOTTOM_CM,
        BOTTOM_ROW_AXES_WIDTH_CM,
        BOTTOM_ROW_AXES_HEIGHT_CM,
    )
    ax_d = _add_axes_cm(
        figure,
        BOTTOM_ROW_RIGHT_AXES_X_CM,
        BOTTOM_ROW_AXES_BOTTOM_CM,
        BOTTOM_ROW_AXES_WIDTH_CM,
        BOTTOM_ROW_AXES_HEIGHT_CM,
    )

    titles = {
        "A": _add_title(
            figure, TITLE_X_LEFT_CM, TOP_ROW_TITLE_TOP_CM, "a", "Event-mean MHW intensity"
        ),
        "B": _add_title(
            figure,
            TITLE_X_TOP_RIGHT_CM,
            TOP_ROW_TITLE_TOP_CM,
            "b",
            "JJAS MHW activity and area fraction",
        ),
        "C": _add_title(figure, TITLE_X_LEFT_CM, BOTTOM_ROW_TITLE_TOP_CM, "c", "Regional SST"),
        "D": _add_title(
            figure,
            TITLE_X_BOTTOM_RIGHT_CM,
            BOTTOM_ROW_TITLE_TOP_CM,
            "d",
            "Event-period MLHB anomaly",
        ),
    }

    draw_panel_a(ax_a, cax_a)
    ax_a.tick_params(axis="y", pad=-1.5)
    b_artists = draw_panel_b(ax_b, label_in_column_gap=True, use_formal_legend=True)
    draw_panel_c(ax_c)
    # Place D's y-category names just inside the left edge, in reserved empty
    # x-range, so they remain legible without intruding into C's axes.
    draw_panel_d(ax_d, ylabels_inside_left=True, final_canvas=True)

    axes = {"A": ax_a, "B": ax_b, "C": ax_c, "D": ax_d}
    return figure, axes, cax_a, titles, b_artists


def main() -> None:
    figure, axes, cax_a, title_artists, b_artists = create_final_canvas()
    # Balance the already compact visible margins while preserving panel sizes
    # and all relative spacing. Fig.1 has four axes plus figure-level labels.
    dx = 0.08 / FIGURE_WIDTH_CM
    dy = 0.10 / FIGURE_HEIGHT_CM
    original_positions = [ax.get_position().frozen() for ax in figure.axes]
    for ax, position in zip(figure.axes, original_positions):
        ax.set_position([position.x0 + dx, position.y0 + dy, position.width, position.height])
    for artist in figure.texts:
        x, y = artist.get_position()
        artist.set_position((x + dx, y + dy))
    output_dir = config.OUTPUT_ROOT
    output_dir.mkdir(parents=True, exist_ok=True)
    output_stem = output_dir / "Fig01"
    paths = []
    for output_format in ("png", "pdf"):
        path = output_stem.with_suffix(f".{output_format}")
        save_kwargs = {
            "format": output_format,
            "bbox_inches": None,
            "facecolor": "white",
        }
        if output_format == "png":
            save_kwargs["dpi"] = PNG_DPI
        with path.open("wb") as output:
            figure.savefig(output, **save_kwargs)
        paths.append(path)
    print(f"Figure: {FIGURE_WIDTH_CM:.2f} x {FIGURE_HEIGHT_CM:.2f} cm")
    for label, ax in axes.items():
        item = _axes_geometry_cm(ax)
        print(
            f"{label} main axes: left={item['left']:.4f}, bottom={item['bottom']:.4f}, "
            f"width={item['width']:.4f}, height={item['height']:.4f}, top={item['top']:.4f} cm"
        )
    for path in paths:
        print(path)
    plt.close(figure)


if __name__ == "__main__":
    main()
