"""Shared publication plotting standards for every manuscript figure.

This module intentionally contains only paper-wide visual standards.  Figure-
specific science, panel arrangements, dimensions, and annotation choices belong
in the individual figure blueprints or plot scripts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib as mpl
from matplotlib.axes import Axes
from matplotlib.colorbar import Colorbar
from matplotlib.figure import Figure
from matplotlib.legend import Legend


# Typography (points)
PAPER_FONT_FAMILY = "Arial"
BASE_FONT_SIZE_PT = 8.0
AXIS_LABEL_SIZE_PT = 8.0
TICK_LABEL_SIZE_PT = 8.0
LEGEND_FONT_SIZE_PT = 8.0
COLORBAR_LABEL_SIZE_PT = 8.0
COLORBAR_TICK_SIZE_PT = 8.0
PANEL_LABEL_SIZE_PT = 9.0
TITLE_SIZE_PT = 9.0

# Shared drawing weights (points)
AXES_SPINE_WIDTH_PT = 0.6
MAJOR_TICK_WIDTH_PT = 0.6
MAJOR_TICK_LENGTH_PT = 3.0
MINOR_TICK_WIDTH_PT = 0.5
MINOR_TICK_LENGTH_PT = 1.8
SCIENTIFIC_LINE_WIDTH_PT = 0.9
LEGEND_BORDER_WIDTH_PT = 0.6

# Publication export standard
PNG_DPI = 600


def cm_to_inch(*values_cm: float) -> float | tuple[float, ...]:
    """Convert one or more physical lengths from centimetres to inches."""
    converted = tuple(value / 2.54 for value in values_cm)
    return converted[0] if len(converted) == 1 else converted


def apply_paper_style() -> None:
    """Apply the paper-wide Matplotlib defaults in a deliberate, idempotent way."""
    mpl.rcParams.update(
        {
            "font.family": PAPER_FONT_FAMILY,
            "font.sans-serif": [PAPER_FONT_FAMILY],
            "mathtext.fontset": "custom",
            "mathtext.fallback": "stixsans",
            "mathtext.rm": PAPER_FONT_FAMILY,
            "mathtext.it": f"{PAPER_FONT_FAMILY}:italic",
            "mathtext.bf": f"{PAPER_FONT_FAMILY}:bold",
            "mathtext.bfit": f"{PAPER_FONT_FAMILY}:italic:bold",
            "font.size": BASE_FONT_SIZE_PT,
            "axes.labelsize": AXIS_LABEL_SIZE_PT,
            "axes.titlesize": TITLE_SIZE_PT,
            "xtick.labelsize": TICK_LABEL_SIZE_PT,
            "ytick.labelsize": TICK_LABEL_SIZE_PT,
            "legend.fontsize": LEGEND_FONT_SIZE_PT,
            "legend.frameon": True,
            "legend.fancybox": False,
            "legend.framealpha": 1.0,
            "legend.facecolor": "white",
            "legend.edgecolor": "#4C4C4C",
            "axes.linewidth": AXES_SPINE_WIDTH_PT,
            "xtick.major.width": MAJOR_TICK_WIDTH_PT,
            "ytick.major.width": MAJOR_TICK_WIDTH_PT,
            "xtick.major.size": MAJOR_TICK_LENGTH_PT,
            "ytick.major.size": MAJOR_TICK_LENGTH_PT,
            "xtick.minor.width": MINOR_TICK_WIDTH_PT,
            "ytick.minor.width": MINOR_TICK_WIDTH_PT,
            "xtick.minor.size": MINOR_TICK_LENGTH_PT,
            "ytick.minor.size": MINOR_TICK_LENGTH_PT,
            "lines.linewidth": SCIENTIFIC_LINE_WIDTH_PT,
            # Embed TrueType fonts so PDF text remains selectable and editable.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": PNG_DPI,
            "savefig.bbox": None,
            "savefig.facecolor": "white",
        }
    )


def add_panel_label(ax: Axes, label: str) -> None:
    """Place a bold paper-standard panel label at the top-left of an axes."""
    ax.text(
        0.02,
        0.98,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=PANEL_LABEL_SIZE_PT,
        fontweight="bold",
        color="black",
        zorder=10,
    )


def style_legend(legend: Legend) -> Legend:
    """Enforce the paper's opaque, thin-bordered legend treatment."""
    frame = legend.get_frame()
    frame.set_facecolor("white")
    frame.set_alpha(1.0)
    frame.set_edgecolor("#4C4C4C")
    frame.set_linewidth(LEGEND_BORDER_WIDTH_PT)
    return legend


def style_colorbar(colorbar: Colorbar) -> Colorbar:
    """Apply the paper's label and tick typography to a colourbar."""
    colorbar.ax.tick_params(
        labelsize=COLORBAR_TICK_SIZE_PT,
        width=MAJOR_TICK_WIDTH_PT,
        length=MAJOR_TICK_LENGTH_PT,
    )
    colorbar.ax.xaxis.label.set_size(COLORBAR_LABEL_SIZE_PT)
    colorbar.ax.yaxis.label.set_size(COLORBAR_LABEL_SIZE_PT)
    return colorbar


def append_unit_to_tick(figure, tick_label, unit, *, gap_points=2.0,
                        fontsize=COLORBAR_TICK_SIZE_PT):
    """Append a unit on the numeric tick's baseline, using current font metrics."""
    renderer = figure.canvas.get_renderer()
    bounds = tick_label.get_window_extent(renderer)
    properties = tick_label.get_fontproperties()
    # Matplotlib reserves the font's full descender even for numeric labels.
    # Include that descender instead of reusing offsets tuned for another font.
    descent = max(renderer.get_text_width_height_descent(text, properties, False)[2]
                  for text in (tick_label.get_text(), "lp"))
    x, y = figure.transFigure.inverted().transform((
        bounds.x1 + gap_points * figure.dpi / 72,
        bounds.y0 + descent,
    ))
    return figure.text(x, y, unit, ha="left", va="baseline", fontsize=fontsize,
                       fontfamily=tick_label.get_fontfamily())


def save_paper_figure(
    figure: Figure,
    output_stem: str | Path,
    formats: Iterable[str] = ("png", "pdf"),
) -> tuple[Path, ...]:
    """Export a figure using the paper's PNG/PDF standard without auto-cropping."""
    stem = Path(output_stem)
    output_paths: list[Path] = []
    for output_format in formats:
        path = stem.with_suffix(f".{output_format}")
        save_kwargs: dict[str, object] = {
            "format": output_format,
            "bbox_inches": None,
            "facecolor": "white",
        }
        if output_format.lower() == "png":
            save_kwargs["dpi"] = PNG_DPI
        figure.savefig(path, **save_kwargs)
        output_paths.append(path)
    return tuple(output_paths)
