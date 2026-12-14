"""Center a single plotted axes by its actual rendered text and marks."""

from __future__ import annotations

import matplotlib.pyplot as plt


def center_axes_ink(fig: plt.Figure, ax: plt.Axes) -> tuple[float, float, float, float]:
    """Shift a fixed-size axes until visible margins balance on all four sides.

    This changes only placement. Axis limits, plotted values, labels, legend,
    and the physical plotting-area size are preserved.
    """
    fig.canvas.draw()
    box = ax.get_tightbbox(fig.canvas.get_renderer())
    frame = fig.bbox
    dx = ((frame.x0 + frame.x1) - (box.x0 + box.x1)) / (2 * frame.width)
    dy = ((frame.y0 + frame.y1) - (box.y0 + box.y1)) / (2 * frame.height)
    pos = ax.get_position()
    ax.set_position([pos.x0 + dx, pos.y0 + dy, pos.width, pos.height])
    fig.canvas.draw()
    box = ax.get_tightbbox(fig.canvas.get_renderer())
    margins = ((box.x0 - frame.x0) / fig.dpi * 2.54,
               (frame.x1 - box.x1) / fig.dpi * 2.54,
               (frame.y1 - box.y1) / fig.dpi * 2.54,
               (box.y0 - frame.y0) / fig.dpi * 2.54)
    if min(margins) < 0.20:
        raise AssertionError(f"Single-panel content is too close to the canvas: {margins}")
    return tuple(float(v) for v in margins)
