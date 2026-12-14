"""Shared regional bars for Fig04, FigS05."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.transforms import Bbox

from bar_primes import align_bar_primes
from paper_style import apply_paper_style, cm_to_inch

TERMS = ["HADV_anom", "BASE", "DYN", "THERM", "NONLINEAR"]
COLORS = ["#252525", "#6f5aa6", "#cb4b40", "#3572a5", "#d39425"]
LABELS = [
    r"$\mathrm{HADV}'$",
    r"$\Delta(-\overline{\mathbf{u}}\cdot\nabla\overline{T})$",
    r"$\Delta(-\mathbf{u}'\cdot\nabla\overline{T})$",
    r"$\Delta(-\overline{\mathbf{u}}\cdot\nabla T')$",
    r"$\Delta(-\mathbf{u}'\cdot\nabla T')$",
]


@align_bar_primes
def plot_attribution(input_table, output_dir, figure):
    source = pd.read_csv(input_table).set_index(["route", "region"])
    span = max(float(np.max(np.abs(source.loc["A", TERMS].to_numpy(dtype=float)))), 0.01)
    apply_paper_style()
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "mathtext.fontset": "custom",
            "pdf.fonttype": 42,
            "axes.linewidth": 0.6,
        }
    )
    width, height = 16.0, 5.5
    fig = plt.figure(figsize=cm_to_inch(width, height), facecolor="white")
    for i, (region, title) in enumerate(
        [
            ("high_value", "High-value region"),
            ("non_high_value", "Non-high-value region"),
            ("whole_region", "Study region"),
        ]
    ):
        x = 2.00 + i * 4.70
        ax = fig.add_axes([x / width, 1.0 / height, 4.25 / width, 4.0 / height])
        values = source.loc[("A", region), TERMS].to_numpy(dtype=float)
        ax.barh(range(5), values, color=COLORS, height=0.7)
        ax.axvline(0, color=".35", lw=0.6)
        ax.set_ylim(4.65, -0.65)
        ax.set_xlim(-1.5 * span, 1.5 * span)
        ax.set_yticks(range(5), LABELS, fontsize=8)
        ax.set_xticks([-2, -1, 0, 1, 2])
        ax.tick_params(which="both", direction="out", length=2.2, width=0.6, pad=2, labelsize=8)
        ax.tick_params(axis="y", labelleft=i == 0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color=".88", lw=0.45)
        ax.set_axisbelow(True)
        ax.set_title(f"({chr(97+i)}) {title}", loc="left", fontsize=9, fontweight="bold", pad=4)
        for j, value in enumerate(values):
            dy = 0.025 * span * (1 if value >= 0 else -1)
            ax.text(
                value + dy,
                j,
                f"{value:+.2f}",
                ha="left" if value >= 0 else "right",
                va="center",
                fontsize=8,
            )
    fig.text(
        8.85 / width,
        0.28 / height,
        "Cumulative contribution (°C)",
        ha="center",
        va="bottom",
        fontsize=8,
    )
    output_dir.mkdir(exist_ok=True)
    # Check visible text against the fixed 16 cm canvas.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    clipped = []
    bottoms = []
    for ax in fig.axes:
        artists = [
            ax.title,
            ax.yaxis.label,
            *ax.get_xticklabels(),
            *ax.get_yticklabels(),
            *ax.texts,
        ]
        for artist in artists:
            if artist.get_visible() and artist.get_text():
                b = artist.get_window_extent(renderer)
                bottoms.append(b.y0)
                if (
                    b.x0 < -0.5
                    or b.y0 < -0.5
                    or b.x1 > fig.bbox.x1 + 0.5
                    or b.y1 > fig.bbox.y1 + 0.5
                ):
                    clipped.append(artist.get_text())
    if clipped:
        raise RuntimeError(f"Clipped labels: {clipped}")
    bottoms.extend(
        artist.get_window_extent(renderer).y0 for artist in fig.texts if artist.get_visible()
    )
    # Preserve the 16 cm width and physical axes sizes; trim unused lower canvas.
    crop_bottom = max(0, min(bottoms) / fig.dpi - 0.30 / 2.54)
    crop = Bbox.from_bounds(0, crop_bottom, fig.get_figwidth(), fig.get_figheight() - crop_bottom)
    for ext in ("png", "pdf"):
        fig.savefig(output_dir / f"{figure}.{ext}", dpi=600, bbox_inches=crop)
    plt.close(fig)
    print("PASS: unchanged table; 16 cm width; 9/8 pt typography; no clipped labels")
    print(output_dir / f"{figure}.png")
