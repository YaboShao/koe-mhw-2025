"""Shared regional bars for FigS04, FigS06."""

from pathlib import Path
import hashlib
import sys
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bar_primes import align_bar_primes
from paper_style import apply_paper_style, cm_to_inch

TERMS = ["DYN", "DYN_X", "DYN_Y"]
LABELS = [
    r"$\Delta(-\mathbf{u}'\cdot\nabla\overline{T})$",
    r"$\Delta\left(-u'\frac{\partial\overline{T}}{\partial x}\right)$",
    r"$\Delta\left(-v'\frac{\partial\overline{T}}{\partial y}\right)$",
]
COLORS = ["#cb4b40", "#3572a5", "#d39425"]
REGIONS = [
    ("high_value", "High-value region"),
    ("non_high_value", "Non-high-value region"),
    ("whole_region", "Whole study region"),
]


@align_bar_primes
def plot_directions(input_table, output_dir, figure):
    before = hashlib.sha256(input_table.read_bytes()).digest()
    table = pd.read_csv(input_table).set_index(["route", "region"])
    values = table.loc["A", TERMS].loc[[r for r, _ in REGIONS]]
    assert np.isfinite(values.to_numpy()).all()
    assert np.allclose(values.DYN, values.DYN_X + values.DYN_Y, atol=1e-12, rtol=0)
    assert np.allclose(values, table.loc["B", TERMS].loc[values.index], atol=1e-12, rtol=0)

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
    width, height = 16.0, 4.6
    fig = plt.figure(figsize=cm_to_inch(width, height), facecolor="white")
    for i, (region, title) in enumerate(REGIONS):
        ax = fig.add_axes(
            [
                (1.8 + (4.3166666667 + 0.45) * i) / width,
                0.95 / height,
                4.3166666667 / width,
                3.15 / height,
            ]
        )
        row = values.loc[region].to_numpy(dtype=float)
        ax.barh(range(3), row, color=COLORS, height=0.64)
        ax.axvline(0, color=".35", lw=0.6)
        ax.set_xlim(-2, 2)
        ax.set_ylim(2.6, -0.6)
        ax.set_xticks([-2, -1, 0, 1, 2])
        ax.set_yticks(range(3), LABELS, fontsize=8)
        ax.tick_params(which="both", direction="out", length=2.2, width=0.6, pad=2, labelsize=8)
        ax.tick_params(axis="y", labelleft=i == 0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color=".88", lw=0.45)
        ax.set_axisbelow(True)
        ax.set_title(f"({chr(97+i)}) {title}", loc="left", fontsize=9, fontweight="bold", pad=4)
        for j, v in enumerate(row):
            ax.text(
                v + (0.035 if v >= 0 else -0.035),
                j,
                f"{v:+.2f}",
                ha="left" if v >= 0 else "right",
                va="center",
                fontsize=8,
            )
    fig.text(
        8.725 / width,
        0.25 / height,
        "Cumulative contribution (°C)",
        ha="center",
        va="bottom",
        fontsize=8,
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    artists = list(fig.texts)
    for ax in fig.axes:
        artists += [ax._left_title, *ax.get_xticklabels(), *ax.get_yticklabels(), *ax.texts]
    for artist in artists:
        if artist.get_visible() and artist.get_text():
            b = artist.get_window_extent(renderer)
            if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > fig.bbox.x1 + 0.5 or b.y1 > fig.bbox.y1 + 0.5:
                raise RuntimeError(f"Clipped label: {artist.get_text()}")
    output_dir.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(output_dir / f"{figure}.{ext}", dpi=600, bbox_inches=None)
    plt.close(fig)
    assert hashlib.sha256(input_table.read_bytes()).digest() == before

    print(values.to_string())
    print(output_dir / f"{figure}.png")
