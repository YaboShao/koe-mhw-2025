"""Draw an annual series from standardized data."""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from compact_layout import center_axes_ink


def _annual(
    data: pd.DataFrame,
    column: str,
    ylabel: str,
    title: str,
    color: str,
    output: Path,
    reference_label: str = "1994–2023 mean",
    legend_location: str = "upper left",
    shade_sd: bool = False,
    legend_ncol: int = 1,
    legend_clearance: bool = False,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    expected = list(range(1994, 2027))
    if data.year.astype(int).tolist() != expected or data[column].isna().any():
        raise RuntimeError(f"Annual source is not a complete 1994–2025 series: {column}")
    baseline = data.loc[data.year.between(1994, 2023), column].mean()
    value_2025 = data.loc[data.year.eq(2025), column].iat[0]
    fig, ax = plt.subplots(figsize=(18 / 2.54, 8.3 / 2.54))
    ax.plot(
        data.year,
        data[column],
        color=color,
        lw=1.9,
        marker="o",
        ms=4.0,
        label="Annual value",
        zorder=3,
    )
    ax.scatter(
        2025,
        value_2025,
        color="#c83e3a",
        edgecolor="white",
        linewidth=0.9,
        s=72,
        zorder=5,
        label="2025",
    )
    ax.axhline(baseline, color="#5e6670", ls="--", lw=1.2, label=reference_label, zorder=2)
    if shade_sd:
        reference = data.loc[data.year.between(1994, 2023), column]
        ax.fill_between(
            data.year,
            baseline - reference.std(ddof=0),
            baseline + reference.std(ddof=0),
            color="#9ca3af",
            alpha=0.25,
            label="1994–2023 ±1 SD",
            zorder=1,
        )
    if legend_clearance and legend_location == "upper left":
        lower, _ = ax.get_ylim()
        peak = float(data[column].max())
        # Reserve a slim in-axis band for the two-row key while retaining the
        # requested upper-left placement and keeping the peak visible.
        ax.set_ylim(lower, peak + 0.35 * (peak - lower))
    ax.set(title=title, xlabel="Year", ylabel=ylabel, xlim=(1993.4, 2026.6))
    ax.set_xticks([1994, 1998, 2002, 2006, 2010, 2014, 2018, 2022, 2025])
    ax.grid(axis="y", color="0.86", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        loc=legend_location,
        ncol=legend_ncol,
        borderaxespad=0.45,
        columnspacing=0.8,
        handlelength=1.7,
    )
    fig.subplots_adjust(left=0.085, right=0.97, top=0.893, bottom=0.172)
    center_axes_ink(fig, ax)
    for suffix in ("png", "pdf"):
        fig.savefig(output.with_suffix(f".{suffix}"), dpi=300)
    plt.close(fig)
