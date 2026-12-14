"""Plot high-value-box heat-budget anomaly stage means from saved 2-D products.

This diagnostic reads standardized oceanographic products and does not rerun the heat
budget.  It area-averages the saved 2025-minus-1994--2023 daily anomaly fields
over the union of the two frozen high-value boxes.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from eq03_heat_budget import residual
import xarray as xr

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent.parent
DATA = HERE / "data"
FIGURE = HERE / "figure"
QC = HERE / "qc"
ANOMALY_DAILY = PAPER / "02_HEAT_BUDGET" / "HB_clim_Hrho_0401_0910" / "anomaly_2025" / "daily_2d"
AREA_GRID = (
    PAPER
    / "01_MLD_DIAGNOSTIC"
    / "density_1C_equiv_202412_202509"
    / "intermediate"
    / "mld_density_1Ceq_20241201_20250930.nc"
)
DAILY_OUTPUT = DATA / "high_value_boxes_daily_hb_anomaly_20250401_20250901.csv"
STAGE_OUTPUT = DATA / "high_value_boxes_hb_anomaly_stage_means_20250401_20250901.csv"
QC_OUTPUT = QC / "qc.json"
FIGURE_OUTPUT = FIGURE / "high_value_boxes_hb_anomaly_stage_means.png"
START, EVENT_START, EVENT_END = (
    pd.Timestamp("2025-04-01"),
    pd.Timestamp("2025-06-18"),
    pd.Timestamp("2025-09-01"),
)
TERMS = ("TENDENCY", "QFLUX", "HADV")
ORDER = (*TERMS, "RES_recomputed")
COLORS = ("#111111", "#E68600", "#008C8C", "#6B7F2A")


def load_config():
    spec = importlib.util.spec_from_file_location(
        "r145_high_value_preview_config", PAPER / "config.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def box_mask(lat: np.ndarray, lon: np.ndarray, boxes: tuple) -> np.ndarray:
    mask = np.zeros((lat.size, lon.size), dtype=bool)
    for _, lon_min, lon_max, lat_min, lat_max in boxes:
        mask |= (
            (lat[:, None] >= lat_min)
            & (lat[:, None] <= lat_max)
            & (lon[None, :] >= lon_min)
            & (lon[None, :] <= lon_max)
        )
    return mask


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    DATA.mkdir(exist_ok=True)
    FIGURE.mkdir(exist_ok=True)
    QC.mkdir(exist_ok=True)
    config = load_config()
    dates = pd.date_range(START, EVENT_END, freq="D")

    with xr.open_dataset(AREA_GRID) as opened:
        area_grid = opened[["cell_area_m2", "official_surface_ocean_mask"]].load()
    first_path = ANOMALY_DAILY / f"HB_daily_2d_Hrho1Ceq_anomaly_{dates[0]:%Y%m%d}.nc"
    with xr.open_dataset(first_path) as opened:
        first = opened.load()
    if not (
        np.array_equal(first.lat.values, area_grid.lat.values)
        and np.array_equal(first.lon.values, area_grid.lon.values)
    ):
        raise ValueError("Saved anomaly and saved area grid coordinates do not match exactly")
    base_mask = box_mask(
        first.lat.values, first.lon.values, config.HIGH_VALUE_BOXES
    ) & area_grid.official_surface_ocean_mask.values.astype(bool)
    if not base_mask.any():
        raise ValueError("The configured high-value-box union contains no valid ocean cells")
    cell_area = area_grid.cell_area_m2.values.astype(float)

    rows: list[dict[str, object]] = []
    source_hashes: dict[str, str] = {}
    for date in dates:
        source = ANOMALY_DAILY / f"HB_daily_2d_Hrho1Ceq_anomaly_{date:%Y%m%d}.nc"
        if not source.is_file():
            raise FileNotFoundError(source)
        with xr.open_dataset(source) as opened:
            daily = opened[list(TERMS)].load().squeeze("time", drop=True)
        row: dict[str, object] = {"date": date.strftime("%Y-%m-%d")}
        for term in TERMS:
            values = daily[term].values.astype(float)
            valid = base_mask & np.isfinite(values)
            if not valid.any():
                raise ValueError(
                    f"No finite high-value-box anomaly cells for {date:%Y-%m-%d} {term}"
                )
            row[term] = float(np.sum(values[valid] * cell_area[valid]) / np.sum(cell_area[valid]))
        rows.append(row)
        source_hashes[source.name] = sha256(source)

    daily = pd.DataFrame(rows)
    daily["date"] = pd.to_datetime(daily["date"])
    daily["RES_recomputed"] = residual(daily.TENDENCY, daily.QFLUX, daily.HADV)
    if len(daily) != 154 or daily.isna().any().any():
        raise ValueError(
            "Expected 154 complete daily anomaly rows from 2025-04-01 through 2025-09-01"
        )
    daily.to_csv(DAILY_OUTPUT, index=False, float_format="%.12g")

    stages = (
        ("before_event", "(a) Before event: 1 Apr–17 Jun", daily[daily.date < EVENT_START]),
        ("event_period", "(b) Event period: 18 Jun–1 Sep", daily[daily.date >= EVENT_START]),
    )
    stage_rows = []
    means = []
    for stage_id, title, subset in stages:
        if len(subset) not in (76, 78):
            raise ValueError(f"Unexpected day count for {stage_id}: {len(subset)}")
        values = subset[list(ORDER)].mean()
        means.append(values)
        stage_rows.extend(
            {
                "stage_id": stage_id,
                "stage_label": title,
                "n_days": len(subset),
                "term": term,
                "mean_anomaly_degC_day": float(values[term]),
            }
            for term in ORDER
        )
    stage_table = pd.DataFrame(stage_rows)
    stage_table.to_csv(STAGE_OUTPUT, index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
