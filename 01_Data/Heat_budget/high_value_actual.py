"""Area-average the spatial union of config-defined high-value boxes."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
EXPERIMENT = HERE / "HB_Hrho1Ceq_202504_202509"
DATA, DAILY_2D = EXPERIMENT / "intermediate", EXPERIMENT / "intermediate" / "daily_2d"
MLD = (
    PAPER
    / "01_MLD_DIAGNOSTIC"
    / "density_1C_equiv_202412_202509"
    / "intermediate"
    / "mld_density_1Ceq_20241201_20250930.nc"
)
START, END, REGION_ID = "2025-04-01", "2025-09-30", "combined_high_value_boxes"
TERMS = ("TENDENCY", "QFLUX", "HADV")

spec = importlib.util.spec_from_file_location("r145_config", PAPER / "config.py")
assert spec and spec.loader
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)


def main() -> None:
    with xr.open_dataset(MLD) as ds:
        grid = ds.load()
    lat, lon = grid.lat.values, grid.lon.values
    box = np.zeros((lat.size, lon.size), dtype=bool)
    for _, lon_min, lon_max, lat_min, lat_max in config.HIGH_VALUE_BOXES:
        box |= (
            (lat[:, None] >= lat_min)
            & (lat[:, None] <= lat_max)
            & (lon[None, :] >= lon_min)
            & (lon[None, :] <= lon_max)
        )
    area = grid.cell_area_m2.values.astype(float)
    ocean = grid.official_surface_ocean_mask.values.astype(bool)
    base = box & ocean
    if not base.any():
        raise RuntimeError("Configured high-value-box union has no ocean grid cells")
    rows = []
    for date in pd.date_range(START, END, freq="D"):
        path = DAILY_2D / f"HB_daily_2d_Hrho1Ceq_{date:%Y%m%d}.nc"
        if not path.is_file():
            raise FileNotFoundError(path)
        with xr.open_dataset(path) as ds:
            q = ds.load().squeeze("time")
        h = q.H.values.astype(float)
        row = {"date": date.strftime("%Y-%m-%d")}
        for name in TERMS:
            values = q[name].values.astype(float)
            valid = base & np.isfinite(h) & np.isfinite(values)
            row[name] = (
                float((values[valid] * area[valid]).sum() / area[valid].sum())
                if valid.any()
                else np.nan
            )
        rows.append(row)
    label = f"{START.replace('-', '')}_{END.replace('-', '')}"
    pd.DataFrame(rows).to_csv(
        DATA / f"HB_daily_regional_mean_Hrho1Ceq_{REGION_ID}_{label}.csv",
        index=False,
        float_format="%.17g",
    )
    print(f"WROTE {REGION_ID}")


if __name__ == "__main__":
    main()
