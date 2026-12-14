"""Prepare native-grid March--June mean GLORYS surface u/v and vector speed."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from netCDF4 import Dataset, num2date

HERE = Path(__file__).resolve().parent
DATA, QC = HERE / "intermediate", HERE / "qc"
SOURCE = Path(
    str(
        __import__("analysis_paths").raw_path("glorys_history")
        / "2025/CMEMS_uo_vo_2025_0_300m_FullYear_120E240E_20N60N.nc"
    )
)
LON_BUFFER = (129.0, 143.0)
LAT_BUFFER = (28.0, 37.0)
MONTHS = (3, 4, 5, 6)


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    QC.mkdir(parents=True, exist_ok=True)
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    with Dataset(SOURCE) as src:
        lon_all = np.asarray(src["longitude"][:], float)
        lat_all = np.asarray(src["latitude"][:], float)
        xi = np.flatnonzero((lon_all >= LON_BUFFER[0]) & (lon_all <= LON_BUFFER[1]))
        yi = np.flatnonzero((lat_all >= LAT_BUFFER[0]) & (lat_all <= LAT_BUFFER[1]))
        if len(xi) < 100 or len(yi) < 80:
            raise ValueError("Buffered extraction domain incomplete")
        lon, lat = lon_all[xi], lat_all[yi]
        times = pd.DatetimeIndex(
            [pd.Timestamp(str(t)[:10]) for t in num2date(src["time"][:], src["time"].units)]
        )
        if not times.is_unique or not times.is_monotonic_increasing:
            raise ValueError("Duplicate or disordered source dates")
        if src["uo"].units != "m s-1" or src["vo"].units != "m s-1":
            raise ValueError("Unexpected velocity units")
        depth = float(src["depth"][0])
        u_month, v_month, raw_masks, qc_months = [], [], [], {}
        for month in MONTHS:
            expected = pd.date_range(f"2025-{month:02d}-01", periods=1)
            expected = pd.date_range(expected[0], expected[0] + pd.offsets.MonthEnd(0), freq="D")
            idx = times.get_indexer(expected)
            if (idx < 0).any() or not np.array_equal(idx, np.arange(idx[0], idx[-1] + 1)):
                raise ValueError(f"Incomplete GLORYS dates: {month}")
            sl = (
                slice(int(idx[0]), int(idx[-1]) + 1),
                0,
                slice(int(yi[0]), int(yi[-1]) + 1),
                slice(int(xi[0]), int(xi[-1]) + 1),
            )
            u = np.ma.filled(src["uo"][sl], np.nan).astype("float64")
            v = np.ma.filled(src["vo"][sl], np.nan).astype("float64")
            if u.shape != v.shape or u.shape[0] != len(expected):
                raise ValueError(f"Unexpected GLORYS shape in month {month}")
            mask = np.isfinite(u) & np.isfinite(v)
            raw_masks.append(mask)
            # A cell is eligible only when its native u and v exist every day.
            complete = mask.all(axis=0)
            u_avg = np.full(complete.shape, np.nan)
            v_avg = np.full(complete.shape, np.nan)
            u_avg[complete] = u[:, complete].mean(axis=0)
            v_avg[complete] = v[:, complete].mean(axis=0)
            u_month.append(u_avg)
            v_month.append(v_avg)
            qc_months[f"2025-{month:02d}"] = {
                "first_day": str(expected[0].date()),
                "last_day": str(expected[-1].date()),
                "actual_days": len(idx),
                "complete_ocean_cells": int(complete.sum()),
                "any_valid_ocean_cells": int(mask.any(axis=0).sum()),
                "partial_missing_ocean_cells": int(np.count_nonzero(mask.any(axis=0) & ~complete)),
            }
    # Identical eligibility mask for all four comparable monthly panels.
    common = np.logical_and.reduce([m.all(axis=0) for m in raw_masks])
    if not common.any():
        raise ValueError("No shared complete ocean cells")
    for k in range(len(MONTHS)):
        u_month[k][~common] = np.nan
        v_month[k][~common] = np.nan
    u_stack, v_stack = np.stack(u_month), np.stack(v_month)
    speed = np.hypot(u_stack, v_stack)
    ds = xr.Dataset(
        {
            "uo_mean": (("month", "latitude", "longitude"), u_stack.astype("float32")),
            "vo_mean": (("month", "latitude", "longitude"), v_stack.astype("float32")),
            "speed_of_mean_vector": (("month", "latitude", "longitude"), speed.astype("float32")),
            "common_ocean_mask": (("latitude", "longitude"), common.astype("int8")),
        },
        coords={
            "month": np.asarray(MONTHS, dtype="int8"),
            "latitude": lat.astype("float32"),
            "longitude": lon.astype("float32"),
        },
        attrs={
            "source": str(SOURCE),
            "source_bytes": SOURCE.stat().st_size,
            "surface_depth_m": depth,
            "method": "mean native daily uo and vo, then hypot of the two mean components",
            "mask": "joint finite uo and vo on all days of March--June; identical across months",
        },
    )
    output = DATA / "monthly_mean_surface_current_Mar_Jun_2025.nc"
    ds.to_netcdf(
        output,
        encoding={
            name: {"zlib": True, "complevel": 4}
            for name in ("uo_mean", "vo_mean", "speed_of_mean_vector")
        },
    )
    report = {
        "status": "PASS",
        "source": str(SOURCE),
        "source_bytes": SOURCE.stat().st_size,
        "source_date_range": [str(times[0].date()), str(times[-1].date())],
        "surface_depth_m": depth,
        "grid_extent": [float(lon[0]), float(lon[-1]), float(lat[0]), float(lat[-1])],
        "native_spacing_deg": [float(np.median(np.diff(lon))), float(np.median(np.diff(lat)))],
        "common_ocean_cells": int(common.sum()),
        "monthly": qc_months,
        "output": str(output),
    }
    (QC / "preparation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
