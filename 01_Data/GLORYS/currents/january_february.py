"""Prepare 2025 native-grid GLORYS surface-current means for monthly and event-period figures.

All periods use the identical native-grid mask and the shallowest uo/vo level.
The exploratory core diagnostic is a globally optimal native-cell speed ridge.
No smoothing, interpolation, or line editing is applied.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from netCDF4 import Dataset, num2date

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
CONFIG_PATH = PAPER / "config.py"
SOURCE = Path(
    str(
        __import__("analysis_paths").raw_path("glorys_history")
        / "2025/CMEMS_uo_vo_2025_0_300m_FullYear_120E240E_20N60N.nc"
    )
)
STATIC = Path(
    str(__import__("analysis_paths").raw_path("glorys_static") / "GLO-MFC_001_030_mask_bathy.nc")
)
INTERMEDIATE = HERE / "intermediate"
QC = HERE / "qc"
LON_LIMIT = (130.0, 142.0)
LAT_LIMIT = (29.5, 35.5)
CORE_LAT_LIMIT = (30.0, 35.5)
MAX_STEP_CELLS = 3  # 0.25 deg lat per 1/12 deg lon; conservative path continuity


def speed_ridge(speed: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Maximize summed mean-vector speed along a native-cell continuous route.

    The entire 130--142 E corridor is solved at once. Each longitudinal move
    can shift at most three native latitude cells. This is a selection rule,
    not post-processing: output points are actual source-grid cell centres.
    """
    corridor = (lat >= CORE_LAT_LIMIT[0]) & (lat <= CORE_LAT_LIMIT[1])
    score = np.asarray(speed[corridor], float)
    if np.any(~np.isfinite(score).any(axis=0)):
        raise ValueError("No finite ridge candidate at one or more longitudes")
    nlat, nlon = score.shape
    dp = np.full((nlat, nlon), -np.inf)
    prior = np.full((nlat, nlon), -1, dtype=np.int16)
    dp[:, 0] = np.where(np.isfinite(score[:, 0]), score[:, 0], -np.inf)
    for x in range(1, nlon):
        for y in np.flatnonzero(np.isfinite(score[:, x])):
            lo, hi = max(0, y - MAX_STEP_CELLS), min(nlat, y + MAX_STEP_CELLS + 1)
            previous = dp[lo:hi, x - 1]
            k = int(np.argmax(previous))
            if np.isfinite(previous[k]):
                dp[y, x] = previous[k] + score[y, x]
                prior[y, x] = lo + k
    if not np.isfinite(dp[:, -1]).any():
        raise ValueError("No continuous speed-ridge path across domain")
    indices = np.empty(nlon, dtype=int)
    indices[-1] = int(np.argmax(dp[:, -1]))
    for x in range(nlon - 1, 0, -1):
        indices[x - 1] = prior[indices[x], x]
        if indices[x - 1] < 0:
            raise ValueError("Broken speed-ridge backtrace")
    return lat[corridor][indices], score[indices, np.arange(nlon)]


def load_config():
    spec = importlib.util.spec_from_file_location("active_paper_config", CONFIG_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def period_definitions(config):
    return {
        "January 2025": ("2025-01-01", "2025-01-31"),
        "February 2025": ("2025-02-01", "2025-02-28"),
        "March 2025": ("2025-03-01", "2025-03-31"),
        "April 2025": ("2025-04-01", "2025-04-30"),
        "May 2025": ("2025-05-01", "2025-05-31"),
        "June 2025": ("2025-06-01", "2025-06-30"),
        "Pre-event": (config.PRE_EVENT_START, config.PRE_EVENT_END),
        "Event": (config.EVENT_START, config.EVENT_END),
    }


def main():
    INTERMEDIATE.mkdir(parents=True, exist_ok=True)
    QC.mkdir(parents=True, exist_ok=True)
    config = load_config()
    periods = period_definitions(config)
    needed = pd.date_range("2025-01-01", periods["Event"][1], freq="D")
    if needed[-1] > pd.Timestamp("2025-12-31"):
        raise ValueError("Event extends past 2025 source")
    with Dataset(SOURCE) as ds:
        lon_all = np.asarray(ds["longitude"][:], float)
        lat_all = np.asarray(ds["latitude"][:], float)
        xi = np.flatnonzero((lon_all >= LON_LIMIT[0]) & (lon_all <= LON_LIMIT[1]))
        yi = np.flatnonzero((lat_all >= LAT_LIMIT[0]) & (lat_all <= LAT_LIMIT[1]))
        if len(xi) < 2 or len(yi) < 2:
            raise ValueError("Requested native-grid domain absent")
        lon, lat = lon_all[xi], lat_all[yi]
        depth = float(ds["depth"][0])
        dates = pd.DatetimeIndex(
            [pd.Timestamp(str(t)[:10]) for t in num2date(ds["time"][:], ds["time"].units)]
        )
        if not dates.is_unique or not dates.is_monotonic_increasing:
            raise ValueError("Source dates duplicate or unsorted")
        selected = dates.get_indexer(needed)
        if (selected < 0).any():
            raise ValueError("Missing source dates: " + str(needed[selected < 0].tolist()))
        if ds["uo"].units != "m s-1" or ds["vo"].units != "m s-1":
            raise ValueError("Unexpected current units")
        u_list, v_list = [], []
        # Consecutive month blocks keep reads bounded and match native daily records.
        for month in range(1, needed[-1].month + 1):
            idx = selected[needed.month == month]
            if len(idx) == 0:
                continue
            u_list.append(
                np.ma.filled(
                    ds["uo"][
                        int(idx[0]) : int(idx[-1]) + 1, 0, yi[0] : yi[-1] + 1, xi[0] : xi[-1] + 1
                    ],
                    np.nan,
                ).astype("float64")
            )
            v_list.append(
                np.ma.filled(
                    ds["vo"][
                        int(idx[0]) : int(idx[-1]) + 1, 0, yi[0] : yi[-1] + 1, xi[0] : xi[-1] + 1
                    ],
                    np.nan,
                ).astype("float64")
            )
    u_daily = np.concatenate(u_list)
    v_daily = np.concatenate(v_list)
    if u_daily.shape[0] != len(needed) or v_daily.shape != u_daily.shape:
        raise ValueError("Native daily shape mismatch")
    finite = np.isfinite(u_daily) & np.isfinite(v_daily)
    common = finite.all(axis=0)
    if not common.any():
        raise ValueError("No complete ocean cells")
    with Dataset(STATIC) as ds:
        static_lon_all = np.asarray(ds["longitude"][:], float)
        static_lat_all = np.asarray(ds["latitude"][:], float)
        static_x = np.searchsorted(static_lon_all, lon)
        static_y = np.searchsorted(static_lat_all, lat)
        static_lon = static_lon_all[static_x]
        static_lat = static_lat_all[static_y]
        if not np.allclose(static_lon, lon, atol=1e-4) or not np.allclose(
            static_lat, lat, atol=1e-4
        ):
            raise ValueError("Static bathymetry grid differs from GLORYS")
        bathy = np.ma.filled(
            ds["deptho"][static_y[0] : static_y[-1] + 1, static_x[0] : static_x[-1] + 1], np.nan
        ).astype("float32")

    rows = []
    axis_rows = []
    monthly_qc = []
    fields = {}
    for name, (start, end) in periods.items():
        expected = pd.date_range(start, end, freq="D")
        mask = (needed >= expected[0]) & (needed <= expected[-1])
        actual = needed[mask]
        if not actual.equals(expected):
            raise ValueError(f"Incomplete {name}: {len(actual)} of {len(expected)} days")
        if not np.all(finite[mask, :, :][:, common]):
            raise ValueError(f"Common mask has missing u/v for {name}")
        u = np.mean(u_daily[mask, :, :][:, common], axis=0)
        v = np.mean(v_daily[mask, :, :][:, common], axis=0)
        full_u = np.full(common.shape, np.nan)
        full_v = np.full(common.shape, np.nan)
        full_u[common], full_v[common] = u, v
        u, v = full_u, full_v
        u[~common] = np.nan
        v[~common] = np.nan
        speed = np.hypot(u, v)
        fields[name] = (u, v, speed)
        axis, core_speed = speed_ridge(speed, lat)
        for j, longitude in enumerate(lon):
            axis_rows.append(
                {
                    "period": name,
                    "longitude": float(longitude),
                    "latitude": float(axis[j]),
                    "core_speed_m_s": float(core_speed[j]),
                }
            )
        jumps = np.abs(np.diff(axis))
        jumps = jumps[np.isfinite(jumps)]
        rows.append(
            {
                "period": name,
                "start": start,
                "end": end,
                "expected_days": len(expected),
                "actual_days": len(actual),
                "source_u_missing_fraction_ocean": float(
                    (~np.isfinite(u_daily[mask, :, :][:, common])).mean()
                ),
                "source_v_missing_fraction_ocean": float(
                    (~np.isfinite(v_daily[mask, :, :][:, common])).mean()
                ),
                "max_speed_m_s": float(np.nanmax(speed)),
                "area_mean_speed_m_s": float(np.nanmean(speed)),
                "axis_lat_min_degN": float(np.nanmin(axis)),
                "axis_lat_max_degN": float(np.nanmax(axis)),
                "axis_lon_min_degE": float(lon[np.isfinite(axis)].min()),
                "axis_lon_max_degE": float(lon[np.isfinite(axis)].max()),
                "axis_max_adjacent_jump_deg": float(jumps.max()) if len(jumps) else np.nan,
                "axis_jump_over_0p5deg_count": int(np.count_nonzero(jumps > 0.5)),
                "axis_valid_longitude_fraction": float(np.isfinite(axis).mean()),
                "axis_at_south_corridor_boundary_count": int(
                    np.count_nonzero(
                        axis == lat[(lat >= CORE_LAT_LIMIT[0]) & (lat <= CORE_LAT_LIMIT[1])][0]
                    )
                ),
                "axis_at_north_corridor_boundary_count": int(
                    np.count_nonzero(
                        axis == lat[(lat >= CORE_LAT_LIMIT[0]) & (lat <= CORE_LAT_LIMIT[1])][-1]
                    )
                ),
            }
        )
        if name in ("March 2025", "April 2025", "May 2025", "June 2025"):
            monthly_qc.append(rows[-1])
    names = list(periods)
    data = xr.Dataset(
        {
            "uo_mean": (
                ("period", "latitude", "longitude"),
                np.stack([fields[k][0] for k in names]).astype("float32"),
            ),
            "vo_mean": (
                ("period", "latitude", "longitude"),
                np.stack([fields[k][1] for k in names]).astype("float32"),
            ),
            "speed_of_mean_vector": (
                ("period", "latitude", "longitude"),
                np.stack([fields[k][2] for k in names]).astype("float32"),
            ),
            "common_ocean_mask": (("latitude", "longitude"), common.astype("int8")),
            "deptho": (("latitude", "longitude"), bathy),
        },
        coords={
            "period": names,
            "longitude": lon.astype("float32"),
            "latitude": lat.astype("float32"),
        },
    )
    data.attrs.update(
        source=str(SOURCE),
        static_grid=str(STATIC),
        surface_depth_m=depth,
        method="mean native daily uo and vo first, then hypot of mean vector",
        mask="joint uo/vo finite on every day 2025-01-01 through event end",
        axis_definition="globally maximum summed speed-of-mean-vector native-cell ridge, 130-142E and 30-35.5N, adjacent latitude move <=3 native cells; exploratory, no smoothing or line editing",
    )
    product = INTERMEDIATE / "surface_current_period_means_2025.nc"
    data.to_netcdf(
        product,
        encoding={
            k: {"zlib": True, "complevel": 4}
            for k in ("uo_mean", "vo_mean", "speed_of_mean_vector")
        },
    )
    monthly = data.sel(period=["March 2025", "April 2025", "May 2025", "June 2025"])
    monthly.to_netcdf(INTERMEDIATE / "02_monthly_current_Mar_Jun.nc")
    pd.DataFrame(axis_rows).to_csv(INTERMEDIATE / "01_axis_evolution_2025.csv", index=False)
    pd.DataFrame(rows).to_csv(QC / "period_qc.csv", index=False)
    report = {
        "status": "PASS",
        "source": str(SOURCE),
        "source_bytes": SOURCE.stat().st_size,
        "source_start": str(dates[0].date()),
        "source_end": str(dates[-1].date()),
        "surface_depth_m": depth,
        "grid_shape_lat_lon": list(common.shape),
        "grid_extent": [float(lon[0]), float(lon[-1]), float(lat[0]), float(lat[-1])],
        "common_mask_cells": int(common.sum()),
        "source_ever_valid_cells": int(finite.any(axis=0).sum()),
        "common_mask_fraction_of_ever_valid": float(common.sum() / finite.any(axis=0).sum()),
        "all_daily_masks_identical_to_common": bool(
            np.array_equal(finite, np.broadcast_to(common, finite.shape))
        ),
        "periods": rows,
        "march_june_qc": monthly_qc,
        "axis_definition": data.attrs["axis_definition"],
        "event_period_from_config": [config.EVENT_START, config.EVENT_END],
        "pre_event_period_from_config": [config.PRE_EVENT_START, config.PRE_EVENT_END],
    }
    (QC / "calculation_qc.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "status",
                    "surface_depth_m",
                    "common_mask_cells",
                    "all_daily_masks_identical_to_common",
                )
            },
            indent=2,
        )
    )
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
