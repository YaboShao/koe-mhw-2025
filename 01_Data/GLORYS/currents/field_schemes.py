"""Prepare comparable 2025 surface-current fields for two current-field schemes.

The only plotted variables are native-grid means of GLORYS surface uo and vo,
and their vector magnitude. Existing March--June means are checked against the
same raw archive and reused on the common January--September ocean mask.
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
CONFIG = PAPER / "config.py"
SOURCE = Path(
    str(
        __import__("analysis_paths").raw_path("glorys_history")
        / "2025/CMEMS_uo_vo_2025_0_300m_FullYear_120E240E_20N60N.nc"
    )
)
OLD_MONTHLY = (
    PAPER
    / "Kuroshio_velocity_axis_validation_2025"
    / "intermediate"
    / "monthly_mean_surface_current_Mar_Jun_2025.nc"
)
INTERMEDIATE = HERE / "intermediate"
QC = HERE / "qc"
OUTPUT = INTERMEDIATE / "surface_current_fields_2025.nc"
LON_RANGE = (132.0, 142.0)
LAT_RANGE = (29.5, 36.0)


def load_config():
    spec = importlib.util.spec_from_file_location("active_current_paper_config", CONFIG)
    cfg = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(cfg)
    return cfg


def panels(cfg):
    periods = [
        ("early", "Early 2025", "2025-01-01", "2025-03-31"),
        ("pre_event", "Pre-event", cfg.PRE_EVENT_START, cfg.PRE_EVENT_END),
        ("event", "Event", cfg.EVENT_START, cfg.EVENT_END),
    ]
    months = [
        (
            f"month_{month:02d}",
            f"{pd.Timestamp(2025, month, 1):%B} 2025",
            f"2025-{month:02d}-01",
            str((pd.Timestamp(2025, month, 1) + pd.offsets.MonthEnd()).date()),
        )
        for month in range(3, 9)
    ]
    return periods + months


def main() -> None:
    INTERMEDIATE.mkdir(parents=True, exist_ok=True)
    QC.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    definitions = panels(cfg)
    if [(x[2], x[3]) for x in definitions[:3]] != [
        ("2025-01-01", "2025-03-31"),
        ("2025-04-01", "2025-06-17"),
        ("2025-06-18", "2025-09-01"),
    ]:
        raise ValueError("Formal config windows do not match the requested periods")
    needed = pd.date_range("2025-01-01", cfg.EVENT_END, freq="D")
    with Dataset(SOURCE) as src:
        all_lon = np.asarray(src["longitude"][:], dtype=float)
        all_lat = np.asarray(src["latitude"][:], dtype=float)
        xi = np.flatnonzero((all_lon >= LON_RANGE[0]) & (all_lon <= LON_RANGE[1]))
        yi = np.flatnonzero((all_lat >= LAT_RANGE[0]) & (all_lat <= LAT_RANGE[1]))
        if (
            len(xi) < 100
            or len(yi) < 70
            or not np.all(np.diff(xi) == 1)
            or not np.all(np.diff(yi) == 1)
        ):
            raise ValueError("Requested contiguous native GLORYS grid is incomplete")
        lon, lat = all_lon[xi], all_lat[yi]
        depth = float(src["depth"][0])
        if src["uo"].units != "m s-1" or src["vo"].units != "m s-1":
            raise ValueError("Unexpected GLORYS current units")
        dates = pd.DatetimeIndex(
            pd.Timestamp(str(d)[:10]) for d in num2date(src["time"][:], src["time"].units)
        )
        if not dates.is_unique or not dates.is_monotonic_increasing:
            raise ValueError("Source dates are duplicated or out of order")
        source_indices = dates.get_indexer(needed)
        if (source_indices < 0).any() or not np.all(np.diff(source_indices) == 1):
            raise ValueError("Daily uo/vo do not completely cover Jan 1--Sep 1")
        u_blocks, v_blocks = [], []
        for month in range(1, 10):
            indices = source_indices[needed.month == month]
            if len(indices) == 0:
                continue
            slab = (
                slice(int(indices[0]), int(indices[-1]) + 1),
                0,
                slice(int(yi[0]), int(yi[-1]) + 1),
                slice(int(xi[0]), int(xi[-1]) + 1),
            )
            u_blocks.append(np.ma.filled(src["uo"][slab], np.nan).astype("float64"))
            v_blocks.append(np.ma.filled(src["vo"][slab], np.nan).astype("float64"))
    u_daily, v_daily = np.concatenate(u_blocks), np.concatenate(v_blocks)
    if u_daily.shape != v_daily.shape or u_daily.shape[0] != len(needed):
        raise ValueError("Daily GLORYS arrays have mismatched dimensions")
    finite = np.isfinite(u_daily) & np.isfinite(v_daily)
    common = finite.all(axis=0)
    if not common.any():
        raise ValueError("No ocean grid cells complete across Jan 1--Sep 1")

    old_means = {}
    old_diffs = {}
    with xr.open_dataset(OLD_MONTHLY) as old:
        if (
            Path(old.attrs["source"]) != SOURCE
            or abs(float(old.attrs["surface_depth_m"]) - depth) > 1e-7
        ):
            raise ValueError("Existing March--June means have different source or surface depth")
        ox = (old.longitude.values >= LON_RANGE[0]) & (old.longitude.values <= LON_RANGE[1])
        oy = (old.latitude.values >= LAT_RANGE[0]) & (old.latitude.values <= LAT_RANGE[1])
        if not np.allclose(old.longitude.values[ox], lon, atol=1e-5) or not np.allclose(
            old.latitude.values[oy], lat, atol=1e-5
        ):
            raise ValueError("Existing March--June grid differs from new native grid")
        old_mask = old.common_ocean_mask.values[oy][:, ox].astype(bool)
        if not np.all(common <= old_mask):
            raise ValueError("New all-period ocean mask is not a subset of old March--June mask")
        for month in range(3, 7):
            old_means[month] = (
                old.uo_mean.sel(month=month).values[oy][:, ox].astype(float),
                old.vo_mean.sel(month=month).values[oy][:, ox].astype(float),
            )

    field_u, field_v, field_speed, panel_qc = [], [], [], {}
    for key, label, start, end in definitions:
        expected = pd.date_range(start, end, freq="D")
        select = (needed >= expected[0]) & (needed <= expected[-1])
        if not needed[select].equals(expected):
            raise ValueError(f"Missing daily records in {label}")
        raw_u = u_daily[select]
        raw_v = v_daily[select]
        mean_u = np.full(common.shape, np.nan, dtype="float64")
        mean_v = np.full(common.shape, np.nan, dtype="float64")
        mean_u[common] = raw_u[:, common].mean(axis=0)
        mean_v[common] = raw_v[:, common].mean(axis=0)
        if key.startswith("month_") and int(key[-2:]) in old_means:
            month = int(key[-2:])
            old_u, old_v = old_means[month]
            diffs = [
                float(np.nanmax(np.abs(old_u[common] - mean_u[common]))),
                float(np.nanmax(np.abs(old_v[common] - mean_v[common]))),
            ]
            if max(diffs) > 2e-6:
                raise ValueError(
                    f"Existing {label} monthly means disagree with the raw source: {diffs}"
                )
            old_diffs[key] = {"uo_max_abs_m_s": diffs[0], "vo_max_abs_m_s": diffs[1]}
            mean_u[common], mean_v[common] = old_u[common], old_v[common]
        speed = np.hypot(mean_u, mean_v)
        field_u.append(mean_u.astype("float32"))
        field_v.append(mean_v.astype("float32"))
        field_speed.append(speed.astype("float32"))
        panel_qc[key] = {
            "label": label,
            "start": start,
            "end": end,
            "expected_days": len(expected),
            "actual_days": int(select.sum()),
            "partial_missing_cells_in_window": int(
                np.count_nonzero(
                    (np.isfinite(raw_u) & np.isfinite(raw_v)).any(axis=0)
                    & ~(np.isfinite(raw_u) & np.isfinite(raw_v)).all(axis=0)
                )
            ),
            "mean_speed_m_s": float(np.nanmean(speed)),
            "max_speed_m_s": float(np.nanmax(speed)),
        }
    u_stack, v_stack, speed_stack = map(np.stack, (field_u, field_v, field_speed))
    if not np.allclose(
        speed_stack, np.hypot(u_stack, v_stack), rtol=2e-6, atol=2e-7, equal_nan=True
    ):
        raise AssertionError("Product speed does not equal hypot of mean uo and vo")
    data = xr.Dataset(
        {
            "uo_mean": (("panel", "latitude", "longitude"), u_stack),
            "vo_mean": (("panel", "latitude", "longitude"), v_stack),
            "speed_of_mean_vector": (("panel", "latitude", "longitude"), speed_stack),
            "common_ocean_mask": (("latitude", "longitude"), common.astype("int8")),
        },
        coords={
            "panel": [p[0] for p in definitions],
            "latitude": lat.astype("float32"),
            "longitude": lon.astype("float32"),
        },
        attrs={
            "source": str(SOURCE),
            "source_bytes": SOURCE.stat().st_size,
            "reused_march_june_means": str(OLD_MONTHLY),
            "surface_depth_m": depth,
            "method": "mean native daily uo and vo first, then speed=hypot(mean_uo,mean_vo)",
            "mask": "joint uo/vo finite on every day 2025-01-01 through 2025-09-01",
        },
    )
    data.to_netcdf(
        OUTPUT,
        encoding={
            name: {"zlib": True, "complevel": 4}
            for name in ("uo_mean", "vo_mean", "speed_of_mean_vector")
        },
    )
    qc = {
        "status": "PASS",
        "source": str(SOURCE),
        "source_bytes": SOURCE.stat().st_size,
        "source_date_range": [str(dates[0].date()), str(dates[-1].date())],
        "surface_depth_m": depth,
        "native_grid_shape": list(common.shape),
        "native_grid_extent": [float(lon[0]), float(lon[-1]), float(lat[0]), float(lat[-1])],
        "requested_extent": [*LON_RANGE, *LAT_RANGE],
        "common_ocean_cells": int(common.sum()),
        "ever_valid_ocean_cells": int(finite.any(axis=0).sum()),
        "partial_missing_cells_all_dates": int(np.count_nonzero(finite.any(axis=0) & ~common)),
        "all_panels_identical_mask": bool(
            all(np.array_equal(np.isfinite(x), common) for x in field_u + field_v)
        ),
        "speed_definition": data.attrs["method"],
        "reused_march_june_means": str(OLD_MONTHLY),
        "march_june_reuse_comparison": old_diffs,
        "panels": panel_qc,
        "output": str(OUTPUT),
    }
    (QC / "preparation.json").write_text(json.dumps(qc, indent=2), encoding="utf-8")
    print(json.dumps(qc, indent=2))


if __name__ == "__main__":
    main()
