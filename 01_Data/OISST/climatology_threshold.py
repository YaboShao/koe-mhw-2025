# -*- coding: utf-8 -*-
"""
01_rebuild_hobday_clim_threshold_1994_2023.py

Purpose
-------
Rebuild NP-region OISST Hobday-style daily climatology and 90th-percentile
threshold for baseline 1994-2023, using:
  - no-leap 365-day calendar, Feb 29 removed
  - 11-day circular day-of-year window: target doy +/- 5 days, including target day
  - 31-day circular smoothing for BOTH climatology and threshold

The workflow reads its grid from common/checks/analysis_specs/mhw_grid.json.
The next stage verifies the calculated baseline against the reference contract.
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import xarray as xr

# ============================================================
# Input bindings and method choices
# ============================================================
RAW_ROOT = Path(str(__import__("analysis_paths").raw_path("oisst") / ""))
RAW_FILE_TEMPLATE = "sst.day.mean.{year}.nc"

LEGACY_DIR = Path(str(__import__("analysis_paths").spec_root()))
LEGACY_CLIM_PATH = LEGACY_DIR / "NP_climatology1994_2023.nc"
LEGACY_THRESHOLD_PATH = LEGACY_DIR / "NP_threshold1994_2023.nc"

OUTPUT_DIR = Path(str(__import__("analysis_paths").product_path("mhw_baseline")))

BASELINE_START_YEAR = 1994
BASELINE_END_YEAR = 2023
WINDOW_HALF_WIDTH_DAYS = 5  # +/- 5 days, including target day => 11 days
SMOOTH_WIDTH_DAYS = 31  # circular running mean along doy
THRESHOLD_QUANTILE = 90.0
PERCENTILE_METHOD = "linear"  # numpy>=1.22 uses method; older numpy uses interpolation

RAW_SST_PREFERRED_NAMES = ["sst", "SST", "analysed_sst", "sea_surface_temperature"]
LEGACY_CLIM_PREFERRED_NAMES = ["climatology", "clim", "sst_climatology", "seasonal_climatology"]
LEGACY_THRESHOLD_PREFERRED_NAMES = ["threshold", "thresh", "pct90", "percentile90"]

# Disk cache: useful because baseline cube is ~several GB. It is deleted by default.
KEEP_BASELINE_CACHE = False
CACHE_FILENAME = "baseline_sst_1994_2023_noleap_float32.dat"

# Output NetCDF filenames
OUT_CLIM_FILENAME = "rebuilt_NP_climatology1994_2023_hobday11_smooth31.nc"
OUT_THRESHOLD_FILENAME = "rebuilt_NP_threshold1994_2023_hobday11_smooth31.nc"
OUT_PREFLIGHT_JSON = "rebuild_preflight_qc_01.json"
OUT_METHOD_JSON = "method_lock_01.json"

# ============================================================
# Utilities
# ============================================================
NOLEAP_MONTH_START = np.array(
    [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334], dtype=np.int16
)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def detect_coord_name(ds: xr.Dataset, candidates: List[str]) -> str:
    lower = {name.lower(): name for name in list(ds.coords) + list(ds.dims)}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    raise KeyError(
        f"Could not detect coordinate from candidates={candidates}. Available coords={list(ds.coords)} dims={list(ds.dims)}"
    )


def detect_data_var(ds: xr.Dataset, preferred_names: List[str]) -> str:
    for name in preferred_names:
        if name in ds.data_vars:
            return name
    # fallback: first numeric data variable with at least lat/lon-like dimensions
    for name, da in ds.data_vars.items():
        if np.issubdtype(da.dtype, np.number) and da.ndim >= 2:
            return name
    raise KeyError(f"Could not detect data variable. Available data_vars={list(ds.data_vars)}")


def noleap_doy_from_times(times) -> np.ndarray:
    """Return no-leap day-of-year 1..365 after Feb 29 has been removed."""
    idx = pd.DatetimeIndex(pd.to_datetime(times))
    return (NOLEAP_MONTH_START[idx.month.values - 1] + idx.day.values).astype(np.int16)


def drop_feb29(da_or_ds: xr.Dataset | xr.DataArray, time_name: str = "time"):
    t = pd.DatetimeIndex(pd.to_datetime(da_or_ds[time_name].values))
    keep = ~((t.month == 2) & (t.day == 29))
    return da_or_ds.isel({time_name: keep})


def normalize_raw_lon_if_needed(
    ds: xr.Dataset, lon_name: str, target_lon: np.ndarray
) -> xr.Dataset:
    """Convert raw lon to 0..360 when target grid is 0..360 and raw is -180..180."""
    raw_lon = ds[lon_name].values
    if np.nanmax(target_lon) > 180 and np.nanmin(raw_lon) < 0:
        new_lon = np.mod(raw_lon, 360.0)
        ds = ds.assign_coords({lon_name: new_lon}).sortby(lon_name)
    return ds


def select_to_target_grid(
    ds: xr.Dataset, var_name: str, target_lat: np.ndarray, target_lon: np.ndarray
) -> xr.DataArray:
    lat_name = detect_coord_name(ds, ["lat", "latitude"])
    lon_name = detect_coord_name(ds, ["lon", "longitude"])
    ds = normalize_raw_lon_if_needed(ds, lon_name, target_lon)

    raw_lat = ds[lat_name].values
    raw_lon = ds[lon_name].values

    lat_min, lat_max = float(np.nanmin(target_lat)), float(np.nanmax(target_lat))
    lon_min, lon_max = float(np.nanmin(target_lon)), float(np.nanmax(target_lon))

    lat_slice = slice(lat_min, lat_max) if raw_lat[0] < raw_lat[-1] else slice(lat_max, lat_min)
    lon_slice = slice(lon_min, lon_max) if raw_lon[0] < raw_lon[-1] else slice(lon_max, lon_min)

    sub = ds[var_name].sel({lat_name: lat_slice, lon_name: lon_slice})

    # If slice selection returns the same count but tiny coordinate differences exist, keep it.
    # Otherwise, try nearest selection to exact legacy coordinates.
    if sub.sizes[lat_name] != len(target_lat) or sub.sizes[lon_name] != len(target_lon):
        sub = ds[var_name].sel({lat_name: target_lat, lon_name: target_lon}, method="nearest")

    sub_lat = sub[lat_name].values
    sub_lon = sub[lon_name].values

    if sub.sizes[lat_name] != len(target_lat) or sub.sizes[lon_name] != len(target_lon):
        raise ValueError(
            "Raw subset grid size does not match legacy grid. "
            f"raw subset lat/lon={sub.sizes[lat_name]}/{sub.sizes[lon_name]}, "
            f"legacy lat/lon={len(target_lat)}/{len(target_lon)}"
        )

    if not np.allclose(sub_lat.astype(float), target_lat.astype(float), atol=1e-6, rtol=0):
        maxdiff = float(np.nanmax(np.abs(sub_lat.astype(float) - target_lat.astype(float))))
        raise ValueError(f"Latitude coordinates do not match legacy grid. max_abs_diff={maxdiff}")

    if not np.allclose(sub_lon.astype(float), target_lon.astype(float), atol=1e-6, rtol=0):
        maxdiff = float(np.nanmax(np.abs(sub_lon.astype(float) - target_lon.astype(float))))
        raise ValueError(f"Longitude coordinates do not match legacy grid. max_abs_diff={maxdiff}")

    return sub


def nanpercentile(
    samples: np.ndarray, q: float, axis: int = 0, method: str = "linear"
) -> np.ndarray:
    try:
        return np.nanpercentile(samples, q, axis=axis, method=method)
    except TypeError:
        # numpy<1.22
        return np.nanpercentile(samples, q, axis=axis, interpolation=method)


def cyclic_running_nanmean(arr: np.ndarray, width: int) -> np.ndarray:
    """Circular running mean over first axis, preserving NaNs over land."""
    if width % 2 != 1:
        raise ValueError("SMOOTH_WIDTH_DAYS must be odd.")
    n = arr.shape[0]
    half = width // 2
    out = np.empty_like(arr, dtype=np.float32)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")
        for i in range(n):
            idx = (np.arange(i - half, i + half + 1) % n).astype(np.int16)
            out[i, :, :] = np.nanmean(arr[idx, :, :], axis=0).astype(np.float32)
    return out


def write_netcdf_daily_doy(
    output_path: Path,
    var_name: str,
    data: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    attrs: Dict,
) -> None:
    ds = xr.Dataset(
        data_vars={
            var_name: (("doy", "lat", "lon"), data.astype(np.float32), attrs),
        },
        coords={
            "doy": ("doy", np.arange(1, 366, dtype=np.int16), {"long_name": "no-leap day of year"}),
            "lat": (
                "lat",
                lat.astype(np.float32),
                {"long_name": "Latitude", "units": "degrees_north"},
            ),
            "lon": (
                "lon",
                lon.astype(np.float32),
                {"long_name": "Longitude", "units": "degrees_east"},
            ),
        },
        attrs={
            "baseline_period": f"{BASELINE_START_YEAR}-{BASELINE_END_YEAR}",
            "calendar": "no-leap 365-day; Feb 29 removed before doy calculation",
            "hobday_window": "11-day circular day-of-year window: doy +/- 5 days including center day",
            "smooth": "31-day circular running mean applied along doy",
            "source_raw_root": str(RAW_ROOT),
        },
    )

    encoding = {
        var_name: {
            "zlib": True,
            "complevel": 4,
            "dtype": "float32",
            "_FillValue": np.float32(-9.96921e36),
            "chunksizes": (365, min(80, data.shape[1]), min(200, data.shape[2])),
        }
    }
    try:
        ds.to_netcdf(output_path, engine="netcdf4", encoding=encoding)
    except Exception as exc:
        print(f"[WARN] netcdf4 compressed write failed: {exc}")
        print("[WARN] Retrying with default xarray writer without compression.")
        ds.to_netcdf(output_path)


def main() -> None:
    ensure_dir(OUTPUT_DIR)

    method_lock = {
        "baseline_start_year": BASELINE_START_YEAR,
        "baseline_end_year": BASELINE_END_YEAR,
        "window_half_width_days": WINDOW_HALF_WIDTH_DAYS,
        "window_sample_days": WINDOW_HALF_WIDTH_DAYS * 2 + 1,
        "smooth_width_days": SMOOTH_WIDTH_DAYS,
        "threshold_quantile": THRESHOLD_QUANTILE,
        "percentile_method": PERCENTILE_METHOD,
        "feb29_policy": "removed before no-leap doy assignment",
        "smoothing_policy": "31-day circular smoothing applied to both climatology and threshold",
        "legacy_climatology_path": str(LEGACY_CLIM_PATH),
        "legacy_threshold_path": str(LEGACY_THRESHOLD_PATH),
        "raw_root": str(RAW_ROOT),
    }
    (OUTPUT_DIR / OUT_METHOD_JSON).write_text(
        json.dumps(method_lock, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    from analysis_paths import spec_root, product_path

    grid = json.loads((spec_root() / "mhw_grid.json").read_text())
    target_lat = np.asarray(grid["lat"], dtype=np.float64)
    target_lon = np.asarray(grid["lon"], dtype=np.float64)
    legacy_th_var, legacy_clim_var = "threshold", "climatology"
    legacy_th_shape = legacy_clim_shape = (365, len(target_lat), len(target_lon))
    product_path("oisst_cache").mkdir(parents=True, exist_ok=True)
    n_years = BASELINE_END_YEAR - BASELINE_START_YEAR + 1
    nlat = len(target_lat)
    nlon = len(target_lon)
    print(
        f"      Target grid from legacy: nlat={nlat}, nlon={nlon}, lat={target_lat.min()}..{target_lat.max()}, lon={target_lon.min()}..{target_lon.max()}"
    )

    cache_path = OUTPUT_DIR / CACHE_FILENAME
    if cache_path.exists():
        print(f"[WARN] Removing existing cache: {cache_path}")
        cache_path.unlink()

    cube = np.memmap(cache_path, mode="w+", dtype="float32", shape=(n_years, 365, nlat, nlon))
    cube[:] = np.nan

    preflight = {
        "legacy": {
            "climatology_path": str(LEGACY_CLIM_PATH),
            "threshold_path": str(LEGACY_THRESHOLD_PATH),
            "climatology_variable": legacy_clim_var,
            "threshold_variable": legacy_th_var,
            "climatology_shape": legacy_clim_shape,
            "threshold_shape": legacy_th_shape,
            "nlat": nlat,
            "nlon": nlon,
            "lat_min": float(np.nanmin(target_lat)),
            "lat_max": float(np.nanmax(target_lat)),
            "lon_min": float(np.nanmin(target_lon)),
            "lon_max": float(np.nanmax(target_lon)),
        },
        "years": {},
        "block_reasons": [],
    }

    print("[2/6] Loading yearly OISST, cropping to legacy grid, removing Feb 29...")
    for yi, year in enumerate(range(BASELINE_START_YEAR, BASELINE_END_YEAR + 1)):
        f = RAW_ROOT / RAW_FILE_TEMPLATE.format(year=year)
        if not f.exists():
            raise FileNotFoundError(f"Missing raw OISST file: {f}")

        with xr.open_dataset(f, decode_times=True) as ds:
            time_name = detect_coord_name(ds, ["time"])
            raw_var = detect_data_var(ds, RAW_SST_PREFERRED_NAMES)
            t_raw = pd.DatetimeIndex(pd.to_datetime(ds[time_name].values))
            has_feb29 = bool(np.any((t_raw.month == 2) & (t_raw.day == 29)))

            sub = select_to_target_grid(ds, raw_var, target_lat, target_lon)
            sub = drop_feb29(sub, time_name=time_name)
            t = pd.DatetimeIndex(pd.to_datetime(sub[time_name].values))
            doy = noleap_doy_from_times(t)

            # Keep only the requested year after decoding, for safety.
            year_keep = t.year == year
            sub = sub.isel({time_name: year_keep})
            t = pd.DatetimeIndex(pd.to_datetime(sub[time_name].values))
            doy = noleap_doy_from_times(t)

            if sub.sizes[time_name] != 365:
                preflight["block_reasons"].append(
                    f"year_{year}_after_feb29_removal_has_{sub.sizes[time_name]}_days"
                )
                raise ValueError(
                    f"Year {year} has {sub.sizes[time_name]} days after Feb 29 removal, expected 365."
                )
            if not np.array_equal(doy, np.arange(1, 366, dtype=np.int16)):
                preflight["block_reasons"].append(f"year_{year}_noleap_doy_not_1_to_365")
                raise ValueError(f"Year {year} no-leap doy is not exactly 1..365.")

            arr = sub.astype("float32").values
            cube[yi, :, :, :] = arr
            np.save(product_path("oisst_cache") / f"oisst_{year}_noleap.npy", arr)

            preflight["years"][str(year)] = {
                "path": str(f),
                "raw_variable": raw_var,
                "raw_days_before_feb29_removal": int(len(t_raw)),
                "has_feb29_before_removal": has_feb29,
                "days_after_feb29_removal": int(sub.sizes[time_name]),
                "finite_count": int(np.isfinite(arr).sum()),
            }
            print(
                f"      {year}: raw_days={len(t_raw)}, feb29={has_feb29}, after_drop={sub.sizes[time_name]}"
            )

    cube.flush()
    preflight["baseline_total_days_after_feb29_removal"] = int(n_years * 365)
    preflight["expected_baseline_total_days_after_feb29_removal"] = int(30 * 365)
    (OUTPUT_DIR / OUT_PREFLIGHT_JSON).write_text(
        json.dumps(preflight, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if preflight["block_reasons"]:
        raise RuntimeError(f"Preflight has block reasons: {preflight['block_reasons']}")

    print("[3/6] Computing unsmoothed climatology and threshold from 11-day circular windows...")
    clim_unsmoothed = np.empty((365, nlat, nlon), dtype=np.float32)
    th_unsmoothed = np.empty((365, nlat, nlon), dtype=np.float32)

    for doy0 in range(365):
        idx = (
            np.arange(doy0 - WINDOW_HALF_WIDTH_DAYS, doy0 + WINDOW_HALF_WIDTH_DAYS + 1) % 365
        ).astype(np.int16)
        # shape: years, 11, lat, lon -> 330, lat, lon
        samples = np.asarray(cube[:, idx, :, :], dtype=np.float32).reshape(
            n_years * len(idx), nlat, nlon
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", category=RuntimeWarning, message="Mean of empty slice"
            )
            clim_unsmoothed[doy0, :, :] = np.nanmean(samples, axis=0).astype(np.float32)
        th_unsmoothed[doy0, :, :] = nanpercentile(
            samples, THRESHOLD_QUANTILE, axis=0, method=PERCENTILE_METHOD
        ).astype(np.float32)
        if (doy0 + 1) % 25 == 0 or doy0 == 0 or doy0 == 364:
            print(f"      doy {doy0 + 1:03d}/365 done")

    print("[4/6] Applying 31-day circular smoothing to climatology and threshold...")
    clim_smoothed = cyclic_running_nanmean(clim_unsmoothed, SMOOTH_WIDTH_DAYS)
    th_smoothed = cyclic_running_nanmean(th_unsmoothed, SMOOTH_WIDTH_DAYS)

    print("[5/6] Writing rebuilt NetCDF files...")
    clim_attrs = {
        "long_name": "Daily SST climatology based on 1994-2023 Hobday 11-day windows, smoothed by 31-day circular mean",
        "units": "degree_Celsius",
        "baseline_period": f"{BASELINE_START_YEAR}-{BASELINE_END_YEAR}",
        "window_days": WINDOW_HALF_WIDTH_DAYS * 2 + 1,
        "smooth_days": SMOOTH_WIDTH_DAYS,
    }
    th_attrs = {
        "long_name": "Daily 90th percentile SST threshold based on 1994-2023 Hobday 11-day windows, smoothed by 31-day circular mean",
        "units": "degree_Celsius",
        "quantile": THRESHOLD_QUANTILE / 100.0,
        "baseline_period": f"{BASELINE_START_YEAR}-{BASELINE_END_YEAR}",
        "window_days": WINDOW_HALF_WIDTH_DAYS * 2 + 1,
        "smooth_days": SMOOTH_WIDTH_DAYS,
        "percentile_method": PERCENTILE_METHOD,
    }

    out_clim = OUTPUT_DIR / OUT_CLIM_FILENAME
    out_th = OUTPUT_DIR / OUT_THRESHOLD_FILENAME
    write_netcdf_daily_doy(
        out_clim, "climatology", clim_smoothed, target_lat, target_lon, clim_attrs
    )
    write_netcdf_daily_doy(out_th, "threshold", th_smoothed, target_lat, target_lon, th_attrs)

    print("[6/6] Finalizing...")
    if not KEEP_BASELINE_CACHE:
        try:
            os.remove(cache_path)
            print(f"      Removed cache: {cache_path}")
        except OSError as exc:
            print(f"[WARN] Could not remove cache {cache_path}: {exc}")

    print("DONE")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Climatology: {out_clim}")
    print(f"Threshold:   {out_th}")


if __name__ == "__main__":
    main()
