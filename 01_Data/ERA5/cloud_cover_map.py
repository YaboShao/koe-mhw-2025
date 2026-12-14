"""Recompute only Fig. 2's broad-domain event-mean TCC calculation product.

The immutable ERA5 inputs and the audited helper functions in the current
03_ATMOSPHERE_Z500_TCC/calc.py are read-only. No regional calculation product
or raw input is overwritten.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xarray as xr


HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
OUT = HERE / "intermediates" / "regional_cloud_cover"
FIELD = OUT / "TCC_map_field_event_2025_large_domain.nc"
PROVENANCE = OUT / "provenance.json"
FORMAL_CALC = PAPER / "03_ATMOSPHERE_Z500_TCC" / "calc.py"
FORMAL_REGION = PAPER / "03_ATMOSPHERE_Z500_TCC" / "intermediate" / "TCC_map_field_event_2025.nc"

spec = importlib.util.spec_from_file_location("r145_formal_atmosphere_calc", FORMAL_CALC)
assert spec and spec.loader
formal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(formal)
config = formal.config

BASELINE_YEARS = range(config.CLIM_START_YEAR, config.CLIM_END_YEAR + 1)
EVENT_DATES = pd.date_range(config.EVENT_START, config.EVENT_END, freq="D")
BASELINE_DATES = pd.date_range(
    EVENT_DATES[0] - pd.Timedelta(days=15),
    EVENT_DATES[-1] + pd.Timedelta(days=15),
    freq="D",
)
LAT_RANGE = (config.DISPLAY_LAT_MIN, config.DISPLAY_LAT_MAX)
LON_RANGE = (config.DISPLAY_LON_MIN, config.DISPLAY_LON_MAX)
VARIABLES = (
    "tcc_2025_event_mean_percent",
    "tcc_1994_2023_same_calendar_day_climatology_event_mean_percent",
    "tcc_anomaly_event_mean_percentage_points",
)


def _file_record(path: Path, frequency: str, conversion: str, units: str) -> dict:
    stat = path.stat()
    return {
        "path": str(path),
        "bytes": stat.st_size,
        "mtime_utc": pd.Timestamp(stat.st_mtime, unit="s", tz="UTC").isoformat(),
        "input_frequency": frequency,
        "unit_conversion": conversion,
        "variable_units": units,
    }


def _prepare_source(ds: xr.Dataset, path: Path):
    variable = "tcc" if "tcc" in ds else "total_cloud_cover"
    if variable not in ds:
        raise KeyError(f"TCC variable is absent from {path}")
    da = formal._standardize(ds[variable], "tcc")
    da = formal._slice_coord(
        formal._slice_coord(da, "lat", *LAT_RANGE),
        "lon",
        *LON_RANGE,
    )
    scale, conversion = formal._tcc_percent_scale(da, path)
    return da, scale, conversion, str(ds[variable].attrs.get("units", ""))


def _check_grid(lat, lon, reference_lat, reference_lon, path):
    if not np.array_equal(lat, reference_lat) or not np.array_equal(lon, reference_lon):
        raise ValueError(f"ERA5 TCC grid differs from first baseline year: {path}")


def _baseline(root: Path):
    total = None
    first_lat = first_lon = None
    records = []
    for year in BASELINE_YEARS:
        path, is_daily = formal._tcc_path(root, year)
        if not is_daily:
            raise ValueError(f"Formal baseline requires daily input for {year}: {path}")
        expected = pd.date_range(
            f"{year}-{BASELINE_DATES[0]:%m-%d}",
            f"{year}-{BASELINE_DATES[-1]:%m-%d}",
            freq="D",
        )
        with xr.open_dataset(path, engine="netcdf4") as ds:
            da, scale, conversion, units = _prepare_source(ds, path)
            lat, lon = da.lat.values.copy(), da.lon.values.copy()
            if first_lat is None:
                first_lat, first_lon = lat, lon
            else:
                _check_grid(lat, lon, first_lat, first_lon, path)
            daily = (da.sel(time=slice(expected[0], expected[-1])) * scale).load()
            formal._check_daily(daily, expected, str(path))
            values = daily.astype("float64").values
            if total is None:
                total = np.zeros_like(values)
            total += values
        records.append(_file_record(path, "daily", conversion, units))
        print(f"Baseline {year}: {path.name}", flush=True)
    assert total is not None and first_lat is not None and first_lon is not None
    climatology_raw = xr.DataArray(
        total / len(BASELINE_YEARS),
        coords={"time": BASELINE_DATES, "lat": first_lat, "lon": first_lon},
        dims=("time", "lat", "lon"),
    )
    smoothed = formal._smooth_tcc_climatology(climatology_raw)
    if not pd.DatetimeIndex(smoothed.time.values).equals(EVENT_DATES):
        raise ValueError("Smoothed baseline dates do not match frozen event dates")
    return smoothed.mean("time"), first_lat, first_lon, records


def _event_2025(root: Path, lat, lon):
    path, is_daily = formal._tcc_path(root, 2025)
    if is_daily:
        raise ValueError(f"Expected the audited hourly 2025 TCC input: {path}")
    total = np.zeros((len(lat), len(lon)), dtype="float64")
    counts = []
    with xr.open_dataset(path, engine="netcdf4") as ds:
        da, scale, conversion, units = _prepare_source(ds, path)
        _check_grid(da.lat.values, da.lon.values, lat, lon, path)
        for day in EVENT_DATES:
            hours = da.sel(
                time=slice(day, day + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1))
            )
            count = int(hours.sizes["time"])
            if count < 18:
                raise ValueError(
                    f"2025 TCC has fewer than 18 hourly samples on {day:%Y-%m-%d}: {count}"
                )
            # The formal calculation converts fractional TCC before the UTC
            # daily mean and then casts the daily field to float64.
            daily = (hours * scale).mean("time", skipna=True).load().astype("float64")
            values = daily.values
            if not np.isfinite(values).all():
                raise ValueError(f"2025 TCC has non-finite event-day cells on {day:%Y-%m-%d}")
            total += values
            counts.append(count)
    record = _file_record(path, "hourly; UTC daily means", conversion, units)
    record["event_daily_hourly_counts_min_max"] = [min(counts), max(counts)]
    print(f"Event 2025: {len(counts)} UTC daily means from {path.name}", flush=True)
    return (
        xr.DataArray(
            total / len(EVENT_DATES), coords={"lat": lat, "lon": lon}, dims=("lat", "lon")
        ),
        record,
    )


def _check_formal_region(result: xr.Dataset) -> dict:
    if not FORMAL_REGION.is_file():
        raise FileNotFoundError(f"Required formal regional comparison is missing: {FORMAL_REGION}")
    with xr.open_dataset(FORMAL_REGION) as source:
        regional = source.load()
    overlap = result.sel(
        lat=slice(config.REGION_LAT_MIN, config.REGION_LAT_MAX),
        lon=slice(config.REGION_LON_MIN, config.REGION_LON_MAX),
    )
    differences = {}
    for name in VARIABLES:
        a, b = xr.align(overlap[name], regional[name], join="exact")
        difference = float(np.nanmax(np.abs(a.values - b.values)))
        differences[name] = difference
        if difference > 1e-9:
            raise ValueError(
                f"Large-domain TCC differs from formal regional field: {name}={difference}"
            )
    return {
        "status": "PASS",
        "tolerance": 1e-9,
        "reference": str(FORMAL_REGION),
        "max_abs_difference": differences,
    }


def main():
    root = config.ERA5_TCC_ROOT
    if not root.is_dir():
        raise FileNotFoundError(f"Audited ERA5 TCC root is unavailable: {root}")
    baseline, lat, lon, baseline_records = _baseline(root)
    event, event_record = _event_2025(root, lat, lon)
    result = xr.Dataset(
        {
            VARIABLES[0]: event,
            VARIABLES[1]: baseline,
            VARIABLES[2]: event - baseline,
        },
        attrs={
            "event_period": f"{config.EVENT_START} to {config.EVENT_END} inclusive",
            "baseline": "1994-2023 same-calendar-day climatology, 31-day centred smoothing",
            "domain": "120-240E, 20-60N",
            "grid": "Native ERA5 input grid; no regridding",
            "method_source": str(FORMAL_CALC),
        },
    )
    for name in VARIABLES[:2]:
        result[name].attrs["units"] = "percent"
    result[VARIABLES[2]].attrs["units"] = "percentage points"
    comparison = _check_formal_region(result)
    OUT.mkdir(parents=True, exist_ok=True)
    temporary = FIELD.with_suffix(".tmp.nc")
    result.to_netcdf(temporary, engine="netcdf4")
    temporary.replace(FIELD)
    output_sha256 = hashlib.sha256(FIELD.read_bytes()).hexdigest()
    provenance = {
        "status": "PASS",
        "command": f"{sys.executable} {Path(__file__).resolve()}",
        "output": str(FIELD),
        "output_bytes": FIELD.stat().st_size,
        "output_sha256": output_sha256,
        "event_period": f"{config.EVENT_START} to {config.EVENT_END}",
        "baseline_years": f"{config.CLIM_START_YEAR}-{config.CLIM_END_YEAR}",
        "baseline_loaded_calendar_days": f"{BASELINE_DATES[0]:%m-%d} to {BASELINE_DATES[-1]:%m-%d}",
        "method": "Formal TCC unit handling and UTC daily means; 1994-2023 gridpoint same-calendar-day mean followed by 31-day centred smoother; 2025 event mean minus baseline event mean",
        "raw_inputs": baseline_records + [event_record],
        "formal_region_consistency_check": comparison,
    }
    PROVENANCE.write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Regional comparison: {comparison['status']}", flush=True)
    print(f"Wrote {FIELD}", flush=True)
    print(f"SHA256 {output_sha256}", flush=True)
    print(f"Wrote {PROVENANCE}", flush=True)


if __name__ == "__main__":
    main()
