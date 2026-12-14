"""Calculate the four retained R145--180E, 32--45N region/event products.

The module preserves the audited calculation: it starts from validated Hobday
climatology/threshold and existing daily OISST, never rebuilds the baseline.
Use ``python calc.py --recompute`` only after binding the README environment
variables.  The default is deliberately non-destructive.
"""

from __future__ import annotations
import argparse, gc, importlib.util, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
CURRENT_PAPER = HERE.parent
INTERNAL_ROOT = CURRENT_PAPER.parent
SHARED_COMMON_ROOT = INTERNAL_ROOT / "Shared" / "common"

# Shared is the only active project-level method package.  Do not resolve an
# ambiguous top-level ``common`` package from a sibling project or environment.
if INTERNAL_ROOT.name != "runtime":
    raise RuntimeError(f"Unexpected internal root: {INTERNAL_ROOT}")
if not (SHARED_COMMON_ROOT / "mhw.py").is_file():
    raise RuntimeError(f"Missing formal Shared/common implementation: {SHARED_COMMON_ROOT}")
if str(INTERNAL_ROOT) not in sys.path:
    sys.path.insert(0, str(INTERNAL_ROOT))
from Shared.common import mhw as _mhw_module
from Shared.common import spatial as _spatial_module
from Shared.common import time_utils as _time_utils_module
from Shared.common.mhw import detect_mhw_grid
from eq01_mhw_activity import annual_activity
from Shared.common.spatial import regular_latlon_cell_area_km2
from Shared.common.time_utils import noleap_dayofyear

for _module in (_mhw_module, _spatial_module, _time_utils_module):
    if Path(_module.__file__).resolve().parent != SHARED_COMMON_ROOT.resolve():
        raise RuntimeError(f"Shared.common import escaped active project: {_module.__file__}")
_config_spec = importlib.util.spec_from_file_location("r145_config", CURRENT_PAPER / "config.py")
assert _config_spec and _config_spec.loader
config = importlib.util.module_from_spec(_config_spec)
_config_spec.loader.exec_module(config)
if Path(config.__file__).resolve() != (CURRENT_PAPER / "config.py").resolve():
    raise RuntimeError(f"Unexpected config source: {config.__file__}")

OUT = HERE / "intermediate"
R_EARTH_M = 6_371_000.0
REGIONAL_SST_DEC_SOURCE = OUT / "daily_sst_threshold_margin_20241201_20250930.nc"
REGIONAL_SST_DEC_OUTPUT = OUT / "regional_sst_climatology_threshold_20241201_20250930.csv"

CONFIG_BINDINGS = {
    "R145_OISST_ROOT": "OISST_DAILY_ROOT",
    "R145_GLORYS_GRID": "GLORYS_COORD_GRID_FILE",
    "R145_MHW_CLIMATOLOGY": "MHW_CLIMATOLOGY_FILE",
    "R145_MHW_THRESHOLD": "MHW_THRESHOLD_FILE",
    "R145_OISST_CACHE": "OISST_NOLEAP_CACHE_ROOT",
}


def _required(name: str) -> Path:
    """Resolve explicit environment overrides before project-config defaults."""
    value = os.environ.get(name)
    if not value:
        configured = getattr(config, CONFIG_BINDINGS[name], None)
        value = None if configured is None else str(configured)
    if not value:
        raise RuntimeError(f"{name} has no provenance-approved project binding; see README.md")
    return Path(value)


def _edges(x: np.ndarray) -> np.ndarray:
    d = np.diff(x)
    return np.r_[x[0] - d[0] / 2, (x[:-1] + x[1:]) / 2, x[-1] + d[-1] / 2]


def _glorys_area() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Native GLORYS coordinate-cell areas (km2), restricted to study region."""
    with xr.open_dataset(_required("R145_GLORYS_GRID"), drop_variables=["uo", "vo"]) as ds:
        lat = ds.latitude.sel(latitude=slice(config.REGION_LAT_MIN, config.REGION_LAT_MAX)).values
        lon = ds.longitude.sel(longitude=slice(config.REGION_LON_MIN, config.REGION_LON_MAX)).values
    a = (
        R_EARTH_M**2
        * np.diff(np.sin(np.deg2rad(_edges(lat))))[:, None]
        * np.diff(np.deg2rad(_edges(lon)))[None, :]
        / 1e6
    )
    return lat, lon, a


def _reference() -> tuple[xr.DataArray, xr.DataArray]:
    c = _climatology_reference()
    with xr.open_dataset(_required("R145_MHW_THRESHOLD")) as ds:
        t = ds.threshold.sel(lat=c.lat, lon=c.lon).load()
    return c, t


def _climatology_reference() -> xr.DataArray:
    """Read the validated regional daily climatology without requiring threshold input."""
    with xr.open_dataset(_required("R145_MHW_CLIMATOLOGY")) as ds:
        return ds.climatology.sel(
            lat=slice(config.REGION_LAT_MIN, config.REGION_LAT_MAX),
            lon=slice(config.REGION_LON_MIN, config.REGION_LON_MAX),
        ).load()


def _map_reference() -> tuple[xr.DataArray, xr.DataArray]:
    """Reference fields on the audited 20--60N,120--240E map display domain."""
    with xr.open_dataset(_required("R145_MHW_CLIMATOLOGY")) as ds:
        c = ds.climatology.sel(
            lat=slice(config.DISPLAY_LAT_MIN, config.DISPLAY_LAT_MAX),
            lon=slice(config.DISPLAY_LON_MIN, config.DISPLAY_LON_MAX),
        ).load()
    with xr.open_dataset(_required("R145_MHW_THRESHOLD")) as ds:
        t = ds.threshold.sel(lat=c.lat, lon=c.lon).load()
    return c, t


def _sst(year: int, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Actual source chain: cache for 1994--23; raw daily OISST for 2024--25."""
    if year <= 2023:
        # Cache grid 20.125--59.875N,120.125--239.875E, 0.25-degree; this slice is 32--45N/145--180E.
        return np.asarray(
            np.load(_required("R145_OISST_CACHE") / f"oisst_{year}_noleap.npy", mmap_mode="r")[
                :, 48:100, 100:240
            ],
            dtype=np.float32,
        )
    with xr.open_dataset(_required("R145_OISST_ROOT") / f"sst.day.mean.{year}.nc") as ds:
        return np.asarray(
            ds.sst.sel(time=slice(f"{year}-01-01", f"{year}-12-31"), lat=lat, lon=lon).load(),
            dtype=np.float32,
        )


def _may_oct(year: int, full: np.ndarray) -> tuple[pd.DatetimeIndex, np.ndarray]:
    d = pd.date_range(f"{year}-05-01", f"{year}-10-31", freq="D")
    if year <= 2023:
        return d, full[120 : 120 + len(d)]
    return d, full[pd.date_range(f"{year}-01-01", f"{year}-12-31").isin(d)]


def _mean(v: np.ndarray, a: np.ndarray, ocean: np.ndarray) -> np.ndarray:
    good = ocean[None] & np.isfinite(v)
    return np.sum(np.where(good, v, 0) * a[None], axis=(1, 2)) / np.sum(
        np.where(good, a[None], 0), axis=(1, 2)
    )


def calculate_regional_sst_dec2024_sep2025() -> None:
    """Write the display-ready regional SST series from the saved daily margin product.

    This is a lightweight regional reduction of the already validated
    2024-12-01--2025-09-30 standardized SST/threshold intermediate and the
    validated 1994--2023 climatology binding.  It neither reads raw OISST nor
    rebuilds the climatology/threshold or detects MHWs.  The daily
    climatology is selected by the shared no-leap calendar mapping and then
    area averaged with the same regular-lat/lon cell areas as the existing
    regional SST product.
    """
    if not REGIONAL_SST_DEC_SOURCE.is_file():
        raise FileNotFoundError(
            f"Missing standardized daily SST-margin product: {REGIONAL_SST_DEC_SOURCE}"
        )
    OUT.mkdir(exist_ok=True)
    with xr.open_dataset(REGIONAL_SST_DEC_SOURCE) as ds:
        dates = pd.DatetimeIndex(ds.time.values)
        expected = pd.date_range("2024-12-01", "2025-09-30", freq="D")
        if not dates.equals(expected):
            raise RuntimeError(
                "Daily SST-margin product does not cover the exact required 2024-12-01--2025-09-30 window"
            )
        lat, lon = ds.lat.values, ds.lon.values
        ocean = ds.valid_ocean_mask.values.astype(bool)
        sst = ds.sst_degC.values
        threshold = ds.threshold_90th_degC.values
    climatology_reference = _climatology_reference()
    if not np.array_equal(lat, climatology_reference.lat.values) or not np.array_equal(
        lon, climatology_reference.lon.values
    ):
        raise RuntimeError(
            "Daily SST-margin grid does not exactly match the validated climatology grid"
        )
    doy = xr.DataArray(noleap_dayofyear(dates), dims="time")
    climatology = climatology_reference.sel(doy=doy).values
    area = regular_latlon_cell_area_km2(lat, lon)
    series = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "sst_2025_degC": _mean(sst, area, ocean),
            "climatology_1994_2023_degC": _mean(climatology, area, ocean),
            "threshold_90th_1994_2023_degC": _mean(threshold, area, ocean),
        }
    )
    series["sst_minus_climatology_degC"] = series.sst_2025_degC - series.climatology_1994_2023_degC
    series["sst_minus_threshold_degC"] = series.sst_2025_degC - series.threshold_90th_1994_2023_degC
    series.to_csv(REGIONAL_SST_DEC_OUTPUT, index=False, float_format="%.12g")


def calculate_hotspot_sst_mar_sep() -> None:
    """Write 2025 Mar--Sep area-weighted SST, climatology, and threshold for the fixed hotspot.

    This lightweight product reads only the 2025 OISST and the already-validated
    daily climatology/threshold; it does not perform MHW detection.
    """
    OUT.mkdir(exist_ok=True)
    lat_slice = slice(config.HOTSPOT_LAT_MIN, config.HOTSPOT_LAT_MAX)
    lon_slice = slice(config.HOTSPOT_LON_MIN, config.HOTSPOT_LON_MAX)
    dates = pd.date_range("2025-03-01", "2025-09-30", freq="D")
    with xr.open_dataset(_required("R145_MHW_CLIMATOLOGY")) as ds:
        c = ds.climatology.sel(lat=lat_slice, lon=lon_slice).load()
    with xr.open_dataset(_required("R145_MHW_THRESHOLD")) as ds:
        t = ds.threshold.sel(lat=c.lat, lon=c.lon).load()
    with xr.open_dataset(_required("R145_OISST_ROOT") / "sst.day.mean.2025.nc") as ds:
        s = ds.sst.sel(time=dates, lat=c.lat, lon=c.lon).load().values
    a = regular_latlon_cell_area_km2(c.lat.values, c.lon.values)
    ocean = np.isfinite(s).any(axis=0)
    doy = xr.DataArray(noleap_dayofyear(dates), dims="time")
    cd, td = c.sel(doy=doy).values, t.sel(doy=doy).values
    series = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "sst_2025_degC": _mean(s, a, ocean),
            "climatology_1994_2023_degC": _mean(cd, a, ocean),
            "threshold_90th_1994_2023_degC": _mean(td, a, ocean),
        }
    )
    series["sst_minus_climatology_degC"] = series.sst_2025_degC - series.climatology_1994_2023_degC
    series["sst_minus_threshold_degC"] = series.sst_2025_degC - series.threshold_90th_1994_2023_degC
    series.to_csv(
        OUT / "hotspot_sst_climatology_threshold_2025_mar_sep.csv",
        index=False,
        float_format="%.12g",
    )


def calculate_all() -> None:
    """Write figure-ready tables, SST series, and JJAS intensity field; no plots."""
    OUT.mkdir(exist_ok=True)
    c, t = _reference()
    lat, lon = c.lat.values, c.lon.values
    a = regular_latlon_cell_area_km2(lat, lon)
    y25 = _sst(2025, lat, lon)
    ocean = np.isfinite(y25).any(axis=0)
    glat, glon, ga = _glorys_area()
    iy = np.abs(lat[:, None] - glat[None, :]).argmin(axis=0)
    ix = np.abs(lon[:, None] - glon[None, :]).argmin(axis=0)
    go = ocean[iy[:, None], ix[None, :]]
    den = float(ga[go].sum())
    activity = []
    coverage = []
    daily = []
    for year in range(1994, 2026):
        full = y25 if year == 2025 else _sst(year, lat, lon)
        dates, w = _may_oct(year, full)
        doy = xr.DataArray(noleap_dayofyear(dates), dims="time")
        cd, td = c.sel(doy=doy).values, t.sel(doy=doy).values
        mhw = detect_mhw_grid(w, td, dates.values, climatology=cd, min_duration=5, max_gap=2)
        j = np.isin(dates.month, [6, 7, 8, 9])
        accepted = mhw.mhw_exceedance_day_mask[j] & np.isfinite(w[j])
        an = w[j] - cd[j]
        activity.append(
            {
                "year": year,
                "JJAS_cumulative_MHW_activity_degC_km2_day": annual_activity(
                    an, accepted, a, ocean
                ),
            }
        )
        frac = np.sum(accepted[:, iy, :][:, :, ix] * ga[None], axis=(1, 2)) / den
        coverage.append(
            {
                "year": year,
                "JJAS_mean_daily_MHW_area_fraction": float(frac.mean()),
                "JJAS_peak_daily_MHW_area_fraction": float(frac.max()),
                "glorys_valid_ocean_area_km2": den,
                "glorys_grid_cells": int(go.sum()),
            }
        )
        daily.extend(
            {"date": d.strftime("%Y-%m-%d"), "year": year, "MHW_area_fraction": float(x)}
            for d, x in zip(dates[j], frac)
        )
        del full, w, cd, td, mhw
        gc.collect()
    act = pd.DataFrame(activity)
    act["rank_desc"] = act.JJAS_cumulative_MHW_activity_degC_km2_day.rank(
        method="min", ascending=False
    ).astype(int)
    act["ocean_cells"] = int(ocean.sum())
    act["ocean_area_km2"] = float(a[ocean].sum())
    act.to_csv(
        OUT / "annual_cumulative_mhw_activity_1994_2025.csv", index=False, float_format="%.12g"
    )
    cov = pd.DataFrame(coverage)
    cov["rank_desc"] = cov.JJAS_mean_daily_MHW_area_fraction.rank(
        method="min", ascending=False
    ).astype(int)
    cov.to_csv(
        OUT / "annual_mhw_area_fraction_1994_2025_glorys.csv", index=False, float_format="%.12g"
    )
    pd.DataFrame(daily).to_csv(
        OUT / "daily_mhw_area_fraction_1994_2025_glorys.csv", index=False, float_format="%.12g"
    )
    dates = pd.date_range("2025-01-01", "2025-09-30", freq="D")
    s = y25[: len(dates)]
    doy = xr.DataArray(noleap_dayofyear(dates), dims="time")
    cd, td = c.sel(doy=doy).values, t.sel(doy=doy).values
    series = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "sst_2025_degC": _mean(s, a, ocean),
            "climatology_1994_2023_degC": _mean(cd, a, ocean),
            "threshold_90th_1994_2023_degC": _mean(td, a, ocean),
        }
    )
    series["sst_minus_climatology_degC"] = series.sst_2025_degC - series.climatology_1994_2023_degC
    series["sst_minus_threshold_degC"] = series.sst_2025_degC - series.threshold_90th_1994_2023_degC
    series.to_csv(
        OUT / "regional_sst_climatology_threshold_2025_jan_sep.csv",
        index=False,
        float_format="%.12g",
    )
    # The map keeps its audited 20--60N,120--240E display domain; the red box
    # in plot.py marks the new study region, rather than cropping the field.
    mc, mt = _map_reference()
    dates = pd.date_range("2025-05-01", "2025-10-31", freq="D")
    with xr.open_dataset(_required("R145_OISST_ROOT") / "sst.day.mean.2025.nc") as ds:
        w = ds.sst.sel(time=dates, lat=mc.lat, lon=mc.lon).load().values
    doy = xr.DataArray(noleap_dayofyear(dates), dims="time")
    cd, td = mc.sel(doy=doy).values, mt.sel(doy=doy).values
    mhw = detect_mhw_grid(w, td, dates.values, climatology=cd, min_duration=5, max_gap=2)
    j = np.isin(dates.month, [6, 7, 8, 9])
    accepted = mhw.mhw_exceedance_day_mask[j] & np.isfinite(w[j] - cd[j])
    valid = np.isfinite(w[j]).any(axis=0)
    field = np.where(
        valid, np.where(accepted, w[j] - cd[j], 0).sum(axis=0) / int(j.sum()), np.nan
    ).astype("float32")
    xr.Dataset(
        {
            "mean_mhw_intensity_fullperiodnorm_degC": (("lat", "lon"), field),
            "mhw_day_count": (("lat", "lon"), accepted.sum(axis=0).astype("int16")),
            "valid_ocean_mask": (("lat", "lon"), valid.astype("int8")),
        },
        coords={"lat": mc.lat, "lon": mc.lon},
        attrs={
            "period": "2025-06-01/2025-09-30",
            "definition": "sum SST anomaly on accepted local MHW exceedance days / 122; non-MHW days=0",
            "minimum_duration_days": 5,
            "maximum_gap_days": 2,
        },
    ).to_netcdf(OUT / "mean_mhw_intensity_JJAS_2025.nc")


def calculate_event_mean_mhw_intensity_map() -> None:
    """Calculate the display-domain MHW intensity for the frozen regional event.

    Only 2025 May--October daily data are read to retain duration and gap
    context. The event map then averages 18 June--1 September over 76 days,
    with non-MHW days contributing zero.
    """
    OUT.mkdir(exist_ok=True)
    mc, mt = _map_reference()
    dates = pd.date_range("2025-05-01", "2025-10-31", freq="D")
    with xr.open_dataset(_required("R145_OISST_ROOT") / "sst.day.mean.2025.nc") as ds:
        sst = ds.sst.sel(time=dates, lat=mc.lat, lon=mc.lon).load().values
    doy = xr.DataArray(noleap_dayofyear(dates), dims="time")
    climatology, threshold = mc.sel(doy=doy).values, mt.sel(doy=doy).values
    mhw = detect_mhw_grid(
        sst, threshold, dates.values, climatology=climatology, min_duration=5, max_gap=2
    )
    event = (dates >= pd.Timestamp(config.EVENT_START)) & (dates <= pd.Timestamp(config.EVENT_END))
    anomaly = sst[event] - climatology[event]
    accepted = mhw.mhw_exceedance_day_mask[event] & np.isfinite(anomaly)
    valid = np.isfinite(sst[event]).any(axis=0)
    event_days = int(event.sum())
    field = np.where(valid, np.where(accepted, anomaly, 0).sum(axis=0) / event_days, np.nan).astype(
        "float32"
    )
    xr.Dataset(
        {
            "mean_mhw_intensity_eventnorm_degC": (("lat", "lon"), field),
            "mhw_day_count": (("lat", "lon"), accepted.sum(axis=0).astype("int16")),
            "valid_ocean_mask": (("lat", "lon"), valid.astype("int8")),
        },
        coords={"lat": mc.lat, "lon": mc.lon},
        attrs={
            "period": f"{config.EVENT_START}/{config.EVENT_END}",
            "event_days": event_days,
            "definition": f"sum SST anomaly on accepted local MHW exceedance days / {event_days}; non-MHW days=0",
            "minimum_duration_days": 5,
            "maximum_gap_days": 2,
        },
    ).to_netcdf(OUT / "mean_mhw_intensity_event_20250618_20250901.nc")
    print(
        {
            "event_start": config.EVENT_START,
            "event_end": config.EVENT_END,
            "event_days": event_days,
            "field_max_degC": float(np.nanmax(field)),
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--hotspot-sst", action="store_true")
    parser.add_argument("--event-map", action="store_true")
    parser.add_argument("--regional-sst-dec2024", action="store_true")
    args = parser.parse_args()
    if args.recompute:
        calculate_all()
    elif args.hotspot_sst:
        calculate_hotspot_sst_mar_sep()
    elif args.event_map:
        calculate_event_mean_mhw_intensity_map()
    elif args.regional_sst_dec2024:
        calculate_regional_sst_dec2024_sep2025()
    else:
        raise SystemExit(
            "No action. Use --recompute, --hotspot-sst, --event-map, or --regional-sst-dec2024."
        )
