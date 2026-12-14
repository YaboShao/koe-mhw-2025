"""Build an auditable 0--300 m OHT/OVT library on every study-domain grid face.

This is the calculation layer for later high-value-region sensitivity tests.
It reads immutable CMEMS monthly sources once per year and writes standardised
face-integrated transports; downstream region/mask aggregation must read these
products rather than the raw CMEMS files.

For each native grid point, ``uo`` represents eastward flux through the
meridional face associated with that longitude and ``vo`` northward flux through
the zonal face associated with that latitude.  The convention matches the
existing configured-boundary calculation exactly.  The 300 m endpoint is
handled by a partial deepest layer, not vertical interpolation.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr


HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
if str(PAPER) not in sys.path:
    sys.path.insert(0, str(PAPER))

import config  # noqa: E402
from OHT_OVT_MLD_section_145E_36_38N.production.common.oht_section_transport import (  # noqa: E402
    CP,
    EARTH_RADIUS_M,
    RHO0,
    midpoint_depth_bounds,
)


# This is the full red-box study domain, including its outer candidate faces.
LON_MIN, LON_MAX = 145.0, 180.0
LAT_MIN, LAT_MAX = 32.0, 45.0
TARGET_DEPTH_M = 300.0
WINDOW = pd.date_range("2025-04-01", "2025-09-01", freq="D")
BASELINE_YEARS = range(1994, 2024)
RHO_CP = RHO0 * CP

OUT = HERE / "intermediate"
ANNUAL = OUT / "annual_face_products"
PROGRESS = OUT / "progress.json"
MANIFEST = OUT / "manifest.json"
RAW_2025 = OUT / "face_transport_2025_20250401_20250901_0_300m.nc"
CLIMATOLOGY = OUT / "face_transport_climatology_1994_2023_20250401_20250901_0_300m.nc"
SMOKE = OUT / "smoke_20250401_20250403_0_300m.nc"


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    raise TypeError(f"Cannot JSON-serialise {type(value)!r}")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def source_paths(year: int, month: int) -> tuple[Path, Path]:
    root = config.GLORYS_MLD_0_266_ROOT / str(year) / "monthly_chunks_0_to_1062m"
    ym = f"{year}{month:02d}"
    theta = sorted(root.glob(f"CMEMS_thetao_{ym}_0_to_1062m_*.nc"))
    velocity = sorted(root.glob(f"CMEMS_uo_vo_{ym}_0_to_1062m_*.nc"))
    if len(theta) != 1 or len(velocity) != 1:
        raise FileNotFoundError(
            f"Expected exactly one thetao and uo/vo source for {ym} below {root}"
        )
    return theta[0], velocity[0]


def strict_depth(depth: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return native layers and their effective thicknesses for exact 0--300 m."""
    bounds = midpoint_depth_bounds(depth)
    selected = np.flatnonzero(bounds[:-1] < TARGET_DEPTH_M - 1e-10).astype(np.int64)
    top = bounds[selected]
    bottom = bounds[selected + 1]
    dz = np.clip(np.minimum(bottom, TARGET_DEPTH_M) - top, 0.0, None)
    if not np.isclose(float(dz.sum()), TARGET_DEPTH_M, rtol=0.0, atol=1e-8):
        raise RuntimeError(f"Effective depth thickness is {dz.sum()} m, not {TARGET_DEPTH_M} m")
    return selected, top, bottom, dz


def exact_domain_indices(coord: np.ndarray, lower: float, upper: float, name: str) -> np.ndarray:
    indices = np.flatnonzero((coord >= lower - 1e-8) & (coord <= upper + 1e-8)).astype(np.int64)
    if indices.size < 2:
        raise RuntimeError(f"Study-domain {name} selection is unexpectedly small")
    if not np.isclose(coord[indices[0]], lower, rtol=0.0, atol=1e-5) or not np.isclose(
        coord[indices[-1]], upper, rtol=0.0, atol=1e-5
    ):
        raise RuntimeError(
            f"Study-domain {name} endpoints must be native coordinates: requested {lower}--{upper}, "
            f"obtained {coord[indices[0]]}--{coord[indices[-1]]}"
        )
    return indices


def time_indices(source_time: np.ndarray, dates: pd.DatetimeIndex) -> list[int]:
    lookup = {
        day: i for i, day in enumerate(pd.DatetimeIndex(pd.to_datetime(source_time)).normalize())
    }
    missing = [date.strftime("%Y-%m-%d") for date in dates if date not in lookup]
    if missing:
        raise RuntimeError(f"Source misses requested dates: {missing}")
    return [lookup[date] for date in dates]


def geometry() -> dict[str, Any]:
    theta_path, velocity_path = source_paths(2025, 4)
    with xr.open_dataset(theta_path, decode_times=True) as theta_ds, xr.open_dataset(
        velocity_path, decode_times=True
    ) as velocity_ds:
        depth = np.asarray(theta_ds.depth.values, dtype=np.float64)
        lat = np.asarray(theta_ds.latitude.values, dtype=np.float64)
        lon = np.asarray(theta_ds.longitude.values, dtype=np.float64)
        for coordinate, values in (("depth", depth), ("latitude", lat), ("longitude", lon)):
            if not np.array_equal(velocity_ds[coordinate].values, values):
                raise RuntimeError(f"2025 thetao and velocity grids differ in {coordinate}")
    depth_indices, depth_top, depth_bottom, dz = strict_depth(depth)
    lat_indices = exact_domain_indices(lat, LAT_MIN, LAT_MAX, "latitude")
    lon_indices = exact_domain_indices(lon, LON_MIN, LON_MAX, "longitude")
    lat_bounds = midpoint_depth_bounds(lat)
    lon_bounds = midpoint_depth_bounds(lon)
    selected_lat, selected_lon = lat[lat_indices], lon[lon_indices]
    # Meridional section length for east/west faces, and zonal section length
    # for north/south faces.  Both reproduce the existing section formulas.
    ds_u = EARTH_RADIUS_M * np.deg2rad(lat_bounds[lat_indices + 1] - lat_bounds[lat_indices])
    ds_v = (
        EARTH_RADIUS_M
        * np.cos(np.deg2rad(selected_lat))[:, None]
        * np.deg2rad(lon_bounds[lon_indices + 1] - lon_bounds[lon_indices])[None, :]
    )
    return {
        "depth": depth,
        "lat": lat,
        "lon": lon,
        "depth_indices": depth_indices,
        "depth_top": depth_top,
        "depth_bottom": depth_bottom,
        "dz": dz,
        "lat_indices": lat_indices,
        "lon_indices": lon_indices,
        "selected_lat": selected_lat,
        "selected_lon": selected_lon,
        "ds_u": ds_u,
        "ds_v": ds_v,
    }


def integrate_face_fields(
    theta: np.ndarray,
    uo: np.ndarray,
    vo: np.ndarray,
    geo: dict[str, Any],
    dates: pd.DatetimeIndex,
) -> xr.Dataset:
    """Vertically integrate signed face transport fields for one date block."""
    dz = geo["dz"][None, :, None, None]
    area_u = dz * geo["ds_u"][None, None, :, None]
    area_v = dz * geo["ds_v"][None, None, :, :]

    def complete_integral(value: np.ndarray, area: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        valid = np.isfinite(value)
        complete = np.all(valid, axis=1)
        integral = np.sum(np.where(valid, value * area, 0.0), axis=1)
        return np.where(complete, integral, np.nan).astype(np.float32), complete.astype(np.int8)

    ovt_u, valid_u = complete_integral(uo, area_u)
    ovt_v, valid_v = complete_integral(vo, area_v)
    oht_u, _ = complete_integral(RHO_CP * uo * theta, area_u)
    oht_v, _ = complete_integral(RHO_CP * vo * theta, area_v)
    coords = {
        "time": dates,
        "latitude": geo["selected_lat"].astype(np.float32),
        "longitude": geo["selected_lon"].astype(np.float32),
    }
    return xr.Dataset(
        {
            "OVT_u_eastward_m3s": (
                ("time", "latitude", "longitude"),
                ovt_u,
                {"units": "m3 s-1", "positive": "eastward"},
            ),
            "OVT_v_northward_m3s": (
                ("time", "latitude", "longitude"),
                ovt_v,
                {"units": "m3 s-1", "positive": "northward"},
            ),
            "OHT_u_eastward_W": (
                ("time", "latitude", "longitude"),
                oht_u,
                {"units": "W", "positive": "eastward"},
            ),
            "OHT_v_northward_W": (
                ("time", "latitude", "longitude"),
                oht_v,
                {"units": "W", "positive": "northward"},
            ),
            "valid_u_face": (
                ("time", "latitude", "longitude"),
                valid_u,
                {"units": "1", "meaning": "complete 0--300 m source coverage"},
            ),
            "valid_v_face": (
                ("time", "latitude", "longitude"),
                valid_v,
                {"units": "1", "meaning": "complete 0--300 m source coverage"},
            ),
        },
        coords=coords,
        attrs={
            "vertical_integration": "strict 0--300 m; deepest native layer is thickness-weighted to 300 m",
            "temperature_velocity_collocation": "native thetao and uo/vo at same grid point",
            "rho0_kg_m3": float(RHO0),
            "Cp_J_kg_K": float(CP),
        },
    )


def calculate_period(year: int, dates: pd.DatetimeIndex, geo: dict[str, Any]) -> xr.Dataset:
    blocks: list[xr.Dataset] = []
    for _, month_dates in dates.to_series().groupby(dates.to_period("M")):
        month_dates = pd.DatetimeIndex(month_dates.values)
        theta_path, velocity_path = source_paths(year, int(month_dates[0].month))
        with xr.open_dataset(theta_path, decode_times=True) as theta_ds, xr.open_dataset(
            velocity_path, decode_times=True
        ) as velocity_ds:
            for coordinate, expected in (
                ("depth", geo["depth"]),
                ("latitude", geo["lat"]),
                ("longitude", geo["lon"]),
            ):
                if not np.array_equal(theta_ds[coordinate].values, expected) or not np.array_equal(
                    velocity_ds[coordinate].values, expected
                ):
                    raise RuntimeError(f"Native grid changed in {theta_path}: {coordinate}")
            indices = time_indices(theta_ds.time.values, month_dates)
            if indices != time_indices(velocity_ds.time.values, month_dates):
                raise RuntimeError(f"thetao and velocity time mismatch in {theta_path}")
            selection = {
                "time": slice(indices[0], indices[-1] + 1),
                "depth": slice(int(geo["depth_indices"][0]), int(geo["depth_indices"][-1]) + 1),
                "latitude": slice(int(geo["lat_indices"][0]), int(geo["lat_indices"][-1]) + 1),
                "longitude": slice(int(geo["lon_indices"][0]), int(geo["lon_indices"][-1]) + 1),
            }
            theta = theta_ds.thetao.isel(**selection).load().values.astype(np.float64)
            uo = velocity_ds.uo.isel(**selection).load().values.astype(np.float64)
            vo = velocity_ds.vo.isel(**selection).load().values.astype(np.float64)
        blocks.append(integrate_face_fields(theta, uo, vo, geo, month_dates))
    result = xr.concat(blocks, dim="time")
    if not pd.DatetimeIndex(result.time.values).equals(dates):
        raise RuntimeError("Calculated date sequence does not match requested period")
    return result


def atomic_write(dataset: xr.Dataset, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".partial")
    if temp.exists():
        temp.unlink()
    dataset.to_netcdf(temp)
    temp.replace(path)


def annual_path(year: int) -> Path:
    return ANNUAL / f"face_transport_baseline_{year}_0401_0901_0_300m.nc"


def validate_dataset(
    dataset: xr.Dataset, expected_dates: pd.DatetimeIndex, geo: dict[str, Any]
) -> None:
    expected_dims = {
        "time": len(expected_dates),
        "latitude": len(geo["selected_lat"]),
        "longitude": len(geo["selected_lon"]),
    }
    for name in (
        "OVT_u_eastward_m3s",
        "OVT_v_northward_m3s",
        "OHT_u_eastward_W",
        "OHT_v_northward_W",
    ):
        if tuple(dataset[name].dims) != ("time", "latitude", "longitude"):
            raise RuntimeError(f"{name} has unexpected dimensions {dataset[name].dims}")
        if dataset[name].shape != tuple(expected_dims[key] for key in dataset[name].dims):
            raise RuntimeError(f"{name} has unexpected shape {dataset[name].shape}")
    if not pd.DatetimeIndex(dataset.time.values).equals(expected_dates):
        raise RuntimeError("Output dates do not match expected dates")
    if int(dataset.valid_u_face.min()) < 0 or int(dataset.valid_v_face.min()) < 0:
        raise RuntimeError("Validity flags are malformed")


def write_progress(**extra: Any) -> None:
    payload = {"updated_utc": utc_now(), **extra}
    PROGRESS.write_text(json.dumps(payload, indent=2, default=json_default), encoding="utf-8")


def build_smoke(geo: dict[str, Any]) -> None:
    dates = pd.date_range("2025-04-01", "2025-04-03", freq="D")
    result = calculate_period(2025, dates, geo)
    validate_dataset(result, dates, geo)
    atomic_write(result, SMOKE)
    print(
        json.dumps(
            {
                "status": "PASS",
                "product": str(SMOKE),
                "days": len(dates),
                "shape": dict(result.sizes),
            },
            default=json_default,
        ),
        flush=True,
    )


def write_manifest(geo: dict[str, Any]) -> None:
    manifest = {
        "status": "RUNNING",
        "purpose": "Reusable study-domain grid-face OHT/OVT calculation library for high-value-region sensitivity tests",
        "domain": {"longitude_degE": [LON_MIN, LON_MAX], "latitude_degN": [LAT_MIN, LAT_MAX]},
        "dates": [WINDOW[0], WINDOW[-1]],
        "baseline_years": [min(BASELINE_YEARS), max(BASELINE_YEARS)],
        "vertical_integration": {
            "target_depth_m": TARGET_DEPTH_M,
            "method": "midpoint layer boundaries with partial deepest native layer; no vertical interpolation",
            "deepest_native_center_m": float(geo["depth"][geo["depth_indices"][-1]]),
            "deepest_partial_layer_top_m": float(geo["depth_top"][-1]),
            "deepest_partial_layer_bottom_m": float(min(geo["depth_bottom"][-1], TARGET_DEPTH_M)),
        },
        "face_products": [
            "OVT_u_eastward_m3s",
            "OVT_v_northward_m3s",
            "OHT_u_eastward_W",
            "OHT_v_northward_W",
        ],
        "raw_product": str(RAW_2025),
        "annual_baseline_directory": str(ANNUAL),
        "climatology_product": str(CLIMATOLOGY),
        "created_utc": utc_now(),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, default=json_default), encoding="utf-8")


def build_full(geo: dict[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ANNUAL.mkdir(parents=True, exist_ok=True)
    write_manifest(geo)
    if RAW_2025.exists():
        with xr.open_dataset(RAW_2025) as existing:
            validate_dataset(existing, WINDOW, geo)
        print("reusing validated 2025 raw face product", flush=True)
    else:
        write_progress(status="RUNNING", stage="2025_raw", completed_baseline_years=[])
        raw = calculate_period(2025, WINDOW, geo)
        validate_dataset(raw, WINDOW, geo)
        atomic_write(raw, RAW_2025)
        print("completed 2025 raw face product", flush=True)

    completed: list[int] = []
    for year in BASELINE_YEARS:
        path = annual_path(year)
        target_dates = pd.DatetimeIndex(
            [pd.Timestamp(year=year, month=day.month, day=day.day) for day in WINDOW]
        )
        if path.exists():
            with xr.open_dataset(path) as existing:
                validate_dataset(existing, target_dates, geo)
            print(f"reusing validated baseline year {year}", flush=True)
        else:
            write_progress(
                status="RUNNING",
                stage="historical_baseline",
                current_year=year,
                completed_baseline_years=completed,
            )
            dataset = calculate_period(year, target_dates, geo)
            validate_dataset(dataset, target_dates, geo)
            atomic_write(dataset, path)
            print(f"completed baseline year {year}", flush=True)
        completed.append(year)

    write_progress(status="RUNNING", stage="daily_climatology", completed_baseline_years=completed)
    totals: dict[str, np.ndarray] = {}
    counts: dict[str, np.ndarray] = {}
    variables = (
        "OVT_u_eastward_m3s",
        "OVT_v_northward_m3s",
        "OHT_u_eastward_W",
        "OHT_v_northward_W",
    )
    for year in BASELINE_YEARS:
        with xr.open_dataset(annual_path(year)) as yearly:
            for variable in variables:
                values = yearly[variable].values.astype(np.float64)
                good = np.isfinite(values)
                if variable not in totals:
                    totals[variable] = np.where(good, values, 0.0)
                    counts[variable] = good.astype(np.int16)
                else:
                    totals[variable] += np.where(good, values, 0.0)
                    counts[variable] += good.astype(np.int16)
    coords = {
        "time": WINDOW,
        "latitude": geo["selected_lat"].astype(np.float32),
        "longitude": geo["selected_lon"].astype(np.float32),
    }
    fields: dict[str, Any] = {}
    for variable in variables:
        climatology = np.where(
            counts[variable] > 0, totals[variable] / counts[variable], np.nan
        ).astype(np.float32)
        fields[variable.replace("_m3s", "_climatology_m3s").replace("_W", "_climatology_W")] = (
            ("time", "latitude", "longitude"),
            climatology,
        )
        fields[variable.replace("_m3s", "_sample_count").replace("_W", "_sample_count")] = (
            ("time", "latitude", "longitude"),
            counts[variable].astype(np.int16),
        )
    clim = xr.Dataset(
        fields,
        coords=coords,
        attrs={
            "baseline": "1994--2023 same-calendar-day mean of annual face products",
            "vertical_integration": "strict 0--300 m; partial deepest native layer",
        },
    )
    # Land/coast faces legitimately retain zero valid samples.  Every face
    # that is present in the library must, however, be represented in every
    # baseline year; partial 1--29-year climatologies are not allowed.
    for name in (name for name in clim.data_vars if name.endswith("sample_count")):
        counts_here = clim[name].values
        allowed = (counts_here == 0) | (counts_here == len(BASELINE_YEARS))
        if not bool(np.all(allowed)):
            raise RuntimeError(f"{name} contains an incomplete 1--29-year climatology")
    atomic_write(clim, CLIMATOLOGY)
    write_progress(
        status="COMPLETE",
        stage="complete",
        completed_baseline_years=completed,
        products={"raw": RAW_2025, "climatology": CLIMATOLOGY, "annual": ANNUAL},
    )
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest["status"] = "COMPLETE"
    manifest["completed_utc"] = utc_now()
    MANIFEST.write_text(json.dumps(manifest, indent=2, default=json_default), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "PASS",
                "raw": str(RAW_2025),
                "climatology": str(CLIMATOLOGY),
                "annual_products": len(BASELINE_YEARS),
            },
            default=json_default,
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke", action="store_true", help="Compute and validate only 2025-04-01 to 2025-04-03."
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    geo = geometry()
    if args.smoke:
        build_smoke(geo)
    else:
        build_full(geo)


if __name__ == "__main__":
    main()
