"Qualified MLD coordinate, profile and official-grid helpers. Experimental entrypoint omitted."
from __future__ import annotations

import importlib.util

from pathlib import Path

import numpy as np

import xarray as xr

HERE = Path(__file__).resolve().parent

CURRENT_PAPER = HERE.parent

_config_spec = importlib.util.spec_from_file_location("r145_config", CURRENT_PAPER / "config.py")

assert _config_spec and _config_spec.loader

config = importlib.util.module_from_spec(_config_spec)

_config_spec.loader.exec_module(config)

H1_DROP_C = 1.0

STATIC_COORDINATES_FILE = "GLO-MFC_001_030_coordinates.nc"

STATIC_MASK_BATHY_FILE = "GLO-MFC_001_030_mask_bathy.nc"


def canonicalize(ds: xr.Dataset) -> xr.Dataset:
    rename = {}
    if "latitude" in ds.coords and "lat" not in ds.coords:
        rename["latitude"] = "lat"
    if "longitude" in ds.coords and "lon" not in ds.coords:
        rename["longitude"] = "lon"
    ds = ds.rename(rename).sortby("lat").sortby("lon")
    for coordinate in ("lat", "lon"):
        values = np.asarray(ds[coordinate].values, float)
        if values.ndim != 1 or not np.all(np.diff(values) > 0):
            raise ValueError(f"{coordinate} must be one-dimensional and strictly increasing")
    return ds


def profile_diagnostic(theta: np.ndarray, depth: np.ndarray) -> dict[str, np.ndarray]:
    """Return H1, inversion, and experimental return-depth fields for one day.

    ``theta`` has dimensions depth, lat, lon.  H1 follows the later native
    legacy implementation exactly in its reference treatment: the shallowest
    finite thetao in each column is T_ref.  The first lower level at or below
    T_ref-1C is then linearly interpolated with the preceding level.
    """
    theta = np.asarray(theta, float)
    depth = np.asarray(depth, float)
    if theta.ndim != 3 or theta.shape[0] != depth.size:
        raise ValueError("theta must have dimensions (depth, lat, lon)")
    if not np.all(np.diff(depth) > 0):
        raise ValueError("depth is not strictly increasing")

    finite = np.isfinite(theta)
    levels = np.arange(depth.size, dtype=np.int16)[:, None, None]
    first = finite.argmax(axis=0)
    has_wet = finite.any(axis=0)
    reference = np.take_along_axis(theta, first[None, :, :], axis=0)[0]
    reference[~has_wet] = np.nan
    reference_depth = depth[first].astype(float)
    reference_depth[~has_wet] = np.nan
    target_h1 = reference - H1_DROP_C
    below_reference = finite & (levels > first[None, :, :])
    has_below = below_reference.any(axis=0)
    valid_profile = has_wet & has_below

    # Formal H1: same selection/interpolation convention as the final native
    # legacy h1() function, including NaN on no crossing or invalid bracket.
    h1_hit_levels = below_reference & (theta <= target_h1[None, :, :])
    h1_found = h1_hit_levels.any(axis=0)
    h1_hi = h1_hit_levels.argmax(axis=0)
    h1_lo = np.maximum(h1_hi - 1, first)
    h1_t_lo = np.take_along_axis(theta, h1_lo[None, :, :], axis=0)[0]
    h1_t_hi = np.take_along_axis(theta, h1_hi[None, :, :], axis=0)[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        h1 = depth[h1_lo] + (target_h1 - h1_t_lo) * (depth[h1_hi] - depth[h1_lo]) / (
            h1_t_hi - h1_t_lo
        )
    h1_bracket_valid = (
        h1_found
        & np.isfinite(h1_t_lo)
        & np.isfinite(h1_t_hi)
        & (h1_t_lo > target_h1)
        & (h1_t_hi <= target_h1)
        & np.isfinite(h1)
    )
    h1[(~has_wet) | (~h1_found) | (~np.isfinite(h1))] = np.nan

    anomaly = theta - reference[None, :, :]
    amplitude_work = np.where(below_reference, anomaly, -np.inf)
    inv_amp = amplitude_work.max(axis=0)
    inv_amp[~has_below] = np.nan
    inversion = valid_profile & (inv_amp > 0.0)

    # A warm interval is strictly T > T_ref.  Missing levels break an interval
    # rather than being bridged.  A return crossing must be an adjacent,
    # downward T_i > T_ref to T_(i+1) <= T_ref pair after warm-layer entry.
    warm = below_reference & (theta > reference[None, :, :])
    previous_warm = np.concatenate((np.zeros_like(warm[:1], dtype=bool), warm[:-1]), axis=0)
    n_warm_intervals = (warm & ~previous_warm).sum(axis=0).astype(np.int8)
    first_warm = warm.argmax(axis=0)
    return_crossings = warm[:-1] & finite[1:] & (theta[1:] <= reference[None, :, :])
    return_crossings &= np.arange(depth.size - 1)[:, None, None] >= first_warm[None, :, :]
    return_found = return_crossings.any(axis=0)
    return_hi = return_crossings.argmax(axis=0) + 1
    return_lo = return_hi - 1
    return_t_lo = np.take_along_axis(theta, return_lo[None, :, :], axis=0)[0]
    return_t_hi = np.take_along_axis(theta, return_hi[None, :, :], axis=0)[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        h_return = depth[return_lo] + (reference - return_t_lo) * (
            depth[return_hi] - depth[return_lo]
        ) / (return_t_hi - return_t_lo)
    return_bracket_valid = (
        return_found
        & np.isfinite(return_t_lo)
        & np.isfinite(return_t_hi)
        & (return_t_lo > reference)
        & (return_t_hi <= reference)
        & np.isfinite(h_return)
    )
    h_return[(~return_found) | (~np.isfinite(h_return))] = np.nan

    flag = np.full(reference.shape, 0, dtype=np.int8)
    flag[valid_profile & ~inversion] = 1
    flag[inversion & return_found & (n_warm_intervals == 1)] = 2
    flag[inversion & ~return_found & (n_warm_intervals <= 1)] = 3
    flag[inversion & (n_warm_intervals > 1)] = 4
    # H_trial_raw is intentionally direct and unmodified.
    h_trial = np.full(reference.shape, np.nan, dtype=float)
    h_trial[valid_profile & ~inversion] = h1[valid_profile & ~inversion]
    h_trial[inversion & return_found] = h_return[inversion & return_found]

    return {
        "H1": h1,
        "T_ref": reference,
        "reference_depth": reference_depth,
        "INV_AMP": inv_amp,
        "inversion_flag": inversion.astype(np.int8),
        "H_return": h_return,
        "H_trial_raw": h_trial,
        "profile_flag": flag,
        "n_warm_intervals": n_warm_intervals,
        "return_crossing_found": return_found.astype(np.int8),
        "h1_crossing_found": h1_found.astype(np.int8),
        "valid_ocean": valid_profile.astype(np.int8),
        "h1_bracket_valid": h1_bracket_valid.astype(np.int8),
        "return_bracket_valid": return_bracket_valid.astype(np.int8),
    }


def read_official_static_grid(
    static_root: Path, lat: np.ndarray, lon: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Read official GLORYS metrics/mask on the diagnostic grid.

    The static product's longitude convention is -180..180 while the source
    diagnostic uses 0..360.  The conversion below is an exact coordinate
    equivalence, not interpolation or regridding.  Official T-cell area is
    constructed only as e1t * e2t, whose source units are both metres.
    """
    coordinates_path = static_root / STATIC_COORDINATES_FILE
    mask_path = static_root / STATIC_MASK_BATHY_FILE
    if not coordinates_path.is_file() or not mask_path.is_file():
        raise FileNotFoundError(
            f"Required canonical GLORYS static files are missing under {static_root}"
        )
    static_lon = ((np.asarray(lon, float) + 180.0) % 360.0) - 180.0
    lat_index = xr.DataArray(np.asarray(lat, float), dims="lat")
    lon_index = xr.DataArray(static_lon, dims="lon")
    with xr.open_dataset(coordinates_path) as coordinates, xr.open_dataset(mask_path) as mask_bathy:
        required_coordinates = {"e1t", "e2t", "latitude", "longitude"}
        required_mask = {"mask", "deptho", "latitude", "longitude"}
        missing = (required_coordinates - set(coordinates.variables)) | (
            required_mask - set(mask_bathy.variables)
        )
        if missing:
            raise KeyError(f"Canonical static product lacks required variables: {sorted(missing)}")
        e1 = coordinates.e1t.sel(latitude=lat_index, longitude=lon_index).load()
        e2 = coordinates.e2t.sel(latitude=lat_index, longitude=lon_index).load()
        surface_mask = (
            mask_bathy["mask"].isel(depth=0).sel(latitude=lat_index, longitude=lon_index).load()
        )
        bathymetry = mask_bathy.deptho.sel(latitude=lat_index, longitude=lon_index).load()
        if e1.attrs.get("units") != "m" or e2.attrs.get("units") != "m":
            raise ValueError(
                f"Official e1t/e2t units must both be metres; found {e1.attrs.get('units')!r}, {e2.attrs.get('units')!r}"
            )
        lat_exact = np.array_equal(np.asarray(e1.latitude.values), np.asarray(lat, float))
        lon_exact = np.array_equal(np.asarray(e1.longitude.values), static_lon)
        if not (lat_exact and lon_exact):
            raise ValueError(
                "Canonical static coordinates do not exactly align with the diagnostic grid"
            )
        e1_values, e2_values = np.asarray(e1.values, float), np.asarray(e2.values, float)
        mask_values, bathy_values = np.asarray(surface_mask.values, np.int8), np.asarray(
            bathymetry.values, float
        )
    area = e1_values * e2_values
    ocean = mask_values == 1
    if not np.all(np.isfinite(area[ocean])) or not np.all(area[ocean] > 0):
        raise ValueError(
            "Official e1t*e2t area is non-finite or non-positive on an official ocean cell"
        )
    metadata = {
        "static_root": str(static_root),
        "coordinates_source": str(coordinates_path),
        "mask_bathy_source": str(mask_path),
        "cell_area_definition": "official GLORYS T-cell horizontal metrics: e1t [m] * e2t [m]",
        "longitude_mapping": "diagnostic 0..360 longitude transformed exactly to static -180..180 for selection, then restored to diagnostic longitude",
    }
    return area, mask_values, bathy_values, metadata
