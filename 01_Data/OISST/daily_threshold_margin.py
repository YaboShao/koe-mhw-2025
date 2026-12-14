"""Save the formal daily OISST-minus-Hobday-threshold intermediate.

This extraction reuses the validated external 1994--2023 threshold product
and immutable 2024--2025 OISST files recorded by the current project.  It
does not construct a baseline, threshold, MHW mask, or figure.
"""

from __future__ import annotations

from datetime import datetime, timezone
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
INTERNAL = PAPER.parent
if str(INTERNAL) not in sys.path:
    sys.path.insert(0, str(INTERNAL))
from Shared.common.time_utils import noleap_dayofyear

THRESHOLD_ROOT = Path(str(__import__("analysis_paths").product_path("mhw_baseline")))
THRESHOLD_PATH = THRESHOLD_ROOT / "rebuilt_NP_threshold1994_2023_hobday11_smooth31.nc"
METHOD_LOCK = THRESHOLD_ROOT / "method_lock_01.json"
PREFLIGHT = THRESHOLD_ROOT / "rebuild_preflight_qc_01.json"
OISST_ROOT = Path(str(__import__("analysis_paths").raw_path("oisst") / ""))
START, END = pd.Timestamp("2024-12-01"), pd.Timestamp("2025-09-30")
OUT = (
    PAPER
    / "00_REGION_EVENT_DEFINITION"
    / "intermediate"
    / "daily_sst_threshold_margin_20241201_20250930.nc"
)
PROVENANCE = OUT.with_suffix(".provenance.json")
EXPECTED_THRESHOLD_SHA256 = "4a2760a347f18220fe7332059b2ed02056549f330eb2bf5a9682799efb1ee9af"


def load_config():
    spec = importlib.util.spec_from_file_location("r145_margin_config", PAPER / "config.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_sst(dates: pd.DatetimeIndex, lat: np.ndarray, lon: np.ndarray) -> xr.DataArray:
    chunks = []
    for year in sorted(set(dates.year)):
        date_chunk = dates[dates.year == year]
        path = OISST_ROOT / f"sst.day.mean.{year}.nc"
        if not path.is_file():
            raise FileNotFoundError(path)
        with xr.open_dataset(path) as opened:
            sst = opened["sst"].sel(time=date_chunk, lat=lat, lon=lon).load()
        if not np.array_equal(sst.lat.values, lat) or not np.array_equal(sst.lon.values, lon):
            raise ValueError(
                f"OISST coordinates do not exactly match threshold coordinates: {path}"
            )
        chunks.append(sst)
    result = xr.concat(chunks, dim="time").sel(time=dates)
    if not np.array_equal(pd.DatetimeIndex(result.time.values), dates):
        raise ValueError("Daily OISST time coordinate does not match requested dates")
    return result


def margin_mean_coslat(
    margin: np.ndarray, valid: np.ndarray, lat: np.ndarray, mask: np.ndarray
) -> float:
    weights = np.cos(np.deg2rad(lat))[:, None] * np.ones(valid.shape, dtype=float)
    good = valid & mask & np.isfinite(margin)
    return float(np.sum(margin[good] * weights[good]) / np.sum(weights[good]))


def main() -> None:
    config = load_config()
    for path in (THRESHOLD_PATH, METHOD_LOCK, PREFLIGHT):
        if not path.is_file():
            raise FileNotFoundError(path)
    threshold_hash = sha256(THRESHOLD_PATH)
    from analysis_paths import verify_baseline_contract

    verify_baseline_contract(
        THRESHOLD_PATH
    )  # exact decoded values/coordinates, metadata-independent
    method = json.loads(METHOD_LOCK.read_text(encoding="utf-8"))
    preflight = json.loads(PREFLIGHT.read_text(encoding="utf-8"))
    if not (
        method["baseline_start_year"] == 1994
        and method["baseline_end_year"] == 2023
        and method["threshold_quantile"] == 90.0
    ):
        raise ValueError("Threshold method lock does not match the formal baseline/quantile")
    dates = pd.date_range(START, END, freq="D")
    with xr.open_dataset(THRESHOLD_PATH) as opened:
        threshold = (
            opened["threshold"]
            .sel(
                lat=slice(config.REGION_LAT_MIN, config.REGION_LAT_MAX),
                lon=slice(config.REGION_LON_MIN, config.REGION_LON_MAX),
            )
            .load()
        )
        threshold_attrs = dict(opened.attrs)
        threshold_var_attrs = dict(opened["threshold"].attrs)
    lat, lon = threshold.lat.values, threshold.lon.values
    sst = select_sst(dates, lat, lon)
    doy = xr.DataArray(noleap_dayofyear(dates), dims="time", coords={"time": dates})
    daily_threshold = (
        threshold.sel(doy=doy).reset_coords("doy", drop=True).assign_coords(time=dates)
    )
    if not (
        sst.shape == daily_threshold.shape
        and np.array_equal(sst.lat.values, daily_threshold.lat.values)
        and np.array_equal(sst.lon.values, daily_threshold.lon.values)
    ):
        raise ValueError("SST and daily threshold do not have identical time/lat/lon grids")
    margin = (sst - daily_threshold).astype("float32")
    # A static valid-ocean mask avoids treating a changing daily availability mask as geography.
    valid = np.isfinite(sst.values).all(axis=0) & np.isfinite(daily_threshold.values).all(axis=0)
    if not valid.any():
        raise ValueError("No cells are finite across the complete requested daily margin series")
    result = xr.Dataset(
        {
            "sst_degC": (("time", "lat", "lon"), sst.values.astype("float32")),
            "threshold_90th_degC": (
                ("time", "lat", "lon"),
                daily_threshold.values.astype("float32"),
            ),
            "sst_minus_threshold_degC": (("time", "lat", "lon"), margin.values),
            "valid_ocean_mask": (("lat", "lon"), valid.astype("int8")),
        },
        coords={"time": dates, "lat": lat, "lon": lon},
        attrs={
            "title": "Daily OISST minus formal 1994-2023 Hobday 90th threshold",
            "region": "145-180E, 32-45N",
            "time_coverage_start": str(START.date()),
            "time_coverage_end": str(END.date()),
            "calendar_mapping": "Shared.common.time_utils.noleap_dayofyear; Feb 29 does not occur in this saved range",
            "formula": "sst_minus_threshold_degC = sst_degC - threshold_90th_degC",
            "sign_convention": "positive means SST exceeds local daily 90th threshold",
            "source_sst_root": str(OISST_ROOT),
            "source_threshold": str(THRESHOLD_PATH),
            "source_threshold_sha256": threshold_hash,
            "method_lock": str(METHOD_LOCK),
            "calculation_code": str(Path(__file__).resolve()),
            "creation_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    for name in ("sst_degC", "threshold_90th_degC", "sst_minus_threshold_degC"):
        result[name].attrs.update({"units": "degC"})
    result["valid_ocean_mask"].attrs.update(
        {"definition": "finite SST and daily threshold for every saved date; 1=ocean-valid"}
    )
    encoding = {
        name: {
            "zlib": True,
            "complevel": 4,
            "dtype": "float32",
            "_FillValue": np.float32(-9.96921e36),
            "chunksizes": (31, len(lat), len(lon)),
        }
        for name in ("sst_degC", "threshold_90th_degC", "sst_minus_threshold_degC")
    }
    encoding["valid_ocean_mask"] = {
        "zlib": True,
        "complevel": 4,
        "dtype": "int8",
        "_FillValue": np.int8(-127),
    }
    result.to_netcdf(OUT, engine="netcdf4", encoding=encoding)

    # Fixed, predeclared samples and tolerance. The data are float32; 1e-6 °C is stricter than their display precision.
    rng = np.random.default_rng(20261011)
    candidates = np.argwhere(np.isfinite(margin.values) & valid[None, :, :])
    sample = candidates[rng.choice(len(candidates), size=20, replace=False)]
    errors = [
        float(abs(margin.values[t, y, x] - (sst.values[t, y, x] - daily_threshold.values[t, y, x])))
        for t, y, x in sample
    ]
    if max(errors) > 1e-6:
        raise AssertionError(f"Margin arithmetic QC failed: {max(errors)}")
    lon2d, lat2d = np.meshgrid(lon, lat)
    high = np.zeros(valid.shape, dtype=bool)
    for _, lo0, lo1, la0, la1 in config.HIGH_VALUE_BOXES:
        high |= (lon2d >= lo0) & (lon2d <= lo1) & (lat2d >= la0) & (lat2d <= la1)
    day_qc = {
        "2025-06-17": {"high": 0.718168, "non_high": -0.273260},
        "2025-06-18": {"high": 0.750191, "non_high": -0.040641},
    }
    mean_checks = {}
    for date, expected in day_qc.items():
        field = margin.sel(time=date).values
        observed = {
            "high": margin_mean_coslat(field, valid, lat, high),
            "non_high": margin_mean_coslat(field, valid, lat, ~high),
        }
        differences = {key: abs(observed[key] - expected[key]) for key in expected}
        if max(differences.values()) > 1e-5:
            raise AssertionError(f"Prior frozen box-margin check failed on {date}: {differences}")
        mean_checks[date] = {
            "expected_from_3_3_degC": expected,
            "observed_coslat_degC": observed,
            "abs_difference_degC": differences,
        }
    provenance = {
        "status": "PASS",
        "product": str(OUT),
        "product_sha256": sha256(OUT),
        "time": {"start": str(START.date()), "end": str(END.date()), "n_days": int(len(dates))},
        "grid": {
            "shape": list(margin.shape),
            "lat_count": int(len(lat)),
            "lon_count": int(len(lon)),
            "latlon_exact_match": True,
        },
        "sources": {
            "oisst_2024": str(OISST_ROOT / "sst.day.mean.2024.nc"),
            "oisst_2025": str(OISST_ROOT / "sst.day.mean.2025.nc"),
            "threshold": str(THRESHOLD_PATH),
            "threshold_sha256": threshold_hash,
            "method_lock": str(METHOD_LOCK),
            "preflight": str(PREFLIGHT),
        },
        "threshold_method_lock": method,
        "threshold_netcdf_attrs": threshold_attrs,
        "threshold_variable_attrs": threshold_var_attrs,
        "formal_event": {
            "start": config.EVENT_START,
            "end": config.EVENT_END,
            "days": config.EVENT_DURATION_DAYS,
        },
        "qc": {
            "random_grid_day_samples": 20,
            "max_abs_arithmetic_error_degC": max(errors),
            "prior_frozen_margin_checks": mean_checks,
            "valid_ocean_cell_count": int(valid.sum()),
        },
        "known_provenance_boundary": "The threshold product has an external method_lock/preflight/NetCDF metadata chain, but the active project config intentionally has no bound MHW paths and no active-project threshold-builder code binding. This product does not claim to repair that upstream code-provenance gap.",
    }
    PROVENANCE.write_text(
        json.dumps(
            provenance,
            ensure_ascii=False,
            indent=2,
            default=lambda value: value.item() if isinstance(value, np.generic) else str(value),
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "output": str(OUT),
                "provenance": str(PROVENANCE),
                "qc": provenance["qc"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
