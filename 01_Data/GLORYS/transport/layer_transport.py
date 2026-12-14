"""Build a resumable 0--300 m layer-resolved OHT/OVT face-transport library.

Each file covers one calendar month, so the library can resume after an
interruption without re-reading completed immutable CMEMS source data.  The
stored layer contributions can be summed directly for any requested depth
limit from the surface through 300 m, with a fractional final layer.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

import build_face_transport_library as common


HERE = Path(__file__).resolve().parent
OUT = Path(str(__import__("analysis_paths").product_path("face_transport")))
RAW = OUT / "raw_2025"
HISTORICAL = OUT / "historical_1994_2023"
CLIMATOLOGY = OUT / "climatology_1994_2023"
SMOKE = OUT / "smoke"
PROGRESS = OUT / "progress.json"
MANIFEST = OUT / "manifest.json"
QC = HERE / "qc"
VARIABLES = (
    "OVT_u_eastward_m3s_layer",
    "OVT_v_northward_m3s_layer",
    "OHT_u_eastward_W_layer",
    "OHT_v_northward_W_layer",
)
WINDOW = pd.date_range("2025-04-01", "2025-09-30", freq="D")
SEPTEMBER_2025 = pd.date_range("2025-09-01", "2025-09-30", freq="D")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    raise TypeError(f"Cannot serialise {type(value)!r}")


def month_groups(dates: pd.DatetimeIndex) -> list[pd.DatetimeIndex]:
    return [
        pd.DatetimeIndex(values.values)
        for _, values in dates.to_series().groupby(dates.to_period("M"))
    ]


def output_path(kind: str, year: int, dates: pd.DatetimeIndex) -> Path:
    name = f"face_transport_layers_{year}_{dates[0]:%Y%m}_0_300m.nc"
    if kind == "raw":
        return RAW / name
    if kind == "historical":
        return HISTORICAL / str(year) / name
    if kind == "climatology":
        return CLIMATOLOGY / name.replace(f"_{year}_", "_1994_2023_")
    if kind == "smoke":
        return SMOKE / name
    raise ValueError(kind)


def layer_dataset(
    theta: np.ndarray, uo: np.ndarray, vo: np.ndarray, geo: dict[str, Any], dates: pd.DatetimeIndex
) -> xr.Dataset:
    """Return layer contributions; missing source layers remain NaN, never zero."""
    dz = geo["dz"][None, :, None, None]
    area_u = dz * geo["ds_u"][None, None, :, None]
    area_v = dz * geo["ds_v"][None, None, :, :]
    valid_u = np.isfinite(theta) & np.isfinite(uo)
    valid_v = np.isfinite(theta) & np.isfinite(vo)
    ovt_u = np.where(valid_u, uo * area_u, np.nan).astype(np.float32)
    ovt_v = np.where(valid_v, vo * area_v, np.nan).astype(np.float32)
    oht_u = np.where(valid_u, common.RHO_CP * uo * theta * area_u, np.nan).astype(np.float32)
    oht_v = np.where(valid_v, common.RHO_CP * vo * theta * area_v, np.nan).astype(np.float32)
    coords = {
        "time": dates,
        "depth": geo["depth"][geo["depth_indices"]].astype(np.float32),
        "latitude": geo["selected_lat"].astype(np.float32),
        "longitude": geo["selected_lon"].astype(np.float32),
    }
    dataset = xr.Dataset(
        {
            "OVT_u_eastward_m3s_layer": (
                ("time", "depth", "latitude", "longitude"),
                ovt_u,
                {"units": "m3 s-1", "positive": "eastward"},
            ),
            "OVT_v_northward_m3s_layer": (
                ("time", "depth", "latitude", "longitude"),
                ovt_v,
                {"units": "m3 s-1", "positive": "northward"},
            ),
            "OHT_u_eastward_W_layer": (
                ("time", "depth", "latitude", "longitude"),
                oht_u,
                {"units": "W", "positive": "eastward"},
            ),
            "OHT_v_northward_W_layer": (
                ("time", "depth", "latitude", "longitude"),
                oht_v,
                {"units": "W", "positive": "northward"},
            ),
            "dz_eff_m": (
                ("depth",),
                geo["dz"].astype(np.float32),
                {"units": "m", "definition": "effective thickness used for this layer"},
            ),
            "depth_top_m": (("depth",), geo["depth_top"].astype(np.float32), {"units": "m"}),
            "depth_bottom_m": (
                ("depth",),
                np.minimum(geo["depth_bottom"], common.TARGET_DEPTH_M).astype(np.float32),
                {"units": "m"},
            ),
            "ds_u_m": (("latitude",), geo["ds_u"].astype(np.float32), {"units": "m"}),
            "ds_v_m": (("latitude", "longitude"), geo["ds_v"].astype(np.float32), {"units": "m"}),
        },
        coords=coords,
        attrs={
            "purpose": "Reusable layer-resolved face transport library for high-value-region sensitivity tests",
            "vertical_integration": "native layer contributions from 0 to 300 m; deepest layer truncated at 300 m without vertical interpolation",
            "temperature_velocity_collocation": "native thetao and uo/vo at same grid point",
            "rho0_kg_m3": float(common.RHO0),
            "Cp_J_kg_K": float(common.CP),
        },
    )
    return dataset


def calculate_month(year: int, dates: pd.DatetimeIndex, geo: dict[str, Any]) -> xr.Dataset:
    theta_path, velocity_path = common.source_paths(year, int(dates[0].month))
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
        ti = common.time_indices(theta_ds.time.values, dates)
        if ti != common.time_indices(velocity_ds.time.values, dates):
            raise RuntimeError(f"thetao and velocity time mismatch in {theta_path}")
        selector = {
            "time": slice(ti[0], ti[-1] + 1),
            "depth": slice(int(geo["depth_indices"][0]), int(geo["depth_indices"][-1]) + 1),
            "latitude": slice(int(geo["lat_indices"][0]), int(geo["lat_indices"][-1]) + 1),
            "longitude": slice(int(geo["lon_indices"][0]), int(geo["lon_indices"][-1]) + 1),
        }
        theta = theta_ds.thetao.isel(**selector).load().values.astype(np.float64)
        uo = velocity_ds.uo.isel(**selector).load().values.astype(np.float64)
        vo = velocity_ds.vo.isel(**selector).load().values.astype(np.float64)
    result = layer_dataset(theta, uo, vo, geo, dates)
    del theta, uo, vo
    return result


def validate(
    dataset: xr.Dataset,
    dates: pd.DatetimeIndex,
    geo: dict[str, Any],
    variables: tuple[str, ...] = VARIABLES,
) -> None:
    expected = (
        len(dates),
        len(geo["depth_indices"]),
        len(geo["selected_lat"]),
        len(geo["selected_lon"]),
    )
    for variable in variables:
        if dataset[variable].shape != expected:
            raise RuntimeError(f"{variable} shape {dataset[variable].shape} != {expected}")
    if not pd.DatetimeIndex(dataset.time.values).equals(dates):
        raise RuntimeError("Output times do not match requested dates")
    # NetCDF transport fields intentionally use float32; allow only its
    # representational roundoff for the 300 m layer-thickness audit.
    if not np.isclose(float(dataset.dz_eff_m.sum()), common.TARGET_DEPTH_M, rtol=0.0, atol=1e-3):
        raise RuntimeError("Layer thicknesses do not sum to 300 m")
    if not any(np.isfinite(dataset[variable].values).any() for variable in variables):
        raise RuntimeError("No valid ocean transport cells were produced")


def atomic_write(dataset: xr.Dataset, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial.nc")
    if partial.exists():
        partial.unlink()
    dataset.to_netcdf(partial)
    partial.replace(path)


def write_sample_count_qc(dates: pd.DatetimeIndex, counts: np.ndarray, geo: dict[str, Any]) -> None:
    """Audit every partial climatology sample without concealing its location."""
    partial = (counts > 0) & (counts < len(common.BASELINE_YEARS))
    values, frequencies = np.unique(counts[partial], return_counts=True)
    records = []
    for time_index, depth_index, lat_index, lon_index in np.argwhere(partial)[:100]:
        records.append(
            {
                "date": dates[int(time_index)].strftime("%Y-%m-%d"),
                "depth_m": float(geo["depth"][geo["depth_indices"]][int(depth_index)]),
                "latitude_degN": float(geo["selected_lat"][int(lat_index)]),
                "longitude_degE": float(geo["selected_lon"][int(lon_index)]),
                "sample_count": int(counts[time_index, depth_index, lat_index, lon_index]),
            }
        )
    payload = {
        "month": dates[0].strftime("%Y-%m"),
        "baseline_years": [min(common.BASELINE_YEARS), max(common.BASELINE_YEARS)],
        "required_joint_validity": "thetao, uo, and vo all finite; a common sample set is used for all four transport fields",
        "partial_sample_count_frequency": {
            str(int(value)): int(frequency) for value, frequency in zip(values, frequencies)
        },
        "partial_sample_cells": int(partial.sum()),
        "records_truncated_at": 100,
        "records": records,
    }
    QC.mkdir(parents=True, exist_ok=True)
    path = QC / f"layer_climatology_sample_count_{dates[0]:%Y%m}.json"
    temporary = path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def verified_september_source_gap(geo: dict[str, Any]) -> tuple[int, int, int, int]:
    """Identify the sole September 29-year sample and verify its source NaN."""
    targets = (
        (SEPTEMBER_2025, pd.Timestamp("2025-09-15"), "time"),
        (geo["depth"][geo["depth_indices"]], 77.85385131835938, "depth"),
        (geo["selected_lat"], 41.41666793823242, "latitude"),
        (geo["selected_lon"], 150.0833282470703, "longitude"),
    )
    indices = []
    for values, target, name in targets:
        if name == "time":
            matches = np.flatnonzero(values == target)
        else:
            matches = np.flatnonzero(np.isclose(values, target, rtol=0.0, atol=1e-5))
        if len(matches) != 1:
            raise RuntimeError(
                f"Expected one September source-gap {name} index; got {len(matches)}"
            )
        indices.append(int(matches[0]))
    _, zi, yi, xi = indices
    theta_path, velocity_path = common.source_paths(2006, 9)
    with xr.open_dataset(theta_path) as theta, xr.open_dataset(velocity_path) as velocity:
        selector = {
            "time": common.time_indices(
                theta.time.values, pd.DatetimeIndex([pd.Timestamp("2006-09-15")])
            )[0],
            "depth": int(geo["depth_indices"][zi]),
            "latitude": int(geo["lat_indices"][yi]),
            "longitude": int(geo["lon_indices"][xi]),
        }
        temperature = float(theta.thetao.isel(**selector).item())
        eastward = float(velocity.uo.isel(**selector).item())
        northward = float(velocity.vo.isel(**selector).item())
    if not (np.isnan(temperature) and np.isfinite(eastward) and np.isfinite(northward)):
        raise RuntimeError("The audited 2006-09-15 thetao source gap is not present as expected")
    return tuple(indices)


def update_progress(**fields: Any) -> None:
    PROGRESS.write_text(
        json.dumps({"updated_utc": now(), **fields}, indent=2, default=json_default),
        encoding="utf-8",
    )


def write_manifest(geo: dict[str, Any], status: str = "RUNNING") -> None:
    payload = {
        "status": status,
        "domain": {
            "longitude_degE": [common.LON_MIN, common.LON_MAX],
            "latitude_degN": [common.LAT_MIN, common.LAT_MAX],
        },
        "window": [WINDOW[0], WINDOW[-1]],
        "baseline_years": [min(common.BASELINE_YEARS), max(common.BASELINE_YEARS)],
        "depth": {
            "target_depth_m": common.TARGET_DEPTH_M,
            "native_layer_count": len(geo["depth_indices"]),
            "method": "layer-resolved transport contributions; partial deepest cell to 300 m; no vertical interpolation",
            "deepest_native_center_m": float(geo["depth"][geo["depth_indices"][-1]]),
            "deepest_partial_layer_top_m": float(geo["depth_top"][-1]),
            "deepest_partial_layer_bottom_m": float(
                min(geo["depth_bottom"][-1], common.TARGET_DEPTH_M)
            ),
        },
        "variables": list(VARIABLES),
        "layout": "one immutable monthly NetCDF product per raw/baseline year; derived monthly daily-climatology products",
        "output_root": str(OUT),
        "updated_utc": now(),
    }
    MANIFEST.write_text(json.dumps(payload, indent=2, default=json_default), encoding="utf-8")


def existing_valid(path: Path, dates: pd.DatetimeIndex, geo: dict[str, Any]) -> bool:
    if not path.exists():
        return False
    with xr.open_dataset(path) as dataset:
        old_dates = pd.DatetimeIndex(dataset.time.values)
        if len(dates) == 30 and dates[0].month == 9 and old_dates.equals(dates[:1]):
            return False  # The audited 1 September product is awaiting extension.
        climatology_variables = tuple(
            variable.replace("_layer", "_climatology_layer") for variable in VARIABLES
        )
        variables = (
            climatology_variables
            if all(variable in dataset.data_vars for variable in climatology_variables)
            else VARIABLES
        )
        validate(dataset, dates, geo, variables)
    return True


def build_products(
    year: int, groups: list[pd.DatetimeIndex], kind: str, geo: dict[str, Any]
) -> None:
    for dates in groups:
        path = output_path(kind, year, dates)
        if existing_valid(path, dates, geo):
            print(f"reusing validated {kind} {year}-{dates[0]:%m}", flush=True)
            continue
        update_progress(
            status="RUNNING",
            stage=kind,
            current_year=year,
            current_month=int(dates[0].month),
            current_product=str(path),
        )
        dataset = calculate_month(year, dates, geo)
        validate(dataset, dates, geo)
        atomic_write(dataset, path)
        dataset.close()
        print(f"completed {kind} {year}-{dates[0]:%m}", flush=True)


def build_climatology(groups: list[pd.DatetimeIndex], geo: dict[str, Any]) -> None:
    for dates_2025 in groups:
        path = output_path("climatology", 2025, dates_2025)
        if existing_valid(path, dates_2025, geo):
            with xr.open_dataset(path) as existing:
                write_sample_count_qc(dates_2025, existing["sample_count"].values, geo)
            print(f"reusing validated climatology {dates_2025[0]:%m}", flush=True)
            continue
        previous_first = None
        previous_sha256 = None
        if path.exists() and dates_2025[0].month == 9:
            previous_sha256 = sha256(path)
            with xr.open_dataset(path) as existing:
                if not pd.DatetimeIndex(existing.time.values).equals(dates_2025[:1]):
                    raise RuntimeError(
                        f"Unexpected existing September climatology calendar: {path}"
                    )
                previous_first = existing.isel(time=0).load()
        sums: dict[str, np.ndarray] = {}
        counts: np.ndarray | None = None
        for year in common.BASELINE_YEARS:
            dates = pd.DatetimeIndex(
                [pd.Timestamp(year=year, month=day.month, day=day.day) for day in dates_2025]
            )
            historical_path = output_path("historical", year, dates)
            with xr.open_dataset(historical_path) as dataset:
                arrays = {
                    variable: dataset[variable].values.astype(np.float64) for variable in VARIABLES
                }
            good = np.logical_and.reduce([np.isfinite(value) for value in arrays.values()])
            if counts is None:
                counts = good.astype(np.int16)
                sums = {variable: np.where(good, value, 0.0) for variable, value in arrays.items()}
            else:
                counts += good.astype(np.int16)
                for variable, value in arrays.items():
                    sums[variable] += np.where(good, value, 0.0)
        assert counts is not None
        # Documented exception: the single known 2018-06-01 vo source gap
        # retains its joint sample_count=29.  Counts 1--28 are still failures.
        allowed = (counts == 0) | (counts == len(common.BASELINE_YEARS))
        if dates_2025[0].month == 6:
            allowed |= counts == len(common.BASELINE_YEARS) - 1
        elif dates_2025[0].month == 9:
            # The sole partial cell is traced to an actual thetao NaN in the
            # immutable 2006-09-15 source.  Retain the other 29 annual samples;
            # any additional partial cell or different count still fails.
            partial = (counts > 0) & (counts < len(common.BASELINE_YEARS))
            expected_partial = np.zeros(counts.shape, dtype=bool)
            expected_index = verified_september_source_gap(geo)
            expected_partial[expected_index] = True
            if not np.array_equal(partial, expected_partial) or counts[expected_index] != 29:
                raise RuntimeError(
                    "September partial samples differ from the single audited 2006 source gap"
                )
            allowed[expected_index] = True
        if not bool(np.all(allowed)):
            raise RuntimeError(
                f"Incomplete 1--28-year baseline sample at one or more positions for month {dates_2025[0]:%m}"
            )
        write_sample_count_qc(dates_2025, counts, geo)
        fields = {
            variable.replace("_layer", "_climatology_layer"): (
                ("time", "depth", "latitude", "longitude"),
                np.where(counts > 0, value / counts, np.nan).astype(np.float32),
            )
            for variable, value in sums.items()
        }
        fields["sample_count"] = (("time", "depth", "latitude", "longitude"), counts)
        climatology = xr.Dataset(
            fields,
            coords={
                "time": dates_2025,
                "depth": geo["depth"][geo["depth_indices"]].astype(np.float32),
                "latitude": geo["selected_lat"].astype(np.float32),
                "longitude": geo["selected_lon"].astype(np.float32),
            },
            attrs={
                "baseline": "1994--2023 same-calendar-day mean of layer-resolved annual transport products",
                "vertical_integration": "native layer contributions through 300 m; no vertical interpolation",
            },
        )
        for name, values in (
            ("dz_eff_m", geo["dz"]),
            ("depth_top_m", geo["depth_top"]),
            ("depth_bottom_m", np.minimum(geo["depth_bottom"], common.TARGET_DEPTH_M)),
        ):
            climatology[name] = (("depth",), values.astype(np.float32))
        if previous_first is not None:
            for name in (*fields.keys(), "sample_count"):
                if not np.array_equal(
                    previous_first[name].values,
                    climatology[name].isel(time=0).values,
                    equal_nan=True,
                ):
                    raise RuntimeError(
                        f"Existing 1 September climatology changed for {name}; refusing replacement"
                    )
        validate(
            climatology,
            dates_2025,
            geo,
            tuple(variable.replace("_layer", "_climatology_layer") for variable in VARIABLES),
        )
        update_progress(
            status="RUNNING",
            stage="climatology",
            current_month=int(dates_2025[0].month),
            current_product=str(path),
        )
        atomic_write(climatology, path)
        climatology.close()
        if previous_sha256 is not None:
            audit = {
                "status": "PASS",
                "product": str(path),
                "previous_one_day_sha256": previous_sha256,
                "previous_first_day_exactly_preserved": True,
                "days": len(dates_2025),
                "baseline_years": [1994, 2023],
            }
            (QC / "september_climatology_extension_qc.json").write_text(
                json.dumps(audit, indent=2), encoding="utf-8"
            )
        print(f"completed climatology {dates_2025[0]:%m}", flush=True)


def preflight_september_sources() -> None:
    """Check all 31 September source pairs before changing the library."""
    for year in (*common.BASELINE_YEARS, 2025):
        dates = pd.DatetimeIndex(
            [pd.Timestamp(year=year, month=day.month, day=day.day) for day in SEPTEMBER_2025]
        )
        theta_path, velocity_path = common.source_paths(year, 9)
        with xr.open_dataset(theta_path) as theta, xr.open_dataset(velocity_path) as velocity:
            theta_indices = common.time_indices(theta.time.values, dates)
            velocity_indices = common.time_indices(velocity.time.values, dates)
            if theta_indices != velocity_indices or theta_indices != list(
                range(theta_indices[0], theta_indices[0] + 30)
            ):
                raise RuntimeError(f"September thetao/velocity calendar mismatch for {year}")
    print("PASS: all 31 September source pairs cover 1–30 September", flush=True)


def extend_september_product(year: int, kind: str, geo: dict[str, Any]) -> None:
    dates = pd.DatetimeIndex(
        [pd.Timestamp(year=year, month=day.month, day=day.day) for day in SEPTEMBER_2025]
    )
    path = output_path(kind, year, dates)
    if existing_valid(path, dates, geo):
        print(f"reusing validated {kind} September {year}", flush=True)
        return
    if not path.exists():
        raise FileNotFoundError(f"Expected the prior 1 September product: {path}")
    previous_sha256 = sha256(path)
    with xr.open_dataset(path) as existing:
        validate(existing, dates[:1], geo)
        previous_first = existing.load()
    update_progress(
        status="RUNNING",
        stage=f"extend_{kind}_september",
        current_year=year,
        current_product=str(path),
    )
    tail = calculate_month(year, dates[1:], geo)
    validate(tail, dates[1:], geo)
    extended = xr.concat(
        [previous_first, tail],
        dim="time",
        data_vars=list(VARIABLES),
        coords="minimal",
        compat="equals",
        join="exact",
    )
    validate(extended, dates, geo)
    for name in VARIABLES:
        if not np.array_equal(
            previous_first[name].values,
            extended[name].isel(time=slice(0, 1)).values,
            equal_nan=True,
        ):
            raise RuntimeError(f"1 September {name} changed in memory; refusing replacement")
    atomic_write(extended, path)
    with xr.open_dataset(path) as saved:
        validate(saved, dates, geo)
        for name in VARIABLES:
            if not np.array_equal(
                previous_first[name].values,
                saved[name].isel(time=slice(0, 1)).values,
                equal_nan=True,
            ):
                raise RuntimeError(f"1 September {name} changed in saved product")
    audit = {
        "status": "PASS",
        "product": str(path),
        "previous_one_day_sha256": previous_sha256,
        "previous_first_day_exactly_preserved": True,
        "days": len(dates),
        "year": year,
        "kind": kind,
    }
    QC.mkdir(parents=True, exist_ok=True)
    (QC / f"september_{kind}_{year}_extension_qc.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(f"completed {kind} September {year}: 30 days, 1 September preserved", flush=True)
    previous_first.close()
    tail.close()
    extended.close()
    del previous_first, tail, extended
    gc.collect()


def extend_september(geo: dict[str, Any]) -> None:
    preflight_september_sources()
    for path in (OUT, RAW, HISTORICAL, CLIMATOLOGY, SMOKE, QC):
        path.mkdir(parents=True, exist_ok=True)
    write_manifest(geo, status="RUNNING")
    extend_september_product(2025, "raw", geo)
    for year in common.BASELINE_YEARS:
        extend_september_product(year, "historical", geo)
    build_climatology([SEPTEMBER_2025], geo)
    update_progress(status="COMPLETE", stage="complete", output_root=OUT)
    write_manifest(geo, status="COMPLETE")
    print(
        json.dumps(
            {
                "status": "PASS",
                "output_root": str(OUT),
                "window_end": "2025-09-30",
                "historical_years": len(common.BASELINE_YEARS),
            },
            default=json_default,
        ),
        flush=True,
    )


def smoke(geo: dict[str, Any]) -> None:
    dates = pd.date_range("2025-04-01", "2025-04-03", freq="D")
    dataset = calculate_month(2025, dates, geo)
    validate(dataset, dates, geo)
    path = output_path("smoke", 2025, dates)
    atomic_write(dataset, path)
    print(
        json.dumps(
            {
                "status": "PASS",
                "product": str(path),
                "sizes": dict(dataset.sizes),
                "valid_ocean_fraction": float(np.isfinite(dataset[VARIABLES[0]].values).mean()),
            },
            default=json_default,
        ),
        flush=True,
    )
    dataset.close()


def full(geo: dict[str, Any]) -> None:
    for path in (OUT, RAW, HISTORICAL, CLIMATOLOGY, SMOKE):
        path.mkdir(parents=True, exist_ok=True)
    write_manifest(geo)
    groups_2025 = month_groups(WINDOW)
    build_products(2025, groups_2025, "raw", geo)
    for year in common.BASELINE_YEARS:
        groups = [
            pd.DatetimeIndex(
                [pd.Timestamp(year=year, month=day.month, day=day.day) for day in dates]
            )
            for dates in groups_2025
        ]
        build_products(year, groups, "historical", geo)
    build_climatology(groups_2025, geo)
    update_progress(status="COMPLETE", stage="complete", output_root=OUT)
    write_manifest(geo, status="COMPLETE")
    print(json.dumps({"status": "PASS", "output_root": str(OUT)}, default=json_default), flush=True)


def climatology_only(geo: dict[str, Any]) -> None:
    """Resume only the derived climatology after validated historical production."""
    for path in (OUT, RAW, HISTORICAL, CLIMATOLOGY, SMOKE):
        path.mkdir(parents=True, exist_ok=True)
    groups_2025 = month_groups(WINDOW)
    expected = [
        output_path(
            "historical",
            year,
            pd.DatetimeIndex(
                [pd.Timestamp(year=year, month=day.month, day=day.day) for day in dates]
            ),
        )
        for year in common.BASELINE_YEARS
        for dates in groups_2025
    ]
    missing = [str(path) for path in expected if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Cannot build climatology: {len(missing)} historical products are missing; first: {missing[0]}"
        )
    write_manifest(geo)
    build_climatology(groups_2025, geo)
    update_progress(status="COMPLETE", stage="complete", output_root=OUT)
    write_manifest(geo, status="COMPLETE")
    print(
        json.dumps(
            {"status": "PASS", "output_root": str(OUT), "mode": "climatology-only"},
            default=json_default,
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--climatology-only", action="store_true")
    parser.add_argument(
        "--extend-september",
        action="store_true",
        help="Extend the existing 1 September monthly products through 30 September and verify the original day.",
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    geo = common.geometry()
    if args.smoke:
        smoke(geo)
    elif args.extend_september:
        extend_september(geo)
    elif args.climatology_only:
        climatology_only(geo)
    else:
        full(geo)


if __name__ == "__main__":
    main()
