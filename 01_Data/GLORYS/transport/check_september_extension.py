"""Verify the April--September layer library and the September extension."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import build_layer_resolved_face_transport_library as library


QC = Path(__file__).resolve().parent / "qc"
DATES = pd.date_range("2025-04-01", "2025-09-30", freq="D")
CLIM_VARS = tuple(name.replace("_layer", "_climatology_layer") for name in library.VARIABLES)


def expected_month_dates(year: int, reference: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(
        [pd.Timestamp(year=year, month=day.month, day=day.day) for day in reference]
    )


def check_calendar(
    path: Path, expected: pd.DatetimeIndex, variables: tuple[str, ...], geo: dict
) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    with xr.open_dataset(path) as ds:
        if not pd.DatetimeIndex(ds.time.values).equals(expected):
            raise RuntimeError(f"Calendar mismatch: {path}")
        shape = (len(expected), 29, len(geo["selected_lat"]), len(geo["selected_lon"]))
        for name in variables:
            if name not in ds or ds[name].shape != shape:
                raise RuntimeError(f"Variable {name} is missing or has the wrong shape: {path}")
        if not np.isclose(float(ds.dz_eff_m.sum()), 300.0, rtol=0.0, atol=1e-3):
            raise RuntimeError(f"Depth coverage is not 0–300 m: {path}")


def check_climatology_samples(geo: dict) -> dict:
    path = library.output_path("climatology", 2025, library.SEPTEMBER_2025)
    time_indices = [0, 14, 29]
    gap_depth = int(np.argmin(abs(geo["depth"][geo["depth_indices"]] - 77.85385131835938)))
    gap_latitude = int(np.argmin(abs(geo["selected_lat"] - 41.41666793823242)))
    gap_longitude = int(np.argmin(abs(geo["selected_lon"] - 150.0833282470703)))
    gap_index = {
        "time": 14,
        "depth": gap_depth,
        "latitude": gap_latitude,
        "longitude": gap_longitude,
    }
    gap_tuple = tuple(gap_index.values())
    depth_indices = [0, 14, 28, gap_depth]
    latitude_indices = [
        int(np.argmin(abs(geo["selected_lat"] - lat))) for lat in (37.0, 40.0, 43.0)
    ] + [gap_latitude]
    longitude_indices = [
        int(np.argmin(abs(geo["selected_lon"] - lon))) for lon in (155.0, 165.0, 175.0)
    ] + [gap_longitude]
    indices = {
        "time": time_indices,
        "depth": depth_indices,
        "latitude": latitude_indices,
        "longitude": longitude_indices,
    }
    historical_samples = {name: [] for name in library.VARIABLES}
    gap_samples = {name: [] for name in library.VARIABLES}
    for year in library.common.BASELINE_YEARS:
        dates = expected_month_dates(year, library.SEPTEMBER_2025)
        annual_path = library.output_path("historical", year, dates)
        with xr.open_dataset(annual_path) as ds:
            for name in library.VARIABLES:
                historical_samples[name].append(ds[name].isel(**indices).values.astype(np.float64))
                gap_samples[name].append(float(ds[name].isel(**gap_index).item()))
    with xr.open_dataset(path) as ds:
        counts = ds.sample_count.values
        allowed = (counts == 0) | (counts == 30)
        partial = (counts > 0) & (counts < 30)
        expected_partial = np.zeros(counts.shape, dtype=bool)
        expected_partial[gap_tuple] = True
        if not np.array_equal(partial, expected_partial) or counts[gap_tuple] != 29:
            raise RuntimeError(
                "September partial samples do not match the sole audited 2006-09-15 gap"
            )
        allowed[gap_tuple] = True
        if not bool(np.all(allowed)):
            values, frequencies = np.unique(counts[~allowed], return_counts=True)
            raise RuntimeError(
                f"Unexpected September sample counts: {dict(zip(values.tolist(), frequencies.tolist()))}"
            )
        selected_counts = ds.sample_count.isel(**indices).values
        max_errors: dict[str, float] = {}
        for raw_name, clim_name in zip(library.VARIABLES, CLIM_VARS):
            samples = np.stack(historical_samples[raw_name])
            joint_valid = np.logical_and.reduce(
                [np.isfinite(np.stack(historical_samples[name])) for name in library.VARIABLES]
            )
            independent_count = joint_valid.sum(axis=0)
            if not np.array_equal(independent_count, selected_counts):
                raise RuntimeError(
                    f"Independent selected-cell sample count mismatch for {raw_name}"
                )
            expected = np.where(
                independent_count > 0,
                np.where(joint_valid, samples, 0.0).sum(axis=0) / np.maximum(independent_count, 1),
                np.nan,
            ).astype(np.float32)
            observed = ds[clim_name].isel(**indices).values
            if not np.allclose(observed, expected, rtol=2e-6, atol=1e-4, equal_nan=True):
                raise RuntimeError(
                    f"Independent selected-cell climatology mismatch for {clim_name}"
                )
            max_errors[clim_name] = float(np.nanmax(np.abs(observed - expected)))
        joint_gap_valid = np.logical_and.reduce(
            [np.isfinite(gap_samples[name]) for name in library.VARIABLES]
        )
        missing_years = [
            year for year, valid in zip(library.common.BASELINE_YEARS, joint_gap_valid) if not valid
        ]
        if missing_years != [2006] or int(joint_gap_valid.sum()) != 29:
            raise RuntimeError(f"Wrong annual samples at September source gap: {missing_years}")
        gap_errors = {}
        for raw_name, clim_name in zip(library.VARIABLES, CLIM_VARS):
            expected = np.mean(np.asarray(gap_samples[raw_name])[joint_gap_valid]).astype(
                np.float32
            )
            observed = ds[clim_name].isel(**gap_index).item()
            if not np.isclose(observed, expected, rtol=2e-6, atol=1e-4):
                raise RuntimeError(f"Wrong 29-year mean at source gap for {clim_name}")
            gap_errors[clim_name] = float(abs(observed - expected))
    return {
        "sample_count_frequency": {str(int(n)): int((counts == n).sum()) for n in (0, 29, 30)},
        "independent_selected_cell_max_abs_error": max_errors,
        "independent_gap_mean_max_abs_error": gap_errors,
        "gap_missing_year": 2006,
        "selected_calendar_days": ["2025-09-01", "2025-09-15", "2025-09-30"],
    }


def main() -> None:
    geo = library.common.geometry()
    checked = {"raw_months": 0, "historical_months": 0, "climatology_months": 0}
    groups = library.month_groups(DATES)
    for group in groups:
        check_calendar(library.output_path("raw", 2025, group), group, library.VARIABLES, geo)
        checked["raw_months"] += 1
        check_calendar(library.output_path("climatology", 2025, group), group, CLIM_VARS, geo)
        checked["climatology_months"] += 1
        for year in library.common.BASELINE_YEARS:
            historical_dates = expected_month_dates(year, group)
            check_calendar(
                library.output_path("historical", year, historical_dates),
                historical_dates,
                library.VARIABLES,
                geo,
            )
            checked["historical_months"] += 1
    audits = [
        QC / "september_raw_2025_extension_qc.json",
        QC / "september_climatology_extension_qc.json",
    ]
    audits += [
        QC / f"september_historical_{year}_extension_qc.json"
        for year in library.common.BASELINE_YEARS
    ]
    for path in audits:
        record = json.loads(path.read_text(encoding="utf-8"))
        if (
            record.get("status") != "PASS"
            or record.get("days") != 30
            or record.get("previous_first_day_exactly_preserved") is not True
        ):
            raise RuntimeError(f"First-day preservation audit is not PASS: {path}")
    climatology = check_climatology_samples(geo)
    manifest = json.loads(library.MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("status") != "COMPLETE" or manifest.get("window") != [
        "2025-04-01",
        "2025-09-30",
    ]:
        raise RuntimeError("Library manifest does not declare a complete April–September window")
    report = {
        "status": "PASS",
        "window": manifest["window"],
        "checked_products": checked,
        "september_first_day_preservation_audits": len(audits),
        "climatology": climatology,
    }
    QC.mkdir(parents=True, exist_ok=True)
    (QC / "september_extension_final_verification.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
