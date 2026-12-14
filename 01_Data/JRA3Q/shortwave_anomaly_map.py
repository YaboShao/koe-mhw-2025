"""Aggregate the existing JRA-3Q QSRF product to the frozen 2025 event mean.

This task does not download data or calculate QSRF.  It only converts the
authoritative hourly, native-grid JRA-3Q QSRF field already used by the active
heat-budget workflow to daily means in memory, then averages the frozen event
window.  The sole new scientific product is the output event-mean field.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
OUTPUT = HERE / "intermediate" / "QSRF_event_mean_20250618_20250901.nc"
CLIMATOLOGY_OUTPUT = (
    HERE / "intermediate" / "QSRF_same_calendar_climatology_event_mean_1994_2023.nc"
)
ANOMALY_OUTPUT = HERE / "intermediate" / "QSRF_event_mean_anomaly_20250618_20250901_vs_1994_2023.nc"
QC_OUTPUT = HERE / "qc" / "calc_qc.json"


def load_config():
    spec = importlib.util.spec_from_file_location("r145_config", PAPER / "config.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the active study/config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_paths(root: Path, start: pd.Timestamp, end: pd.Timestamp) -> list[Path]:
    paths = [
        root / f"JRA3Q_NP_{period.year}{period.month:02d}_heatflux_native_Wm2.nc"
        for period in pd.period_range(start, end, freq="M")
    ]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing existing JRA-3Q source product(s):\n" + "\n".join(missing))
    return paths


def daily_event_field(paths: list[Path], start: pd.Timestamp, end: pd.Timestamp) -> xr.DataArray:
    """Aggregate existing hourly QSRF to daily means for one inclusive window."""
    daily_fields: list[xr.DataArray] = []
    for path in paths:
        with xr.open_dataset(path) as source:
            if "QSRF" not in source:
                raise KeyError(f"{path} does not contain QSRF")
            field = source["QSRF"]
            if field.attrs.get("units") != "W m-2":
                raise ValueError(
                    f"{path}: QSRF units must be 'W m-2', got {field.attrs.get('units')!r}"
                )
            daily_fields.append(field.resample(time="1D").mean().load())
    daily = xr.concat(daily_fields, dim="time").sortby("time").sel(time=slice(start, end))
    expected = pd.date_range(start, end, freq="D")
    if not daily.time.to_index().equals(expected):
        raise RuntimeError(
            f"JRA-3Q daily aggregation does not exactly cover {start:%Y-%m-%d} to {end:%Y-%m-%d}"
        )
    return daily


def main() -> None:
    config = load_config()
    start, end = pd.Timestamp(config.EVENT_START), pd.Timestamp(config.EVENT_END)
    expected = pd.date_range(start, end, freq="D")
    paths = source_paths(Path(config.JRA3Q_HEATFLUX_ROOT), start, end)
    print(f"FROZEN EVENT: {start:%Y-%m-%d} to {end:%Y-%m-%d} ({len(expected)} days)")
    print("SOURCE MONTHLY JRA-3Q FILES:")
    for path in paths:
        print(path)

    # Temporal aggregation only: retain the existing QSRF values and take
    # daily means before the frozen event-window average.
    daily = daily_event_field(paths, start, end)
    if daily.sizes["lat"] == 0 or daily.sizes["lon"] == 0:
        raise RuntimeError("QSRF source unexpectedly has an empty spatial grid")

    mean_field = daily.mean("time", keep_attrs=True).astype("float32")
    mean_field.name = "QSRF_event_mean"
    mean_field.attrs.update(
        {
            "units": "W m-2",
            "long_name": "Event-mean net shortwave radiation flux into ocean",
            "positive": "downward into ocean",
            "event_start": start.strftime("%Y-%m-%d"),
            "event_end": end.strftime("%Y-%m-%d"),
            "event_day_count": int(len(expected)),
            "temporal_aggregation": "existing hourly JRA-3Q QSRF -> daily mean -> event mean",
            "calculation_scope": "temporal aggregation only; QSRF itself was not recalculated",
        }
    )
    result = mean_field.to_dataset().assign_coords(event_start=start, event_end=end)
    result.attrs.update(
        {
            "source_product": "existing JRA3Q_NP_YYYYMM_heatflux_native_Wm2.nc",
            "source_files": " | ".join(str(path) for path in paths),
            "formal_event_source": str(PAPER / "config.py"),
            "formal_event": f"{start:%Y-%m-%d} to {end:%Y-%m-%d}",
            "source_domain": "120-240E, 20-60N",
            "provenance": "No download and no QSRF recalculation; existing source values were temporally aggregated.",
        }
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_netcdf(OUTPUT)

    # The active Heat Budget uses a 1994--2023 same-calendar-day baseline.
    # This forms the spatial counterpart without recalculating QSRF.
    baseline_years = range(int(config.CLIM_START_YEAR), int(config.CLIM_END_YEAR) + 1)
    annual_means: list[xr.DataArray] = []
    climatology_paths: list[str] = []
    for year in baseline_years:
        year_start, year_end = start.replace(year=year), end.replace(year=year)
        year_paths = source_paths(Path(config.JRA3Q_HEATFLUX_ROOT), year_start, year_end)
        climatology_paths.extend(str(path) for path in year_paths)
        annual_means.append(
            daily_event_field(year_paths, year_start, year_end)
            .mean("time")
            .expand_dims(year=[year])
        )
        print(f"COMPLETED BASELINE YEAR {year}")
    climatology = (
        xr.concat(annual_means, dim="year").mean("year", keep_attrs=True).astype("float32")
    )
    climatology.name = "QSRF_same_calendar_climatology_event_mean"
    climatology.attrs.update(
        {
            "units": "W m-2",
            "long_name": "1994-2023 same-calendar-day climatological event-mean QSRF",
            "positive": "downward into ocean",
            "baseline_years": f"{config.CLIM_START_YEAR}-{config.CLIM_END_YEAR}",
            "calendar_window": f"{start:%m-%d} to {end:%m-%d}",
            "temporal_aggregation": "existing hourly JRA-3Q QSRF -> daily mean -> annual event mean -> 1994-2023 mean",
        }
    )
    climatology.to_dataset().assign_coords(event_start=start, event_end=end).to_netcdf(
        CLIMATOLOGY_OUTPUT
    )
    anomaly = (mean_field - climatology).astype("float32")
    anomaly.name = "QSRF_event_mean_anomaly"
    anomaly.attrs.update(
        {
            "units": "W m-2",
            "long_name": "2025 event-mean QSRF anomaly relative to 1994-2023 same-calendar-day climatology",
            "positive": "positive means more downward shortwave flux into ocean than climatology",
            "event_start": start.strftime("%Y-%m-%d"),
            "event_end": end.strftime("%Y-%m-%d"),
            "baseline_years": f"{config.CLIM_START_YEAR}-{config.CLIM_END_YEAR}",
            "formula": "QSRF_event_mean_2025 - QSRF_same_calendar_climatology_event_mean_1994_2023",
            "calculation_scope": "temporal and baseline aggregation only; QSRF itself was not recalculated",
        }
    )
    anomaly.to_dataset().assign_coords(event_start=start, event_end=end).to_netcdf(ANOMALY_OUTPUT)

    finite = mean_field.values[np.isfinite(mean_field.values)]
    if finite.size == 0:
        raise RuntimeError("Event-mean QSRF has no finite cells")
    qc = {
        "status": "PASS",
        "event_start": start.strftime("%Y-%m-%d"),
        "event_end": end.strftime("%Y-%m-%d"),
        "event_day_count": int(len(expected)),
        "source_files": [str(path) for path in paths],
        "source_variable": "QSRF",
        "source_units": "W m-2",
        "output": str(OUTPUT),
        "output_shape_lat_lon": [int(mean_field.sizes["lat"]), int(mean_field.sizes["lon"])],
        "output_lon_bounds": [float(mean_field.lon.min()), float(mean_field.lon.max())],
        "output_lat_bounds": [float(mean_field.lat.min()), float(mean_field.lat.max())],
        "finite_cell_count": int(finite.size),
        "field_min_W_m2": float(finite.min()),
        "field_max_W_m2": float(finite.max()),
        "qsr_recalculated": False,
        "operation": "existing hourly QSRF -> daily mean -> event mean",
        "climatology_baseline": f"same-calendar-day {config.CLIM_START_YEAR}-{config.CLIM_END_YEAR}",
        "climatology_source_file_count": len(climatology_paths),
        "climatology_source_files": climatology_paths,
        "climatology_output": str(CLIMATOLOGY_OUTPUT),
        "anomaly_output": str(ANOMALY_OUTPUT),
        "anomaly_formula": "2025 event mean - 1994-2023 same-calendar-day climatology event mean",
    }
    QC_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    QC_OUTPUT.write_text(json.dumps(qc, indent=2), encoding="utf-8")
    print(f"WROTE {OUTPUT}")
    print(f"WROTE {CLIMATOLOGY_OUTPUT}")
    print(f"WROTE {ANOMALY_OUTPUT}")
    print(f"WROTE {QC_OUTPUT}")


if __name__ == "__main__":
    main()
