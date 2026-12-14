"""Calculate the all-day pre-event mean SST minus threshold map.

For 2025-04-01 through the day before EVENT_START, every valid daily value of
SST - daily 90th threshold participates in the mean. Positive and negative
values are retained; no Hobday detection, duration filtering, or gap merging
is used.
"""

from __future__ import annotations
import importlib.util
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
CURRENT_PAPER = HERE.parent.parent
INTERNAL_ROOT = CURRENT_PAPER.parent
if INTERNAL_ROOT.name != "runtime":
    raise RuntimeError(f"Unexpected internal root: {INTERNAL_ROOT}")
if str(INTERNAL_ROOT) not in sys.path:
    sys.path.insert(0, str(INTERNAL_ROOT))
from Shared.common.time_utils import noleap_dayofyear
from Shared.common.mhw import detect_mhw_grid

_spec = importlib.util.spec_from_file_location("r145_pre_event_config", CURRENT_PAPER / "config.py")
assert _spec and _spec.loader
config = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(config)

OUT = HERE / "derived"
CONFIG_BINDINGS = {
    "R145_OISST_ROOT": "OISST_DAILY_ROOT",
    "R145_MHW_CLIMATOLOGY": "MHW_CLIMATOLOGY_FILE",
    "R145_MHW_THRESHOLD": "MHW_THRESHOLD_FILE",
}


def _required(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        configured = getattr(config, CONFIG_BINDINGS[name], None)
        value = None if configured is None else str(configured)
    if not value:
        raise RuntimeError(f"{name} has no approved binding")
    return Path(value)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    start = pd.Timestamp("2025-04-01")
    end = pd.Timestamp(config.EVENT_START) - pd.Timedelta(days=1)
    dates = pd.date_range(start, end, freq="D")
    lat_slice = slice(config.DISPLAY_LAT_MIN, config.DISPLAY_LAT_MAX)
    lon_slice = slice(config.DISPLAY_LON_MIN, config.DISPLAY_LON_MAX)
    with xr.open_dataset(_required("R145_MHW_CLIMATOLOGY")) as ds:
        clim = ds.climatology.sel(lat=lat_slice, lon=lon_slice).load()
    with xr.open_dataset(_required("R145_MHW_THRESHOLD")) as ds:
        threshold = ds.threshold.sel(lat=clim.lat, lon=clim.lon).load()
    with xr.open_dataset(_required("R145_OISST_ROOT") / "sst.day.mean.2025.nc") as ds:
        sst = ds.sst.sel(time=dates, lat=clim.lat, lon=clim.lon).load().values
    doy = xr.DataArray(noleap_dayofyear(dates), dims="time")
    threshold_daily = threshold.sel(doy=doy).values
    excess = sst - threshold_daily
    valid_daily = np.isfinite(excess)
    count = valid_daily.sum(axis=0).astype("int16")
    all_day_mean = np.full(count.shape, np.nan, dtype="float32")
    np.divide(
        np.where(valid_daily, excess, 0).sum(axis=0), count, out=all_day_mean, where=count > 0
    )
    valid = count > 0
    result = xr.Dataset(
        {
            "mean_sst_minus_threshold_degC": (("lat", "lon"), all_day_mean),
            "valid_day_count": (("lat", "lon"), count),
            "valid_ocean_mask": (("lat", "lon"), valid.astype("int8")),
        },
        coords={"lat": clim.lat, "lon": clim.lon},
        attrs={
            "period_start": str(start.date()),
            "period_end": str(end.date()),
            "period_days": int(len(dates)),
            "definition": "mean(SST - daily_90th_threshold) over all valid days; positive and negative values both participate",
            "mhw_detection": "not applied",
        },
    )
    nc = OUT / "pre_event_mean_sst_minus_threshold_20250401_20250617.nc"
    result.to_netcdf(nc)
    values = all_day_mean[valid]
    summary = {
        "period": [str(start.date()), str(end.date())],
        "period_days": int(len(dates)),
        "valid_ocean_cells": int(valid.sum()),
        "field_min_degC": float(np.nanmin(values)),
        "field_max_degC": float(np.nanmax(values)),
        "field_p01_degC": float(np.nanpercentile(values, 1)),
        "field_p99_degC": float(np.nanpercentile(values, 99)),
    }
    (OUT / "pre_event_mean_sst_minus_threshold_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


def calculate_event_mean_mhw_intensity(
    lat_max: float | None = None, output_name: str = "event_mean_mhw_intensity_20250618_20250901.nc"
) -> None:
    """Write event-window mean local MHW intensity for the frozen 2025 event.

    Detection is performed on May--October so that duration and gap handling
    are evaluated on the same surrounding daily context as the event analysis.
    The mapped value is accepted local MHW SST anomaly summed over the frozen
    76-day event window and divided by 76; non-MHW days contribute zero.
    """
    OUT.mkdir(exist_ok=True)
    detection_dates = pd.date_range("2025-05-01", "2025-10-31", freq="D")
    event_start = pd.Timestamp(config.EVENT_START)
    event_end = pd.Timestamp(config.EVENT_END)
    lat_max = config.REGION_LAT_MAX if lat_max is None else lat_max
    with xr.open_dataset(_required("R145_MHW_CLIMATOLOGY")) as ds:
        clim = ds.climatology.sel(
            lat=slice(config.REGION_LAT_MIN, lat_max),
            lon=slice(config.REGION_LON_MIN, config.REGION_LON_MAX),
        ).load()
    with xr.open_dataset(_required("R145_MHW_THRESHOLD")) as ds:
        threshold = ds.threshold.sel(lat=clim.lat, lon=clim.lon).load()
    with xr.open_dataset(_required("R145_OISST_ROOT") / "sst.day.mean.2025.nc") as ds:
        sst = ds.sst.sel(time=detection_dates, lat=clim.lat, lon=clim.lon).load().values
    doy = xr.DataArray(noleap_dayofyear(detection_dates), dims="time")
    clim_daily = clim.sel(doy=doy).values
    threshold_daily = threshold.sel(doy=doy).values
    mhw = detect_mhw_grid(
        sst,
        threshold_daily,
        detection_dates.values,
        climatology=clim_daily,
        min_duration=5,
        max_gap=2,
    )
    event = (detection_dates >= event_start) & (detection_dates <= event_end)
    anomaly = sst[event] - clim_daily[event]
    accepted = mhw.mhw_exceedance_day_mask[event] & np.isfinite(anomaly)
    valid = np.isfinite(sst[event]).any(axis=0)
    n_days = int(event.sum())
    field = np.where(valid, np.where(accepted, anomaly, 0).sum(axis=0) / n_days, np.nan).astype(
        "float32"
    )
    xr.Dataset(
        {
            "event_mean_mhw_intensity_degC": (("lat", "lon"), field),
            "mhw_day_count": (("lat", "lon"), accepted.sum(axis=0).astype("int16")),
            "valid_ocean_mask": (("lat", "lon"), valid.astype("int8")),
        },
        coords={"lat": clim.lat, "lon": clim.lon},
        attrs={
            "event_start": str(event_start.date()),
            "event_end": str(event_end.date()),
            "event_days": n_days,
            "definition": "sum(SST - climatology on accepted local MHW exceedance days) / event_days; non-MHW days = 0",
            "minimum_duration_days": 5,
            "maximum_gap_days": 2,
        },
    ).to_netcdf(OUT / output_name)
    print(
        json.dumps(
            {
                "event_start": str(event_start.date()),
                "event_end": str(event_end.date()),
                "event_days": n_days,
                "field_max_degC": float(np.nanmax(field)),
            },
            indent=2,
        )
    )


def calculate_fixed_margin_region_timeseries() -> None:
    """Area-weighted April--September SST series for fixed pre-event regions.

    Regions are defined once from the all-day 1 April--17 June mean daily
    SST-minus-threshold field: high-value cells are >= 0 °C and non-high-value
    cells are < 0 °C. The fixed masks are then applied to every day through
    30 September; they are not recalculated day by day.
    """
    OUT.mkdir(exist_ok=True)
    dates = pd.date_range("2025-04-01", "2025-09-30", freq="D")
    with xr.open_dataset(OUT / "pre_event_mean_sst_minus_threshold_20250401_20250617.nc") as ds:
        margin = ds.mean_sst_minus_threshold_degC.sel(
            lat=slice(config.REGION_LAT_MIN, config.REGION_LAT_MAX),
            lon=slice(config.REGION_LON_MIN, config.REGION_LON_MAX),
        ).load()
    valid = np.isfinite(margin.values)
    high = valid & (margin.values >= 0)
    nonhigh = valid & (margin.values < 0)
    weights = np.cos(np.deg2rad(margin.lat.values))[:, None] * np.ones(
        (1, margin.sizes["lon"]), dtype="float64"
    )

    def mean_for_mask(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        usable = np.isfinite(values) & mask[None, :, :]
        numerator = np.where(usable, values * weights[None, :, :], 0.0).sum(axis=(1, 2))
        denominator = np.where(usable, weights[None, :, :], 0.0).sum(axis=(1, 2))
        return np.divide(
            numerator, denominator, out=np.full(len(dates), np.nan), where=denominator > 0
        )

    with xr.open_dataset(_required("R145_MHW_CLIMATOLOGY")) as ds:
        clim = ds.climatology.sel(lat=margin.lat, lon=margin.lon).load()
    with xr.open_dataset(_required("R145_MHW_THRESHOLD")) as ds:
        threshold = ds.threshold.sel(lat=margin.lat, lon=margin.lon).load()
    with xr.open_dataset(_required("R145_OISST_ROOT") / "sst.day.mean.2025.nc") as ds:
        sst = ds.sst.sel(time=dates, lat=margin.lat, lon=margin.lon).load().values
    doy = xr.DataArray(noleap_dayofyear(dates), dims="time")
    clim_daily = clim.sel(doy=doy).values
    threshold_daily = threshold.sel(doy=doy).values
    pd.DataFrame(
        {
            "date": dates,
            "high_value_sst_degC": mean_for_mask(sst, high),
            "high_value_climatology_degC": mean_for_mask(clim_daily, high),
            "high_value_threshold_degC": mean_for_mask(threshold_daily, high),
            "non_high_value_sst_degC": mean_for_mask(sst, nonhigh),
            "non_high_value_climatology_degC": mean_for_mask(clim_daily, nonhigh),
            "non_high_value_threshold_degC": mean_for_mask(threshold_daily, nonhigh),
        }
    ).to_csv(
        OUT / "fixed_pre_event_margin_regions_sst_timeseries_20250401_20250930.csv",
        index=False,
        float_format="%.6f",
    )
    cell_area_weight = weights * valid
    summary = {
        "mask_definition_period": ["2025-04-01", "2025-06-17"],
        "timeseries_period": ["2025-04-01", "2025-09-30"],
        "high_value_definition": "mean daily SST minus daily 90th threshold >= 0 degC",
        "non_high_value_definition": "mean daily SST minus daily 90th threshold < 0 degC",
        "high_value_ocean_cells": int(high.sum()),
        "non_high_value_ocean_cells": int(nonhigh.sum()),
        "high_value_coslat_weight_fraction": float((weights * high).sum() / cell_area_weight.sum()),
        "non_high_value_coslat_weight_fraction": float(
            (weights * nonhigh).sum() / cell_area_weight.sum()
        ),
    }
    (OUT / "fixed_pre_event_margin_regions_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


def calculate_box_high_value_timeseries() -> None:
    """Area-weighted SST series for the two user-defined high-value boxes.

    High-value cells are the valid-ocean union of the configured
    ``HIGH_VALUE_BOXES``. All remaining valid ocean cells in the formal
    145--180E, 32--45N domain form the non-high-value comparison region.
    """
    OUT.mkdir(exist_ok=True)
    dates = pd.date_range("2025-04-01", "2025-09-30", freq="D")
    with xr.open_dataset(OUT / "pre_event_mean_sst_minus_threshold_20250401_20250617.nc") as ds:
        valid = np.isfinite(
            ds.mean_sst_minus_threshold_degC.sel(
                lat=slice(config.REGION_LAT_MIN, config.REGION_LAT_MAX),
                lon=slice(config.REGION_LON_MIN, config.REGION_LON_MAX),
            )
            .load()
            .values
        )
        lat = ds.lat.sel(lat=slice(config.REGION_LAT_MIN, config.REGION_LAT_MAX)).values
        lon = ds.lon.sel(lon=slice(config.REGION_LON_MIN, config.REGION_LON_MAX)).values
    lon2d, lat2d = np.meshgrid(lon, lat)
    configured_boxes = [
        (lon2d >= lon_min) & (lon2d <= lon_max) & (lat2d >= lat_min) & (lat2d <= lat_max)
        for _, lon_min, lon_max, lat_min, lat_max in config.HIGH_VALUE_BOXES
    ]
    high = valid & np.logical_or.reduce(configured_boxes)
    nonhigh = valid & ~high
    weights = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon)), dtype="float64")

    def mean_for_mask(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        usable = np.isfinite(values) & mask[None, :, :]
        numerator = np.where(usable, values * weights[None, :, :], 0.0).sum(axis=(1, 2))
        denominator = np.where(usable, weights[None, :, :], 0.0).sum(axis=(1, 2))
        return np.divide(
            numerator, denominator, out=np.full(len(dates), np.nan), where=denominator > 0
        )

    with xr.open_dataset(_required("R145_MHW_CLIMATOLOGY")) as ds:
        clim = ds.climatology.sel(lat=lat, lon=lon).load()
    with xr.open_dataset(_required("R145_MHW_THRESHOLD")) as ds:
        threshold = ds.threshold.sel(lat=lat, lon=lon).load()
    with xr.open_dataset(_required("R145_OISST_ROOT") / "sst.day.mean.2025.nc") as ds:
        sst = ds.sst.sel(time=dates, lat=lat, lon=lon).load().values
    doy = xr.DataArray(noleap_dayofyear(dates), dims="time")
    clim_daily = clim.sel(doy=doy).values
    threshold_daily = threshold.sel(doy=doy).values
    pd.DataFrame(
        {
            "date": dates,
            "box_high_value_sst_degC": mean_for_mask(sst, high),
            "box_high_value_climatology_degC": mean_for_mask(clim_daily, high),
            "box_high_value_threshold_degC": mean_for_mask(threshold_daily, high),
            "box_non_high_value_sst_degC": mean_for_mask(sst, nonhigh),
            "box_non_high_value_climatology_degC": mean_for_mask(clim_daily, nonhigh),
            "box_non_high_value_threshold_degC": mean_for_mask(threshold_daily, nonhigh),
        }
    ).to_csv(
        OUT / "box_high_value_regions_sst_timeseries_20250401_20250930.csv",
        index=False,
        float_format="%.6f",
    )
    summary = {
        "timeseries_period": ["2025-04-01", "2025-09-30"],
        "high_value_definition": "valid-ocean union of configured HIGH_VALUE_BOXES",
        "high_value_boxes": [
            {
                "id": name,
                "lon_min": lon_min,
                "lon_max": lon_max,
                "lat_min": lat_min,
                "lat_max": lat_max,
            }
            for name, lon_min, lon_max, lat_min, lat_max in config.HIGH_VALUE_BOXES
        ],
        "non_high_value_definition": "all other valid ocean cells in 145-180E, 32-45N",
        "high_value_ocean_cells": int(high.sum()),
        "non_high_value_ocean_cells": int(nonhigh.sum()),
        "high_value_coslat_weight_fraction": float(
            (weights * high).sum() / (weights * valid).sum()
        ),
    }
    (OUT / "box_high_value_regions_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--event-intensity", action="store_true")
    parser.add_argument("--event-intensity-47n", action="store_true")
    parser.add_argument("--fixed-margin-timeseries", action="store_true")
    parser.add_argument("--box-high-timeseries", action="store_true")
    args = parser.parse_args()
    if args.event_intensity:
        calculate_event_mean_mhw_intensity()
    elif args.event_intensity_47n:
        calculate_event_mean_mhw_intensity(
            47.0, "event_mean_mhw_intensity_20250618_20250901_32_47N.nc"
        )
    elif args.fixed_margin_timeseries:
        calculate_fixed_margin_region_timeseries()
    elif args.box_high_timeseries:
        calculate_box_high_value_timeseries()
    else:
        main()
