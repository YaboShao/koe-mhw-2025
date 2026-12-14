"""Create a December-2024 extension of the fixed high/non-high-box SST series."""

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
EVENT = HERE.parent
PAPER = EVENT.parent.parent
PROJECT = PAPER.parents[2]
INTERNAL = PAPER.parent
if str(INTERNAL) not in sys.path:
    sys.path.insert(0, str(INTERNAL))
from Shared.common.time_utils import noleap_dayofyear

DATA, QC = HERE / "data", HERE / "qc"
OUTPUT = DATA / "box_sst_20241201_20250930.csv"
QC_OUTPUT = QC / "calculation_qc.json"
REFERENCE = EVENT / "derived" / "box_high_value_regions_sst_timeseries_20250401_20250930.csv"
MASK_SOURCE = EVENT / "derived" / "pre_event_mean_sst_minus_threshold_20250401_20250617.nc"
BASELINE_ROOT = Path(str(__import__("analysis_paths").product_path("mhw_baseline")))
CLIMATOLOGY = BASELINE_ROOT / "rebuilt_NP_climatology1994_2023_hobday11_smooth31.nc"
THRESHOLD = BASELINE_ROOT / "rebuilt_NP_threshold1994_2023_hobday11_smooth31.nc"
OISST_ROOT = Path(str(__import__("analysis_paths").raw_path("oisst") / ""))
START, END = pd.Timestamp("2024-12-01"), pd.Timestamp("2025-09-30")


def load_config():
    spec = importlib.util.spec_from_file_location("r145_dec_sst_config", PAPER / "config.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_record(path: Path) -> dict[str, object]:
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": stat.st_size,
        "modified_utc": pd.Timestamp(stat.st_mtime, unit="s", tz="UTC").isoformat(),
    }


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    QC.mkdir(parents=True, exist_ok=True)
    config = load_config()
    dates = pd.date_range(START, END, freq="D")
    with xr.open_dataset(MASK_SOURCE) as opened:
        mask_product = (
            opened[["valid_ocean_mask"]]
            .sel(
                lat=slice(config.REGION_LAT_MIN, config.REGION_LAT_MAX),
                lon=slice(config.REGION_LON_MIN, config.REGION_LON_MAX),
            )
            .load()
        )
    lat, lon = mask_product.lat.values, mask_product.lon.values
    valid_ocean = mask_product.valid_ocean_mask.values.astype(bool)
    lon2d, lat2d = np.meshgrid(lon, lat)
    box_masks = [
        (lon2d >= lon_min) & (lon2d <= lon_max) & (lat2d >= lat_min) & (lat2d <= lat_max)
        for _, lon_min, lon_max, lat_min, lat_max in config.HIGH_VALUE_BOXES
    ]
    high = valid_ocean & np.logical_or.reduce(box_masks)
    non_high = valid_ocean & ~high
    weights = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon)), dtype="float64")

    source_files = []
    chunks = []
    for year in sorted(set(dates.year)):
        year_dates = dates[dates.year == year]
        source = OISST_ROOT / f"sst.day.mean.{year}.nc"
        if not source.is_file():
            raise FileNotFoundError(source)
        source_files.append(source_record(source))
        with xr.open_dataset(source) as opened:
            chunk = opened.sst.sel(time=year_dates, lat=lat, lon=lon).load()
        chunks.append(chunk)
    sst = xr.concat(chunks, dim="time").sel(time=dates).values

    with xr.open_dataset(CLIMATOLOGY) as opened:
        climatology_field = opened.climatology.sel(lat=lat, lon=lon).load()
    with xr.open_dataset(THRESHOLD) as opened:
        threshold_field = opened.threshold.sel(lat=lat, lon=lon).load()
    doy = xr.DataArray(noleap_dayofyear(dates), dims="time", coords={"time": dates})
    climatology = climatology_field.sel(doy=doy).values
    threshold = threshold_field.sel(doy=doy).values

    def mean_for_mask(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        usable = np.isfinite(values) & mask[None, :, :]
        numerator = np.where(usable, values * weights[None, :, :], 0.0).sum(axis=(1, 2))
        denominator = np.where(usable, weights[None, :, :], 0.0).sum(axis=(1, 2))
        return np.divide(
            numerator, denominator, out=np.full(len(dates), np.nan), where=denominator > 0
        )

    result = pd.DataFrame(
        {
            "date": dates,
            "box_high_value_sst_degC": mean_for_mask(sst, high),
            "box_high_value_climatology_degC": mean_for_mask(climatology, high),
            "box_high_value_threshold_degC": mean_for_mask(threshold, high),
            "box_non_high_value_sst_degC": mean_for_mask(sst, non_high),
            "box_non_high_value_climatology_degC": mean_for_mask(climatology, non_high),
            "box_non_high_value_threshold_degC": mean_for_mask(threshold, non_high),
        }
    )
    if len(result) != 304 or result.isna().any().any():
        raise ValueError("Expected 304 complete daily rows from 2024-12-01 through 2025-09-30")
    result.to_csv(OUTPUT, index=False, float_format="%.6f", date_format="%Y-%m-%d")

    original = pd.read_csv(REFERENCE, parse_dates=["date"])
    overlap = result.merge(original, on="date", suffixes=("_new", "_reference"))
    value_columns = [column for column in original.columns if column != "date"]
    differences = {
        column: float(np.max(np.abs(overlap[f"{column}_new"] - overlap[f"{column}_reference"])))
        for column in value_columns
    }
    maximum_difference = max(differences.values())
    if len(overlap) != 183 or maximum_difference > 1.0e-6:
        raise ValueError(
            f"April--September comparison against the existing series failed: n={len(overlap)}, max_abs_diff={maximum_difference}"
        )
    QC_OUTPUT.write_text(
        json.dumps(
            {
                "status": "PASS",
                "product": "fixed high/non-high box area-weighted SST, climatology, and 90th threshold",
                "period": {
                    "start": START.strftime("%Y-%m-%d"),
                    "end": END.strftime("%Y-%m-%d"),
                    "n_days": len(result),
                },
                "fixed_high_value_boxes": [
                    {
                        "id": name,
                        "lon_min": lon_min,
                        "lon_max": lon_max,
                        "lat_min": lat_min,
                        "lat_max": lat_max,
                    }
                    for name, lon_min, lon_max, lat_min, lat_max in config.HIGH_VALUE_BOXES
                ],
                "mask_source": source_record(MASK_SOURCE),
                "climatology_source": source_record(CLIMATOLOGY),
                "threshold_source": source_record(THRESHOLD),
                "oisst_sources": source_files,
                "weighting": "cos(latitude), restricted to the saved valid-ocean mask",
                "calendar_mapping": "Shared.common.time_utils.noleap_dayofyear",
                "existing_april_september_reference": source_record(REFERENCE),
                "overlap_days": len(overlap),
                "max_abs_difference_vs_existing_april_september_series_degC": maximum_difference,
                "max_abs_difference_by_column_degC": differences,
                "output": str(OUTPUT),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(OUTPUT)


if __name__ == "__main__":
    main()
