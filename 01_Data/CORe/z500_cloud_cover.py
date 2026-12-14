"""Calculate CORe Z500 and unchanged ERA5 TCC diagnostics from daily inputs.

The module implements the audited legacy definitions for a different study
region.  It writes only standardized calculation products; ``plot.py`` never
opens a raw input file.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr


Z500_END_YEAR = 2026
ROOT = Path(__file__).resolve().parent
CURRENT_PAPER = ROOT.parent
_config_spec = importlib.util.spec_from_file_location("r145_config", CURRENT_PAPER / "config.py")
assert _config_spec and _config_spec.loader
config = importlib.util.module_from_spec(_config_spec)
_config_spec.loader.exec_module(config)
INTERMEDIATE = ROOT / "intermediate"
QC = ROOT / "qc"
YEARS = tuple(range(1994, 2026))
BASELINE_YEARS = tuple(range(1994, 2024))
REPORT_DATES = pd.date_range("2025-06-01", "2025-09-30", freq="D")
# TCC's 31-day smoother for all JJAS dates needs these 15-day shoulders.
TCC_LOAD_START, TCC_LOAD_END = "05-17", "10-15"
LAT_RANGE, LON_RANGE = (32.0, 45.0), (145.0, 180.0)
MAP_LAT_RANGE, MAP_LON_RANGE = (20.0, 60.0), (120.0, 240.0)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    raise TypeError(type(value).__name__)


def _area_weights(lat: xr.DataArray) -> xr.DataArray:
    """Cosine-latitude weights, matching the audited regular-lat/lon method."""
    return np.cos(np.deg2rad(lat.astype("float64")))


def _region_mean(da: xr.DataArray) -> xr.DataArray:
    return da.weighted(_area_weights(da.lat)).mean(("lat", "lon"))


def _slice_coord(da: xr.DataArray, name: str, low: float, high: float) -> xr.DataArray:
    values = np.asarray(da[name].values, dtype=float)
    return da.sel({name: slice(low, high) if values[0] < values[-1] else slice(high, low)})


def _standardize(da: xr.DataArray, variable: str) -> xr.DataArray:
    names = {str(name).lower(): str(name) for name in list(da.dims) + list(da.coords)}
    try:
        time = next(names[key] for key in ("time", "valid_time") if key in names)
        lat = next(names[key] for key in ("lat", "latitude") if key in names)
        lon = next(names[key] for key in ("lon", "longitude") if key in names)
    except StopIteration as exc:
        raise ValueError(f"{variable}: cannot identify time/latitude/longitude") from exc
    extra = [dim for dim in da.dims if dim not in {time, lat, lon}]
    for dim in extra:
        if da.sizes[dim] != 1:
            raise ValueError(f"{variable}: unexpected non-singleton dimension {dim!r}")
        da = da.isel({dim: 0}, drop=True)
    return da.rename({time: "time", lat: "lat", lon: "lon"}).sortby("lat").sortby("lon")


def _required_dates(year: int, start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(f"{year}-{start}", f"{year}-{end}", freq="D")


def _check_daily(da: xr.DataArray, expected: pd.DatetimeIndex, label: str) -> xr.DataArray:
    actual = pd.DatetimeIndex(da.time.values)
    if not actual.equals(expected):
        missing = expected.difference(actual).strftime("%Y-%m-%d").tolist()
        unexpected = actual.difference(expected).strftime("%Y-%m-%d").tolist()
        raise ValueError(
            f"{label}: daily dates differ; missing={missing[:5]}, unexpected={unexpected[:5]}"
        )
    if bool(da.isnull().any()):
        raise ValueError(f"{label}: contains non-finite values")
    return da


def _tcc_path(root: Path, year: int) -> tuple[Path, bool]:
    daily = root / f"ERA5_daily_mean_total_cloud_cover_{year}_120E240E_20N60N.nc"
    hourly = root / f"ERA5_single_levels_total_cloud_cover_{year}_120E240E_20N60N.nc"
    if daily.is_file():
        return daily, True
    if hourly.is_file():
        return hourly, False
    raise FileNotFoundError(
        f"Neither daily nor hourly ERA5 TCC input exists for {year} under {root}"
    )


def _tcc_percent_scale(da: xr.DataArray, path: Path) -> tuple[float, str]:
    sample = np.asarray(da.isel(time=slice(0, min(8, da.sizes["time"]))).values, dtype=float)
    finite = sample[np.isfinite(sample)]
    if finite.size == 0:
        raise ValueError(f"{path}: no finite TCC values for unit validation")
    units = str(da.attrs.get("units", "")).lower().strip()
    vmin, vmax = float(finite.min()), float(finite.max())
    if vmin >= -0.01 and vmax <= 1.01 and "percent" not in units and "%" not in units:
        return 100.0, "0–1 fraction converted to percent"
    if vmin >= -1.0 and vmax <= 100.01 and ("percent" in units or "%" in units or vmax > 1.01):
        return 1.0, "0–100 percent retained"
    raise ValueError(f"{path}: ambiguous TCC units={units!r}, sampled range={vmin:g}..{vmax:g}")


def _read_tcc(root: Path, year: int) -> tuple[xr.DataArray, dict[str, Any]]:
    path, is_daily = _tcc_path(root, year)
    expected = _required_dates(year, TCC_LOAD_START, TCC_LOAD_END)
    with xr.open_dataset(path, engine="netcdf4") as ds:
        variable = "tcc" if "tcc" in ds else "total_cloud_cover"
        if variable not in ds:
            raise KeyError(f"TCC variable is absent from {path}")
        da = _standardize(ds[variable], "tcc")
        da = _slice_coord(_slice_coord(da, "lat", *LAT_RANGE), "lon", *LON_RANGE)
        scale, conversion = _tcc_percent_scale(da, path)
        da = da.sel(time=slice(expected[0], expected[-1])) * scale
        if not is_daily:
            time = pd.DatetimeIndex(da.time.values)
            counts = pd.Series(1, index=time.normalize()).groupby(level=0).sum()
            da = da.resample(time="1D").mean(skipna=True)
            count_values = counts.reindex(pd.DatetimeIndex(da.time.values), fill_value=0).to_numpy()
            da = da.where(xr.DataArray(count_values >= 18, coords={"time": da.time}, dims="time"))
        da = da.load()
        # The expanded window supplies the 15-day shoulders of the *baseline*
        # 31-day smoother.  The target-year diagnostic itself requires only
        # JJAS; do not reject an unused shoulder day.  Every baseline field
        # and every requested 2025 JJAS day must still be complete.
        required = _required_dates(year, "06-01", "09-30")
        _check_daily(da.sel(time=slice(required[0], required[-1])), required, str(path))
        if year in BASELINE_YEARS and bool(da.isnull().any()):
            raise ValueError(f"{path}: baseline TCC shoulder has non-finite values")
        record = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "mtime_utc": pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC").isoformat(),
            "input_frequency": "daily" if is_daily else "hourly; UTC daily mean calculated",
            "unit_conversion": conversion,
            "variable_units": str(ds[variable].attrs.get("units", "")),
        }
    return da.astype("float64"), record


def _smooth_tcc_climatology(raw: xr.DataArray) -> xr.DataArray:
    """31-day centred mean, valid for JJAS after loading 15-day shoulders."""
    values = raw.values
    if values.shape[0] < 31:
        raise ValueError("TCC climatology cannot be smoothed with fewer than 31 days")
    smoothed = np.stack(
        [values[i - 15 : i + 16].mean(axis=0) for i in range(15, values.shape[0] - 15)]
    )
    times = raw.time.values[15:-15]
    return xr.DataArray(
        smoothed,
        coords={"time": times, "lat": raw.lat, "lon": raw.lon},
        dims=("time", "lat", "lon"),
        name="tcc_climatology_percent",
    )


def _rank_desc(values: pd.Series, target_year: int, years: pd.Series) -> int:
    target = float(values.loc[years == target_year].iloc[0])
    return int(1 + np.sum(values.to_numpy(dtype=float) > target))


def _file_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _calculate_core_products(
    z500_root: Path, end_year: int, z500_global_root: Path | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate standardized CORe Z500 products using the sole canonical engine.

    The runtime source map stages core_z500.py beside this entry point. TCC
    continues to use its original 1994--2025 implementation below. No R1/R2
    reader, climatology or coverage calculation remains in this adapter.
    """
    producer_path = ROOT / "core_z500.py"
    producer_spec = importlib.util.spec_from_file_location("public_core_z500", producer_path)
    if not producer_spec or not producer_spec.loader:
        raise ImportError(producer_path)
    producer = importlib.util.module_from_spec(producer_spec)
    sys.modules[producer_spec.name] = producer
    producer_spec.loader.exec_module(producer)

    def io_path(path):
        if os.name != "nt":
            return path
        prefix = os.sep + os.sep + "?" + os.sep
        absolute = str(path.resolve())
        if not absolute.startswith(prefix):
            return (
                Path(prefix + "UNC" + os.sep + absolute[2:])
                if absolute.startswith(os.sep + os.sep)
                else Path(prefix + absolute)
            )
        return path

    output_root = io_path(ROOT / "core_z500_products")
    intermediate = io_path(INTERMEDIATE)
    intermediate.mkdir(parents=True, exist_ok=True)
    products = output_root / "intermediate"
    global_root = z500_global_root or z500_root.parent / "raw_global_z500"
    if not global_root.is_dir():
        raise FileNotFoundError(
            f"CORe map viewport requires original global HGT500 messages: {global_root}; retain the download layout or set --z500-global-root"
        )
    producer.calculate(
        raw_root=z500_root, output_root=products, end_year=end_year, raw_global_root=global_root
    )
    annual = products / f"1994_{end_year}"
    for filename in ("Z500_map_field_JJAS_2025.nc",):
        shutil.copy2(products / filename, intermediate / filename)
    for filename in (
        "Z500_interannual_event_20250618_20250901.csv",
        "Z500_area_weighted_anomaly_interannual_event_20250618_20250901.csv",
    ):
        shutil.copy2(annual / filename, intermediate / filename)
    metrics_paths = sorted(products.glob("annual_metrics_1994_*.csv"))
    if len(metrics_paths) != 1:
        raise ValueError("Expected one canonical CORe annual metrics table")
    metrics = pd.read_csv(metrics_paths[0], float_precision="round_trip")
    metrics = metrics.loc[metrics.year.between(1994, end_year)].copy()
    if metrics.year.astype(int).tolist() != list(range(1994, end_year + 1)):
        raise ValueError("Canonical CORe annual metric years are incomplete")
    jjas = metrics[["year", "jjas_mean_daily_positive_anomaly_coverage_pct"]].copy()
    jjas[f"rank_descending_1994_{end_year}"] = (
        jjas.jjas_mean_daily_positive_anomaly_coverage_pct.rank(
            method="min", ascending=False
        ).astype(int)
    )
    jjas.to_csv(
        intermediate / f"Z500_interannual_JJAS_1994_{end_year}.csv",
        index=False,
        float_format="%.17g",
    )
    daily_name = "Z500_daily_region_metrics_20250601_20250930.csv"
    shutil.copy2(products / daily_name, intermediate / daily_name)
    daily = pd.read_csv(
        intermediate / daily_name, parse_dates=["date"], float_precision="round_trip"
    )
    if not pd.DatetimeIndex(daily.date).equals(REPORT_DATES):
        raise ValueError("Canonical CORe product has incomplete 2025 JJAS dates")
    if "z500_positive_anomaly_coverage_pct" not in daily:
        raise ValueError("Canonical CORe daily coverage column is missing")
    provenance = {
        "source": "NOAA NCEP/CPC Conventional Observation Reanalysis (CORe)",
        "years": f"1994-{end_year}",
        "producer": "analysis/atmosphere/core_z500.py",
        "canonical_report": str(output_root / "qc/calculation.json"),
    }
    return daily, provenance


def calculate(
    z500_root: Path,
    tcc_root: Path,
    z500_end_year: int = Z500_END_YEAR,
    z500_global_root: Path | None = None,
) -> dict[str, Any]:
    INTERMEDIATE.mkdir(parents=True, exist_ok=True)
    QC.mkdir(parents=True, exist_ok=True)
    if config.EVENT_START is None or config.EVENT_END is None:
        raise ValueError(
            "EVENT_START and EVENT_END must be frozen in study/config.py before event-period diagnostics are calculated"
        )
    event_dates = pd.date_range(config.EVENT_START, config.EVENT_END, freq="D")
    if event_dates.empty or event_dates[0] < REPORT_DATES[0] or event_dates[-1] > REPORT_DATES[-1]:
        raise ValueError(
            f"Configured event period {config.EVENT_START} to {config.EVENT_END} is outside the available JJAS window"
        )
    event_indices = np.flatnonzero(
        (REPORT_DATES >= event_dates[0]) & (REPORT_DATES <= event_dates[-1])
    )
    z500_daily, z500_provenance = _calculate_core_products(
        z500_root, z500_end_year, z500_global_root
    )

    tcc_daily_fields, tcc_provenance, tcc_regional = {}, {}, {}
    for year in YEARS:
        tcc_daily_fields[year], tcc_provenance[str(year)] = _read_tcc(tcc_root, year)
        tcc_regional[year] = _region_mean(tcc_daily_fields[year])
    tcc_baseline = xr.concat(
        [
            tcc_daily_fields[year].assign_coords(
                time=np.arange(tcc_daily_fields[year].sizes["time"])
            )
            for year in BASELINE_YEARS
        ],
        dim="year",
    ).mean("year")
    tcc_climatology = _smooth_tcc_climatology(tcc_baseline)
    tcc_daily_rows, tcc_annual_rows, tcc_event_annual_rows = [], [], []
    tcc_2025_event_raw = tcc_2025_event_climatology = tcc_2025_event_anomaly = None
    for year in YEARS:
        current = tcc_daily_fields[year].sel(time=slice(f"{year}-06-01", f"{year}-09-30"))
        clim = tcc_climatology.assign_coords(time=current.time.values)
        anomaly = current - clim
        mean_raw, mean_clim, mean_anom = (
            _region_mean(current),
            _region_mean(clim),
            _region_mean(anomaly),
        )
        tcc_annual_rows.append(
            {
                "year": year,
                "jjas_mean_tcc_anomaly_percentage_points": float(mean_anom.mean()),
                "jjas_mean_tcc_percent": float(mean_raw.mean()),
            }
        )
        event_dates_year = pd.date_range(
            f"{year}-{event_dates[0]:%m-%d}", f"{year}-{event_dates[-1]:%m-%d}", freq="D"
        )
        event_raw, event_clim, event_anom = (
            value.sel(time=event_dates_year) for value in (mean_raw, mean_clim, mean_anom)
        )
        tcc_event_annual_rows.append(
            {
                "year": year,
                "event_mean_tcc_anomaly_percentage_points": float(event_anom.mean()),
                "event_mean_tcc_percent": float(event_raw.mean()),
            }
        )
        if year == 2025:
            tcc_2025_event_raw = current.sel(time=event_dates).mean("time")
            tcc_2025_event_climatology = clim.sel(time=event_dates).mean("time")
            tcc_2025_event_anomaly = anomaly.sel(time=event_dates).mean("time")
            for date, raw, baseline, value in zip(
                pd.DatetimeIndex(current.time.values),
                mean_raw.values,
                mean_clim.values,
                mean_anom.values,
            ):
                tcc_daily_rows.append(
                    {
                        "date": date,
                        "tcc_raw_percent": float(raw),
                        "tcc_climatology_percent": float(baseline),
                        "tcc_anomaly_percentage_points": float(value),
                    }
                )
    tcc_daily = pd.DataFrame(tcc_daily_rows)
    tcc_daily["tcc_anomaly_11day_mean_percentage_points"] = (
        tcc_daily["tcc_anomaly_percentage_points"].rolling(11, center=True, min_periods=1).mean()
    )
    tcc_daily.to_csv(
        INTERMEDIATE / "TCC_daily_region_metrics_20250601_20250930.csv",
        index=False,
        float_format="%.15g",
    )
    tcc_annual = pd.DataFrame(tcc_annual_rows)
    tcc_annual["rank_descending_1994_2025"] = (
        tcc_annual["jjas_mean_tcc_anomaly_percentage_points"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    tcc_annual.to_csv(
        INTERMEDIATE / "TCC_interannual_JJAS_1994_2025.csv", index=False, float_format="%.15g"
    )
    tcc_event_annual = pd.DataFrame(tcc_event_annual_rows)
    tcc_event_annual["rank_descending_1994_2025"] = (
        tcc_event_annual["event_mean_tcc_anomaly_percentage_points"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    tcc_event_annual.to_csv(
        INTERMEDIATE / "TCC_interannual_event_20250618_20250901.csv",
        index=False,
        float_format="%.15g",
    )
    assert (
        tcc_2025_event_raw is not None
        and tcc_2025_event_climatology is not None
        and tcc_2025_event_anomaly is not None
    )
    tcc_map_ds = xr.Dataset(
        {
            "tcc_2025_event_mean_percent": tcc_2025_event_raw,
            "tcc_1994_2023_same_calendar_day_climatology_event_mean_percent": tcc_2025_event_climatology,
            "tcc_anomaly_event_mean_percentage_points": tcc_2025_event_anomaly,
        },
        attrs={
            "event_period": f"{event_dates[0]:%Y-%m-%d} to {event_dates[-1]:%Y-%m-%d}",
            "baseline": "1994-2023 same-calendar-day climatology, 31-day centred cyclic smoothing",
            "domain": "145-180E, 32-45N",
        },
    )
    tcc_map_ds["tcc_2025_event_mean_percent"].attrs["units"] = "percent"
    tcc_map_ds["tcc_1994_2023_same_calendar_day_climatology_event_mean_percent"].attrs[
        "units"
    ] = "percent"
    tcc_map_ds["tcc_anomaly_event_mean_percentage_points"].attrs["units"] = "percentage points"
    tcc_map_ds.to_netcdf(INTERMEDIATE / "TCC_map_field_event_2025.nc")
    combined = z500_daily.merge(tcc_daily, on="date", validate="one_to_one")
    combined.to_csv(
        INTERMEDIATE / "Z500_TCC_daily_combined_20250601_20250930.csv",
        index=False,
        float_format="%.15g",
    )

    metadata = {
        "status": "calculated",
        "region": "145-180E, 32-45N",
        "display_extent": "120-240E, 20-60N",
        "years": "1994-2025",
        "z500_years": f"1994-{z500_end_year}",
        "tcc_years": "1994-2025",
        "baseline": "1994-2023",
        "daily_window": "2025-06-01 to 2025-09-30",
        "z500_definition": "daily Z500 minus fixed 1994-2023 same-calendar-day gridpoint climatology; no smoothing",
        "z500_coverage_definition": "100 × cos(latitude)-weighted valid regional area with daily Z500 anomaly > 0 m / valid regional area",
        "tcc_definition": "regional TCC percent minus 31-day cyclic-smoothed 1994-2023 same-calendar-day gridpoint climatology; TCC reported in percentage points",
        "tcc_input_processing": "Hourly inputs are UTC-day averaged with at least 18 samples/day; daily inputs are used directly.",
        "interannual_definition": "JJAS and event-window annual products are arithmetic means of their daily values; event window is 18 June to 1 September in every year",
        "map_contours": "5880 m: solid black = 2025 event mean absolute CORe Z500; dashed grey = 1994-2023 same-calendar-day climatology event mean absolute CORe Z500",
        "z500_provenance": z500_provenance,
        "tcc_provenance": tcc_provenance,
        "outputs": [
            _file_record(path) for path in sorted(INTERMEDIATE.iterdir()) if path.is_file()
        ],
    }
    (INTERMEDIATE / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8"
    )
    run_manifest = (
        "# Run manifest\n\n"
        + "\n".join(
            [
                "- Calculation command: `python calc.py --z500-root <path> --tcc-root <path>`",
                "- Inputs were opened read-only; outputs are limited to this module.",
                "- Z500 input data attribute is retained in `intermediate/metadata.json` for each year.",
                "- TCC 2025 is an hourly source converted to UTC daily means; historical daily-mean sources are used directly.",
            ]
        )
        + "\n"
    )
    (QC / "RUN_MANIFEST.md").write_text(run_manifest, encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--z500-root",
        default=None,
        help="Directory containing CORe_Z500_daily_<year>_AprSep_120E240E_20N60N.nc",
    )
    parser.add_argument(
        "--tcc-root",
        default=None,
        help="Directory containing ERA5 total-cloud-cover annual NetCDF files",
    )
    parser.add_argument("--z500-end-year", type=int, choices=(2025, 2026), default=Z500_END_YEAR)
    parser.add_argument(
        "--z500-global-root",
        type=Path,
        default=None,
        help="Original global HGT500 GRIB2 directory; default sibling raw_global_z500",
    )
    args = parser.parse_args()
    z500_root = (
        args.z500_root or os.environ.get("R145_180E_32_45N_Z500_ROOT") or config.NCEP_Z500_ROOT
    )
    tcc_root = args.tcc_root or os.environ.get("R145_180E_32_45N_TCC_ROOT") or config.ERA5_TCC_ROOT
    print(
        json.dumps(
            calculate(Path(z500_root), Path(tcc_root), args.z500_end_year, args.z500_global_root),
            ensure_ascii=False,
            indent=2,
            default=_json_default,
        )
    )


if __name__ == "__main__":
    main()
