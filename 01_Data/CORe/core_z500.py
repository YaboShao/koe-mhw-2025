"""Recalculate the paper's Z500 diagnostics from verified NOAA CORe daily fields.

Preserve the formal unsmoothed 1994--2023 calendar-day climatology, inclusive
study-region grid-centre selection and cosine-latitude weighting. Coverage is
calculated for each daily anomaly (>0 strictly) before its 76-day mean. The
positive area of the event-mean map is retained as a separate diagnostic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parent
INPUT_ROOT = ROOT.parent / "CORe_Z500"
DATA = ROOT / "intermediate"
QC = ROOT / "qc"
YEARS = tuple(range(1994, 2027))
BASELINE_YEARS = tuple(range(1994, 2024))
REFERENCE_DATES = pd.date_range("2025-04-01", "2025-09-30")
EVENT_INDICES = np.flatnonzero(REFERENCE_DATES.isin(pd.date_range("2025-06-18", "2025-09-01")))
JJAS_INDICES = np.flatnonzero(REFERENCE_DATES >= "2025-06-01")
LAT_RANGE = (32.0, 45.0)
LON_RANGE = (145.0, 180.0)
METHOD_ORIGIN = (
    "validated atmosphere calc.py::_area_weights/_region_mean/_coverage_pct/_slice_coord"
)
METHOD_ORIGIN_SHA256 = "aadfefc96f5c71c934de8cdec1af8442658bffaf9946fd525656e1f27574f7e4"
COVERAGE = "event_mean_daily_positive_anomaly_coverage_pct"
ANOMALY = "event_mean_area_weighted_z500_anomaly_m"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_path(path: str | Path) -> Path:
    """Use Windows extended paths for HDF5 outputs in deep project folders."""
    resolved = Path(path).resolve()
    value = str(resolved)
    if os.name == "nt" and not value.startswith("\\\\?\\"):
        value = "\\\\?\\UNC\\" + value[2:] if value.startswith("\\\\") else "\\\\?\\" + value
        return Path(value)
    return resolved


def _area_weights(lat: xr.DataArray) -> xr.DataArray:
    """Cosine-latitude weights, matching the audited regular-lat/lon method."""
    return np.cos(np.deg2rad(lat.astype("float64")))


def _region_mean(da: xr.DataArray) -> xr.DataArray:
    return da.weighted(_area_weights(da.lat)).mean(("lat", "lon"))


def _coverage_pct(anomaly: xr.DataArray) -> xr.DataArray:
    """Daily percent of valid regional area with Z500 anomaly strictly above 0 m."""
    weights = _area_weights(anomaly.lat).broadcast_like(anomaly.isel(time=0))
    valid = anomaly.notnull()
    numerator = weights.where(valid & (anomaly > 0.0), 0.0).sum(("lat", "lon"))
    denominator = weights.where(valid, 0.0).sum(("lat", "lon"))
    result = 100.0 * numerator / denominator
    if bool(result.isnull().any()):
        raise ValueError("Z500 coverage has an all-missing regional day")
    return result


def _slice_coord(da: xr.DataArray, name: str, low: float, high: float) -> xr.DataArray:
    values = np.asarray(da[name].values, dtype=float)
    return da.sel({name: slice(low, high) if values[0] < values[-1] else slice(high, low)})


def read_year(year: int, manifests: dict[int, dict], input_root: Path = INPUT_ROOT) -> xr.DataArray:
    record = manifests[year]
    path = input_root / record["path"]
    if sha256(path) != record["sha256"]:
        raise ValueError(f"Verified input checksum differs: {path}")
    with xr.open_dataset(path) as source:
        if source.attrs.get("source") != "NOAA NCEP/CPC Conventional Observation Reanalysis (CORe)":
            raise ValueError(f"Unexpected source: {path}")
        if (
            source.z500.attrs.get("units") != "m"
            or source.z500.attrs.get("original_units") != "gpm"
        ):
            raise ValueError(f"Unexpected units: {path}")
        field = source.z500.load()
    dates = pd.date_range(f"{year}-04-01", f"{year}-09-30")
    np.testing.assert_array_equal(field.time.values, dates.values)
    if not np.isfinite(field.values).all():
        raise ValueError(f"Nonfinite annual input: {path}")
    if field.dims != ("time", "lat", "lon") or field.shape != (183, 57, 171):
        raise ValueError(f"Unexpected annual dimensions: {path}")
    return field.astype("float64")


def region(field: xr.DataArray) -> xr.DataArray:
    return _slice_coord(_slice_coord(field, "lat", *LAT_RANGE), "lon", *LON_RANGE)


def cell_band_weights(lat: xr.DataArray) -> xr.DataArray:
    """Full spherical cell-band sensitivity, without changing selected centres.

    Reconstruct the 256 global Gaussian latitude centres, verify their alignment,
    put cell edges at neighbouring-centre midpoints and poles, and use sine-edge
    differences. Longitude widths are uniform and cancel in normalized means.
    These weights are a sensitivity calculation, not the primary paper method.
    """
    gaussian_lat = np.rad2deg(np.arcsin(np.polynomial.legendre.leggauss(256)[0]))
    edges = np.r_[-90.0, (gaussian_lat[:-1] + gaussian_lat[1:]) / 2.0, 90.0]
    areas = np.diff(np.sin(np.deg2rad(edges)))
    positions = np.array([np.argmin(np.abs(gaussian_lat - value)) for value in lat.values])
    np.testing.assert_allclose(gaussian_lat[positions], lat.values, rtol=0, atol=1e-10)
    return xr.DataArray(areas[positions], dims="lat", coords={"lat": lat})


def coverage_with_weights(anomaly: xr.DataArray, weights: xr.DataArray) -> xr.DataArray:
    broadcast = weights.broadcast_like(anomaly.isel(time=0))
    valid = anomaly.notnull()
    return (
        100.0
        * broadcast.where(valid & (anomaly > 0), 0).sum(("lat", "lon"))
        / broadcast.where(valid, 0).sum(("lat", "lon"))
    )


def rank(values: pd.Series) -> pd.Series:
    return values.rank(method="min", ascending=False).astype(int)


def compute_map_halo(raw_global_root: Path, qc_root: Path) -> tuple[xr.Dataset, xr.DataArray, dict]:
    """Build real native-grid map fields with one neighbour outside the viewport.

    Retained source GRIB2 messages supply the halo. The entire June--September
    climatology uses the same year-order arithmetic as the regional annual
    calculation, allowing the overlap to be checked exactly.
    """
    import eccodes as ec

    dates = pd.date_range("2025-06-01", "2025-09-30")
    event_indices = np.flatnonzero(dates.isin(pd.date_range("2025-06-18", "2025-09-01")))
    grid = None
    source_rows = []

    def decode(date):
        nonlocal grid
        path = raw_global_root / f"{date:%Y/%m}/CORe_Z500_{date:%Y%m%d}.grib2"
        receipt = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        digest = sha256(path)
        if (
            digest != receipt["sha256"]
            or receipt["date"] != f"{date:%Y-%m-%d}"
            or receipt["provider_field"] != "HGT"
            or receipt["level"] != "500 mb"
        ):
            raise ValueError(f"Global halo source receipt failed: {path}")
        with path.open("rb") as stream:
            handle = ec.codes_grib_new_from_file(stream)
            if handle is None:
                raise ValueError(f"Missing GRIB field: {path}")
            try:
                signature = tuple(
                    ec.codes_get(handle, key)
                    for key in (
                        "gridType",
                        "Ni",
                        "Nj",
                        "latitudeOfFirstGridPointInDegrees",
                        "latitudeOfLastGridPointInDegrees",
                        "longitudeOfFirstGridPointInDegrees",
                        "longitudeOfLastGridPointInDegrees",
                    )
                )
                if signature[:3] != ("regular_gg", 512, 256):
                    raise ValueError(f"Unexpected halo grid: {path}")
                identity = tuple(
                    ec.codes_get(handle, key)
                    for key in (
                        "centre",
                        "shortName",
                        "typeOfLevel",
                        "level",
                        "units",
                        "dataDate",
                        "numberOfMissing",
                    )
                )
                if identity != (
                    "kwbc",
                    "gh",
                    "isobaricInhPa",
                    500,
                    "gpm",
                    int(f"{date:%Y%m%d}"),
                    0,
                ):
                    raise ValueError(f"Unexpected global Z500 identity: {path}")
                if grid is None:
                    latitude = ec.codes_get_array(handle, "latitudes").reshape(256, 512)[:, 0]
                    longitude = ec.codes_get_array(handle, "longitudes").reshape(256, 512)[0]
                    lat_order, lon_order = np.argsort(latitude), np.argsort(longitude)
                    sorted_lat, sorted_lon = latitude[lat_order], longitude[lon_order]
                    lat_inner = np.flatnonzero((sorted_lat >= 20) & (sorted_lat <= 60))
                    lon_inner = np.flatnonzero((sorted_lon >= 120) & (sorted_lon <= 240))
                    lat_pos = np.arange(lat_inner[0] - 1, lat_inner[-1] + 2)
                    lon_pos = np.arange(lon_inner[0] - 1, lon_inner[-1] + 2)
                    grid = (
                        signature,
                        lat_order[lat_pos],
                        lon_order[lon_pos],
                        sorted_lat[lat_pos],
                        sorted_lon[lon_pos],
                    )
                if signature != grid[0]:
                    raise ValueError(f"Global grid changed: {path}")
                field = ec.codes_get_values(handle).reshape(256, 512)[np.ix_(grid[1], grid[2])]
                if not np.isfinite(field).all():
                    raise ValueError(f"Missing source halo values: {path}")
            finally:
                ec.codes_release(handle)
        source_rows.append(
            {
                "year": date.year,
                "date": f"{date:%Y-%m-%d}",
                "path": str(path),
                "sha256": digest,
                "source_url": receipt["source_url"],
            }
        )
        return field

    baseline_sum = None
    for year in BASELINE_YEARS:
        for day, reference in enumerate(dates):
            field = decode(reference.replace(year=year))
            if baseline_sum is None:
                baseline_sum = np.zeros((len(dates), *field.shape), dtype="float64")
            baseline_sum[day] += field
    baseline_values = baseline_sum / len(BASELINE_YEARS)
    target_values = np.stack([decode(date) for date in dates])
    target = xr.DataArray(
        target_values,
        dims=("time", "lat", "lon"),
        coords={"time": dates, "lat": grid[3], "lon": grid[4]},
    )
    baseline = xr.DataArray(
        baseline_values, dims=target.dims, coords=target.coords, name="z500_climatology_m"
    )
    anomaly = target - baseline
    dataset = xr.Dataset(
        {
            "z500_2025_jjas_mean_m": target.mean("time"),
            "z500_1994_2023_same_calendar_day_climatology_jjas_mean_m": baseline.mean("time"),
            "z500_anomaly_jjas_mean_m": anomaly.mean("time"),
            "z500_2025_event_mean_m": target.isel(time=event_indices).mean("time"),
            "z500_1994_2023_same_calendar_day_climatology_event_mean_m": baseline.isel(
                time=event_indices
            ).mean("time"),
            "z500_anomaly_event_mean_m": anomaly.isel(time=event_indices).mean("time"),
        },
        attrs={
            "source": "NOAA NCEP/CPC CORe daily ensemble mean",
            "baseline": "1994-2023 same-calendar-day climatology; no smoothing",
            "period": "2025-06-01 to 2025-09-30",
            "event_period": "2025-06-18 to 2025-09-01",
            "domain_requested": "120-240E,20-60N",
            "native_grid": "global512x256Gaussian; native map with one grid-neighbour halo",
            "map_halo": "real retained global GRIB2 data beyond viewport; no extrapolation or fabricated coordinates",
            "native_lon_min": float(grid[4].min()),
            "native_lon_max": float(grid[4].max()),
            "native_lat_min": float(grid[3].min()),
            "native_lat_max": float(grid[3].max()),
            "spatial_interpolation": "none in calculation; plotting may interpolate display only",
            "regional_weighting": "cos(latitude) on inclusive study-region grid centres, retained from formal method",
        },
    )
    for variable in dataset.data_vars:
        dataset[variable].attrs["units"] = "m"
    baseline.attrs.update(units="m", baseline="1994-2023", smoothing="none")
    manifest_path = qc_root / "map_halo_input_manifest.json"
    manifest = {
        "status": "PASS",
        "raw_file_count": len(source_rows),
        "baseline_years": list(BASELINE_YEARS),
        "target_year": 2025,
        "calendar_window": "06-01 to09-30",
        "files": source_rows,
    }
    for row in source_rows:
        if sha256(Path(row["path"])) != row["sha256"]:
            raise ValueError(f"Global source changed during calculation: {row['path']}")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    summary = {
        "manifest": "qc/map_halo_input_manifest.json",
        "manifest_sha256": sha256(manifest_path),
        "global_raw_files": len(source_rows),
        "raw_inputs_unchanged": True,
        "map_shape": [dataset.sizes["lat"], dataset.sizes["lon"]],
        "native_bounds": [
            float(grid[4].min()),
            float(grid[4].max()),
            float(grid[3].min()),
            float(grid[3].max()),
        ],
    }
    return dataset, baseline, summary


def calculate(
    raw_root: str | Path,
    output_root: str | Path,
    end_year: int = 2026,
    *,
    qc_root: str | Path | None = None,
    raw_global_root: str | Path | None = None,
) -> dict:
    """Calculate standardized products from annual CORe inputs and global halo.

    ``raw_root`` is the directory of 183-day annual regional NetCDFs;
    ``output_root`` is the standardized intermediate directory itself. The
    optional archive verifier is detected at ``raw_root.parent/qc/verification.json``.
    The global HGT500 GRIB archive is needed to retain true data just outside
    the map viewport. No coordinate fabrication or map extrapolation is used.
    """
    if end_year not in (2025, 2026):
        raise ValueError("This paper contract requires end_year2025 or2026")
    raw_root = normalized_path(raw_root)
    INPUT_ROOT = raw_root.parent
    DATA = normalized_path(output_root)
    QC = normalized_path(qc_root) if qc_root is not None else DATA.parent / "qc"
    YEARS = tuple(range(1994, end_year + 1))
    DATA.mkdir(parents=True, exist_ok=True)
    QC.mkdir(parents=True, exist_ok=True)
    verification_path = INPUT_ROOT / "qc/verification.json"
    if verification_path.is_file():
        verification = json.loads(verification_path.read_text(encoding="utf-8"))
        if not (
            verification["status"] == "PASS"
            and verification["verified_date_count"] == 6039
            and verification["verified_annual_count"] == 33
        ):
            raise ValueError(
                "The complete CORe input archive must pass its independent verifier first"
            )
        manifests = {item["year"]: item for item in verification["annual_products"]}
    else:
        manifests = {
            year: {
                "path": str(
                    (raw_root / f"CORe_Z500_daily_{year}_AprSep_120E240E_20N60N.nc").relative_to(
                        INPUT_ROOT
                    )
                ),
                "sha256": sha256(raw_root / f"CORe_Z500_daily_{year}_AprSep_120E240E_20N60N.nc"),
            }
            for year in YEARS
        }
    source_hashes = {year: manifests[year]["sha256"] for year in YEARS}
    total = None
    first = None
    for year in BASELINE_YEARS:
        field = read_year(year, manifests, INPUT_ROOT)
        if first is None:
            first = field
            total = np.zeros_like(field.values, dtype="float64")
        np.testing.assert_array_equal(field.lat.values, first.lat.values)
        np.testing.assert_array_equal(field.lon.values, first.lon.values)
        total += field.values
    climatology = xr.DataArray(
        total / len(BASELINE_YEARS),
        dims=("time", "lat", "lon"),
        coords={"time": REFERENCE_DATES, "lat": first.lat, "lon": first.lon},
        name="z500_climatology_m",
    )
    climatology.attrs.update(
        units="m",
        baseline="1994-2023",
        smoothing="none",
        time_coordinate="2025 dates identify calendar month/day only; target year is not part of baseline",
    )
    climatology.to_dataset().to_netcdf(DATA / "Z500_daily_climatology_1994_2023_AprSep.nc")
    annual_rows, daily_rows, sensitivity_rows = [], [], []
    map_product = None
    for year in YEARS:
        field = read_year(year, manifests, INPUT_ROOT)
        anomaly = field.assign_coords(time=REFERENCE_DATES) - climatology
        anomaly = anomaly.assign_coords(time=field.time)
        local = region(anomaly)
        daily_coverage = _coverage_pct(local)
        daily_anomaly = _region_mean(local)
        daily_raw = _region_mean(region(field))
        sensitivity_weights = cell_band_weights(local.lat)
        sensitivity_coverage = coverage_with_weights(local, sensitivity_weights)
        sensitivity_anomaly = local.weighted(sensitivity_weights).mean(("lat", "lon"))
        event = local.isel(time=EVENT_INDICES)
        event_map = event.mean("time")
        map_coverage = float(_coverage_pct(event_map.expand_dims(time=[0])).isel(time=0))
        row = {
            "year": year,
            COVERAGE: float(daily_coverage.isel(time=EVENT_INDICES).mean()),
            ANOMALY: float(daily_anomaly.isel(time=EVENT_INDICES).mean()),
            "event_mean_z500_m": float(daily_raw.isel(time=EVENT_INDICES).mean()),
            "event_mean_map_positive_anomaly_coverage_pct": map_coverage,
            "jjas_mean_daily_positive_anomaly_coverage_pct": float(
                daily_coverage.isel(time=JJAS_INDICES).mean()
            ),
            "jjas_mean_area_weighted_z500_anomaly_m": float(
                daily_anomaly.isel(time=JJAS_INDICES).mean()
            ),
            "event_days": len(EVENT_INDICES),
        }
        annual_rows.append(row)
        sensitivity_rows.append(
            {
                "year": year,
                "cos_lat_coverage_pct": row[COVERAGE],
                "cell_band_coverage_pct": float(
                    sensitivity_coverage.isel(time=EVENT_INDICES).mean()
                ),
                "cos_lat_anomaly_m": row[ANOMALY],
                "cell_band_anomaly_m": float(sensitivity_anomaly.isel(time=EVENT_INDICES).mean()),
            }
        )
        daily_rows.extend(
            {
                "year": year,
                "date": str(date.date()),
                "z500_positive_anomaly_coverage_pct": float(coverage),
                "z500_area_weighted_anomaly_m": float(anom),
                "z500_area_weighted_absolute_m": float(raw),
            }
            for date, coverage, anom, raw in zip(
                pd.DatetimeIndex(field.time.values),
                daily_coverage.values,
                daily_anomaly.values,
                daily_raw.values,
            )
        )
        if year == 2025:
            map_product = xr.Dataset(
                {
                    "z500_2025_jjas_mean_m": field.isel(time=JJAS_INDICES).mean("time"),
                    "z500_1994_2023_same_calendar_day_climatology_jjas_mean_m": climatology.isel(
                        time=JJAS_INDICES
                    ).mean("time"),
                    "z500_anomaly_jjas_mean_m": anomaly.isel(time=JJAS_INDICES).mean("time"),
                    "z500_2025_event_mean_m": field.isel(time=EVENT_INDICES).mean("time"),
                    "z500_1994_2023_same_calendar_day_climatology_event_mean_m": climatology.isel(
                        time=EVENT_INDICES
                    ).mean("time"),
                    "z500_anomaly_event_mean_m": anomaly.isel(time=EVENT_INDICES).mean("time"),
                },
                attrs={
                    "source": "NOAA NCEP/CPC CORe daily ensemble mean",
                    "baseline": "1994-2023 same-calendar-day climatology; no smoothing",
                    "period": "2025-06-01 to 2025-09-30",
                    "event_period": "2025-06-18 to 2025-09-01",
                    "domain_requested": "120-240E,20-60N",
                    "native_grid": "global512x256Gaussian; regional57x171centres",
                    "grid_longitude_step_degrees": float(field.lon.diff("lon").min()),
                    "native_lon_min": float(field.lon.min()),
                    "native_lon_max": float(field.lon.max()),
                    "native_lat_min": float(field.lat.min()),
                    "native_lat_max": float(field.lat.max()),
                    "spatial_interpolation": "none in calculation; plotting may interpolate display only",
                    "regional_weighting": "cos(latitude) on inclusive study-region grid centres, retained from formal method",
                },
            )
            for variable in map_product.data_vars:
                map_product[variable].attrs.update(units="m")
    annual = pd.DataFrame(annual_rows)
    for period_end in (year for year in (2025, 2026) if year <= end_year):
        mask = annual.year.le(period_end)
        annual.loc[mask, f"coverage_rank_descending_1994_{period_end}"] = rank(
            annual.loc[mask, COVERAGE]
        )
        annual.loc[mask, f"anomaly_rank_descending_1994_{period_end}"] = rank(
            annual.loc[mask, ANOMALY]
        )
        out = DATA / f"1994_{period_end}"
        out.mkdir(exist_ok=True)
        for column, filename, prefix in (
            (COVERAGE, "Z500_interannual_event_20250618_20250901.csv", "coverage"),
            (
                ANOMALY,
                "Z500_area_weighted_anomaly_interannual_event_20250618_20250901.csv",
                "anomaly",
            ),
        ):
            saved = annual.loc[mask, ["year", column]].copy()
            saved[f"rank_descending_1994_{period_end}"] = annual.loc[
                mask, f"{prefix}_rank_descending_1994_{period_end}"
            ].astype(int)
            saved.to_csv(out / filename, index=False, float_format="%.17g")
    annual.to_csv(DATA / f"annual_metrics_1994_{end_year}.csv", index=False, float_format="%.17g")
    daily = pd.DataFrame(daily_rows)
    daily.to_csv(
        DATA / f"Z500_daily_region_metrics_1994_{end_year}_AprSep.csv",
        index=False,
        float_format="%.17g",
    )
    daily.loc[daily.year.eq(2025)].drop(columns="year").to_csv(
        DATA / "Z500_daily_region_metrics_20250401_20250930.csv", index=False, float_format="%.17g"
    )
    compatible_daily = (
        daily.loc[daily.year.eq(2025) & daily.date.ge("2025-06-01")].drop(columns="year").copy()
    )
    compatible_daily["z500_positive_anomaly_coverage_11day_pct"] = (
        compatible_daily.z500_positive_anomaly_coverage_pct.rolling(
            11, center=True, min_periods=1
        ).mean()
    )
    compatible_daily.to_csv(
        DATA / "Z500_daily_region_metrics_20250601_20250930.csv", index=False, float_format="%.17g"
    )
    cropped_map_product = map_product
    global_root = (
        normalized_path(raw_global_root)
        if raw_global_root is not None
        else INPUT_ROOT / "raw_global_z500"
    )
    if not global_root.is_dir():
        raise FileNotFoundError(
            f"Retained global CORe Z500 GRIB archive is required for true map halo: {global_root}"
        )
    map_product, halo_climatology, halo_report = compute_map_halo(global_root, QC)
    # The genuine halo must reproduce every original cropped source field.
    for variable in cropped_map_product.data_vars:
        np.testing.assert_array_equal(
            map_product[variable]
            .sel(lat=cropped_map_product.lat, lon=cropped_map_product.lon)
            .values,
            cropped_map_product[variable].values,
        )
    np.testing.assert_array_equal(
        halo_climatology.sel(lat=climatology.lat, lon=climatology.lon).values,
        climatology.isel(time=JJAS_INDICES).values,
    )
    map_product.to_netcdf(DATA / "Z500_map_field_JJAS_2025.nc")
    halo_climatology.to_dataset().to_netcdf(
        DATA / "Z500_daily_climatology_1994_2023_JJAS_map_halo.nc"
    )
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity["coverage_cell_minus_cos_pp"] = (
        sensitivity.cell_band_coverage_pct - sensitivity.cos_lat_coverage_pct
    )
    sensitivity["anomaly_cell_minus_cos_m"] = (
        sensitivity.cell_band_anomaly_m - sensitivity.cos_lat_anomaly_m
    )
    sensitivity.to_csv(DATA / "area_weight_sensitivity.csv", index=False, float_format="%.17g")
    target = annual.loc[annual.year.eq(2025)].iloc[0]
    next_year = annual.loc[annual.year.eq(2026)].iloc[0] if end_year == 2026 else None
    study = region(climatology)
    report = {
        "status": "PASS",
        "source": "NOAA NCEP/CPC Conventional Observation Reanalysis (CORe)",
        "source_archive": "https://storage.googleapis.com/noaa-nws-ncep-core/",
        "input_verification_sha256": (
            sha256(verification_path) if verification_path.is_file() else None
        ),
        "method_origin": METHOD_ORIGIN,
        "method_origin_sha256": METHOD_ORIGIN_SHA256,
        "event_calendar_window": ["06-18", "09-01"],
        "event_days": 76,
        "baseline": "1994-2023",
        "smoothing": "none",
        "region_bounds": [145, 180, 32, 45],
        "region_grid_shape": [study.sizes["lat"], study.sizes["lon"]],
        "region_selected_centre_bounds": [
            float(study.lon.min()),
            float(study.lon.max()),
            float(study.lat.min()),
            float(study.lat.max()),
        ],
        "primary_weighting": "cos(latitude); inclusive grid-centre selection; all valid regional cells; unchanged formal method",
        "positive_coverage_definition": "daily fraction of cos(latitude)-weighted valid area with daily anomaly strictly>0, then76daymean",
        "map_positive_coverage_definition": "fraction of region with event-mean anomaly strictly>0; distinct from mean daily coverage",
        "grid": {
            "global": [256, 512],
            "regional": [57, 171],
            "native_bounds": [
                float(climatology.lon.min()),
                float(climatology.lon.max()),
                float(climatology.lat.min()),
                float(climatology.lat.max()),
            ],
            "lon_spacing_deg": float(climatology.lon.diff("lon").min()),
            "lat_spacing_deg_min": float(climatology.lat.diff("lat").min()),
            "lat_spacing_deg_max": float(climatology.lat.diff("lat").max()),
        },
        "map_halo": halo_report,
        "metrics_2025": {key: float(value) for key, value in target.items()},
        "metrics_2026": (
            {key: None if pd.isna(value) else float(value) for key, value in next_year.items()}
            if next_year is not None
            else None
        ),
        "baseline_annual_mean_daily_coverage_pct": float(
            annual.loc[annual.year.between(1994, 2023), COVERAGE].mean()
        ),
        "baseline_event_mean_absolute_z500_m": float(
            _region_mean(study.isel(time=EVENT_INDICES)).mean()
        ),
        "sensitivity": {
            "method": "full spherical cell bands from native Gaussian latitude-centre midpoints, same centre support, no study-bound clipping",
            "coverage_max_abs_change_pp": float(sensitivity.coverage_cell_minus_cos_pp.abs().max()),
            "anomaly_max_abs_change_m": float(sensitivity.anomaly_cell_minus_cos_m.abs().max()),
            "coverage_2025_change_pp": float(
                sensitivity.loc[sensitivity.year.eq(2025), "coverage_cell_minus_cos_pp"].iloc[0]
            ),
            "anomaly_2025_change_m": float(
                sensitivity.loc[sensitivity.year.eq(2025), "anomaly_cell_minus_cos_m"].iloc[0]
            ),
        },
        "input_files": [
            {"year": y, "path": str(INPUT_ROOT / manifests[y]["path"]), "sha256": source_hashes[y]}
            for y in YEARS
        ],
    }
    for item in report["input_files"]:
        if sha256(Path(item["path"])) != item["sha256"]:
            raise RuntimeError(f"Input changed during calculation: {item['path']}")
    report["input_files_unchanged"] = True
    report["products"] = [
        {"path": str(path.relative_to(DATA)), "sha256": sha256(path), "bytes": path.stat().st_size}
        for path in sorted(DATA.rglob("*"))
        if path.is_file()
    ]
    (QC / "calculation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {key: value for key, value in report.items() if key not in {"input_files", "products"}},
            indent=2,
            allow_nan=False,
        )
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=INPUT_ROOT / "annual_region")
    parser.add_argument("--output-root", type=Path, default=DATA)
    parser.add_argument("--raw-global-root", type=Path)
    parser.add_argument("--end-year", type=int, choices=(2025, 2026), default=2026)
    args = parser.parse_args()
    calculate(args.raw_root, args.output_root, args.end_year, raw_global_root=args.raw_global_root)


if __name__ == "__main__":
    main()
