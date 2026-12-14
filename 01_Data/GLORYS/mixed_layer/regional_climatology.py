"""Build plot-specific regional MLD climatology products from saved daily MLD fields.

This calculation deliberately reads only existing standardized MLD outputs.
It does not re-read oceanographic raw data or re-run the MLD diagnostic.
For every calendar date from 1 April through 10 September it calculates the
official-mask, area-weighted 2025 H_rho_1Ceq mean, the arithmetic mean of the
30 annual regional means from 1994--2023, and their difference.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent.parent
START = pd.Timestamp("2025-04-01")
END = pd.Timestamp("2025-09-10")
DATES_2025 = pd.date_range(START, END, freq="D")
YEARS = range(1994, 2024)
CURRENT_2025 = (
    PAPER
    / "01_MLD_DIAGNOSTIC"
    / "density_1C_equiv_202412_202509"
    / "intermediate"
    / "mld_density_1Ceq_20241201_20250930.nc"
)
HISTORICAL_ROOTS = (
    PAPER / "02_HEAT_BUDGET" / "HB_clim_Hrho_0401_0617" / "yearly_daily",
    PAPER / "02_HEAT_BUDGET" / "HB_clim_Hrho_0601_0617" / "yearly_daily",
    PAPER / "02_HEAT_BUDGET" / "HB_climatology_1994_2023_event" / "yearly_daily",
    PAPER / "02_HEAT_BUDGET" / "HB_clim_Hrho_0401_0910" / "yearly_daily",
)
DERIVED = HERE / "derived"
OUTPUT = DERIVED / "mld_regional_daily_2025_climatology_anomaly_20250401_20250910.csv"
QC = HERE / "qc" / "calculation_qc.json"


def fingerprint(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def weighted_daily_mean(ds: xr.Dataset, selected: xr.Dataset) -> tuple[pd.Series, dict]:
    """Return official-mask area-weighted H_rho_1Ceq mean for selected days."""
    required = {"H_rho_1Ceq", "cell_area_m2", "official_surface_ocean_mask"}
    missing = required - set(ds.variables)
    if missing:
        raise KeyError(f"Missing standardized MLD variables: {sorted(missing)}")
    area = np.asarray(ds["cell_area_m2"].load(), dtype=float)
    ocean = np.asarray(ds["official_surface_ocean_mask"].load(), dtype=bool)
    h = np.asarray(selected["H_rho_1Ceq"].load(), dtype=float)
    valid = ocean[None, :, :] & np.isfinite(h)
    weights = np.where(valid, area[None, :, :], 0.0)
    denominator = weights.sum(axis=(1, 2))
    if np.any(denominator <= 0):
        raise ValueError("An MLD date has no finite official-ocean cells")
    mean = np.sum(np.where(valid, h * area[None, :, :], 0.0), axis=(1, 2)) / denominator
    index = pd.DatetimeIndex(pd.to_datetime(selected.time.values))
    metadata = {
        "lat": np.asarray(ds.lat.values, dtype=float),
        "lon": np.asarray(ds.lon.values, dtype=float),
        "area": area,
        "ocean": ocean,
        "mean_valid_area_fraction_min": float(
            np.min(denominator / np.sum(np.where(ocean, area, 0.0)))
        ),
    }
    return pd.Series(mean, index=index), metadata


def read_window(
    path: Path, start: pd.Timestamp, end: pd.Timestamp
) -> tuple[pd.Series, dict] | None:
    """Read only an intersecting standardized MLD segment."""
    with xr.open_dataset(path) as ds:
        source_dates = pd.DatetimeIndex(pd.to_datetime(ds.time.values))
        keep = (source_dates >= start) & (source_dates <= end)
        if not np.any(keep):
            return None
        selected = ds.sel(time=source_dates[keep])
        return weighted_daily_mean(ds, selected)


def merge_year(year: int, reference: dict | None) -> tuple[pd.Series, dict, list[str], int]:
    """Merge all saved MLD chunks for one historical year and validate overlaps."""
    candidates: list[Path] = []
    for root in HISTORICAL_ROOTS:
        candidates.extend(
            sorted((root / str(year) / "mld_intermediate").glob(f"mld_density_1Ceq_{year}*.nc"))
        )
    if not candidates:
        raise FileNotFoundError(f"No saved standardized MLD chunks for {year}")
    series_by_day: dict[pd.Timestamp, float] = {}
    overlap_count = 0
    used: list[str] = []
    local_reference: dict | None = None
    for path in candidates:
        result = read_window(path, START.replace(year=year), END.replace(year=year))
        if result is None:
            continue
        series, metadata = result
        used.append(str(path))
        if local_reference is None:
            local_reference = metadata
        elif not (
            np.array_equal(local_reference["lat"], metadata["lat"])
            and np.array_equal(local_reference["lon"], metadata["lon"])
            and np.array_equal(local_reference["ocean"], metadata["ocean"])
            and np.allclose(local_reference["area"], metadata["area"], rtol=0, atol=0)
        ):
            raise ValueError(f"Historical MLD grid/mask mismatch inside {year}: {path}")
        for date, value in series.items():
            if date in series_by_day:
                overlap_count += 1
                if not np.isclose(series_by_day[date], value, rtol=0, atol=1e-9):
                    raise ValueError(f"Inconsistent duplicated {year} MLD value on {date:%F}")
            else:
                series_by_day[date] = float(value)
    expected = pd.date_range(START.replace(year=year), END.replace(year=year), freq="D")
    merged = pd.Series(series_by_day, dtype=float).reindex(expected)
    if merged.isna().any():
        missing = ", ".join(merged.index[merged.isna()].strftime("%F"))
        raise ValueError(f"Saved historical MLD coverage incomplete for {year}: {missing}")
    if (
        reference is not None
        and local_reference is not None
        and not (
            np.array_equal(reference["lat"], local_reference["lat"])
            and np.array_equal(reference["lon"], local_reference["lon"])
            and np.array_equal(reference["ocean"], local_reference["ocean"])
            and np.allclose(reference["area"], local_reference["area"], rtol=0, atol=0)
        )
    ):
        raise ValueError(f"Historical MLD grid/mask mismatch against 2025 in {year}")
    if local_reference is None:
        raise ValueError(f"No intersecting saved MLD chunk was read for {year}")
    return merged, local_reference, used, overlap_count


def main() -> None:
    if not CURRENT_2025.is_file():
        raise FileNotFoundError(f"Missing 2025 standardized MLD product: {CURRENT_2025}")
    current_result = read_window(CURRENT_2025, START, END)
    if current_result is None:
        raise ValueError("2025 standardized MLD product does not intersect the approved window")
    current, reference = current_result
    current = current.reindex(DATES_2025)
    if current.isna().any():
        raise ValueError("2025 MLD product does not provide every approved date")

    annual: dict[int, pd.Series] = {}
    source_files: dict[str, list[str]] = {"2025": [str(CURRENT_2025)]}
    overlap_counts: dict[str, int] = {}
    valid_area_fraction: list[float] = [reference["mean_valid_area_fraction_min"]]
    for year in YEARS:
        values, metadata, used, overlaps = merge_year(year, reference)
        annual[year] = values
        source_files[str(year)] = used
        overlap_counts[str(year)] = overlaps
        valid_area_fraction.append(metadata["mean_valid_area_fraction_min"])

    annual_by_calendar = pd.DataFrame(
        {year: values.to_numpy() for year, values in annual.items()}, index=DATES_2025
    )
    climatology = annual_by_calendar.mean(axis=1)
    n_years = annual_by_calendar.count(axis=1)
    if not (n_years == len(YEARS)).all():
        raise ValueError("At least one calendar day does not have all 30 baseline years")
    result = pd.DataFrame(
        {
            "date": DATES_2025,
            "H_rho_1Ceq_2025_area_weighted_mean_m": current.to_numpy(),
            "H_rho_1Ceq_climatology_1994_2023_m": climatology.to_numpy(),
            "H_rho_1Ceq_anomaly_2025_minus_climatology_m": (current - climatology).to_numpy(),
            "baseline_year_count": n_years.to_numpy(dtype=int),
        }
    )
    DERIVED.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT, index=False, float_format="%.17g")
    QC.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "status": "PASS",
        "approved_window": [str(START.date()), str(END.date())],
        "days": len(result),
        "baseline_years": [min(YEARS), max(YEARS)],
        "baseline_year_count_unique": sorted(set(result.baseline_year_count.astype(int))),
        "source_files": source_files,
        "duplicate_boundary_days_checked": overlap_counts,
        "grid": {"lat": len(reference["lat"]), "lon": len(reference["lon"])},
        "official_mask_sha256": fingerprint(reference["ocean"].astype(np.uint8)),
        "cell_area_sha256": fingerprint(reference["area"]),
        "minimum_valid_area_fraction": float(min(valid_area_fraction)),
        "mld_2025_range_m": [float(result.iloc[:, 1].min()), float(result.iloc[:, 1].max())],
        "mld_climatology_range_m": [float(result.iloc[:, 2].min()), float(result.iloc[:, 2].max())],
        "mld_anomaly_range_m": [float(result.iloc[:, 3].min()), float(result.iloc[:, 3].max())],
        "output": str(OUTPUT),
        "definition": "daily official-mask area-weighted H_rho_1Ceq; climatology = arithmetic mean of 1994-2023 same-calendar-day regional means; anomaly = 2025 minus climatology",
    }
    QC.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
