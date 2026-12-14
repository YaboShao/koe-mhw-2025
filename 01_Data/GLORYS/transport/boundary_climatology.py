"""Build a 1994--2023 same-calendar-day boundary-transport climatology.

The raw 2025 boundary product is retained unchanged.  This producer streams
the immutable historical monthly CMEMS files, saves every year/day/boundary
sample, then derives a 30-year daily climatology and 2025-minus-climatology
anomaly table.  Positive normal transport remains inward to each box.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import calc


HERE = Path(__file__).resolve().parent
OUT = HERE / "intermediate"
RAW_DAILY = OUT / "high_value_box_boundary_transport_daily_20250618_20250901.csv"
SAMPLES_PARTIAL = OUT / "high_value_box_boundary_baseline_samples_1994_2023.partial.csv"
SAMPLES = OUT / "high_value_box_boundary_baseline_samples_1994_2023.csv"
CLIM_DAILY = (
    OUT / "high_value_box_boundary_transport_daily_raw_climatology_anomaly_20250618_20250901.csv"
)
QC = OUT / "high_value_box_boundary_climatology_qc.json"
PROGRESS = OUT / "high_value_box_boundary_climatology_progress.json"
YEARS = range(1994, 2024)


def source_paths(year: int, month: int) -> tuple[Path, Path]:
    root = calc.config.GLORYS_MLD_0_266_ROOT / str(year) / "monthly_chunks_0_to_1062m"
    ym = f"{year}{month:02d}"
    theta = sorted(root.glob(f"CMEMS_thetao_{ym}_0_to_1062m_*.nc"))
    velocity = sorted(root.glob(f"CMEMS_uo_vo_{ym}_0_to_1062m_*.nc"))
    if len(theta) != 1 or len(velocity) != 1:
        raise FileNotFoundError(f"Expected one thetao and uo/vo source for {ym} under {root}")
    return theta[0], velocity[0]


def indices_for_dates(source_time: np.ndarray, dates: pd.DatetimeIndex) -> list[int]:
    lookup = {
        day: i for i, day in enumerate(pd.DatetimeIndex(pd.to_datetime(source_time)).normalize())
    }
    missing = [day.strftime("%Y-%m-%d") for day in dates if day not in lookup]
    if missing:
        raise RuntimeError(f"Source misses dates: {missing}")
    return [lookup[day] for day in dates]


def baseline_dates(year: int) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(
        [pd.Timestamp(year=year, month=day.month, day=day.day) for day in calc.EVENT_DATES]
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if SAMPLES_PARTIAL.exists() or SAMPLES.exists() or CLIM_DAILY.exists():
        raise FileExistsError(
            "Baseline/anomaly outputs already exist; refuse to overwrite auditable intermediate products."
        )
    raw_daily = pd.read_csv(RAW_DAILY, parse_dates=["date"])
    if len(raw_daily) != 8 * len(calc.EVENT_DATES):
        raise RuntimeError(
            "The complete 2025 boundary product is required before calculating anomalies"
        )
    sample_theta, sample_velocity = source_paths(1994, 6)
    with xr.open_dataset(sample_theta) as theta_ds, xr.open_dataset(sample_velocity) as velocity_ds:
        depth = np.asarray(theta_ds.depth.values, dtype=np.float64)
        lat = np.asarray(theta_ds.latitude.values, dtype=np.float64)
        lon = np.asarray(theta_ds.longitude.values, dtype=np.float64)
        for coordinate, expected in (("depth", depth), ("latitude", lat), ("longitude", lon)):
            if not np.array_equal(velocity_ds[coordinate].values, expected):
                raise RuntimeError(f"1994 thetao and velocity grids differ in {coordinate}")
    depth_indices, _, _, dz = calc._strict_depth(depth)
    depth_slice = slice(int(depth_indices[0]), int(depth_indices[-1]) + 1)
    lat_bounds, lon_bounds = calc.midpoint_depth_bounds(lat), calc.midpoint_depth_bounds(lon)
    line_setup = []
    for boundary in calc._boundaries():
        lat_indices, lon_indices, along, ds, _ = calc._line_geometry(
            boundary, lat, lon, lat_bounds, lon_bounds
        )
        line_setup.append((boundary, lat_indices, lon_indices, ds))
    all_lat = np.unique(np.concatenate([item[1] for item in line_setup]))
    all_lon = np.unique(np.concatenate([item[2] for item in line_setup]))
    lat_start, lat_stop = int(all_lat.min()), int(all_lat.max()) + 1
    lon_start, lon_stop = int(all_lon.min()), int(all_lon.max()) + 1

    header = True
    for year in YEARS:
        target_dates = baseline_dates(year)
        blocks = {
            f"{item[0].box_id}_{item[0].boundary}": {"theta": [], "u": [], "v": []}
            for item in line_setup
        }
        for _, month_dates in target_dates.to_series().groupby(target_dates.to_period("M")):
            dates = pd.DatetimeIndex(month_dates.values)
            theta_path, velocity_path = source_paths(year, int(dates[0].month))
            with xr.open_dataset(theta_path) as theta_ds, xr.open_dataset(
                velocity_path
            ) as velocity_ds:
                for coordinate, expected in (
                    ("depth", depth),
                    ("latitude", lat),
                    ("longitude", lon),
                ):
                    if not np.array_equal(
                        theta_ds[coordinate].values, expected
                    ) or not np.array_equal(velocity_ds[coordinate].values, expected):
                        raise RuntimeError(f"Native grid changed in {theta_path}")
                ti = indices_for_dates(theta_ds.time.values, dates)
                if ti != indices_for_dates(velocity_ds.time.values, dates):
                    raise RuntimeError(f"thetao/velocity time mismatch in {theta_path}")
                selector = {
                    "time": slice(ti[0], ti[-1] + 1),
                    "depth": depth_slice,
                    "latitude": slice(lat_start, lat_stop),
                    "longitude": slice(lon_start, lon_stop),
                }
                theta = theta_ds.thetao.isel(**selector).load().values.astype(np.float64)
                uo = velocity_ds.uo.isel(**selector).load().values.astype(np.float64)
                vo = velocity_ds.vo.isel(**selector).load().values.astype(np.float64)
                for boundary, lat_indices, lon_indices, _ in line_setup:
                    key = f"{boundary.box_id}_{boundary.boundary}"
                    if boundary.component == "uo":
                        li, xi = lat_indices - lat_start, int(lon_indices[0]) - lon_start
                        blocks[key]["theta"].append(theta[:, :, li, xi])
                        blocks[key]["u"].append(uo[:, :, li, xi])
                    else:
                        li, xi = int(lat_indices[0]) - lat_start, lon_indices - lon_start
                        blocks[key]["theta"].append(theta[:, :, li, xi])
                        blocks[key]["v"].append(vo[:, :, li, xi])
        rows = []
        for boundary, _, _, ds in line_setup:
            key = f"{boundary.box_id}_{boundary.boundary}"
            theta = np.concatenate(blocks[key]["theta"], axis=0)
            component = np.concatenate(
                blocks[key]["u"] if boundary.component == "uo" else blocks[key]["v"], axis=0
            )
            normal = boundary.inward_sign * component
            area = dz[None, :, None] * ds[None, None, :]
            valid = np.isfinite(theta) & np.isfinite(normal)
            for index, event_day in enumerate(calc.EVENT_DATES):
                n = normal[index]
                t = theta[index]
                good = valid[index]
                rows.append(
                    {
                        "baseline_year": year,
                        "calendar_date": event_day.strftime("%m-%d"),
                        "date": pd.Timestamp(
                            year=year, month=event_day.month, day=event_day.day
                        ).strftime("%Y-%m-%d"),
                        "box_id": boundary.box_id,
                        "boundary": boundary.boundary,
                        "component": boundary.component,
                        "positive_normal": boundary.positive_normal,
                        "OVT_signed_Sv": float(
                            np.nansum(np.where(good, n * area[0], np.nan)) * 1e-6
                        ),
                        "OVT_inflow_Sv": float(
                            np.nansum(np.where(good, np.maximum(n, 0.0) * area[0], np.nan)) * 1e-6
                        ),
                        "OHT_signed_PW": float(
                            np.nansum(np.where(good, calc.RHO_CP * n * t * area[0], np.nan)) * 1e-15
                        ),
                        "OHT_inflow_PW": float(
                            np.nansum(
                                np.where(
                                    good, calc.RHO_CP * np.maximum(n, 0.0) * t * area[0], np.nan
                                )
                            )
                            * 1e-15
                        ),
                        "valid_cell_count": int(good.sum()),
                        "expected_cell_count": int(good.size),
                        "missing_cell_fraction": float(1.0 - good.sum() / good.size),
                    }
                )
        pd.DataFrame(rows).to_csv(
            SAMPLES_PARTIAL, mode="w" if header else "a", header=header, index=False
        )
        header = False
        PROGRESS.write_text(
            json.dumps(
                {
                    "status": "RUNNING",
                    "last_completed_year": year,
                    "samples_written": (year - 1993) * len(rows),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"completed baseline year {year}", flush=True)

    samples = pd.read_csv(SAMPLES_PARTIAL)
    value_cols = ["OVT_signed_Sv", "OVT_inflow_Sv", "OHT_signed_PW", "OHT_inflow_PW"]
    clim = (
        samples.groupby(["calendar_date", "box_id", "boundary"], as_index=False)[value_cols]
        .mean()
        .rename(
            columns={
                column: column.replace("_Sv", "_clim_Sv").replace("_PW", "_clim_PW")
                for column in value_cols
            }
        )
    )
    raw = raw_daily.copy()
    raw["calendar_date"] = raw.date.dt.strftime("%m-%d")
    joined = raw.merge(clim, on=["calendar_date", "box_id", "boundary"], validate="many_to_one")
    joined["OVT_anomaly_Sv"] = joined.OVT_signed_Sv - joined.OVT_signed_clim_Sv
    joined["OHT_anomaly_PW"] = joined.OHT_signed_PW - joined.OHT_signed_clim_PW
    joined.to_csv(CLIM_DAILY, index=False)
    SAMPLES_PARTIAL.replace(SAMPLES)
    counts = samples.groupby(["calendar_date", "box_id", "boundary"]).size()
    qc = {
        "status": "PASS",
        "baseline_years": [1994, 2023],
        "baseline_sample_count_min": int(counts.min()),
        "baseline_sample_count_max": int(counts.max()),
        "raw_daily_rows": int(len(raw)),
        "baseline_sample_rows": int(len(samples)),
        "anomaly_rows": int(len(joined)),
        "strict_integration_depth_m": float(dz.sum()),
        "max_missing_cell_fraction": float(samples.missing_cell_fraction.max()),
        "products": {
            "baseline_samples": str(SAMPLES),
            "daily_raw_climatology_anomaly": str(CLIM_DAILY),
        },
    }
    QC.write_text(json.dumps(qc, indent=2), encoding="utf-8")
    PROGRESS.write_text(
        json.dumps(
            {"status": "COMPLETE", "last_completed_year": 2023, "outputs": qc["products"]}, indent=2
        ),
        encoding="utf-8",
    )
    print(json.dumps(qc), flush=True)


if __name__ == "__main__":
    main()
