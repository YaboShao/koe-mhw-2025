"""Standardize existing 2025 current fields and verified annual PDO for two figures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from netCDF4 import Dataset, num2date


HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
OLD_CURRENT = (
    PAPER / "surface_current_field_schemes_2025" / "intermediate" / "surface_current_fields_2025.nc"
)
OLD_JAN_FEB = (
    PAPER / "kuroshio_path_transition" / "intermediate" / "surface_current_period_means_2025.nc"
)
PDO_SOURCE = PAPER / "PDO_JJAS_LM_years_1994_2025" / "intermediate" / "pdo_jjas_lm_1994_2025.csv"
INTERMEDIATE, QC = HERE / "intermediate", HERE / "qc"
CURRENT_OUTPUT = INTERMEDIATE / "surface_current_pre_event_event_Jan_Aug_2025.nc"
PDO_OUTPUT = INTERMEDIATE / "pdo_jjas_2015_2025.csv"
PANELS = ["pre_event", "event"] + [f"month_{m:02d}" for m in range(1, 9)]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    INTERMEDIATE.mkdir(parents=True, exist_ok=True)
    QC.mkdir(parents=True, exist_ok=True)
    previous_qc = json.loads(
        (OLD_CURRENT.parent.parent / "qc" / "verification.json").read_text(encoding="utf-8")
    )
    if previous_qc["status"] != "PASS":
        raise ValueError("Existing March--August and period fields have not passed verification")
    with xr.open_dataset(OLD_CURRENT) as previous:
        lon = previous.longitude.values.astype(float)
        lat = previous.latitude.values.astype(float)
        common = previous.common_ocean_mask.values.astype(bool)
        source = Path(previous.attrs["source"])
        depth = float(previous.attrs["surface_depth_m"])
        if previous.sizes["latitude"] != 79 or previous.sizes["longitude"] != 121:
            raise ValueError("Unexpected prior current-field grid")
        if not np.isclose([lon[0], lon[-1], lat[0], lat[-1]], [132, 142, 29.5, 36]).all():
            raise ValueError("Prior current-field extent differs")
        fields = {
            key: (
                previous.uo_mean.sel(panel=key).values.astype(float),
                previous.vo_mean.sel(panel=key).values.astype(float),
            )
            for key in PANELS
            if key not in ("month_01", "month_02")
        }
    with xr.open_dataset(OLD_JAN_FEB) as old:
        if (
            Path(old.attrs["source"]) != source
            or abs(float(old.attrs["surface_depth_m"]) - depth) > 1e-7
        ):
            raise ValueError("January--February source or surface depth differs")
        ox = (old.longitude.values >= lon[0]) & (old.longitude.values <= lon[-1])
        oy = (old.latitude.values >= lat[0]) & (old.latitude.values <= 35.5)
        lower = lat <= 35.5
        if not np.allclose(old.longitude.values[ox], lon, atol=1e-5) or not np.allclose(
            old.latitude.values[oy], lat[lower], atol=1e-5
        ):
            raise ValueError("January--February product grid differs")
        if not np.array_equal(old.common_ocean_mask.values[oy][:, ox].astype(bool), common[lower]):
            raise ValueError("Existing January--February ocean mask differs")
        for month in (1, 2):
            name = f"{pd.Timestamp(2025, month, 1):%B} 2025"
            u = np.full(common.shape, np.nan)
            v = np.full(common.shape, np.nan)
            u[lower] = old.uo_mean.sel(period=name).values[oy][:, ox]
            v[lower] = old.vo_mean.sel(period=name).values[oy][:, ox]
            fields[f"month_{month:02d}"] = (u, v)

    january_february_days = {}
    # The former Jan--Feb product stops at 35.5 N. Read only its missing
    # northern strip from the same native GLORYS daily source.
    upper = lat > 35.5
    with Dataset(source) as src:
        source_lon = np.asarray(src["longitude"][:], float)
        source_lat = np.asarray(src["latitude"][:], float)
        xi = np.searchsorted(source_lon, lon)
        yi = np.searchsorted(source_lat, lat[upper])
        if not np.allclose(source_lon[xi], lon, atol=1e-5) or not np.allclose(
            source_lat[yi], lat[upper], atol=1e-5
        ):
            raise ValueError("Native raw grid differs in the northern extension")
        if abs(float(src["depth"][0]) - depth) > 1e-7:
            raise ValueError("Raw surface depth differs")
        dates = pd.DatetimeIndex(
            pd.Timestamp(str(t)[:10]) for t in num2date(src["time"][:], src["time"].units)
        )
        for month in (1, 2):
            expected = pd.date_range(
                f"2025-{month:02d}-01",
                pd.Timestamp(2025, month, 1) + pd.offsets.MonthEnd(),
                freq="D",
            )
            indices = dates.get_indexer(expected)
            if (indices < 0).any() or not np.all(np.diff(indices) == 1):
                raise ValueError(f"Missing January--February raw dates in month {month}")
            january_february_days[f"month_{month:02d}"] = int(len(indices))
            slab = (
                slice(int(indices[0]), int(indices[-1]) + 1),
                0,
                slice(int(yi[0]), int(yi[-1]) + 1),
                slice(int(xi[0]), int(xi[-1]) + 1),
            )
            raw_u = np.ma.filled(src["uo"][slab], np.nan).astype(float)
            raw_v = np.ma.filled(src["vo"][slab], np.nan).astype(float)
            north_mask = common[upper]
            if (
                not np.isfinite(raw_u[:, north_mask]).all()
                or not np.isfinite(raw_v[:, north_mask]).all()
            ):
                raise ValueError(f"Incomplete raw current in month {month} on common mask")
            u, v = fields[f"month_{month:02d}"]
            north_u, north_v = np.full(north_mask.shape, np.nan), np.full(north_mask.shape, np.nan)
            north_u[north_mask] = raw_u[:, north_mask].mean(axis=0)
            north_v[north_mask] = raw_v[:, north_mask].mean(axis=0)
            u[upper], v[upper] = north_u, north_v

    for key, (u, v) in fields.items():
        u[~common] = np.nan
        v[~common] = np.nan
        if not np.array_equal(np.isfinite(u) & np.isfinite(v), common):
            raise ValueError(f"Inconsistent common ocean mask in {key}")
    u_stack = np.stack([fields[key][0] for key in PANELS]).astype("float32")
    v_stack = np.stack([fields[key][1] for key in PANELS]).astype("float32")
    speed_stack = np.hypot(u_stack, v_stack).astype("float32")
    output = xr.Dataset(
        {
            "uo_mean": (("panel", "latitude", "longitude"), u_stack),
            "vo_mean": (("panel", "latitude", "longitude"), v_stack),
            "speed_of_mean_vector": (("panel", "latitude", "longitude"), speed_stack),
            "common_ocean_mask": (("latitude", "longitude"), common.astype("int8")),
        },
        coords={
            "panel": PANELS,
            "latitude": lat.astype("float32"),
            "longitude": lon.astype("float32"),
        },
        attrs={
            "raw_source": str(source),
            "surface_depth_m": depth,
            "existing_current_product": str(OLD_CURRENT),
            "existing_january_february_product": str(OLD_JAN_FEB),
            "method": "mean native daily uo and vo, then speed=hypot(mean_uo,mean_vo)",
            "mask": "joint uo and vo finite every day 2025-01-01 through 2025-09-01",
        },
    )
    output.to_netcdf(
        CURRENT_OUTPUT,
        encoding={
            name: {"zlib": True, "complevel": 4}
            for name in ("uo_mean", "vo_mean", "speed_of_mean_vector")
        },
    )

    pdo = pd.read_csv(PDO_SOURCE)
    required = ["year", "pdo_jun", "pdo_jul", "pdo_aug", "pdo_sep", "pdo_jjas"]
    if any(col not in pdo for col in required):
        raise ValueError("Existing standardized PDO product is incomplete")
    selected = pdo.loc[pdo.year.between(2015, 2025), required].copy()
    if selected.year.tolist() != list(range(2015, 2026)):
        raise ValueError("PDO background years 2015--2025 are incomplete")
    mean_error = float(
        np.max(
            np.abs(
                selected[["pdo_jun", "pdo_jul", "pdo_aug", "pdo_sep"]].mean(axis=1)
                - selected.pdo_jjas
            )
        )
    )
    if mean_error > 2e-9:
        raise ValueError("PDO index is not the strict Jun--Sep four-month mean")
    selected.to_csv(PDO_OUTPUT, index=False, float_format="%.10g")
    day_counts = {
        key: previous_qc["actual_days"][key]
        for key in PANELS
        if key not in ("month_01", "month_02")
    }
    day_counts.update(january_february_days)
    qc = {
        "status": "PASS",
        "current_source": str(source),
        "surface_depth_m": depth,
        "current_grid_extent": [float(lon[0]), float(lon[-1]), float(lat[0]), float(lat[-1])],
        "common_ocean_cells": int(common.sum()),
        "all_panels_identical_mask": True,
        "speed_definition": output.attrs["method"],
        "actual_days": day_counts,
        "january_february_method": "reuse validated old means through 35.5 N; compute the native-grid 35.5--36 N strip from original daily uo/vo",
        "pdo_source": str(PDO_SOURCE),
        "pdo_source_sha256": sha256(PDO_SOURCE),
        "pdo_definition": "Jun--Sep arithmetic mean of the existing monthly PDO index",
        "pdo_selected_years": [2015, 2025],
        "pdo_rows": len(selected),
        "pdo_max_abs_four_month_mean_error": mean_error,
        "current_output": str(CURRENT_OUTPUT),
        "pdo_output": str(PDO_OUTPUT),
    }
    (QC / "preparation.json").write_text(json.dumps(qc, indent=2), encoding="utf-8")
    print(json.dumps(qc, indent=2))


if __name__ == "__main__":
    main()
