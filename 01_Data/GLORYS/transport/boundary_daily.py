"""Calculate strict-0--266 m OHT/OVT across all high-value-box boundaries.

The two configured high-value boxes each have four native-grid boundaries.
For a given box, all signed transports are positive *into* that box:

* west/east: eastward/westward, respectively;
* south/north: northward/southward, respectively.

This calculator is deliberately the only reader of the immutable 2025
GLORYS/CMEMS source.  The companion plotting script consumes only the
standardised products written here.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr


HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
if str(PAPER) not in sys.path:
    sys.path.insert(0, str(PAPER))

import config  # noqa: E402
from OHT_OVT_MLD_section_145E_36_38N.production.common.oht_section_transport import (  # noqa: E402
    CP,
    EARTH_RADIUS_M,
    RHO0,
    midpoint_depth_bounds,
)


EVENT_DATES = pd.date_range("2025-06-18", "2025-09-01", freq="D")
TARGET_DEPTH_M = 266.0
RHO_CP = RHO0 * CP
OUT = HERE / "intermediate"


@dataclass(frozen=True)
class Boundary:
    box_id: str
    boundary: str
    nominal_longitude_degE: float | None
    nominal_latitude_degN: float | None
    along_min_deg: float
    along_max_deg: float
    component: str
    inward_sign: int
    positive_normal: str


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    raise TypeError(f"Cannot JSON-serialise {type(value)!r}")


def _raw_paths() -> list[tuple[pd.DatetimeIndex, Path, Path]]:
    """Bind the small monthly immutable source files covering the event.

    The yearly files use storage chunks that make narrow section reads very
    slow.  The monthly source files have identical native coordinates and are
    the authoritative local copies, so they avoid loading unrelated months.
    """

    root = config.GLORYS_MLD_0_266_ROOT / "2025" / "monthly_chunks_0_to_1062m"
    result: list[tuple[pd.DatetimeIndex, Path, Path]] = []
    for _, dates in EVENT_DATES.to_series().groupby(EVENT_DATES.to_period("M")):
        month_dates = pd.DatetimeIndex(dates.values)
        ym = month_dates[0].strftime("%Y%m")
        theta = sorted(root.glob(f"CMEMS_thetao_{ym}_0_to_1062m_*.nc"))
        velocity = sorted(root.glob(f"CMEMS_uo_vo_{ym}_0_to_1062m_*.nc"))
        if len(theta) != 1 or len(velocity) != 1:
            raise FileNotFoundError(
                f"Expected one thetao and uo/vo monthly source for {ym} below {root}"
            )
        result.append((month_dates, theta[0], velocity[0]))
    return result


def _indices_between(coord: np.ndarray, lower: float, upper: float, label: str) -> np.ndarray:
    indices = np.flatnonzero((coord >= lower - 1e-8) & (coord < upper - 1e-8))
    if indices.size < 2:
        raise RuntimeError(
            f"{label}: expected at least two native centres in [{lower}, {upper}), got {indices.size}"
        )
    return indices.astype(np.int64)


def _exact_index(coord: np.ndarray, value: float, label: str) -> int:
    index = int(np.argmin(np.abs(coord - value)))
    if not np.isclose(coord[index], value, rtol=0.0, atol=1e-5):
        raise RuntimeError(f"{label}: no native coordinate at {value}; nearest is {coord[index]}")
    return index


def _boundaries() -> list[Boundary]:
    output: list[Boundary] = []
    for box_id, lon_min, lon_max, lat_min, lat_max in config.HIGH_VALUE_BOXES:
        output.extend(
            [
                Boundary(
                    box_id, "west", lon_min, None, lat_min, lat_max, "uo", +1, "eastward into box"
                ),
                Boundary(
                    box_id, "east", lon_max, None, lat_min, lat_max, "uo", -1, "westward into box"
                ),
                Boundary(
                    box_id, "south", None, lat_min, lon_min, lon_max, "vo", +1, "northward into box"
                ),
                Boundary(
                    box_id, "north", None, lat_max, lon_min, lon_max, "vo", -1, "southward into box"
                ),
            ]
        )
    return output


def _time_indices(source_time: np.ndarray, dates: pd.DatetimeIndex) -> list[int]:
    lookup = {
        date: i for i, date in enumerate(pd.DatetimeIndex(pd.to_datetime(source_time)).normalize())
    }
    missing = [date.strftime("%Y-%m-%d") for date in dates if date not in lookup]
    if missing:
        raise RuntimeError(f"2025 source is missing requested dates: {missing}")
    return [lookup[date] for date in dates]


def _strict_depth(depth: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    all_bounds = midpoint_depth_bounds(depth)
    selected = np.flatnonzero(all_bounds[:-1] < TARGET_DEPTH_M - 1e-10).astype(np.int64)
    top = all_bounds[selected]
    bottom = all_bounds[selected + 1]
    dz = np.clip(np.minimum(bottom, TARGET_DEPTH_M) - top, 0.0, None)
    if not np.isclose(float(dz.sum()), TARGET_DEPTH_M, rtol=0.0, atol=1e-8):
        raise RuntimeError(f"Strict depth thickness sums to {dz.sum()} m, not {TARGET_DEPTH_M} m")
    return selected, top, bottom, dz


def _line_geometry(
    boundary: Boundary,
    lat: np.ndarray,
    lon: np.ndarray,
    lat_bounds: np.ndarray,
    lon_bounds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return line indices, coordinates and along-section lengths in metres."""

    if boundary.component == "uo":
        lat_indices = _indices_between(
            lat,
            boundary.along_min_deg,
            boundary.along_max_deg,
            f"{boundary.box_id} {boundary.boundary} latitude",
        )
        lon_index = _exact_index(
            lon,
            float(boundary.nominal_longitude_degE),
            f"{boundary.box_id} {boundary.boundary} longitude",
        )
        along = lat[lat_indices]
        ds = EARTH_RADIUS_M * np.deg2rad(lat_bounds[lat_indices + 1] - lat_bounds[lat_indices])
        along_lat, along_lon = along, np.full(along.size, lon[lon_index])
        return (
            lat_indices,
            np.asarray([lon_index]),
            along,
            ds,
            np.column_stack((along_lat, along_lon)),
        )

    lon_indices = _indices_between(
        lon,
        boundary.along_min_deg,
        boundary.along_max_deg,
        f"{boundary.box_id} {boundary.boundary} longitude",
    )
    lat_index = _exact_index(
        lat,
        float(boundary.nominal_latitude_degN),
        f"{boundary.box_id} {boundary.boundary} latitude",
    )
    along = lon[lon_indices]
    ds = (
        EARTH_RADIUS_M
        * np.cos(np.deg2rad(lat[lat_index]))
        * np.deg2rad(lon_bounds[lon_indices + 1] - lon_bounds[lon_indices])
    )
    along_lat, along_lon = np.full(along.size, lat[lat_index]), along
    return np.asarray([lat_index]), lon_indices, along, ds, np.column_stack((along_lat, along_lon))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw_sources = _raw_paths()
    boundaries = _boundaries()
    daily_rows: list[dict[str, Any]] = []
    geometry_rows: list[dict[str, Any]] = []
    stores: list[dict[str, Any]] = []
    _, sample_theta_path, sample_velocity_path = raw_sources[0]
    with xr.open_dataset(sample_theta_path, decode_times=True) as theta_ds, xr.open_dataset(
        sample_velocity_path, decode_times=True
    ) as velocity_ds:
        required_theta = {"thetao"}
        required_velocity = {"uo", "vo"}
        if not required_theta.issubset(theta_ds.data_vars) or not required_velocity.issubset(
            velocity_ds.data_vars
        ):
            raise KeyError("Expected thetao in temperature source and uo/vo in velocity source")
        depth = np.asarray(theta_ds["depth"].values, dtype=np.float64)
        lat = np.asarray(theta_ds["latitude"].values, dtype=np.float64)
        lon = np.asarray(theta_ds["longitude"].values, dtype=np.float64)
        for coordinate in ("depth", "latitude", "longitude"):
            if not np.array_equal(theta_ds[coordinate].values, velocity_ds[coordinate].values):
                raise RuntimeError(
                    f"thetao and velocity sources have different {coordinate} coordinates"
                )
    depth_indices, depth_top, depth_bottom, dz = _strict_depth(depth)
    lat_bounds, lon_bounds = midpoint_depth_bounds(lat), midpoint_depth_bounds(lon)
    depth_slice = slice(depth_indices[0], depth_indices[-1] + 1)

    line_setup = []
    for boundary in boundaries:
        lat_indices, lon_indices, along, ds, along_latlon = _line_geometry(
            boundary, lat, lon, lat_bounds, lon_bounds
        )
        line_setup.append((boundary, lat_indices, lon_indices, along, ds, along_latlon))
    # Read one compact rectangular native sub-domain per month.  It contains
    # every one of the eight boundary lines, avoiding repeated remote HDF
    # reads of the same values for coincident box edges.
    all_lat_indices = np.unique(np.concatenate([item[1] for item in line_setup]))
    all_lon_indices = np.unique(np.concatenate([item[2] for item in line_setup]))
    lat_start, lat_stop = int(all_lat_indices.min()), int(all_lat_indices.max()) + 1
    lon_start, lon_stop = int(all_lon_indices.min()), int(all_lon_indices.max()) + 1
    blocks: dict[str, dict[str, list[np.ndarray]]] = {
        f"{item[0].box_id}_{item[0].boundary}": {"theta": [], "component": []}
        for item in line_setup
    }
    for month_dates, theta_path, velocity_path in raw_sources:
        with xr.open_dataset(theta_path, decode_times=True) as theta_ds, xr.open_dataset(
            velocity_path, decode_times=True
        ) as velocity_ds:
            for coordinate, expected in (("depth", depth), ("latitude", lat), ("longitude", lon)):
                if not np.array_equal(theta_ds[coordinate].values, expected) or not np.array_equal(
                    velocity_ds[coordinate].values, expected
                ):
                    raise RuntimeError(f"Native {coordinate} grid changed in {theta_path}")
            time_indices = _time_indices(theta_ds["time"].values, month_dates)
            if time_indices != _time_indices(velocity_ds["time"].values, month_dates):
                raise RuntimeError(f"thetao/velocity time mismatch in {theta_path}")
            selection = {
                "time": slice(time_indices[0], time_indices[-1] + 1),
                "depth": depth_slice,
                "latitude": slice(lat_start, lat_stop),
                "longitude": slice(lon_start, lon_stop),
            }
            theta_block = theta_ds["thetao"].isel(**selection).load().values.astype(np.float64)
            u_block = velocity_ds["uo"].isel(**selection).load().values.astype(np.float64)
            v_block = velocity_ds["vo"].isel(**selection).load().values.astype(np.float64)
            for boundary, lat_indices, lon_indices, _, _, _ in line_setup:
                key = f"{boundary.box_id}_{boundary.boundary}"
                if boundary.component == "uo":
                    lat_local = lat_indices - lat_start
                    lon_local = int(lon_indices[0]) - lon_start
                    blocks[key]["theta"].append(theta_block[:, :, lat_local, lon_local])
                    blocks[key]["component"].append(u_block[:, :, lat_local, lon_local])
                else:
                    lat_local = int(lat_indices[0]) - lat_start
                    lon_local = lon_indices - lon_start
                    blocks[key]["theta"].append(theta_block[:, :, lat_local, lon_local])
                    blocks[key]["component"].append(v_block[:, :, lat_local, lon_local])
    for boundary, _, _, along, ds, along_latlon in line_setup:
        key = f"{boundary.box_id}_{boundary.boundary}"
        theta = np.concatenate(blocks[key]["theta"], axis=0)
        component = np.concatenate(blocks[key]["component"], axis=0)
        if theta.shape != (len(EVENT_DATES), len(depth_indices), len(along)):
            raise RuntimeError(
                f"Unexpected line shape for {boundary.box_id} {boundary.boundary}: {theta.shape}"
            )
        normal = boundary.inward_sign * component
        area = dz[None, :, None] * ds[None, None, :]
        valid = np.isfinite(theta) & np.isfinite(normal)
        ovt_signed_cell = np.where(valid, normal * area, np.nan)
        ovt_inflow_cell = np.where(valid, np.maximum(normal, 0.0) * area, np.nan)
        oht_signed_cell = np.where(valid, RHO_CP * normal * theta * area, np.nan)
        oht_inflow_cell = np.where(valid, RHO_CP * np.maximum(normal, 0.0) * theta * area, np.nan)
        expected_count = len(depth_indices) * len(along)
        for i, date in enumerate(EVENT_DATES):
            daily_rows.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "box_id": boundary.box_id,
                    "boundary": boundary.boundary,
                    "component": boundary.component,
                    "positive_normal": boundary.positive_normal,
                    "OVT_signed_Sv": float(np.nansum(ovt_signed_cell[i]) * 1e-6),
                    "OVT_inflow_Sv": float(np.nansum(ovt_inflow_cell[i]) * 1e-6),
                    "OHT_signed_PW": float(np.nansum(oht_signed_cell[i]) * 1e-15),
                    "OHT_inflow_PW": float(np.nansum(oht_inflow_cell[i]) * 1e-15),
                    "valid_cell_count": int(valid[i].sum()),
                    "expected_cell_count": expected_count,
                    "missing_cell_fraction": float(1.0 - valid[i].sum() / expected_count),
                }
            )
        geometry_rows.append(
            {
                "box_id": boundary.box_id,
                "boundary": boundary.boundary,
                "component": boundary.component,
                "positive_normal": boundary.positive_normal,
                "nominal_longitude_degE": boundary.nominal_longitude_degE,
                "nominal_latitude_degN": boundary.nominal_latitude_degN,
                "along_coordinate_name": "latitude" if boundary.component == "uo" else "longitude",
                "along_min_config_deg": boundary.along_min_deg,
                "along_max_config_deg": boundary.along_max_deg,
                "native_along_count": int(len(along)),
                "native_along_first_deg": float(along[0]),
                "native_along_last_deg": float(along[-1]),
                "section_length_m": float(ds.sum()),
                "integration_depth_m": float(dz.sum()),
            }
        )
        stores.append(
            {
                "boundary": boundary,
                "along": along,
                "along_latlon": along_latlon,
                "ds": ds,
                "theta": theta,
                "normal": normal,
                "valid": valid,
                "ovt_signed": ovt_signed_cell,
                "ovt_inflow": ovt_inflow_cell,
                "oht_signed": oht_signed_cell,
                "oht_inflow": oht_inflow_cell,
            }
        )

    max_along = max(len(item["along"]) for item in stores)
    shape = (len(stores), len(EVENT_DATES), len(depth_indices), max_along)

    def full(fill: float = np.nan, dtype: Any = np.float32) -> np.ndarray:
        return np.full(shape, fill, dtype=dtype)

    theta_out, normal_out, valid_out = full(), full(), full(-1, np.int8)
    ovt_out, ovt_in_out, oht_out, oht_in_out = full(), full(), full(), full()
    along_out = np.full((len(stores), max_along), np.nan, dtype=np.float64)
    lat_out, lon_out, ds_out = along_out.copy(), along_out.copy(), along_out.copy()
    for index, item in enumerate(stores):
        count = len(item["along"])
        theta_out[index, :, :, :count] = item["theta"]
        normal_out[index, :, :, :count] = item["normal"]
        valid_out[index, :, :, :count] = item["valid"].astype(np.int8)
        ovt_out[index, :, :, :count] = item["ovt_signed"]
        ovt_in_out[index, :, :, :count] = item["ovt_inflow"]
        oht_out[index, :, :, :count] = item["oht_signed"]
        oht_in_out[index, :, :, :count] = item["oht_inflow"]
        along_out[index, :count] = item["along"]
        lat_out[index, :count], lon_out[index, :count] = item["along_latlon"].T
        ds_out[index, :count] = item["ds"]
    ids = [f"{item['boundary'].box_id}_{item['boundary'].boundary}" for item in stores]
    ds_product = xr.Dataset(
        {
            "thetao_degC": (
                ("boundary_id", "time", "depth", "along"),
                theta_out,
                {"units": "degrees_C"},
            ),
            "normal_velocity_m_s": (
                ("boundary_id", "time", "depth", "along"),
                normal_out,
                {"units": "m s-1", "positive_definition": "into corresponding high-value box"},
            ),
            "valid_cell": (
                ("boundary_id", "time", "depth", "along"),
                valid_out,
                {"units": "1", "fill_value": -1},
            ),
            "OVT_signed_m3s_cell": (
                ("boundary_id", "time", "depth", "along"),
                ovt_out,
                {"units": "m3 s-1"},
            ),
            "OVT_inflow_m3s_cell": (
                ("boundary_id", "time", "depth", "along"),
                ovt_in_out,
                {"units": "m3 s-1"},
            ),
            "OHT_signed_W_cell": (
                ("boundary_id", "time", "depth", "along"),
                oht_out,
                {"units": "W"},
            ),
            "OHT_inflow_W_cell": (
                ("boundary_id", "time", "depth", "along"),
                oht_in_out,
                {"units": "W"},
            ),
            "dz_eff_m": (
                ("depth",),
                dz.astype(np.float64),
                {"units": "m", "definition": "strict partial-cell 0--266 m integration"},
            ),
            "depth_top_m": (("depth",), depth_top.astype(np.float64), {"units": "m"}),
            "depth_bottom_m": (("depth",), depth_bottom.astype(np.float64), {"units": "m"}),
            "along_coordinate_deg": (
                ("boundary_id", "along"),
                along_out.astype(np.float32),
                {"units": "degrees"},
            ),
            "along_latitude_degN": (
                ("boundary_id", "along"),
                lat_out.astype(np.float32),
                {"units": "degrees_north"},
            ),
            "along_longitude_degE": (
                ("boundary_id", "along"),
                lon_out.astype(np.float32),
                {"units": "degrees_east"},
            ),
            "ds_m": (("boundary_id", "along"), ds_out.astype(np.float32), {"units": "m"}),
        },
        coords={
            "boundary_id": ids,
            "time": EVENT_DATES,
            "depth": depth[depth_indices].astype(np.float32),
            "along": np.arange(max_along, dtype=np.int16),
        },
        attrs={
            "positive_transport": "into corresponding high-value box",
            "vertical_integration": "strict 0--266 m with partial deepest native cell",
            "rho0_kg_m3": RHO0,
            "Cp_J_kg_K": CP,
        },
    )
    daily = pd.DataFrame(daily_rows).sort_values(["box_id", "boundary", "date"])
    geometry = pd.DataFrame(geometry_rows).sort_values(["box_id", "boundary"])
    summary = daily.groupby(["box_id", "boundary", "component", "positive_normal"], as_index=False)[
        ["OVT_signed_Sv", "OVT_inflow_Sv", "OHT_signed_PW", "OHT_inflow_PW"]
    ].mean()
    daily_path = OUT / "high_value_box_boundary_transport_daily_20250618_20250901.csv"
    geometry_path = OUT / "high_value_box_boundary_geometry.csv"
    summary_path = OUT / "high_value_box_boundary_transport_event_mean_20250618_20250901.csv"
    nc_path = OUT / "high_value_box_boundary_transport_cell_depth_20250618_20250901.nc"
    daily.to_csv(daily_path, index=False)
    geometry.to_csv(geometry_path, index=False)
    summary.to_csv(summary_path, index=False)
    ds_product.to_netcdf(nc_path)

    expected_rows = len(EVENT_DATES) * len(boundaries)
    if len(daily) != expected_rows or daily["missing_cell_fraction"].max() != 0.0:
        raise RuntimeError("Boundary daily product has missing rows or cells")
    qc = {
        "status": "PASS",
        "dates": [EVENT_DATES[0], EVENT_DATES[-1]],
        "days": len(EVENT_DATES),
        "boundary_count": len(boundaries),
        "expected_daily_rows": expected_rows,
        "actual_daily_rows": int(len(daily)),
        "strict_integration_depth_m": float(dz.sum()),
        "deepest_native_center_m": float(depth[depth_indices[-1]]),
        "deepest_partial_layer_top_m": float(depth_top[-1]),
        "deepest_partial_layer_bottom_m": float(min(depth_bottom[-1], TARGET_DEPTH_M)),
        "max_missing_cell_fraction": float(daily["missing_cell_fraction"].max()),
        "inflow_ovt_nonnegative": bool((daily["OVT_inflow_Sv"] >= -1e-12).all()),
        "inflow_oht_nonnegative": bool((daily["OHT_inflow_PW"] >= -1e-12).all()),
        "sources": {
            "monthly_thetao": [str(item[1]) for item in raw_sources],
            "monthly_uo_vo": [str(item[2]) for item in raw_sources],
        },
        "products": {
            "daily": str(daily_path),
            "geometry": str(geometry_path),
            "event_mean": str(summary_path),
            "cell_depth": str(nc_path),
        },
        "boundaries": [asdict(item) for item in boundaries],
    }
    (OUT / "high_value_box_boundary_transport_qc.json").write_text(
        json.dumps(qc, indent=2, default=_json_default), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
