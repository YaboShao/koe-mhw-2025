"""Assemble existing daily HADV and surface-current products for animation.

This module does not recalculate the heat budget or detect MHWs.  It reads the
audited 2025/anomaly heat-budget fields and the layer-resolved transport library
to make one standard daily plotting product for 1 April--1 September 2025.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
OUT = HERE / "intermediate"
QC = HERE / "qc"
DATES = pd.date_range("2025-04-01", "2025-09-01", freq="D")
HEAT_RAW = PAPER / "02_HEAT_BUDGET" / "HB_Hrho1Ceq_202504_202509" / "intermediate" / "daily_2d"
HEAT_ANOM = PAPER / "02_HEAT_BUDGET" / "HB_clim_Hrho_0401_0910" / "anomaly_2025" / "daily_2d"
LAYER_LIBRARY = Path(str(__import__("analysis_paths").product_path("face_transport")))
U_RAW = "OVT_u_eastward_m3s_layer"
V_RAW = "OVT_v_northward_m3s_layer"
U_CLIM = "OVT_u_eastward_m3s_climatology_layer"
V_CLIM = "OVT_v_northward_m3s_climatology_layer"


def heat_path(root: Path, date: pd.Timestamp, anomaly: bool) -> Path:
    stem = "HB_daily_2d_Hrho1Ceq_anomaly_" if anomaly else "HB_daily_2d_Hrho1Ceq_"
    return root / f"{stem}{date:%Y%m%d}.nc"


def read_hadv(root: Path, anomaly: bool) -> xr.DataArray:
    parts: list[xr.DataArray] = []
    missing: list[str] = []
    for date in DATES:
        path = heat_path(root, date, anomaly)
        if not path.is_file():
            missing.append(str(path))
            continue
        with xr.open_dataset(path) as ds:
            parts.append(ds["HADV"].isel(time=0).expand_dims(time=[date]).load())
    if missing:
        raise FileNotFoundError("Missing HADV products:\n" + "\n".join(missing))
    result = xr.concat(parts, dim="time")
    if not pd.DatetimeIndex(result.time.values).equals(DATES):
        raise RuntimeError("HADV dates are not an exact daily 1 Apr--1 Sep series")
    return result.astype("float32")


def library_paths(kind: str) -> list[Path]:
    directory = LAYER_LIBRARY / ("raw_2025" if kind == "raw" else "climatology_1994_2023")
    files = sorted(directory.glob("*.nc"))
    if len(files) != 6:
        raise RuntimeError(f"Expected six monthly {kind} layer-library files, found {len(files)}")
    return files


def read_surface_component(kind: str, variable: str) -> xr.DataArray:
    pieces: list[xr.DataArray] = []
    for path in library_paths(kind):
        with xr.open_dataset(path) as ds:
            part = ds[variable].isel(depth=0).load()
        pieces.append(part)
    transport = xr.concat(pieces, dim="time").sortby("time").sel(time=DATES)
    if not pd.DatetimeIndex(transport.time.values).equals(DATES):
        raise RuntimeError(f"Surface {variable} dates are incomplete")
    with xr.open_dataset(library_paths("raw")[0]) as geo:
        dz = float(geo["dz_eff_m"].isel(depth=0))
        metric = geo["ds_u_m" if variable.startswith("OVT_u") else "ds_v_m"].load()
    return (transport / (dz * metric)).astype("float32")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    QC.mkdir(parents=True, exist_ok=True)

    hadv_raw = read_hadv(HEAT_RAW, anomaly=False)
    hadv_anomaly = read_hadv(HEAT_ANOM, anomaly=True)
    u_raw = read_surface_component("raw", U_RAW).rename({"latitude": "lat", "longitude": "lon"})
    v_raw = read_surface_component("raw", V_RAW).rename({"latitude": "lat", "longitude": "lon"})
    u_clim = read_surface_component("climatology", U_CLIM).rename(
        {"latitude": "lat", "longitude": "lon"}
    )
    v_clim = read_surface_component("climatology", V_CLIM).rename(
        {"latitude": "lat", "longitude": "lon"}
    )

    # Both products describe exactly the formal study domain.  Enforce coordinate
    # alignment rather than silently interpolating a field for a presentation.
    for name, field in {"u_raw": u_raw, "v_raw": v_raw, "u_clim": u_clim, "v_clim": v_clim}.items():
        if not np.allclose(field.lat.values, hadv_raw.lat.values) or not np.allclose(
            field.lon.values, hadv_raw.lon.values
        ):
            raise RuntimeError(f"{name} grid differs from the heat-budget grid")

    ds = xr.Dataset(
        {
            "HADV_raw": hadv_raw,
            "HADV_anomaly": hadv_anomaly,
            "u_current_raw": u_raw,
            "v_current_raw": v_raw,
            "u_current_anomaly": (u_raw - u_clim).astype("float32"),
            "v_current_anomaly": (v_raw - v_clim).astype("float32"),
        }
    )
    ds["speed_current_raw"] = np.hypot(ds.u_current_raw, ds.v_current_raw).astype("float32")
    ds["speed_current_anomaly"] = (
        np.hypot(ds.u_current_raw, ds.v_current_raw) - np.hypot(u_clim, v_clim)
    ).astype("float32")
    ds.attrs.update(
        {
            "period": "2025-04-01 to 2025-09-01 inclusive",
            "study_domain": "145-180E, 32-45N",
            "hadv_raw": "existing 2025 mixed-layer heat-budget HADV product",
            "hadv_anomaly": "2025 HADV minus 1994-2023 same-calendar-day heat-budget climatology",
            "surface_current": "shallowest native layer-centre current, reconstructed from audited layer-resolved transport library",
            "surface_current_anomaly": "2025 vector minus 1994-2023 same-calendar-day component climatology; speed anomaly is the difference of vector magnitudes",
            "high_value_boxes": "western: 156-164E,37-43N; eastern: 166.5-176E,37-41N",
        }
    )
    for name in ds.data_vars:
        ds[name].attrs["units"] = "degC day-1" if name.startswith("HADV") else "m s-1"
    output = OUT / "daily_hadv_surface_current_raw_anomaly_20250401_20250901.nc"
    encoding = {name: {"zlib": True, "complevel": 4, "dtype": "float32"} for name in ds.data_vars}
    ds.to_netcdf(output, encoding=encoding)

    finite = {name: float(np.isfinite(ds[name].values).mean()) for name in ds.data_vars}
    report = {
        "status": "PASS",
        "output": str(output),
        "days": int(ds.sizes["time"]),
        "date_start": str(pd.Timestamp(ds.time.values[0]).date()),
        "date_end": str(pd.Timestamp(ds.time.values[-1]).date()),
        "grid": {"lat": int(ds.sizes["lat"]), "lon": int(ds.sizes["lon"])},
        "finite_fraction": finite,
    }
    if min(finite.values()) <= 0.99:
        raise RuntimeError("At least one animation input has <=99% finite coverage")
    (QC / "calculation_qc.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
