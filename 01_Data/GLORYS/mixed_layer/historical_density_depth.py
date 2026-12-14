"""Build a historical event-window H_rho_1Ceq input with the qualified MLD core.

This is an I/O wrapper only: H1 and density-crossing mathematics are imported
directly from the current qualified MLD implementation.  It writes the
one-day pre-event H buffer required by the unchanged Heat Budget tendency.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
spec = importlib.util.spec_from_file_location("r145_config", PAPER / "config.py")
assert spec and spec.loader
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)

density_spec = importlib.util.spec_from_file_location(
    "qualified_density_mld", HERE / "density_1C_equiv_summer" / "calc.py"
)
assert density_spec and density_spec.loader
density = importlib.util.module_from_spec(density_spec)
density_spec.loader.exec_module(density)


def historical_theta_path(year: int) -> Path:
    return (
        config.GLORYS_MLD_0_266_ROOT
        / str(year)
        / f"CMEMS_thetao_{year}_0_300m_FullYear_120E240E_20N60N.nc"
    )


def historical_so_path(year: int, month: int) -> Path:
    return config.GLORYS_HISTORICAL_SO_ROOT / config.GLORYS_HISTORICAL_SO_MONTHLY_PATTERN.format(
        year=year, month=month
    )


def _canonical(ds: xr.Dataset) -> xr.Dataset:
    return density.canonical(ds)


def build(year: int, start: pd.Timestamp, end: pd.Timestamp, output: Path, qc_dir: Path) -> None:
    expected = pd.date_range(start, end, freq="D")
    theta_path = historical_theta_path(year)
    if not theta_path.is_file():
        raise FileNotFoundError(theta_path)
    chunks: list[xr.Dataset] = []
    sources: list[dict[str, str]] = []
    for period in pd.period_range(start, end, freq="M"):
        month_start = max(start, period.start_time.normalize())
        month_end = min(end, period.end_time.normalize())
        so_path = historical_so_path(year, period.month)
        if not so_path.is_file():
            raise FileNotFoundError(so_path)
        with xr.open_dataset(theta_path) as traw, xr.open_dataset(so_path) as sraw:
            theta = _canonical(traw[["thetao"]]).sel(
                time=slice(month_start, month_end),
                lat=slice(config.REGION_LAT_MIN, config.REGION_LAT_MAX),
                lon=slice(config.REGION_LON_MIN, config.REGION_LON_MAX),
            )
            salt = _canonical(sraw[["so"]]).sel(
                time=theta.time, lat=theta.lat, lon=theta.lon, depth=theta.depth
            )
            dates = pd.DatetimeIndex(theta.time.values).normalize()
            required = pd.date_range(month_start, month_end, freq="D")
            if not dates.equals(required) or not np.array_equal(
                theta.time.values, salt.time.values
            ):
                raise ValueError(f"thetao/so time mismatch in {year}-{period.month:02d}")
            for coord in ("lat", "lon", "depth"):
                if not np.array_equal(theta[coord].values, salt[coord].values):
                    raise ValueError(f"thetao/so {coord} mismatch in {year}-{period.month:02d}")
            z, lat, lon = (np.asarray(theta[x].values, float) for x in ("depth", "lat", "lon"))
            tv, sv = theta.thetao.load().values, salt.so.load().values
            shape = (len(dates), len(lat), len(lon))
            floats = {
                n: np.full(shape, np.nan, dtype="f4")
                for n in ("H_T1", "H_rho_1Ceq", "delta_H", "Delta_sigma_1C", "sigma0_surface")
            }
            flags = {
                n: np.zeros(shape, dtype="i1")
                for n in (
                    "ht1_crossing_found",
                    "ht1_valid_ocean",
                    "ht1_no_crossing",
                    "rho_crossing_found",
                    "rho_bracket_valid",
                    "rho_surface_nan",
                    "rho_threshold_nan",
                    "rho_insufficient_profile",
                    "rho_no_crossing",
                )
            }
            for index in range(len(dates)):
                h1 = density.production_mld.profile_diagnostic(np.asarray(tv[index], float), z)
                rho = density.density_mld(
                    np.asarray(tv[index], float), np.asarray(sv[index], float), z, lat, lon
                )
                floats["H_T1"][index] = h1["H1"]
                floats["H_rho_1Ceq"][index] = rho["H_rho_1Ceq"]
                floats["delta_H"][index] = rho["H_rho_1Ceq"] - h1["H1"]
                floats["Delta_sigma_1C"][index] = rho["Delta_sigma_1C"]
                floats["sigma0_surface"][index] = rho["sigma0_surface"]
                flags["ht1_crossing_found"][index] = h1["h1_crossing_found"]
                flags["ht1_valid_ocean"][index] = h1["valid_ocean"]
                flags["ht1_no_crossing"][index] = h1["valid_ocean"].astype(bool) & ~h1[
                    "h1_crossing_found"
                ].astype(bool)
                for name in tuple(rho)[3:9]:
                    flags[name][index] = rho[name]
            chunks.append(
                xr.Dataset(
                    {
                        **{n: (("time", "lat", "lon"), v) for n, v in floats.items()},
                        **{n: (("time", "lat", "lon"), v) for n, v in flags.items()},
                    },
                    coords={"time": dates, "lat": lat, "lon": lon},
                )
            )
            sources.append(
                {
                    "month": f"{year}-{period.month:02d}",
                    "thetao": str(theta_path),
                    "so": str(so_path),
                }
            )
            print(f"processed {year}-{period.month:02d}", flush=True)
    ds = xr.concat(chunks, dim="time").sortby("time")
    if not pd.DatetimeIndex(ds.time.values).equals(expected):
        raise RuntimeError("historical H_rho output dates do not equal requested buffer window")
    area, mask, bathy, static_meta = density.production_mld.read_official_static_grid(
        config.GLORYS_STATIC_GRID_ROOT, ds.lat.values, ds.lon.values
    )
    if not np.array_equal(mask == 1, ds.ht1_valid_ocean.values.any(axis=0).astype(bool)):
        raise RuntimeError("official surface mask does not match valid theta profiles")
    ds["cell_area_m2"] = (("lat", "lon"), area.astype("f4"))
    ds["official_surface_ocean_mask"] = (("lat", "lon"), mask.astype("i1"))
    ds["bathymetry_m"] = (("lat", "lon"), bathy.astype("f4"))
    ds.attrs.update(
        title="Historical event-window surface-based 1 C-equivalent density MLD",
        period=f"{start:%Y-%m-%d} through {end:%Y-%m-%d}",
        region="145-180E, 32-45N",
        h_rho_definition="Imported verbatim from density_1C_equiv_summer.density_mld",
        h_t1_definition="Imported verbatim from 01_MLD_DIAGNOSTIC.calc.profile_diagnostic",
        thermodynamics="TEOS-10: so Practical Salinity, thetao potential temperature, gsw SA_from_SP/CT_from_pt/sigma0",
        **static_meta,
    )
    for name in ("H_T1", "H_rho_1Ceq", "delta_H"):
        ds[name].attrs["units"] = "m"
    for name in ("Delta_sigma_1C", "sigma0_surface"):
        ds[name].attrs["units"] = "kg m-3"
    ds.cell_area_m2.attrs["units"] = "m2"
    output.parent.mkdir(parents=True, exist_ok=True)
    encoding = {
        name: {"zlib": True, "complevel": 4, "dtype": "f4"}
        for name in (
            "H_T1",
            "H_rho_1Ceq",
            "delta_H",
            "Delta_sigma_1C",
            "sigma0_surface",
            "cell_area_m2",
            "bathymetry_m",
        )
    }
    encoding |= {name: {"zlib": True, "complevel": 4, "dtype": "i1"} for name in flags}
    encoding["official_surface_ocean_mask"] = {"zlib": True, "complevel": 4, "dtype": "i1"}
    ds.to_netcdf(output, encoding=encoding)
    qc_dir.mkdir(parents=True, exist_ok=True)
    qc_dir.joinpath("mld_source_files.json").write_text(
        json.dumps(sources, indent=2), encoding="utf-8"
    )
    h = np.asarray(ds.H_rho_1Ceq.values, float)
    valid = np.isfinite(h)
    summary = {
        "year": year,
        "requested_dates": [str(start.date()), str(end.date())],
        "output_day_count": int(ds.sizes["time"]),
        "finite_fraction": float(valid.mean()),
        "min_m": float(np.nanmin(h)),
        "median_m": float(np.nanmedian(h)),
        "p95_m": float(np.nanpercentile(h, 95)),
        "p99_m": float(np.nanpercentile(h, 99)),
        "max_m": float(np.nanmax(h)),
    }
    qc_dir.joinpath("mld_basic_qc.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("WROTE", output, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qc-dir", type=Path, required=True)
    args = parser.parse_args()
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    if start.year != args.year or end.year != args.year or end < start:
        raise ValueError("year, start, and end must describe one non-empty calendar-year window")
    build(args.year, start, end, args.output, args.qc_dir)


if __name__ == "__main__":
    main()
