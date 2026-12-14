"""Independent JJAS 2025 surface-based 1 C-equivalent density MLD experiment."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import gsw
import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
INTERMEDIATE, QC = HERE / "intermediate", HERE / "qc"
START, END = pd.Timestamp("2025-06-01"), pd.Timestamp("2025-09-30")
LON_MIN, LON_MAX, LAT_MIN, LAT_MAX = 145.0, 180.0, 32.0, 45.0
from ocean_inputs import temperature_paths, salinity_path, open_temperature_month

STATIC = Path(str(__import__("analysis_paths").raw_path("glorys_static") / ""))

OUT = INTERMEDIATE / "mld_density_1Ceq_summer_20250601_20250930.nc"
OVERALL_PERIOD_LABEL = "JJAS_2025"

spec = importlib.util.spec_from_file_location("production_mld", PARENT / "calc.py")
assert spec and spec.loader
production_mld = importlib.util.module_from_spec(spec)
spec.loader.exec_module(production_mld)


def canonical(raw: xr.Dataset) -> xr.Dataset:
    return production_mld.canonicalize(raw)


def qstats(values: np.ndarray, prefix: str = "") -> dict[str, float | int]:
    a = np.asarray(values, float)
    a = a[np.isfinite(a)]
    result: dict[str, float | int] = {f"{prefix}count": int(a.size)}
    for name, fun in (
        ("min", np.min),
        ("median", np.median),
        ("mean", np.mean),
        ("p90", lambda x: np.percentile(x, 90)),
        ("p95", lambda x: np.percentile(x, 95)),
        ("p99", lambda x: np.percentile(x, 99)),
        ("max", np.max),
    ):
        result[f"{prefix}{name}"] = float(fun(a)) if a.size else np.nan
    return result


from eq02_density_mld import density_mld


def monthly_paths(month: str) -> tuple[Path, Path]:
    return temperature_paths(month), salinity_path(month)


def main() -> None:
    INTERMEDIATE.mkdir(parents=True, exist_ok=True)
    QC.mkdir(parents=True, exist_ok=True)
    chunks: list[xr.Dataset] = []
    sources = []
    metadata = {}
    for period in pd.period_range(START, END, freq="M"):
        month = period.strftime("%Y%m")
        tpath, spath = monthly_paths(month)
        if not all(p.is_file() for p in tpath) or not spath.is_file():
            raise FileNotFoundError((tpath, spath))
        with open_temperature_month(
            month, (LAT_MIN, LAT_MAX), (LON_MIN, LON_MAX)
        ) as traw, xr.open_dataset(spath) as sraw:
            if not metadata:
                for name, raw, var in (("thetao", traw, "thetao"), ("so", sraw, "so")):
                    metadata[name] = {
                        "path": str(tpath if name == "thetao" else spath),
                        "dimensions": dict(raw.sizes),
                        "variable": var,
                        "attrs": {k: str(v) for k, v in raw[var].attrs.items()},
                        "fill_value": str(raw[var].encoding.get("_FillValue")),
                        "coordinates": {
                            k: {
                                "attrs": {a: str(b) for a, b in raw[k].attrs.items()},
                                "shape": list(raw[k].shape),
                            }
                            for k in raw.coords
                        },
                    }
            theta_ds = canonical(traw[["thetao"]]).sel(
                time=slice(START, END), lat=slice(LAT_MIN, LAT_MAX), lon=slice(LON_MIN, LON_MAX)
            )
            salt_ds = canonical(sraw[["so"]]).sel(
                lat=theta_ds.lat, lon=theta_ds.lon, depth=theta_ds.depth, time=theta_ds.time
            )
            dates = pd.DatetimeIndex(theta_ds.time.values).normalize()
            expected = pd.date_range(max(START, dates.min()), min(END, dates.max()), freq="D")
            if not dates.equals(expected) or not np.array_equal(
                theta_ds.time.values, salt_ds.time.values
            ):
                raise ValueError(f"time mismatch {month}")
            depth, lat, lon = (np.asarray(theta_ds[x], float) for x in ("depth", "lat", "lon"))
            theta_all, salt_all = theta_ds.thetao.load(), salt_ds.so.load()
            nt, ny, nx = theta_all.shape[0], lat.size, lon.size
            names = ("H_T1", "H_rho_1Ceq", "delta_H", "Delta_sigma_1C", "sigma0_surface")
            f = {n: np.full((nt, ny, nx), np.nan, "f4") for n in names}
            flags = {
                n: np.zeros((nt, ny, nx), "i1")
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
            for i in range(nt):
                theta, salt = np.asarray(theta_all.isel(time=i), float), np.asarray(
                    salt_all.isel(time=i), float
                )
                h1 = production_mld.profile_diagnostic(theta, depth)
                rho = density_mld(theta, salt, depth, lat, lon)
                f["H_T1"][i] = h1["H1"]
                f["H_rho_1Ceq"][i] = rho["H_rho_1Ceq"]
                f["delta_H"][i] = rho["H_rho_1Ceq"] - h1["H1"]
                f["Delta_sigma_1C"][i] = rho["Delta_sigma_1C"]
                f["sigma0_surface"][i] = rho["sigma0_surface"]
                flags["ht1_crossing_found"][i] = h1["h1_crossing_found"]
                flags["ht1_valid_ocean"][i] = h1["valid_ocean"]
                flags["ht1_no_crossing"][i] = h1["valid_ocean"].astype(bool) & ~h1[
                    "h1_crossing_found"
                ].astype(bool)
                for n in tuple(rho)[3:9]:
                    flags[n][i] = rho[n]
            chunks.append(
                xr.Dataset(
                    {
                        **{n: (("time", "lat", "lon"), v) for n, v in f.items()},
                        **{n: (("time", "lat", "lon"), v) for n, v in flags.items()},
                    },
                    coords={"time": dates, "lat": lat, "lon": lon},
                )
            )
            sources += [{"month": month, "thetao": str(tpath), "so": str(spath)}]
            print("processed", month, flush=True)
    ds = xr.concat(chunks, "time").sortby("time")
    area, mask, bathy, static_meta = production_mld.read_official_static_grid(
        STATIC, ds.lat.values, ds.lon.values
    )
    if not np.array_equal(mask == 1, ds.ht1_valid_ocean.values.any(0).astype(bool)):
        raise RuntimeError("official mask mismatch")
    ds["cell_area_m2"] = (("lat", "lon"), area.astype("f4"))
    ds["official_surface_ocean_mask"] = (("lat", "lon"), mask.astype("i1"))
    ds["bathymetry_m"] = (("lat", "lon"), bathy.astype("f4"))
    ds.attrs.update(
        title="Independent JJAS 2025 surface-based 1 C-equivalent density MLD experiment",
        period="2025-06-01 through 2025-09-30",
        region="145-180E, 32-45N",
        h_t1_definition="production profile_diagnostic H1: shallowest finite thetao; first thetao <= T_ref - 1 C; linear interpolation; no crossing = NaN",
        h_rho_definition="same reference index; first sigma0(S(z),theta(z)) >= sigma0_ref + [sigma0(S_ref,theta_ref-1 C)-sigma0_ref]; linear interpolation; no crossing = NaN",
        thermodynamics="so treated as Practical Salinity from metadata; thetao treated as potential temperature; SA_from_SP, CT_from_pt, sigma0 using gsw",
        gsw_version=gsw.__version__,
        pressure="gsw.p_from_z(-depth_m, latitude)",
        **static_meta,
    )
    for n in ("H_T1", "H_rho_1Ceq", "delta_H"):
        ds[n].attrs["units"] = "m"
    for n in ("Delta_sigma_1C", "sigma0_surface"):
        ds[n].attrs["units"] = "kg m-3"
    ds.cell_area_m2.attrs["units"] = "m2"
    ds.to_netcdf(
        OUT,
        encoding={
            n: {"zlib": True, "complevel": 4, "dtype": "f4"}
            for n in (
                "H_T1",
                "H_rho_1Ceq",
                "delta_H",
                "Delta_sigma_1C",
                "sigma0_surface",
                "cell_area_m2",
                "bathymetry_m",
            )
        }
        | {n: {"zlib": True, "complevel": 4, "dtype": "i1"} for n in flags}
        | {"official_surface_ocean_mask": {"zlib": True, "complevel": 4, "dtype": "i1"}},
    )
    make_tables(ds)
    (QC / "source_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (QC / "source_files.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")
    print("PASS", OUT, flush=True)


def make_tables(ds: xr.Dataset) -> None:
    dates = pd.DatetimeIndex(ds.time.values)
    area = ds.cell_area_m2.values.astype(float)
    total = area.sum()
    rows = []
    metric = []
    daily = []
    periods = [
        (period.strftime("%Y-%m"), (dates.year == period.year) & (dates.month == period.month))
        for period in pd.PeriodIndex(dates, freq="M").unique()
    ]
    periods.append((OVERALL_PERIOD_LABEL, np.ones(len(dates), bool)))
    for label, select in periods:
        for name, nocross in (("H_T1", "ht1_no_crossing"), ("H_rho_1Ceq", "rho_no_crossing")):
            values = ds[name].values[select]
            valid = ds.ht1_valid_ocean.values[select].astype(bool)
            rows.append(
                {
                    "period": label,
                    "variable": name,
                    "finite_fraction": float(np.isfinite(values).sum() / valid.sum()),
                    "nan_fraction": float(np.isnan(values).sum() / valid.sum()),
                    "no_crossing_fraction": float(ds[nocross].values[select].sum() / valid.sum()),
                    **qstats(values),
                }
            )
        common = np.isfinite(ds.H_T1.values[select]) & np.isfinite(ds.H_rho_1Ceq.values[select])
        d = ds.delta_H.values[select][common]
        a = ds.cell_area_m2.values[None][np.broadcast_to(common, common.shape)] if False else None
        metric.append(
            {
                "period": label,
                "common_valid_grid_days": int(common.sum()),
                "paired_valid_fraction_of_valid_ocean": float(
                    common.sum() / ds.ht1_valid_ocean.values[select].sum()
                ),
                "bias_m": float(d.mean()),
                "median_bias_m": float(np.median(d)),
                "MAE_m": float(np.abs(d).mean()),
                "RMSE_m": float(np.sqrt(np.mean(d * d))),
                "Pearson_r": float(
                    np.corrcoef(
                        ds.H_T1.values[select][common], ds.H_rho_1Ceq.values[select][common]
                    )[0, 1]
                ),
                "Spearman_r": float(
                    pd.Series(ds.H_T1.values[select][common]).corr(
                        pd.Series(ds.H_rho_1Ceq.values[select][common]), method="spearman"
                    )
                ),
                "abs_delta_le_2m_fraction": float((np.abs(d) <= 2).mean()),
                "abs_delta_le_5m_fraction": float((np.abs(d) <= 5).mean()),
                "abs_delta_le_10m_fraction": float((np.abs(d) <= 10).mean()),
            }
        )
        rows.append(
            {
                "period": label,
                "variable": "Delta_sigma_1C",
                "finite_fraction": float(np.isfinite(ds.Delta_sigma_1C.values[select]).mean()),
                **qstats(ds.Delta_sigma_1C.values[select]),
            }
        )
    for i, date in enumerate(dates):
        r = {"date": date.strftime("%Y-%m-%d")}
        for name in ("H_T1", "H_rho_1Ceq"):
            v = ds[name].values[i]
            ok = np.isfinite(v)
            r[f"{name}_area_mean_m"] = (
                float((v[ok] * area[ok]).sum() / area[ok].sum()) if ok.any() else np.nan
            )
            r[f"{name}_valid_area_fraction"] = float(area[ok].sum() / total)
        r["delta_H_area_mean_m"] = r["H_rho_1Ceq_area_mean_m"] - r["H_T1_area_mean_m"]
        daily.append(r)
    common = np.isfinite(ds.H_T1.values) & np.isfinite(ds.H_rho_1Ceq.values)
    # salinity at H_T1 is recorded by interpolation in a dedicated follow-up field only if needed
    pd.DataFrame(rows).to_csv(QC / "summer_density_basic_qc.csv", index=False)
    pd.DataFrame(metric).to_csv(QC / "summer_Hrho_vs_HT1_metrics.csv", index=False)
    pd.DataFrame(daily).to_csv(INTERMEDIATE / "daily_area_weighted_density_mld.csv", index=False)


if __name__ == "__main__":
    main()
