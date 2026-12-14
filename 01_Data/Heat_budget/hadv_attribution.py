"""Year-wise, four-physical-term HADV attribution using production operators.

All inputs are read-only. A reproduces historical 28/current 36 depth support;
B uses 36 levels in every year. Both use each year's saved formal H.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter
import warnings

sys.dont_write_bytecode = True
import netCDF4 as nc
import numpy as np
import pandas as pd
import xarray as xr
from hadv_attribution_context import (
    BASE_QC,
    QC,
    OUT,
    TABLES,
    RUN_VERSION,
    BACKGROUND_CACHE,
    HERE,
    PAPER,
    RAW,
)

from eq08_advection_anomaly import advection_products, contribution_anomaly

PROJECT = HERE.parent
HB = PAPER / "02_HEAT_BUDGET"
OLD = HERE / "previous_inputs"
MLD = (
    PAPER
    / "01_MLD_DIAGNOSTIC"
    / "density_1C_equiv_202412_202509"
    / "intermediate"
    / "mld_density_1Ceq_20241201_20250930.nc"
)
spec = importlib.util.spec_from_file_location("exact_hadv_production", HB / "calc.py")
production = importlib.util.module_from_spec(spec)
spec.loader.exec_module(production)
cfg = production.config
YEARS = (*range(1994, 2024), 2025)
DATES = pd.date_range("2025-04-01", "2025-06-17")
TERMS = ("BASE_X", "BASE_Y", "DYN_X", "DYN_Y", "THERM_X", "THERM_Y", "NONLINEAR_X", "NONLINEAR_Y")
PHYSICAL = ("BASE", "DYN", "THERM", "NONLINEAR")
ROUTES = ("A", "B")
# Declared before any trial. Numerical closure and saved-float32 reproduction
# are different gates; neither accepts a residual of physical magnitude.
ALGEBRA_TOL_C_S = 1e-17
CLOSURE_TOL_C_DAY = 1e-11
SAVED_TOL_C_DAY = 1e-6
CUMULATIVE_SAVED_TOL_C = 1e-6


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def rawfile(year, month, kind):
    return RAW / kind / f"CMEMS_{kind}_{year}{month:02d}_0_to_1062m_120E240E_20N60N.nc"


def historical_file(year, date):
    folder = "HB_clim_Hrho_0401_0910" if date.month in (4, 5) else "HB_clim_Hrho_0601_0617"
    return (
        HB
        / folder
        / "yearly_daily"
        / str(year)
        / "intermediate"
        / "daily_2d"
        / f"HB_daily_2d_Hrho1Ceq_{year}{date:%m%d}.nc"
    )


def formal_file(date, kind):
    if kind == "actual":
        return (
            HB
            / "HB_Hrho1Ceq_202504_202509"
            / "intermediate"
            / "daily_2d"
            / f"HB_daily_2d_Hrho1Ceq_{date:%Y%m%d}.nc"
        )
    folder, stem = (
        ("climatology_daily", "climatology") if kind == "clim" else ("anomaly_2025", "anomaly")
    )
    return (
        HB
        / "HB_clim_Hrho_0401_0910"
        / folder
        / "daily_2d"
        / f"HB_daily_2d_Hrho1Ceq_{stem}_{date:%Y%m%d}.nc"
    )


@lru_cache(maxsize=1)
def grid():
    with nc.Dataset(rawfile(1994, 4, "thetao")) as ds:
        z = np.asarray(ds["depth"][:], float)
        la, lo = (np.asarray(ds[n][:], float) for n in ("latitude", "longitude"))
    js = slice(int(np.searchsorted(la, 30)), int(np.searchsorted(la, 47, side="right")))
    ii = slice(int(np.searchsorted(lo, 143)), int(np.searchsorted(lo, 182, side="right")))
    lat, lon = la[js], lo[ii]
    jj = np.flatnonzero((lat >= 32) & (lat <= 45))
    kk = np.flatnonzero((lon >= 145) & (lon <= 180))
    if len(z) != 36 or not np.isclose(z[27], 266.0403):
        raise RuntimeError("Unexpected production depth support")
    with xr.open_dataset(MLD) as ds:
        if not (np.array_equal(lat[jj], ds.lat) and np.array_equal(lon[kk], ds.lon)):
            raise RuntimeError("Frozen H / raw target grid mismatch")
    return dict(z=z, lat=lat, lon=lon, js=js, ins=ii, jj=jj, ii=kk)


def read(ds, name, day, g):
    # Match production's xarray CF decoding exactly. NetCDF4's default masked
    # reader ALSO masks valid_min/max excursions; xarray production does not.
    # Some real CMEMS velocities exceed those metadata extrema. They are not
    # source _FillValue/missing_value and must remain in the formal calculation.
    if ds.attrs.get("exact_hadv_parent_subset") == "true":
        return ds[name].isel(time=0).values.astype(float)
    # Source files store a complete native day in one HDF5 chunk. Reading that
    # chunk contiguously avoids many small mechanical-disk hyperslab reads.
    # CF decoding is elementwise and unchanged; crop after the contiguous read.
    return ds[name].isel(time=day - 1).values[:, g["js"], g["ins"]].astype(float)


def integral(a, z, H, g):
    cropped = a[:, g["jj"]][:, :, g["ii"]]
    return production.layer_integral(cropped[None], z, H[None])[0] / H * production.DAY


def stats(error):
    a = np.asarray(error)[np.isfinite(error)]
    if not a.size:
        raise RuntimeError("QC comparison has no valid values")
    return dict(
        n=int(a.size),
        mean=float(a.mean()),
        rmse=float(np.sqrt(np.mean(a * a))),
        p95_abs=float(np.quantile(abs(a), 0.95)),
        max_abs=float(np.max(abs(a))),
    )


def compare(a, b):
    return {**stats(a - b), "mask_mismatch": int(np.count_nonzero(np.isfinite(a) ^ np.isfinite(b)))}


def reusable_year_components(year, date, Tb, Ub, Vb, T, U, V, H, tds, vds):
    """Reuse completed components only when the actual scientific inputs agree.

    The only v1/v2 reader difference was valid_min/max masking. Reject reuse
    if any such excursion exists anywhere in this record's parent 3-D grid.
    Require identical primitive means and H as well; no tolerance is used.
    """
    old = HERE / "intermediate" / "yearly" / str(year) / f"{date:%m%d}.nc"
    qpath = BASE_QC / "yearly" / str(year) / f"{date:%m%d}.json"
    clim = HERE / "intermediate" / "climatology_3d" / f"{date:%m%d}.nc"
    if not (old.is_file() and qpath.is_file() and clim.is_file()):
        return None
    q = json.loads(qpath.read_text(encoding="utf-8"))
    if q.get("status") != "PASS":
        return None
    for source, name, a in ((tds, "thetao", T), (vds, "uo", U), (vds, "vo", V)):
        variable = source[name]
        if variable.attrs.get("_Unsigned"):
            return None
        if not np.issubdtype(variable.encoding.get("dtype", np.dtype("float64")), np.integer):
            return None
        scale = variable.encoding.get("scale_factor", 1.0)
        offset = variable.encoding.get("add_offset", 0.0)
        packed = np.rint((a - offset) / scale)
        if "valid_min" in variable.attrs and np.any(packed < variable.attrs["valid_min"]):
            return None
        if "valid_max" in variable.attrs and np.any(packed > variable.attrs["valid_max"]):
            return None
    with xr.open_dataset(clim) as ds:
        if not all(
            np.array_equal(value, ds[name].values, equal_nan=True)
            for name, value in zip(("T", "u", "v"), (Tb, Ub, Vb))
        ):
            return None
    with xr.open_dataset(old) as ds:
        if not np.array_equal(H, ds.H.values, equal_nan=True):
            return None
        return dict(path=str(old), components=ds.components.values.copy())


def save_nc(ds, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.nc")
    ds.to_netcdf(tmp, encoding={n: {"zlib": True, "complevel": 1} for n in ds.data_vars})
    tmp.replace(path)
    if all(n in ds for n in ("T", "u", "v")) and path.parent.name == "climatology_3d":
        save_climatology_arrays(ds, path.stem)


def save_climatology_arrays(ds, stem):
    """Shared uncompressed views avoid repeated decoding of the same mean."""
    folder = BACKGROUND_CACHE
    folder.mkdir(parents=True, exist_ok=True)
    for name, values in [
        ("primitives", np.stack([ds[n].values for n in ("T", "u", "v")])),
        ("gradients", np.stack(production.gradients(ds.T.values, ds.lat.values, ds.lon.values))),
    ]:
        path = folder / f"{stem}_{name}.npy"
        if path.exists():
            continue
        temp = path.with_suffix(".tmp.npy")
        np.save(temp, values)
        temp.replace(path)


def preflight():
    """Metadata completeness and protected-code hashes, before computation."""
    g = grid()
    missing = []
    files = []
    for y in YEARS:
        for m in (4, 5, 6):
            for kind in ("thetao", "uo_vo"):
                p = rawfile(y, m, kind)
                if not p.is_file():
                    missing.append(str(p))
                    continue
                with nc.Dataset(p) as ds:
                    for name, v in [
                        ("depth", g["z"]),
                        ("latitude", g["lat"]),
                        ("longitude", g["lon"]),
                    ]:
                        a = np.asarray(ds[name][:], float)
                        if name == "latitude":
                            a = a[g["js"]]
                        if name == "longitude":
                            a = a[g["ins"]]
                        if not np.array_equal(a, v):
                            raise RuntimeError(f"Coordinate mismatch {p} {name}")
                    times = nc.num2date(ds["time"][:], ds["time"].units)
                    if [(t.year, t.month, t.day) for t in times] != [
                        (y, m, d) for d in range(1, len(times) + 1)
                    ]:
                        raise RuntimeError(f"Non daily/monthly time axis: {p}")
                    expected = 30 if m in (4, 6) else 31
                    if len(times) != expected:
                        raise RuntimeError(f"Incomplete month: {p}")
                files.append(
                    dict(path=str(p), bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
                )
    for d in DATES:
        for y in YEARS[:-1]:
            p = historical_file(y, d)
            if not p.is_file():
                missing.append(str(p))
        for k in ("actual", "clim", "anomaly"):
            p = formal_file(d, k)
            if not p.is_file():
                missing.append(str(p))
    protected = [p for p in PAPER.rglob("*.py") if "__pycache__" not in p.parts]
    protected += [
        p
        for p in OLD.rglob("*")
        if p.is_file() and p.suffix in (".py", ".md", ".json", ".csv", ".png", ".pdf")
    ]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    manifest = BASE_QC / "PROTECTED_ARTIFACT_HASHES.json"
    if manifest.exists():
        prior = json.loads(manifest.read_text(encoding="utf-8"))
        if prior != hashes:
            raise RuntimeError("Protected artifact changed since task start")
    else:
        dump(manifest, hashes)
    audit = dict(
        status="PASS" if not missing else "FAIL",
        missing=missing,
        files=files,
        depth_levels=36,
        route_A_historical_levels=28,
        protected_artifacts=len(hashes),
        H_definition="Saved formal per-year H_rho_1Ceq; not recomputed in either route",
        raw_completeness_scope="monthly metadata and availability; actual values checked during all computations",
    )
    dump(QC / "PREFLIGHT.json", audit)
    if missing:
        raise FileNotFoundError(f"{len(missing)} required files missing; see qc/PREFLIGHT.json")
    print(
        f"PREFLIGHT PASS: {len(files)} monthly files; frozen H/HADV for 31 years and 78 days",
        flush=True,
    )


def build_climatology(dates):
    """Fresh 1994--2023 means from the current archive, no old-cache assumption."""
    g = grid()
    for month in sorted({d.month for d in dates}):
        wanted = [
            d
            for d in dates
            if d.month == month and not (OUT / "climatology_3d" / f"{d:%m%d}.nc").is_file()
        ]
        if not wanted:
            continue
        tick = perf_counter()
        shape = (len(wanted), 3, len(g["z"]), len(g["lat"]), len(g["lon"]))
        sums, counts = np.zeros(shape), np.zeros(shape, dtype="uint8")
        for y in YEARS[:-1]:
            with xr.open_dataset(rawfile(y, month, "thetao")) as t, xr.open_dataset(
                rawfile(y, month, "uo_vo")
            ) as v:
                for j, d in enumerate(wanted):
                    for i, (ds, name) in enumerate(((t, "thetao"), (v, "uo"), (v, "vo"))):
                        a = read(ds, name, d.day, g)
                        ok = np.isfinite(a)
                        sums[j, i] += np.where(ok, a, 0)
                        counts[j, i] += ok
            print(f"CLIM month={month} year={y} {perf_counter()-tick:.1f}s", flush=True)
        records = []
        for j, d in enumerate(wanted):
            means = np.divide(
                sums[j], counts[j], out=np.full_like(sums[j], np.nan), where=counts[j] > 0
            )
            ds = xr.Dataset(
                {n: (("depth", "lat", "lon"), a) for n, a in zip(("T", "u", "v"), means)},
                coords={k: g[v] for k, v in (("depth", "z"), ("lat", "lat"), ("lon", "lon"))},
                attrs={"baseline": "1994-2023 unsmoothed same calendar day", "raw_root": str(RAW)},
            )
            save_nc(ds, OUT / "climatology_3d" / f"{d:%m%d}.nc")
            record = dict(
                date=str(d.date()),
                minimum_nonzero_count=int(counts[j][counts[j] > 0].min()),
                maximum_count=int(counts[j].max()),
            )
            oldpath = (
                OLD / "intermediate" / "climatology_3d" / f"primitive_climatology_{d:%Y%m%d}.nc"
            )
            if oldpath.is_file():
                with xr.open_dataset(oldpath) as old:
                    record["old_cache_comparison"] = {
                        n: compare(a, old[o].values)
                        for n, o, a in zip(("T", "u", "v"), ("T_clim", "u_clim", "v_clim"), means)
                    }
            records.append(record)
        dump(
            QC / f"CLIMATOLOGY_{month:02d}_{wanted[0]:%d}_{wanted[-1]:%d}.json",
            dict(status="PASS", days=records, elapsed_seconds=perf_counter() - tick),
        )


def compute_year_day(year, date, tds, vds, g):
    tick = perf_counter()
    target = OUT / "yearly" / str(year) / f"{date:%m%d}.nc"
    qpath = QC / "yearly" / str(year) / f"{date:%m%d}.json"
    if target.is_file() and qpath.is_file():
        return
    array = BACKGROUND_CACHE / f"{date:%m%d}_primitives.npy"
    if array.exists():
        Tb, Ub, Vb = np.load(array, mmap_mode="r")
    else:
        with xr.open_dataset(OUT / "climatology_3d" / f"{date:%m%d}.nc") as ds:
            Tb, Ub, Vb = (ds[n].values.astype(float) for n in ("T", "u", "v"))
    T, U, V = (
        read(tds, "thetao", date.day, g),
        read(vds, "uo", date.day, g),
        read(vds, "vo", date.day, g),
    )
    source = formal_file(date, "actual") if year == 2025 else historical_file(year, date)
    with xr.open_dataset(source) as ds:
        H, saved = (np.asarray(ds[n].values, float).squeeze() for n in ("H", "HADV"))
    if np.nanmax(H) > g["z"][-1]:
        raise RuntimeError(f"Own-year H exceeds 36-level archive support {year} {date}")
    if year == 2025:
        with xr.open_dataset(MLD) as ds:
            frozen = ds.H_rho_1Ceq.sel(time=date).values.astype(float)
        hcheck = compare(H, frozen)
        if hcheck["mask_mismatch"] or hcheck["max_abs"] > 1e-6:
            raise RuntimeError(f"Saved current H differs from frozen H_rho_1Ceq: {hcheck}")
    prior = reusable_year_components(year, date, Tb, Ub, Vb, T, U, V, H, tds, vds)
    # Mask-dependent finite differencing is linear only for a shared stencil.
    # Keep the production Tk stencil on the background and perturbation. No
    # interpolation, fabricated wet values, or change of raw masks is made.
    missing_background = int(np.count_nonzero(np.isfinite(T) & ~np.isfinite(Tb)))
    if missing_background:
        raise RuntimeError(f"Primitive climatology lacks {missing_background} actual T cells")
    same_stencil = np.array_equal(np.isfinite(T), np.isfinite(Tb))
    Tb = np.where(np.isfinite(T), Tb, np.nan)
    Tp, Up, Vp = T - Tb, U - Ub, V - Vb
    gx, gy = production.gradients(T, g["lat"], g["lon"])
    gradient_cache = BACKGROUND_CACHE / f"{date:%m%d}_gradients.npy"
    if same_stencil and gradient_cache.exists():
        bx, by = np.load(gradient_cache, mmap_mode="r")
    else:
        bx, by = production.gradients(Tb, g["lat"], g["lon"])
    # All three fields have exactly the same production neighbour stencil.
    # Its linearity gives G(T-Tbar)=G(T)-G(Tbar), without a third gradient pass.
    px, py = gx - bx, gy - by
    products = advection_products(Ub, Vb, Up, Vp, bx, by, px, py)
    direct3d = -(U * gx + V * gy)
    # A single term can be finite where the total is undefined (e.g. THERM
    # uses climatological velocity where actual velocity is missing). All
    # terms must inherit the year's TOTAL production support before means.
    total_valid = np.isfinite(direct3d)
    if any(np.any(total_valid & ~np.isfinite(p)) for p in products):
        raise RuntimeError(f"Background decomposition loses valid production cells {year} {date}")
    extra_term_valid = [int(np.count_nonzero(np.isfinite(p) & ~total_valid)) for p in products]
    products = tuple(np.where(total_valid, p, np.nan) for p in products)
    expansion = sum(products)
    algebra = compare(direct3d, expansion)
    if algebra["max_abs"] > ALGEBRA_TOL_C_S or algebra["mask_mismatch"]:
        raise RuntimeError(f"3-D algebra does not close {year} {date}: {algebra}")
    fields, direct, checks = [], [], {}
    for route in ROUTES:
        q = 28 if route == "A" and year != 2025 else 36
        z = g["z"][:q]
        common_support = route == "B" and (year == 2025 or np.nanmax(H) <= g["z"][27])
        if common_support:
            # With no integration length below level 28, both production
            # operators act on exactly the same values. The direct B total
            # is still independently integrated over all 36 levels below.
            parts = fields[0]
        else:
            parts = (
                prior["components"][ROUTES.index(route)]
                if prior
                else np.stack([integral(p[:q], z, H, g) for p in products])
            )
        hadv = integral(direct3d[:q], z, H, g)
        clos = compare(hadv, parts.sum(axis=0))
        if clos["max_abs"] > CLOSURE_TOL_C_DAY or clos["mask_mismatch"]:
            raise RuntimeError(f"Vertical closure failed {route} {year} {date}: {clos}")
        if any(np.any(np.isfinite(p) ^ np.isfinite(hadv)) for p in parts):
            raise RuntimeError(f"Component/total masks differ {route} {year} {date}")
        checks[route] = dict(
            vertical_daily_grid=clos,
            source_reproduction=compare(hadv, saved),
            H_above_last_depth_cells=int(np.count_nonzero(H > z[-1])),
            levels=q,
            algebra_3d=compare(direct3d[:q], expansion[:q]),
        )
        fields.append(parts)
        direct.append(hadv)
    reproduction = checks["A"]["source_reproduction"]
    if reproduction["max_abs"] > SAVED_TOL_C_DAY or reproduction["mask_mismatch"]:
        dump(qpath, dict(status="FAIL", year=year, date=str(date.date()), checks=checks))
        raise RuntimeError(f"Route A fails formal HADV reproduction {year} {date}: {reproduction}")
    data = dict(
        components=(("route", "term", "lat", "lon"), np.stack(fields)),
        HADV=(("route", "lat", "lon"), np.stack(direct)),
        HADV_saved=(("lat", "lon"), saved),
        H=(("lat", "lon"), H),
    )
    if year == 2025:
        data.update(
            v_prime_ml=(("lat", "lon"), integral(Vp, g["z"], H, g) / production.DAY),
            background_dTdy_ml=(("lat", "lon"), integral(by, g["z"], H, g) / production.DAY),
        )
        for name, sign_mask in [
            ("north_cold", (Vp > 0) & (by < 0)),
            ("south_warm", (Vp < 0) & (by > 0)),
        ]:
            field = np.where(np.isfinite(products[3]), np.where(sign_mask, products[3], 0), np.nan)
            data["DYN_Y_2025_" + name] = (("lat", "lon"), integral(field, g["z"], H, g))
    ds = xr.Dataset(
        data,
        coords=dict(
            route=list(ROUTES), term=list(TERMS), lat=g["lat"][g["jj"]], lon=g["lon"][g["ii"]]
        ),
        attrs=dict(
            year=year,
            calendar_day=f"{date:%m-%d}",
            operator="Imported production gradients and layer_integral; own-year frozen formal H",
            background_gradient="Production stencil restricted to actual-year finite T support for linear algebra",
            units_components="degree_C day-1",
        ),
    )
    save_nc(ds, target)
    record = dict(
        status="PASS",
        year=year,
        date=str(date.date()),
        checks=checks,
        elapsed_seconds=perf_counter() - tick,
        H_source=str(source),
        extra_individual_term_cells_restricted_to_total_production_3d_mask=extra_term_valid,
    )
    record["reused_components_from"] = prior["path"] if prior else None
    record["reuse_basis"] = (
        "Bitwise-identical primitive means and H; no reader-mask excursions anywhere; current direct HADV and 3-D algebra independently checked"
        if prior
        else "new calculation"
    )
    record["route_B_component_operator_common_support"] = bool(
        year == 2025 or np.nanmax(H) <= g["z"][27]
    )
    dump(qpath, record)
    print(
        f'YEAR_DAY PASS {year}-{date:%m-%d} {record["elapsed_seconds"]:.1f}s formal_max={reproduction["max_abs"]:.3g}',
        flush=True,
    )


def yearly(dates, years):
    g = grid()
    for month in sorted({d.month for d in dates}):
        days = [d for d in dates if d.month == month]
        for y in years:
            if all(
                (QC / "yearly" / str(y) / f"{d:%m%d}.json").is_file()
                and (OUT / "yearly" / str(y) / f"{d:%m%d}.nc").is_file()
                for d in days
            ):
                continue
            with xr.open_dataset(rawfile(y, month, "thetao")) as t, xr.open_dataset(
                rawfile(y, month, "uo_vo")
            ) as v:
                for d in days:
                    cached = HERE / "intermediate" / "packed_parent_cache" / str(y) / f"{d:%m%d}.nc"
                    if cached.exists():
                        with xr.open_dataset(cached) as subset:
                            compute_year_day(y, d, subset, subset, g)
                    else:
                        compute_year_day(y, d, t, v, g)


def region_grid():
    with xr.open_dataset(MLD) as ds:
        lat, lon = ds.lat.values, ds.lon.values
        area, ocean = ds.cell_area_m2.values, ds.official_surface_ocean_mask.values.astype(bool)
    high = np.zeros_like(ocean)
    for _, x0, x1, y0, y1 in cfg.HIGH_VALUE_BOXES:
        high |= (
            (lat[:, None] >= y0)
            & (lat[:, None] <= y1)
            & (lon[None, :] >= x0)
            & (lon[None, :] <= x1)
        )
    return (
        lat,
        lon,
        area,
        dict(high_value=ocean & high, non_high_value=ocean & ~high, whole_region=ocean),
    )


def mean(a):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=0)


def aggregate(dates, pilot=False):
    lat, lon, area, masks = region_grid()
    rows, comparisons, closure_records, direct_rows = [], [], [], []
    map_sums, map_counts = {}, {}
    for d in dates:
        yy, hh, ss = [], [], []
        for y in YEARS:
            with xr.open_dataset(OUT / "yearly" / str(y) / f"{d:%m%d}.nc") as ds:
                yy.append(ds.components.values)
                hh.append(ds.HADV.values)
                ss.append(ds.HADV_saved.values)
                if y == 2025:
                    diagnostic = {
                        n: ds[n].values
                        for n in (
                            "v_prime_ml",
                            "background_dTdy_ml",
                            "DYN_Y_2025_north_cold",
                            "DYN_Y_2025_south_warm",
                        )
                    }
        yy, hh, ss = np.stack(yy), np.stack(hh), np.stack(ss)
        historical, current = mean(yy[:-1]), yy[-1]
        parts = contribution_anomaly(current, historical)
        hadv_hist, hadv_current = mean(hh[:-1]), hh[-1]
        hadv_anom = contribution_anomaly(hadv_current, hadv_hist)
        with xr.open_dataset(formal_file(d, "anomaly")) as ds:
            official = np.asarray(ds.HADV.values, float).squeeze()
        with xr.open_dataset(formal_file(d, "clim")) as ds:
            official_clim = np.asarray(ds.HADV.values, float).squeeze()
        error = hadv_anom - parts.sum(axis=1)
        for ri, route in enumerate(ROUTES):
            for name, a, b in [
                ("anomaly_vs_formal", hadv_anom[ri], official),
                ("clim_vs_formal", hadv_hist[ri], official_clim),
                ("clim_vs_unrounded_saved_year_mean", hadv_hist[ri], mean(ss[:-1])),
                ("2025_vs_formal", hadv_current[ri], ss[-1]),
            ]:
                comparisons.append(
                    dict(date=str(d.date()), route=route, comparison=name, **compare(a, b))
                )
            closure_records.append(
                dict(
                    date=str(d.date()), route=route, **compare(hadv_anom[ri], parts[ri].sum(axis=0))
                )
            )
        variables = dict(
            components_anom=(("route", "term", "lat", "lon"), parts),
            components_2025=(("route", "term", "lat", "lon"), current),
            components_clim=(("route", "term", "lat", "lon"), historical),
            HADV_anom=(("route", "lat", "lon"), hadv_anom),
            HADV_2025=(("route", "lat", "lon"), hadv_current),
            HADV_clim=(("route", "lat", "lon"), hadv_hist),
            closure_residual=(("route", "lat", "lon"), error),
            formal_HADV_anom=(("lat", "lon"), official),
            **{n: (("lat", "lon"), a) for n, a in diagnostic.items()},
        )
        save_nc(
            xr.Dataset(
                variables,
                coords=dict(route=list(ROUTES), term=list(TERMS), lat=lat, lon=lon),
                attrs=dict(
                    date=str(d.date()),
                    definition="Each term in 2025 minus the same-calendar-day mean of separately integrated historical terms",
                ),
            ),
            OUT / "daily_anomaly" / f"{d:%Y%m%d}.nc",
        )
        for name, (_, a) in variables.items():
            if name not in map_sums:
                map_sums[name] = np.zeros_like(a, dtype=float)
                map_counts[name] = np.zeros_like(a, dtype="uint16")
            good = np.isfinite(a)
            map_sums[name] += np.where(good, a, 0)
            map_counts[name] += good
        common = (
            masks["whole_region"]
            & np.isfinite(official)
            & np.isfinite(hadv_anom).all(axis=0)
            & np.isfinite(parts).all(axis=(0, 1))
        )
        formal_mask = masks["whole_region"] & np.isfinite(official)
        for ri, route in enumerate(ROUTES):
            fields = {n: parts[ri, i] for i, n in enumerate(TERMS)}
            fields.update(
                {n: parts[ri, 2 * i : 2 * i + 2].sum(axis=0) for i, n in enumerate(PHYSICAL)}
            )
            fields.update(
                HADV_anom=hadv_anom[ri],
                closure_residual=error[ri],
                formal_HADV_anom=official,
                HADV_2025=hadv_current[ri],
                HADV_clim=hadv_hist[ri],
                DYN_Y_2025=current[ri, 3],
                DYN_Y_hist=historical[ri, 3],
                DYN_Y_2025_north_cold=diagnostic["DYN_Y_2025_north_cold"],
                DYN_Y_2025_south_warm=diagnostic["DYN_Y_2025_south_warm"],
            )
            for region, mask in masks.items():
                valid = mask & common
                weight = area[valid]
                row = dict(
                    date=str(d.date()),
                    route=route,
                    region=region,
                    valid_cells=int(valid.sum()),
                    valid_area_m2=float(weight.sum()),
                    formal_valid_cells=int((mask & formal_mask).sum()),
                )
                row.update(
                    {n: float(np.sum(a[valid] * weight) / weight.sum()) for n, a in fields.items()}
                )
                own = mask & formal_mask
                row["formal_HADV_own_mask"] = float(
                    np.sum(official[own] * area[own]) / area[own].sum()
                )
                rows.append(row)
        # Preserve per-year regional closure evidence, not just anomaly closure.
        for yi, y in enumerate(YEARS):
            for ri, route in enumerate(ROUTES):
                common_y = (
                    masks["whole_region"]
                    & np.isfinite(hh[yi, ri])
                    & np.isfinite(yy[yi, ri]).all(axis=0)
                )
                for region, mask in masks.items():
                    good = mask & common_y
                    w = area[good]
                    den = w.sum()
                    values = np.array([np.sum(a[good] * w) / den for a in yy[yi, ri]])
                    total = float(np.sum(hh[yi, ri][good] * w) / den)
                    direct_rows.append(
                        dict(
                            date=str(d.date()),
                            year=y,
                            route=route,
                            region=region,
                            HADV=total,
                            closure_residual=float(total - values.sum()),
                            **dict(zip(TERMS, values)),
                        )
                    )
        print(f"AGGREGATED {d:%Y-%m-%d}", flush=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    prefix = "pilot_" if pilot else ""
    daily = pd.DataFrame(rows)
    daily.to_csv(TABLES / f"{prefix}daily.csv", index=False, float_format="%.17g")
    pd.DataFrame(direct_rows).to_csv(
        TABLES / f"{prefix}yearly_daily.csv", index=False, float_format="%.17g"
    )
    pd.DataFrame(comparisons).to_csv(
        TABLES / f"{prefix}formal_comparisons.csv", index=False, float_format="%.17g"
    )
    pd.DataFrame(closure_records).to_csv(
        TABLES / f"{prefix}anomaly_grid_closure.csv", index=False, float_format="%.17g"
    )
    columns = [
        *TERMS,
        *PHYSICAL,
        "HADV_anom",
        "closure_residual",
        "formal_HADV_anom",
        "formal_HADV_own_mask",
        "HADV_2025",
        "HADV_clim",
        "DYN_Y_2025",
        "DYN_Y_hist",
        "DYN_Y_2025_north_cold",
        "DYN_Y_2025_south_warm",
    ]
    summary = daily.groupby(["route", "region"], sort=False)[columns].sum().reset_index()
    summary.to_csv(TABLES / f"{prefix}cumulative.csv", index=False, float_format="%.17g")
    map_fields = {
        n: (
            variables[n][0],
            np.divide(a, map_counts[n], out=np.full_like(a, np.nan), where=map_counts[n] > 0),
        )
        for n, a in map_sums.items()
    }
    map_fields.update(
        cell_area_m2=(("lat", "lon"), area),
        **{n + "_mask": (("lat", "lon"), a.astype("uint8")) for n, a in masks.items()},
    )
    save_nc(
        xr.Dataset(
            map_fields,
            coords=dict(route=list(ROUTES), term=list(TERMS), lat=lat, lon=lon),
            attrs=dict(
                period=f"{dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}",
                days=len(dates),
                mean_definition="Arithmetic mean of finite daily standardized calculation products; no product-of-layer-means substitution",
            ),
        ),
        OUT / f"{prefix}pre_event_maps.nc",
    )
    print(
        summary[
            ["route", "region", "HADV_anom", *PHYSICAL, "DYN_X", "DYN_Y", "closure_residual"]
        ].to_string(index=False),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage", choices=["preflight", "climatology", "yearly", "aggregate"], required=True
    )
    ap.add_argument("--start", default="2025-04-01")
    ap.add_argument("--end", default="2025-06-17")
    ap.add_argument("--month", type=int)
    ap.add_argument("--year", type=int)
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    dates = pd.date_range(a.start, a.end)
    if a.month:
        dates = dates[dates.month == a.month]
    for p in (OUT, QC, TABLES, HERE / "figures"):
        p.mkdir(parents=True, exist_ok=True)
    if a.stage == "preflight":
        preflight()
    elif a.stage == "climatology":
        build_climatology(dates)
    elif a.stage == "yearly":
        yearly(dates, [a.year] if a.year else YEARS)
    else:
        aggregate(dates, a.pilot)


if __name__ == "__main__":
    main()
