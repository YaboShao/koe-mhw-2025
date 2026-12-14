"""Exact regional Qpen diagnostic using calc.py's native-JRA bin algebra only.

It is an audit product: it reads the frozen H/cache and JRA files and writes
only into this directory.  No HB term is re-run or written back to production.
"""

from pathlib import Path
import numpy as np, pandas as pd, xarray as xr, matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
HB = HERE.parent
RHO = HB / "HB_climatology_1994_2023_event"
T1 = HB / "HB_Tminus1C_climatology_1994_2023_event"
R25 = HB / "HB_Hrho1Ceq_202504_202509"
JRA = Path(str(__import__("analysis_paths").raw_path("jra3q") / ""))
DATES = pd.date_range("2025-06-18", "2025-09-01")
FAC = 86400 / (1024 * 3850)


def hpath(k, y):
    return (
        (
            RHO
            / "yearly_daily"
            / str(y)
            / "mld_intermediate"
            / f"mld_density_1Ceq_{y}0617_{y}0901.nc"
        )
        if k == "rho"
        else (T1 / "yearly_daily" / str(y) / "h_intermediate" / f"H_Tminus1C_{y}0617_{y}0901.nc")
    )


def hname(k):
    return "H_rho_1Ceq" if k == "rho" else "H_Tminus1C"


def actual(k, d):
    r = (
        R25 / "intermediate" / "daily_2d"
        if k == "rho"
        else T1 / "event_actual_2025" / "intermediate" / "daily_2d"
    )
    return r / f"HB_daily_2d_Hrho1Ceq_{d:%Y%m%d}.nc"


def jra_year(y, lats, lons):
    out = []
    for m in [6, 7, 8, 9]:
        p = JRA / f"JRA3Q_NP_{y}{m:02d}_heatflux_native_Wm2.nc"
        with xr.open_dataset(p) as ds:
            ren = {
                a: b
                for a, b in {"latitude": "lat", "longitude": "lon"}.items()
                if a in ds and b not in ds
            }
            q = (
                ds.rename(ren)
                .sortby("lat")
                .sortby("lon")["QSRF"]
                .resample(time="1D")
                .mean()
                .interp(lat=lats, lon=lons, method="linear")
                .load()
            )
            q = q.assign_coords(time=pd.date_range(f"{y}-{m:02d}-01", periods=q.sizes["time"]))
        out.append(q)
    return xr.concat(out, "time").sel(time=slice(f"{y}-06-18", f"{y}-09-01"))


def main():
    with xr.open_dataset(hpath("rho", 1994)) as ds:
        area = np.asarray(ds.cell_area_m2)
        ocean = np.asarray(ds.official_surface_ocean_mask).astype(bool)
        lat = np.asarray(ds.lat)
        lon = np.asarray(ds.lon)
    lb = np.floor(lat + 0.5).astype(int)
    ob = np.floor(lon + 0.5).astype(int)
    ulas = np.unique(lb)
    ulos = np.unique(ob)
    ny, nx = len(ulas), len(ulos)
    gid = (np.searchsorted(ulas, lb)[:, None] * nx + np.searchsorted(ulos, ob)[None, :]).ravel()
    af = area.ravel()
    of = ocean.ravel()
    outarea = np.bincount(gid[of], weights=af[of], minlength=ny * nx)
    total = outarea.sum()

    def calc(H, q):
        h = np.asarray(H, float).ravel()
        ok = of & np.isfinite(h) & (h > 0)
        den = np.bincount(gid[ok], weights=af[ok], minlength=ny * nx)
        inv = np.divide(
            np.bincount(gid[ok], weights=af[ok] / h[ok], minlength=ny * nx),
            den,
            out=np.full(ny * nx, np.nan),
            where=den > 0,
        )
        f = 0.58 * np.exp(-h[ok] / 0.35) + 0.42 * np.exp(-h[ok] / 23.0)
        pen = np.divide(
            np.bincount(gid[ok], weights=af[ok] * f / h[ok], minlength=ny * nx),
            den,
            out=np.full(ny * nx, np.nan),
            where=den > 0,
        )
        qf = np.asarray(q, float).reshape(-1)
        good = np.isfinite(inv) & np.isfinite(qf)
        gross = FAC * np.sum(qf[good] * inv[good] * outarea[good]) / np.sum(outarea[good])
        qp = FAC * np.sum(qf[good] * pen[good] * outarea[good]) / np.sum(outarea[good])
        raw = np.sum(qf[good] * outarea[good]) / np.sum(outarea[good])
        return raw, gross, qp, gross - qp

    rows = []
    for y in list(range(1994, 2024)) + [2025]:
        q = jra_year(y, ulas, ulos)
        if y == 2025:
            for d in DATES:
                for k in ["rho"]:
                    with xr.open_dataset(actual(k, d)) as ds:
                        h = np.asarray(ds.H.squeeze())
                    raw, g, p, s = calc(h, q.sel(time=d))
                    rows.append(
                        dict(
                            year=y,
                            date=d.strftime("%m-%d"),
                            version=k,
                            QSRF_input_Wm2=raw,
                            QSW_gross=g,
                            Qpen=p,
                            QSRF_minus_Qz=s,
                        )
                    )
        else:
            ds = {k: xr.open_dataset(hpath(k, y)) for k in ["rho"]}
            for d in DATES:
                dy = d.replace(year=y)
                for k in ["rho"]:
                    raw, g, p, s = calc(ds[k][hname(k)].sel(time=dy).values, q.sel(time=dy))
                    rows.append(
                        dict(
                            year=y,
                            date=d.strftime("%m-%d"),
                            version=k,
                            QSRF_input_Wm2=raw,
                            QSW_gross=g,
                            Qpen=p,
                            QSRF_minus_Qz=s,
                        )
                    )
            [x.close() for x in ds.values()]
        print("JRA/Qpen complete", y, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "qpen_exact_daily_diagnostic.csv", index=False)
    print("RHO_QSRF_TABLE_WRITTEN", HERE)


if __name__ == "__main__":
    main()
