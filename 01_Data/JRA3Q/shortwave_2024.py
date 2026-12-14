"""Read-only JRA native QSRF regional mean for the newly produced 2024 window."""

from pathlib import Path
import numpy as np, pandas as pd, xarray as xr

HERE = Path(__file__).resolve().parent
HB = HERE.parent
H = (
    HB
    / "HB_climatology_1994_2023_event"
    / "yearly_daily"
    / "2024"
    / "mld_intermediate"
    / "mld_density_1Ceq_20240617_20240901.nc"
)
J = Path(str(__import__("analysis_paths").raw_path("jra3q") / ""))
with xr.open_dataset(H) as ds:
    a = np.asarray(ds.cell_area_m2)
    o = np.asarray(ds.official_surface_ocean_mask).astype(bool)
    lat = np.asarray(ds.lat)
    lon = np.asarray(ds.lon)
lb = np.floor(lat + 0.5).astype(int)
ob = np.floor(lon + 0.5).astype(int)
ulas = np.unique(lb)
ulos = np.unique(ob)
nx = len(ulos)
gid = (np.searchsorted(ulas, lb)[:, None] * nx + np.searchsorted(ulos, ob)[None, :]).ravel()
out = np.bincount(gid[o.ravel()], weights=a.ravel()[o.ravel()], minlength=len(ulas) * len(ulos))
ms = []
for m in [6, 7, 8, 9]:
    p = J / f"JRA3Q_NP_2024{m:02d}_heatflux_native_Wm2.nc"
    with xr.open_dataset(p) as ds:
        ds = (
            ds.rename(
                {
                    k: v
                    for k, v in {"latitude": "lat", "longitude": "lon"}.items()
                    if k in ds and v not in ds
                }
            )
            .sortby("lat")
            .sortby("lon")
        )
        q = ds.QSRF.resample(time="1D").mean().interp(lat=ulas, lon=ulos, method="linear").load()
        q = q.assign_coords(time=pd.date_range(f"2024-{m:02d}-01", periods=q.sizes["time"]))
    ms.append(q)
q = xr.concat(ms, "time").sel(time=slice("2024-06-18", "2024-09-01"))
rows = []
for d in q.time.values:
    z = np.asarray(q.sel(time=d)).ravel()
    good = np.isfinite(z)
    rows.append(
        {
            "year": 2024,
            "date": str(pd.Timestamp(d).date()),
            "QSRF_raw_Wm2": float(np.sum(z[good] * out[good]) / np.sum(out[good])),
        }
    )
(HERE / "intermediate").mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(HERE / "intermediate" / "QSRF_raw_Wm2_2024_daily.csv", index=False)
print("WROTE", len(rows), "daily QSRF values")
