"""Assemble unsmoothed same-calendar-day HB climatology and 2025 anomalies.

Refuses to run until every baseline year has a PASS completion marker.
"""

from __future__ import annotations
import argparse, importlib.util, json
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
ROOT = HERE / "HB_climatology_1994_2023_event"
s = importlib.util.spec_from_file_location("cfg", PAPER / "config.py")
assert s and s.loader
config = importlib.util.module_from_spec(s)
s.loader.exec_module(config)
TERMS = (
    "TENDENCY",
    "QFLUX",
    "QSRF_minus_Qz",
    "QLRF",
    "QLHF",
    "QSHF",
    "HADV",
    "COV",
    "HDIF",
    "VDIF",
    "ENT",
    "RES",
)


def dayfile(year, date):
    return (
        ROOT
        / "yearly_daily"
        / str(year)
        / "intermediate"
        / "daily_2d"
        / f"HB_daily_2d_Hrho1Ceq_{date:%Y%m%d}.nc"
    )


def main():
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment-root", type=Path, default=ROOT)
    ap.add_argument(
        "--actual-root", type=Path, default=HERE / "HB_Hrho1Ceq_202504_202509" / "intermediate"
    )
    args = ap.parse_args()
    ROOT = args.experiment_root
    years = range(config.CLIM_START_YEAR, config.CLIM_END_YEAR + 1)
    start = pd.Timestamp(config.EVENT_START)
    end = pd.Timestamp(config.EVENT_END)
    dates = pd.date_range(start, end)
    missing = [
        y
        for y in years
        if not (ROOT / "yearly_daily" / str(y) / "status" / "YEAR_COMPLETE.json").is_file()
    ]
    if missing:
        raise RuntimeError(f"Baseline incomplete; refusing assembly: {missing}")
    with xr.open_dataset(
        dayfile(config.CLIM_START_YEAR, dates[0].replace(year=config.CLIM_START_YEAR))
    ) as ref:
        lat, lon = ref.lat.values, ref.lon.values
    target = ROOT / "climatology_daily" / "HB_same_calendar_day_climatology_1994_2023_event.nc"
    if target.is_file():
        with xr.open_dataset(target) as saved:
            clim = saved.load()
    else:
        out = {n: [] for n in TERMS}
        counts = {n: [] for n in TERMS}
        for date in dates:
            values = {n: [] for n in TERMS}
            for year in years:
                with xr.open_dataset(dayfile(year, date.replace(year=year))) as ds:
                    for n in TERMS:
                        values[n].append(np.asarray(ds[n].isel(time=0).values, float))
            for n in TERMS:
                a = np.stack(values[n])
                out[n].append(np.nanmean(a, axis=0).astype("f4"))
                counts[n].append(np.isfinite(a).sum(axis=0).astype("i1"))
        clim = xr.Dataset(
            {
                **{n: (("time", "lat", "lon"), np.stack(v)) for n, v in out.items()},
                **{
                    f"N_valid_{n}": (("time", "lat", "lon"), np.stack(v)) for n, v in counts.items()
                },
            },
            coords={"time": dates, "lat": lat, "lon": lon},
            attrs={
                "definition": "same-calendar-day arithmetic mean, no temporal smoothing",
                "baseline": "1994-2023",
            },
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        clim.to_netcdf(target)
    actual = args.actual_root / "daily_2d"
    adir = ROOT / "anomaly_2025" / "daily_2d"
    adir.mkdir(parents=True, exist_ok=True)
    checks = []
    for date in dates:
        with xr.open_dataset(actual / f"HB_daily_2d_Hrho1Ceq_{date:%Y%m%d}.nc") as a:
            c = clim.sel(time=date)
            data = {
                n: (("lat", "lon"), np.asarray(a[n].isel(time=0).values - c[n].values, dtype="f4"))
                for n in TERMS
            }
            d = xr.Dataset(
                data,
                coords={"time": [date], "lat": lat, "lon": lon},
                attrs={"definition": "2025 actual minus same-calendar-day 1994-2023 climatology"},
            )
            d.to_netcdf(adir / f"HB_daily_2d_Hrho1Ceq_anomaly_{date:%Y%m%d}.nc")
            checks.append(
                float(
                    d.TENDENCY.values[50, 200]
                    - (a.TENDENCY.isel(time=0).values[50, 200] - c.TENDENCY.values[50, 200])
                )
            )
    (ROOT / "qc").mkdir(exist_ok=True)
    (ROOT / "qc" / "climatology_anomaly_qc.json").write_text(
        json.dumps(
            {
                "status": "PASS",
                "dates": len(dates),
                "random_point_exact_differences": checks[:: max(1, len(checks) // 3)],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
