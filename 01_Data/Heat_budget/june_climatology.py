"""Build independent 1994-2023 June 1-17 HB products and climatology only."""

from pathlib import Path
import subprocess, sys, json, traceback
import pandas as pd, xarray as xr, numpy as np

HERE = Path(__file__).resolve().parent
HB = HERE.parent.parent
PAPER = HB.parent
# Keep this independent from the existing event climatology, but use a short
# path because the Windows path limit is otherwise exceeded by yearly files.
OUT = HB / "HB_clim_Hrho_0601_0617"
YEARS = range(1994, 2024)
DATES = pd.date_range("2025-06-01", "2025-06-17")
BUILDER = PAPER / "01_MLD_DIAGNOSTIC" / "build_historical_event_hrho.py"
CALC = HB / "calc.py"
OCEAN = Path(str(__import__("analysis_paths").raw_path("glorys_history") / ""))
TERMS = [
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
]


def run(cmd, log):
    with log.open("a", encoding="utf8") as f:
        f.write("\n$ " + subprocess.list2cmdline(cmd) + "\n")
        f.flush()
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        raise RuntimeError(f"failed, see {log}")


def complete(y):
    d = OUT / "yearly_daily" / str(y) / "intermediate" / "daily_2d"
    return all((d / f"HB_daily_2d_Hrho1Ceq_{y}{x:%m%d}.nc").is_file() for x in DATES)


def assemble():
    sets = []
    for y in YEARS:
        daily = []
        for x in DATES:
            p = (
                OUT
                / "yearly_daily"
                / str(y)
                / "intermediate"
                / "daily_2d"
                / f"HB_daily_2d_Hrho1Ceq_{y}{x:%m%d}.nc"
            )
            daily.append(xr.open_dataset(p).assign_coords(time=[x]))
        sets.append(xr.concat(daily, "time"))
    all = xr.concat(sets, "sample")
    clim = all[TERMS].groupby("time").mean("sample")
    clim.to_netcdf(
        OUT / "climatology_daily" / "HB_same_calendar_day_climatology_1994_2023_pre_event.nc"
    )
    rows = []
    for x in DATES:
        vals = clim.sel(time=x)
        rows.append({"date": str(x.date()), **{t: float(vals[t].mean()) for t in TERMS}})
    pd.DataFrame(rows).to_csv(
        OUT / "climatology_daily" / "HB_daily_regional_mean_climatology_1994_2023_pre_event.csv",
        index=False,
    )
    all.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "climatology_daily").mkdir(exist_ok=True)
    log = OUT / "run.log"
    for y in YEARS:
        if complete(y):
            continue
        base = OUT / "yearly_daily" / str(y)
        (base / "mld_intermediate").mkdir(parents=True, exist_ok=True)
        (base / "qc" / "mld").mkdir(parents=True, exist_ok=True)
        h = base / "mld_intermediate" / f"mld_density_1Ceq_{y}0531_{y}0617.nc"
        run(
            [
                sys.executable,
                str(BUILDER),
                "--year",
                str(y),
                "--start",
                f"{y}-05-31",
                "--end",
                f"{y}-06-17",
                "--output",
                str(h),
                "--qc-dir",
                str(base / "qc" / "mld"),
            ],
            log,
        )
        run(
            [
                sys.executable,
                str(CALC),
                "--start",
                f"{y}-06-01",
                "--end",
                f"{y}-06-17",
                "--mld-file",
                str(h),
                "--ocean-source",
                "historical_0_266m",
                "--ocean-root",
                str(OCEAN),
                "--out-root",
                str(base / "intermediate"),
            ],
            log,
        )
        (base / "status.json").write_text(
            json.dumps({"status": "PASS", "year": y}), encoding="utf8"
        )
    assemble()
    (OUT / "status.json").write_text(
        json.dumps(
            {"status": "COMPLETE", "years": list(YEARS), "dates": [str(x.date()) for x in DATES]}
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
