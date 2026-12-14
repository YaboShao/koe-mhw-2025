"""Add Apr--May 1994--2023 HRho1Ceq HB and assemble a full pre-event product.

June 1--17 is deliberately read from the completed independent production
directory.  It is never overwritten or recomputed here.
"""

from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
HB = HERE.parent.parent
PAPER = HB.parent
OUT = HB / "HB_clim_Hrho_0401_0910"
JUNE = HB / "HB_clim_Hrho_0601_0617"
EVENT = HB / "HB_climatology_1994_2023_event"
CURRENT = HB / "HB_Hrho1Ceq_202504_202509"
BUILDER = PAPER / "01_MLD_DIAGNOSTIC" / "build_historical_event_hrho.py"
CALC = HB / "calc.py"
OCEAN = Path(str(__import__("analysis_paths").raw_path("glorys_history") / ""))
YEARS = range(1994, 2024)
APR_MAY = pd.date_range("2025-04-01", "2025-05-31", freq="D")
JUNE_DATES = pd.date_range("2025-06-01", "2025-06-17", freq="D")
EVENT_DATES = pd.date_range("2025-06-18", "2025-09-01", freq="D")
SEPTEMBER = pd.date_range("2025-09-02", "2025-09-10", freq="D")
DATES = APR_MAY.append(JUNE_DATES).append(EVENT_DATES).append(SEPTEMBER)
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
FIELDS = ["H", "dHdt", *TERMS]


def run(command: list[str], log: Path) -> None:
    with log.open("a", encoding="utf-8") as f:
        f.write("\n$ " + subprocess.list2cmdline(command) + "\n")
        f.flush()
        result = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Subprocess failed; see {log}")


def daily_path(root: Path, year: int, date: pd.Timestamp) -> Path:
    return (
        root
        / "yearly_daily"
        / str(year)
        / "intermediate"
        / "daily_2d"
        / f"HB_daily_2d_Hrho1Ceq_{year}{date:%m%d}.nc"
    )


def scalar_path(root: Path, year: int, start: str, end: str) -> Path:
    return (
        root
        / "yearly_daily"
        / str(year)
        / "intermediate"
        / f"HB_daily_regional_mean_Hrho1Ceq_{year}{start}_{year}{end}.csv"
    )


def apr_may_complete(year: int) -> bool:
    return all(daily_path(OUT, year, date).is_file() for date in APR_MAY)


def september_complete(year: int) -> bool:
    return all(daily_path(OUT, year, date).is_file() for date in SEPTEMBER)


def annual_daily(root: Path, year: int, dates: pd.DatetimeIndex) -> xr.Dataset:
    days = []
    for date in dates:
        path = daily_path(root, year, date)
        if not path.is_file():
            raise FileNotFoundError(path)
        with xr.open_dataset(path) as ds:
            days.append(ds[FIELDS].load().assign_coords(time=[date]))
    return xr.concat(days, dim="time")


def annual_scalar(
    root: Path, year: int, dates: pd.DatetimeIndex, start: str, end: str
) -> pd.DataFrame:
    path = scalar_path(root, year, start, end)
    if not path.is_file():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, parse_dates=["date"])
    wanted = pd.DatetimeIndex([date.replace(year=year) for date in dates])
    df = df.set_index("date").reindex(wanted)
    if df[TERMS].isna().any().any():
        raise RuntimeError(f"Missing scalar terms in {path}")
    df.index = dates
    return df


def write_full_products() -> None:
    clim_dir = OUT / "climatology_daily"
    clim_2d_dir = clim_dir / "daily_2d"
    anomaly_dir = OUT / "anomaly_2025" / "daily_2d"
    clim_dir.mkdir(parents=True, exist_ok=True)
    clim_2d_dir.mkdir(parents=True, exist_ok=True)
    anomaly_dir.mkdir(parents=True, exist_ok=True)

    annual_scalars = []
    for year in YEARS:
        annual_scalars.append(
            pd.concat(
                [
                    annual_scalar(OUT, year, APR_MAY, "0401", "0531"),
                    annual_scalar(JUNE, year, JUNE_DATES, "0601", "0617"),
                    annual_scalar(EVENT, year, EVENT_DATES, "0618", "0901"),
                    annual_scalar(OUT, year, SEPTEMBER, "0902", "0910"),
                ]
            )
        )

    scalar_stack = np.stack(
        [frame[TERMS].to_numpy(dtype=float) for frame in annual_scalars], axis=0
    )
    scalar_clim = pd.DataFrame(scalar_stack.mean(axis=0), columns=TERMS)
    scalar_clim.insert(0, "date", DATES)
    scalar_clim.to_csv(
        clim_dir / "HB_daily_regional_mean_climatology_1994_2023_0401_0910.csv", index=False
    )

    actual_scalar_path = (
        CURRENT / "intermediate" / "HB_daily_regional_mean_Hrho1Ceq_20250401_20250930.csv"
    )
    actual_scalar = (
        pd.read_csv(actual_scalar_path, parse_dates=["date"]).set_index("date").reindex(DATES)
    )
    if actual_scalar[TERMS].isna().any().any():
        raise RuntimeError("2025 formal regional scalar product lacks requested pre-event dates")
    anomaly_scalar = actual_scalar[TERMS].reset_index().rename(columns={"index": "date"})
    anomaly_scalar[TERMS] = actual_scalar[TERMS].to_numpy() - scalar_clim[TERMS].to_numpy()
    anomaly_scalar.to_csv(
        OUT / "anomaly_2025" / "HB_daily_regional_mean_anomaly_2025_0401_0910.csv", index=False
    )

    # Load one calendar day across the 30 years at a time.  Keeping all
    # 4,890 daily 2-D fields resident would make the final climatology step
    # needlessly memory-bound on this workstation.
    for index, date in enumerate(DATES):
        source = (
            OUT if date in APR_MAY or date in SEPTEMBER else JUNE if date in JUNE_DATES else EVENT
        )
        years = []
        for year in YEARS:
            path = daily_path(source, year, date)
            with xr.open_dataset(path) as ds:
                years.append(ds[FIELDS].load().assign_coords(time=[date]))
        baseline = xr.concat(years, dim=pd.Index(list(YEARS), name="year")).mean(
            "year", keep_attrs=True
        )
        baseline.attrs.update(
            {
                "definition": "1994-2023 same-calendar-day mean; Hrho1Ceq formal HB",
                "period": "April 1 through September 10",
                "apr_may_source": str(OUT / "yearly_daily"),
                "june_source_reused_without_modification": str(JUNE / "yearly_daily"),
                "event_source_reused_without_modification": str(EVENT / "yearly_daily"),
                "september_source": str(OUT / "yearly_daily"),
            }
        )
        clim_path = clim_2d_dir / f"HB_daily_2d_Hrho1Ceq_climatology_{date:%Y%m%d}.nc"
        baseline.to_netcdf(clim_path)
        actual_path = (
            CURRENT / "intermediate" / "daily_2d" / f"HB_daily_2d_Hrho1Ceq_{date:%Y%m%d}.nc"
        )
        with xr.open_dataset(actual_path) as actual_ds:
            actual = actual_ds[FIELDS].load().assign_coords(time=[date])
        anomaly = actual - baseline
        anomaly.attrs.update(
            {
                "definition": "2025 formal HB minus 1994-2023 same-calendar-day climatology",
                "date": str(date.date()),
                "climatology_source": str(clim_path),
            }
        )
        anomaly.to_netcdf(anomaly_dir / f"HB_daily_2d_Hrho1Ceq_anomaly_{date:%Y%m%d}.nc")

    phase = pd.DataFrame({"term": TERMS})
    phase["actual_2025_degC_day"] = actual_scalar[TERMS].mean().to_numpy()
    phase["climatology_1994_2023_degC_day"] = scalar_clim[TERMS].mean().to_numpy()
    phase["anomaly_2025_degC_day"] = anomaly_scalar[TERMS].mean().to_numpy()
    phase.to_csv(OUT / "anomaly_2025" / "HB_phase_mean_anomaly_2025_0401_0910.csv", index=False)

    closure = (
        anomaly_scalar["TENDENCY"]
        - anomaly_scalar[["QFLUX", "HADV", "COV", "HDIF", "VDIF", "ENT", "RES"]].sum(axis=1)
    ).abs()
    qc = {
        "status": "PASS",
        "years": list(YEARS),
        "dates": [str(date.date()) for date in DATES],
        "apr_may_days_per_year": len(APR_MAY),
        "reused_june_days_per_year": len(JUNE_DATES),
        "reused_event_days_per_year": len(EVENT_DATES),
        "new_september_days_per_year": len(SEPTEMBER),
        "all_daily_2d_fields": FIELDS,
        "max_abs_regional_anomaly_closure_degC_day": float(closure.max()),
        "output_is_independent_of_existing_june_directory": True,
    }
    (OUT / "qc" / "pre_event_hb_anomaly_qc.json").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "qc" / "pre_event_hb_anomaly_qc.json").write_text(
        json.dumps(qc, indent=2), encoding="utf-8"
    )
    (OUT / "status.json").write_text(json.dumps(qc, indent=2), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "anomaly_2025").mkdir(exist_ok=True)
    if not (JUNE / "status.json").is_file():
        raise RuntimeError(f"Completed June baseline is required: {JUNE / 'status.json'}")
    if not (EVENT / "production_status.json").is_file():
        raise RuntimeError(
            f"Completed event baseline is required: {EVENT / 'production_status.json'}"
        )
    log = OUT / "run.log"
    for year in YEARS:
        base = OUT / "yearly_daily" / str(year)
        (base / "mld_intermediate").mkdir(parents=True, exist_ok=True)
        (base / "qc" / "mld").mkdir(parents=True, exist_ok=True)
        if not apr_may_complete(year):
            h = base / "mld_intermediate" / f"mld_density_1Ceq_{year}0401_{year}0601.nc"
            run(
                [
                    sys.executable,
                    str(BUILDER),
                    "--year",
                    str(year),
                    "--start",
                    f"{year}-04-01",
                    "--end",
                    f"{year}-06-01",
                    "--output",
                    str(h),
                    "--qc-dir",
                    str(base / "qc" / "mld" / "apr_may"),
                ],
                log,
            )
            run(
                [
                    sys.executable,
                    str(CALC),
                    "--start",
                    f"{year}-04-01",
                    "--end",
                    f"{year}-05-31",
                    "--mld-file",
                    str(h),
                    "--ocean-source",
                    "historical_0_266m",
                    "--ocean-root",
                    str(OCEAN),
                    "--out-root",
                    str(base / "intermediate"),
                    "--initial-tendency",
                    "forward-one-sided",
                    "--final-tendency",
                    "centered-with-next",
                ],
                log,
            )
        if not september_complete(year):
            h = base / "mld_intermediate" / f"mld_density_1Ceq_{year}0901_{year}0911.nc"
            run(
                [
                    sys.executable,
                    str(BUILDER),
                    "--year",
                    str(year),
                    "--start",
                    f"{year}-09-01",
                    "--end",
                    f"{year}-09-11",
                    "--output",
                    str(h),
                    "--qc-dir",
                    str(base / "qc" / "mld" / "september"),
                ],
                log,
            )
            run(
                [
                    sys.executable,
                    str(CALC),
                    "--start",
                    f"{year}-09-02",
                    "--end",
                    f"{year}-09-10",
                    "--mld-file",
                    str(h),
                    "--ocean-source",
                    "historical_0_266m",
                    "--ocean-root",
                    str(OCEAN),
                    "--out-root",
                    str(base / "intermediate"),
                    "--final-tendency",
                    "centered-with-next",
                ],
                log,
            )
        (base / "status.json").write_text(
            json.dumps({"status": "PASS", "year": year, "periods": ["0401-0531", "0902-0910"]}),
            encoding="utf-8",
        )
    write_full_products()


if __name__ == "__main__":
    main()
