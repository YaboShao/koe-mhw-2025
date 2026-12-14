"""Resumable year-by-year production runner; it never starts unless invoked."""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
spec = importlib.util.spec_from_file_location("r145_config", PAPER / "config.py")
assert spec and spec.loader
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)

ROOT = HERE / "HB_climatology_1994_2023_event"
MLD_BUILDER = PAPER / "01_MLD_DIAGNOSTIC" / "build_historical_event_hrho.py"
HB_CALC = HERE / "calc.py"
VERIFY = HERE / "verify_historical_hb_year.py"
REFERENCE_2025 = (
    HERE
    / "HB_Hrho1Ceq_202504_202509"
    / "intermediate"
    / "daily_2d"
    / "HB_daily_2d_Hrho1Ceq_20250618.nc"
)


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temp.replace(path)


def event_dates(year: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    return pd.Timestamp(config.EVENT_START).replace(year=year), pd.Timestamp(
        config.EVENT_END
    ).replace(year=year)


def complete(year: int) -> bool:
    start, end = event_dates(year)
    base = ROOT / "yearly_daily" / str(year)
    marker = base / "status" / "YEAR_COMPLETE.json"
    if not marker.is_file():
        return False
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
    except Exception:
        return False
    if payload.get("status") != "PASS":
        return False
    dates = pd.date_range(start, end, freq="D")
    return (
        all(
            (base / "intermediate" / "daily_2d" / f"HB_daily_2d_Hrho1Ceq_{d:%Y%m%d}.nc").is_file()
            for d in dates
        )
        and (base / "qc" / "hb_basic_qc.json").is_file()
    )


def run_logged(command: list[str], log: Path) -> None:
    with log.open("a", encoding="utf-8") as handle:
        handle.write("\n$ " + subprocess.list2cmdline(command) + "\n")
        handle.flush()
        result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}); see {log}")


def run_year(year: int) -> None:
    start, end = event_dates(year)
    base = ROOT / "yearly_daily" / str(year)
    logs = ROOT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"{year}.log"
    status = ROOT / "production_status.json"
    started = now()
    tick = time.monotonic()
    write_json(
        status,
        {
            "status": "RUNNING",
            "current_year": year,
            "start_time": started,
            "output_root": str(ROOT),
            "main_log": str(log),
        },
    )
    try:
        mld = (
            base
            / "mld_intermediate"
            / f"mld_density_1Ceq_{start-pd.Timedelta(days=1):%Y%m%d}_{end:%Y%m%d}.nc"
        )
        run_logged(
            [
                sys.executable,
                str(MLD_BUILDER),
                "--year",
                str(year),
                "--start",
                str((start - pd.Timedelta(days=1)).date()),
                "--end",
                str(end.date()),
                "--output",
                str(mld),
                "--qc-dir",
                str(base / "qc" / "mld"),
            ],
            log,
        )
        run_logged(
            [
                sys.executable,
                str(HB_CALC),
                "--start",
                str(start.date()),
                "--end",
                str(end.date()),
                "--mld-file",
                str(mld),
                "--ocean-source",
                "historical_0_266m",
                "--ocean-root",
                str(config.GLORYS_MLD_0_266_ROOT),
                "--out-root",
                str(base / "intermediate"),
            ],
            log,
        )
        run_logged(
            [
                sys.executable,
                str(VERIFY),
                "--year",
                str(year),
                "--year-root",
                str(base),
                "--reference-2025",
                str(REFERENCE_2025),
            ],
            log,
        )
        write_json(
            base / "status" / "YEAR_COMPLETE.json",
            {
                "status": "PASS",
                "year": year,
                "start_time": started,
                "end_time": now(),
                "elapsed_seconds": round(time.monotonic() - tick, 3),
                "log": str(log),
            },
        )
        write_json(
            status,
            {
                "status": "YEAR_COMPLETE",
                "current_year": year,
                "completed_years": [
                    y
                    for y in range(config.CLIM_START_YEAR, config.CLIM_END_YEAR + 1)
                    if complete(y)
                ],
                "updated": now(),
            },
        )
    except Exception:
        trace = traceback.format_exc()
        with log.open("a", encoding="utf-8") as h:
            h.write("\n" + trace)
        write_json(
            status,
            {
                "status": "FAILED",
                "current_year": year,
                "start_time": started,
                "end_time": now(),
                "traceback": trace,
                "main_log": str(log),
            },
        )
        raise


def adopt_verified_year(year: int) -> None:
    """Create a marker only for an already-produced year with PASS QC."""
    base = ROOT / "yearly_daily" / str(year)
    report = base / "qc" / "hb_basic_qc.json"
    if (
        not report.is_file()
        or json.loads(report.read_text(encoding="utf-8")).get("status") != "PASS"
    ):
        raise RuntimeError(f"Cannot adopt {year}: missing or failed HB QC")
    start, end = event_dates(year)
    expected = pd.date_range(start, end, freq="D")
    if not all(
        (base / "intermediate" / "daily_2d" / f"HB_daily_2d_Hrho1Ceq_{d:%Y%m%d}.nc").is_file()
        for d in expected
    ):
        raise RuntimeError(f"Cannot adopt {year}: incomplete daily 2-D files")
    write_json(
        base / "status" / "YEAR_COMPLETE.json",
        {
            "status": "PASS",
            "year": year,
            "adopted_verified_output": True,
            "completion_time": now(),
            "qc": str(report),
        },
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--years",
        nargs="*",
        type=int,
        default=list(range(config.CLIM_START_YEAR, config.CLIM_END_YEAR + 1)),
    )
    ap.add_argument(
        "--adopt-verified",
        action="store_true",
        help="mark already-produced, QC-PASS years complete without recalculation",
    )
    args = ap.parse_args()
    for year in args.years:
        if year < config.CLIM_START_YEAR or year > config.CLIM_END_YEAR:
            raise ValueError(year)
        if args.adopt_verified:
            adopt_verified_year(year)
            print(f"ADOPTED {year}", flush=True)
            continue
        if complete(year):
            print(f"SKIP complete {year}", flush=True)
            continue
        run_year(year)
        print(f"COMPLETE {year}", flush=True)


if __name__ == "__main__":
    main()
