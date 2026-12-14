"""Basic production QC for one historical event-window HB year."""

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


def stats(values: np.ndarray) -> dict[str, float | int]:
    a = np.asarray(values, float)
    finite = np.isfinite(a)
    f = a[finite]
    return {
        "finite_fraction": float(finite.mean()),
        "nan_fraction": float(np.isnan(a).mean()),
        "inf_count": int(np.isinf(a).sum()),
        "min": float(f.min()) if f.size else np.nan,
        "mean": float(f.mean()) if f.size else np.nan,
        "max": float(f.max()) if f.size else np.nan,
        "p01": float(np.percentile(f, 1)) if f.size else np.nan,
        "p99": float(np.percentile(f, 99)) if f.size else np.nan,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--year-root", type=Path, required=True)
    ap.add_argument("--reference-2025", type=Path, required=True)
    args = ap.parse_args()
    start = pd.Timestamp(config.EVENT_START).replace(year=args.year)
    end = pd.Timestamp(config.EVENT_END).replace(year=args.year)
    dates = pd.date_range(start, end, freq="D")
    daily = args.year_root / "intermediate" / "daily_2d"
    files = [daily / f"HB_daily_2d_Hrho1Ceq_{d:%Y%m%d}.nc" for d in dates]
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} daily 2-D products; first={missing[0]}")
    with xr.open_dataset(args.reference_2025) as reference, xr.open_dataset(files[0]) as first:
        expected_vars = set(reference.data_vars)
        exact_vars = set(first.data_vars) == expected_vars
        coords_equal = np.array_equal(first.lat.values, reference.lat.values) and np.array_equal(
            first.lon.values, reference.lon.values
        )
        units_equal = {
            n: first[n].attrs.get("units") == reference[n].attrs.get("units") for n in expected_vars
        }
        dims_equal = {n: first[n].dims == reference[n].dims for n in expected_vars}
    all_fields = {n: [] for n in ("H", "dHdt", *TERMS)}
    closure = []
    for path, date in zip(files, dates):
        with xr.open_dataset(path) as ds:
            actual = pd.DatetimeIndex(ds.time.values)
            if len(actual) != 1 or actual[0].normalize() != date:
                raise ValueError(f"bad time coordinate in {path.name}")
            for name in all_fields:
                all_fields[name].append(np.asarray(ds[name].values, float))
            resolved = ds.QFLUX + ds.HADV + ds.COV + ds.HDIF + ds.VDIF + ds.ENT + ds.RES
            closure.append(np.asarray((ds.TENDENCY - resolved).values, float))
    output = {
        "year": args.year,
        "requested_dates": [str(start.date()), str(end.date())],
        "loaded_dates": [str(d.date()) for d in dates],
        "buffer_dates": [str((start - pd.Timedelta(days=1)).date())],
        "output_dates": [str(start.date()), str(end.date())],
        "output_day_count": len(files),
        "time_difference_days": {"central": len(files) - 1, "forward": 0, "backward": 1},
        "reference_2025": str(args.reference_2025),
        "consistency": {
            "variable_names_equal": exact_vars,
            "lat_lon_equal": coords_equal,
            "units_equal": units_equal,
            "dims_equal": dims_equal,
        },
        "H": stats(np.stack(all_fields["H"])),
        "components": {n: stats(np.stack(all_fields[n])) for n in TERMS},
        "dHdt": stats(np.stack(all_fields["dHdt"])),
        "closure": stats(np.stack(closure)),
    }
    checks = [
        exact_vars,
        coords_equal,
        all(units_equal.values()),
        all(dims_equal.values()),
        output["H"]["inf_count"] == 0,
        all(v["inf_count"] == 0 for v in output["components"].values()),
        output["closure"]["inf_count"] == 0,
    ]
    output["status"] = "PASS" if all(checks) else "FAIL"
    qc = args.year_root / "qc"
    qc.mkdir(parents=True, exist_ok=True)
    target = qc / "hb_basic_qc.json"
    target.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": output["status"],
                "year": args.year,
                "days": len(files),
                "closure_max": output["closure"]["max"],
            },
            indent=2,
        )
    )
    if output["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
