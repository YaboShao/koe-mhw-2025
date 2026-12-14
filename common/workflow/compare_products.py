"""Strict comparison of regenerated plot inputs; never adjusts acceptance tolerances."""

from pathlib import Path
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compare(data):
    import numpy as np
    import pandas as pd
    import xarray as xr

    records = []
    for entry in csv.DictReader((ROOT / "common/checks/DATA_MANIFEST.csv").open(encoding="utf-8")):
        name = entry["file"]
        ref, got = ROOT / "01_Data/processed" / name, Path(data) / name
        row = {"file": name, "status": "FAILED"}
        try:
            if digest(ref) != entry["sha256"]:
                raise ValueError("Packaged reference changed")
            row["sha256"] = digest(got)
            row["byte_equal"] = row["sha256"] == entry["sha256"]
            if ref.suffix == ".nc":
                with xr.open_dataset(ref) as a, xr.open_dataset(got) as b:
                    # Provenance attributes may contain new paths/timestamps. All
                    # variables, coordinates and missing values must match exactly.
                    xr.testing.assert_equal(a, b)
                    for variable in a.variables:
                        if a[variable].dtype != b[variable].dtype:
                            raise ValueError("Variable dtype changed: " + variable)
                    path_attributes = {
                        "current_source",
                        "window_source",
                        "raw_source",
                        "existing_current_product",
                        "existing_january_february_product",
                        "method_source",
                    }
                    checked_a, checked_b = a.copy(deep=False), b.copy(deep=False)
                    checked_a.attrs = {k: v for k, v in a.attrs.items() if k not in path_attributes}
                    checked_b.attrs = {k: v for k, v in b.attrs.items() if k not in path_attributes}
                    xr.testing.assert_identical(checked_a, checked_b)
                    row["comparison"] = (
                        "exact values/coords/dimensions/dtypes/scientific attributes; six explicit source-path attributes reported separately"
                    )
                    row["global_attribute_changes"] = [
                        k
                        for k in set(a.attrs) | set(b.attrs)
                        if str(a.attrs.get(k)) != str(b.attrs.get(k))
                    ]
                    row["variable_attribute_changes"] = {
                        n: [
                            k
                            for k in set(a[n].attrs) | set(b[n].attrs)
                            if str(a[n].attrs.get(k)) != str(b[n].attrs.get(k))
                        ]
                        for n in a.variables
                    }
            elif ref.suffix == ".csv":
                a, b = pd.read_csv(ref), pd.read_csv(got)
                pd.testing.assert_frame_equal(a, b, check_exact=True)
                row["comparison"] = "all rows, columns, dtypes and values exact"
            elif ref.suffix == ".json":
                if json.loads(ref.read_text()) != json.loads(got.read_text()):
                    raise ValueError("JSON values differ")
                row["comparison"] = "exact JSON values"
            elif not row["byte_equal"]:
                raise ValueError("File bytes differ")
            row["status"] = "PASS"
        except Exception as exc:
            row["error"] = str(exc)[:6000]
        records.append(row)
    return {
        "status": "PASS" if all(r["status"] == "PASS" for r in records) else "REVIEW_REQUIRED",
        "tolerance": "exact; no numeric tolerance introduced",
        "products": records,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    result = compare(args.data)
    args.report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result["status"])
    raise SystemExit(0 if result["status"] == "PASS" else 1)
