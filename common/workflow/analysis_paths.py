"""Explicit paths and exact baseline contracts for isolated upstream runs."""

from pathlib import Path
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parents[2]


def raw_path(key):
    config = os.environ.get("PAPER_RAW_CONFIG")
    if not config:
        raise RuntimeError(
            "Set PAPER_RAW_CONFIG using run_pipeline.py; no implicit workstation paths"
        )
    values = json.loads(Path(config).read_text(encoding="utf-8-sig"))
    value = values.get(key)
    if not value:
        if key.endswith("_optional"):
            return product_path("unused_optional_inputs") / key
        raise ValueError(f"Missing raw input binding: {key}")
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f"Raw path must be absolute: {key}={value}")
    return path


def product_path(key):
    run = os.environ.get("PAPER_ANALYSIS_RUN_ROOT")
    if not run:
        raise RuntimeError("Set PAPER_ANALYSIS_RUN_ROOT using run_pipeline.py")
    return Path(run).resolve() / "products" / key


def spec_root():
    return ROOT / "common/checks/analysis_specs"


def array_signature(values):
    import numpy as np

    a = np.asarray(values)
    # Canonicalize NaN payload only; preserve shape, dtype, and all finite bits.
    if a.dtype.kind in "fc":
        a = a.copy()
        a[np.isnan(a)] = np.nan
    a = np.ascontiguousarray(a)
    return {
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "sha256": hashlib.sha256(a.tobytes()).hexdigest(),
    }


def dataset_contract(path):
    import xarray as xr

    with xr.open_dataset(path) as ds:
        return {
            name: {"dims": list(ds[name].dims), **array_signature(ds[name].values)}
            for name in sorted(ds.variables)
        }


def verify_baseline_contract(path):
    expected = json.loads((spec_root() / "baseline_array_contract.json").read_text())[
        Path(path).name
    ]
    observed = dataset_contract(path)
    if observed != expected["variables"]:
        # Measured threshold exception with an exact array signature. The original exact
        # contract remains immutable; any further/unreviewed difference fails.
        review_path = spec_root() / "baseline_reviewed_exception.json"
        if review_path.is_file():
            review = json.loads(review_path.read_text(encoding="utf-8"))
            if (
                Path(path).name == review["file"]
                and expected["file_sha256"] == review["reference_file_sha256"]
                and observed == review["reviewed_variables"]
            ):
                return {
                    "status": "PASS",
                    "comparison": "measured threshold deviation; exact match to specified reference arrays",
                    "reference_file_sha256": expected["file_sha256"],
                    "review": str(review_path),
                    "metrics": review["metrics"],
                    "downstream_acceptance": "still required",
                }
        raise RuntimeError(
            f"Rebuilt baseline differs from frozen coordinates/values: {path}; no tolerance applied"
        )
    return {
        "status": "PASS",
        "comparison": "exact decoded values, masks, coordinates, dtype and dimensions",
        "reference_file_sha256": expected["file_sha256"],
    }
