"Current-field window and provenance helpers used by the full-period mean current fields."
from __future__ import annotations

import hashlib

import sys

from pathlib import Path

import pandas as pd

import xarray as xr

HERE = Path(__file__).resolve().parent

PAPER = HERE.parent.parent

sys.path.insert(0, str(PAPER))

import config

CURRENT = (
    PAPER
    / "daily_currents/production/intermediate/daily_hadv_surface_current_raw_anomaly_20250401_20250901.nc"
)

CURRENT_QC = PAPER / "daily_currents/production/qc/calculation_qc.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def verified_window(ds: xr.Dataset, start: str, end: str) -> xr.Dataset:
    expected = pd.date_range(start, end, freq="D")
    sub = ds.sel(time=slice(start, end))
    actual = pd.DatetimeIndex(sub.time.values).normalize()
    if not actual.equals(expected):
        raise ValueError(f"Missing/misdated window days: {start} to {end}; actual={actual}")
    return sub
