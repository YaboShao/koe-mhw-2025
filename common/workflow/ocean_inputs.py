"""Read 0–1062 m temperature without modifying raw files."""

from contextlib import ExitStack, contextmanager
import numpy as np
import pandas as pd
import xarray as xr
from analysis_paths import raw_path


def temperature_paths(month):
    root = raw_path("glorys_history") / month[:4]
    complete_month = (
        root / "monthly_chunks_0_to_1062m" / f"CMEMS_thetao_{month}_0_to_1062m_120E240E_20N60N.nc"
    )
    if complete_month.is_file():
        return [complete_month]
    if 4 <= int(month[4:]) <= 9:
        return [complete_month]
    return [
        root / f"CMEMS_thetao_{month[:4]}_0_300m_FullYear_120E240E_20N60N.nc",
        root / "monthly_chunks_deep" / f"CMEMS_thetao_{month}_318m_to_1062m_120E240E_20N60N.nc",
    ]


def salinity_path(month):
    return (
        raw_path("glorys_salinity")
        / month[:4]
        / "monthly_chunks"
        / f"GLORYS_so_{month}_0_to_1062m_120E240E_20N60N.nc"
    )


@contextmanager
def open_temperature_month(month, lat_bounds, lon_bounds):
    period = pd.Period(month, freq="M")
    with ExitStack() as stack:
        parts = []
        for path in temperature_paths(month):
            ds = stack.enter_context(xr.open_dataset(path))
            # Select the month and requested region before joining depth blocks.
            parts.append(
                ds[["thetao"]].sel(
                    time=slice(period.start_time, period.end_time),
                    latitude=slice(*lat_bounds),
                    longitude=slice(*lon_bounds),
                )
            )
        if len(parts) == 2:
            for coord in ("time", "latitude", "longitude"):
                if not np.array_equal(parts[0][coord], parts[1][coord]):
                    raise ValueError(f"Shallow/deep coordinate mismatch: {month} {coord}")
        ds = parts[0] if len(parts) == 1 else xr.concat(parts, dim="depth", join="exact")
        z = ds.depth.values
        if len(z) != 36 or not np.all(np.diff(z) > 0) or not 1062 < z[-1] < 1063:
            raise ValueError(f"Unexpected 0–1062 m depth grid: {month}")
        expected = pd.date_range(period.start_time, period.end_time, freq="D")
        if not pd.DatetimeIndex(ds.time.values).normalize().equals(expected):
            raise ValueError(f"Incomplete temperature month: {month}")
        yield ds
