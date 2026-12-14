"""Quantities that several figures use, evaluated on the packaged products."""

import numpy as np
import pandas as pd

from config import DATA_ROOT


def annual(filename, column, *, factor=1.0):
    """Return the series in plotted units and report 2025 against the reference period."""
    table = pd.read_csv(DATA_ROOT / filename).set_index("year", verify_integrity=True)
    series = table[column].sort_index() * factor
    baseline = series.loc[1994:2023]
    if len(baseline) != 30 or not np.isfinite(series).all():
        raise ValueError(f"Incomplete series in {filename}")
    print(column, "2025 =", series.at[2025], "1994–2023 mean =", baseline.mean())
    return series


def contributions(filename):
    """Select the route A regional integrals used for the bars, in °C."""
    data = pd.read_csv(DATA_ROOT / filename)
    return data.loc[data.route == "A"].set_index("region", verify_integrity=True)


def current_speed(filename, dim, periods, east, north):
    """Calculate the speed of each time-mean velocity vector, in m/s."""
    import xarray as xr

    with xr.open_dataset(DATA_ROOT / filename) as data:
        for period in periods:
            field = data.sel({dim: period})
            speed = np.hypot(field[east].values, field[north].values)
            np.testing.assert_allclose(
                speed, field.speed_of_mean_vector.values, rtol=2e-6, atol=2e-7, equal_nan=True
            )
            print(period, "speed range (m/s)", np.nanmin(speed), np.nanmax(speed))
