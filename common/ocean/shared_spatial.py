"""Reusable grid geometry helpers; figure-specific scientific formulas stay local."""

from __future__ import annotations

import numpy as np


EARTH_RADIUS_KM = 6371.0


def regular_latlon_cell_area_km2(lat, lon) -> np.ndarray:
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    if lat.ndim != 1 or lon.ndim != 1 or lat.size < 2 or lon.size < 2:
        raise ValueError("lat and lon must be one-dimensional coordinates with at least two cells")
    lat_edges = np.empty(lat.size + 1, dtype=float)
    lat_edges[1:-1] = (lat[:-1] + lat[1:]) / 2
    lat_edges[0] = lat[0] - (lat[1] - lat[0]) / 2
    lat_edges[-1] = lat[-1] + (lat[-1] - lat[-2]) / 2
    lon_width = np.deg2rad(float(np.median(np.diff(lon))))
    band = EARTH_RADIUS_KM**2 * lon_width * np.diff(np.sin(np.deg2rad(lat_edges)))
    return np.repeat(band[:, None], lon.size, axis=1)
