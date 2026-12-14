"""§2.2 · Equation (1) · June–September marine heatwave activity, Figure 1b."""

import numpy as np


def annual_activity(intensity, accepted, area_km2, ocean):
    """Return Σ(day, cell) I × A × Δt in °C km² day for a single JJAS season.

    The first two arrays have dimensions (day, latitude, longitude). The
    area and ocean mask have dimensions (latitude, longitude). One sample
    represents one day. The calling code selects the exceedance days of
    qualified events from common/mhw.py before slicing the season.
    """
    active_intensity = np.where(accepted, intensity, 0)
    return float(np.sum(active_intensity * area_km2[None] * ocean[None]))
