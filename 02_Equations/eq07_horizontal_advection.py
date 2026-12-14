"""§2.3 · Equation (7) · Mixed-layer horizontal advection in °C per day.

Calculate the temperature gradients on the native GLORYS grid with its
neighbouring cells. Form the velocity-gradient product at each depth,
crop to the study area, and then integrate over the local depth H.
"""

import numpy as np


def horizontal_advection(u, v, dtdx, dtdy, rows, columns, depth, H):
    """Velocity is in m s⁻¹, temperature gradients in °C m⁻¹ and depths in m."""
    rate = -(u * dtdx + v * dtdy)
    local = rate[:, rows][:, :, columns]
    return layer_integral(local[None], depth, H[None])[0] / H * 86400.0


def layer_integral(a: np.ndarray, z: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Piecewise-linear integral over 0–H including the last partial layer."""
    zz = np.r_[0.0, z]
    f = np.concatenate((a[:, :1], a), axis=1)
    dz = np.diff(zz)
    length = np.clip(H[:, None] - zz[:-1, None, None], 0.0, dz[:, None, None])
    end = f[:, :-1] + (f[:, 1:] - f[:, :-1]) * length / dz[None, :, None, None]
    integ = np.nansum(0.5 * (f[:, :-1] + end) * length, axis=1)
    bad = np.any((length > 0) & ~np.isfinite(f[:, :-1] + f[:, 1:]), axis=1)
    integ[bad | ~np.isfinite(H) | (H <= 0)] = np.nan
    return integ
