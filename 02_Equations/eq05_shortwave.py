"""§2.3 · Equation (5) · Penetrating shortwave radiation for Jerlov type I water."""

import numpy as np


def transmission(depth_m):
    """Return the fraction of incoming shortwave remaining at depth H (m)."""
    return 0.58 * np.exp(-depth_m / 0.35) + 0.42 * np.exp(-depth_m / 23.0)


def penetrating_shortwave(shortwave, depth_m):
    """Qz in W m⁻². Equation (6) uses the absorbed fraction 1 − transmission."""
    return shortwave * transmission(depth_m)
