"""§2.3 · Equation (6) · Mixed-layer warming from air–sea fluxes.

QFLUX = 86400 (QSRF − Qz + QLRF + QLHF + QSHF) / (ρ₀ cₚ H).
Fluxes in W m⁻² are positive into the ocean. Output is in °C per day.
"""

import numpy as np
from eq05_shortwave import transmission

RHO0 = 1024.0  # kg m⁻³
CP = 3850.0  # J kg⁻¹ K⁻¹
DAY = 86400.0  # s


def depth_coefficients(depth_m, fraction_through, mask, weight, total_area):
    """Area-average 1/H and (1 − Qz/QSRF)/H on the fine GLORYS grid.

    A single flux cell spans several mixed-layer depths. Averaging the
    coefficients keeps the contribution from each ocean point. Invalid
    or out-of-cell depths are excluded before division.
    """
    inverse = np.divide(1.0, depth_m, out=np.zeros_like(depth_m), where=mask)
    absorbed = np.divide(1.0 - fraction_through, depth_m, out=np.zeros_like(depth_m), where=mask)
    return (inverse * weight).sum() / total_area, (absorbed * weight).sum() / total_area


def flux_components(q, inverse_depth, absorbed_per_m):
    """Four warming contributions for one JRA-3Q cell."""
    factor = DAY / (RHO0 * CP)
    return {
        "QSRF_minus_Qz": factor * float(q.QSRF) * absorbed_per_m,
        "QLRF": factor * float(q.QLRF) * inverse_depth,
        "QLHF": factor * float(q.QLHF) * inverse_depth,
        "QSHF": factor * float(q.QSHF) * inverse_depth,
    }


def net_flux(components):
    """Sum SW, LW, LH and SH in their original order."""
    return sum(components.values())
