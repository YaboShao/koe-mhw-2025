"""Supplement · Equation (S1) · Zonal and meridional dynamic contributions."""


def dynamic_components(u_prime, v_prime, mean_dtdx, mean_dtdy):
    """Return −u′ ∂T̄/∂x and −v′ ∂T̄/∂y at each depth, in °C s⁻¹.

    Equation (8) retains both terms through vertical integration and
    subtraction of the historical mean. Figures S4 and S6 use their
    cumulative anomalies before and during the event, respectively.
    """
    return -u_prime * mean_dtdx, -v_prime * mean_dtdy
