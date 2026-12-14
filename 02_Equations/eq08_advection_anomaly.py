"""§2.3 · Equation (8) · Decompose HADV′, Figures 4 and S5.

Products are formed at each depth. Each is vertically integrated with
its own year's H before the same-calendar-day anomaly is calculated.
The four terms are background, dynamic, thermal and interaction.
"""

from eqS1_directional_advection import dynamic_components


def advection_products(u_bar, v_bar, u_prime, v_prime, tx_bar, ty_bar, tx_prime, ty_prime):
    """Return the x and y components of each physical term, in °C s⁻¹."""
    background = (-u_bar * tx_bar, -v_bar * ty_bar)
    dynamic = dynamic_components(u_prime, v_prime, tx_bar, ty_bar)
    thermal = (-u_bar * tx_prime, -v_bar * ty_prime)
    interaction = (-u_prime * tx_prime, -v_prime * ty_prime)
    return background + dynamic + thermal + interaction


def contribution_anomaly(current, historical_mean):
    """Δ is the 2025 contribution minus the 1994–2023 mean for this date.

    The mixed-layer depth varies across years. Even the background term
    can have a nonzero anomaly. Time integration follows this subtraction.
    """
    return current - historical_mean
