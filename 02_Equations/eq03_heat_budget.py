"""§2.3 · Equation (3) · TENDENCY = QFLUX + HADV + RES, Figures 1d and 3c."""


def residual(tendency, surface_flux, horizontal_advection):
    """Unresolved warming in the same units as the three input terms."""
    return tendency - surface_flux - horizontal_advection


def combined_residual(table):
    """Recover Figure 1d's RES_star from the detailed heat-budget output.

    The calculation separately saves covariance, diffusion, entrainment and
    the remaining closure residual. Sum those terms in the original order
    for the reported three-term balance. Units are °C per day.
    """
    terms = ["COV", "HDIF", "VDIF", "ENT", "RES"]
    return float(table.loc[terms, "mean_degC_day"].sum())
