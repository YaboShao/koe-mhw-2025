"""§2.3 · Equation (2) · Mixed-layer depth H from a 1 °C cooling.

Use the shallowest valid potential temperature and the salinity there.
The threshold is σ₀(Tref − 1 °C) − σ₀(Tref), in kg m⁻³. Interpolate the
first valid crossing. A profile without a crossing has undefined H.
Inputs have dimensions (depth, latitude, longitude), with depth in m.
"""

import numpy as np
import gsw


def density_mld(
    theta: np.ndarray, salinity: np.ndarray, depth: np.ndarray, lat: np.ndarray, lon: np.ndarray
) -> dict[str, np.ndarray]:
    """Return H, the density increment and the flags describing each profile."""
    finite_t = np.isfinite(theta)
    levels = np.arange(depth.size)[:, None, None]
    first = finite_t.argmax(axis=0)
    has_theta = finite_t.any(axis=0)
    tref = np.take_along_axis(theta, first[None], axis=0)[0]
    tref[~has_theta] = np.nan
    sref = np.take_along_axis(salinity, first[None], axis=0)[0]
    sref[~has_theta] = np.nan
    # GLORYS so metadata identifies Practical Salinity; thetao is potential temperature.
    pressure = gsw.p_from_z(-depth[:, None, None], lat[None, :, None])
    sa = gsw.SA_from_SP(salinity, pressure, lon[None, None, :], lat[None, :, None])
    ct = gsw.CT_from_pt(sa, theta)
    sigma = gsw.sigma0(sa, ct)
    sa_ref = gsw.SA_from_SP(sref, pressure[0], lon[None, :], lat[:, None])
    ct_ref = gsw.CT_from_pt(sa_ref, tref)
    sigma_ref = gsw.sigma0(sa_ref, ct_ref)
    ct_cool = gsw.CT_from_pt(sa_ref, tref - 1.0)
    delta_sigma = gsw.sigma0(sa_ref, ct_cool) - sigma_ref
    threshold = sigma_ref + delta_sigma
    surface_nan = has_theta & (~np.isfinite(sref))
    threshold_nan = has_theta & ~surface_nan & (~np.isfinite(threshold))
    finite_sigma = np.isfinite(sigma)
    below = finite_sigma & (levels > first[None])
    hit = below & (sigma >= threshold[None])
    found = hit.any(axis=0)
    hi = hit.argmax(axis=0)
    lo = np.maximum(hi - 1, first)
    slo = np.take_along_axis(sigma, lo[None], axis=0)[0]
    shi = np.take_along_axis(sigma, hi[None], axis=0)[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        hrho = depth[lo] + (threshold - slo) * (depth[hi] - depth[lo]) / (shi - slo)
    bracket = (
        found
        & np.isfinite(slo)
        & np.isfinite(shi)
        & (slo < threshold)
        & (shi >= threshold)
        & np.isfinite(hrho)
    )
    insufficient = (
        has_theta & ~surface_nan & ~threshold_nan & (~below.any(axis=0) | (found & ~bracket))
    )
    no_crossing = has_theta & ~surface_nan & ~threshold_nan & ~found
    hrho[~bracket] = np.nan
    return {
        "H_rho_1Ceq": hrho,
        "Delta_sigma_1C": delta_sigma,
        "sigma0_surface": sigma_ref,
        "rho_crossing_found": found.astype("i1"),
        "rho_bracket_valid": bracket.astype("i1"),
        "rho_surface_nan": surface_nan.astype("i1"),
        "rho_threshold_nan": threshold_nan.astype("i1"),
        "rho_insufficient_profile": insufficient.astype("i1"),
        "rho_no_crossing": no_crossing.astype("i1"),
        "sigma0": sigma,
        "salinity": salinity,
    }
