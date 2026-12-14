"""Shared scientific functions for the new 145E meridional section.

The functions in this module are a local, auditable migration of the old
formal OHT/OVT method.  The only geometric rotation is from ``vo`` across a
fixed-latitude section to ``uo`` across a fixed-longitude section.  The
four-term formulas below are the formulas used by the old formal
``S3_OHT_4term/calc.py`` implementation:

    DYN   = rho0*Cp * (v25-vclim) * Tclim * area
    THERM = rho0*Cp * Vclim * (T25-Tclim) * area
    INT   = rho0*Cp * (v25-vclim) * (T25-Tclim) * area
    COV   = rho0*Cp * [(vT)25-v25*T25 - ((vT)clim-vclim*Tclim)] * area

The cell-level sum of these four terms equals the direct signed OHT anomaly.
This module does not read raw files and does not know event dates; those
responsibilities remain in the task-local ``calc.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


RHO0 = 1024.0
CP = 3850.0
RHO_CP = RHO0 * CP
EARTH_RADIUS_M = 6_371_000.0
M3S_TO_SV = 1.0e-6
W_TO_PW = 1.0e-15
PW_TO_TW = 1000.0


@dataclass(frozen=True)
class FixedDepthGeometry:
    """Native layers selected by nearest center to the requested depth."""

    all_depth_centers_m: np.ndarray
    all_bounds_m: np.ndarray
    selected_indices: np.ndarray
    depth_centers_m: np.ndarray
    top_m: np.ndarray
    bottom_m: np.ndarray
    dz_m: np.ndarray
    target_depth_m: float
    deepest_native_depth_center_m: float
    effective_lower_interface_m: float


@dataclass(frozen=True)
class SectionGeometry:
    """Native horizontal coordinates and meridional section lengths."""

    longitude_degE: float
    latitude_degN: np.ndarray
    ds_m: np.ndarray
    latitude_bounds_degN: np.ndarray


def midpoint_depth_bounds(depth_centers_m: Sequence[float]) -> np.ndarray:
    """Return old-formal midpoint layer bounds from every native depth center.

    The first bound is clipped at the surface and the last bound extends from
    the last two native centers.  This is intentionally the same construction
    used by the old ``infer_depth_axis_from_raw_depths`` function.
    """

    depth = np.unique(np.asarray(depth_centers_m, dtype=np.float64))
    depth = depth[np.isfinite(depth)]
    depth.sort()
    if depth.size < 2:
        raise ValueError("At least two finite native depth centers are required.")
    bounds = np.empty(depth.size + 1, dtype=np.float64)
    bounds[1:-1] = 0.5 * (depth[:-1] + depth[1:])
    bounds[0] = max(0.0, depth[0] - 0.5 * (depth[1] - depth[0]))
    bounds[-1] = depth[-1] + 0.5 * (depth[-1] - depth[-2])
    if not np.all(np.diff(bounds) > 0):
        raise ValueError("Native depth centers do not produce strictly increasing bounds.")
    return bounds


def select_nearest_native_depth_geometry(
    depth_centers_m: Sequence[float], target_depth_m: float = 400.0
) -> FixedDepthGeometry:
    """Select layers through the native center nearest the target depth.

    This is deliberately not ``depth <= target``.  The nearest native center
    is selected first; all shallower native layers through that index are
    integrated with their midpoint-interface thicknesses, without inventing a
    partial cell at the requested target depth.
    """

    depth = np.unique(np.asarray(depth_centers_m, dtype=np.float64))
    depth = depth[np.isfinite(depth)]
    depth.sort()
    bounds = midpoint_depth_bounds(depth)
    nearest_idx = int(np.argmin(np.abs(depth - float(target_depth_m))))
    selected = np.arange(nearest_idx + 1, dtype=np.int64)
    top = bounds[selected]
    bottom = bounds[selected + 1]
    dz = bottom - top
    return FixedDepthGeometry(
        all_depth_centers_m=depth,
        all_bounds_m=bounds,
        selected_indices=selected,
        depth_centers_m=depth[selected],
        top_m=top,
        bottom_m=bottom,
        dz_m=dz,
        target_depth_m=float(target_depth_m),
        deepest_native_depth_center_m=float(depth[nearest_idx]),
        effective_lower_interface_m=float(bottom[-1]),
    )


def meridional_section_geometry(
    latitude_centers_degN: Sequence[float], longitude_degE: float = 145.0
) -> SectionGeometry:
    """Construct positive northward line lengths for a fixed-longitude section.

    The latitude bounds are center midpoints plus half-spacing outer bounds.
    ``ds`` is ``R*dlatitude`` in radians; unlike the old zonal section there is
    no cosine(latitude) factor.
    """

    lat = np.asarray(latitude_centers_degN, dtype=np.float64)
    if lat.ndim != 1 or lat.size < 2 or not np.all(np.isfinite(lat)):
        raise ValueError("At least two finite latitude centers are required.")
    order = np.argsort(lat)
    sorted_lat = lat[order]
    if np.any(np.diff(sorted_lat) <= 0):
        raise ValueError("Latitude centers must be unique and sortable.")
    bounds = np.empty(sorted_lat.size + 1, dtype=np.float64)
    bounds[1:-1] = 0.5 * (sorted_lat[:-1] + sorted_lat[1:])
    bounds[0] = sorted_lat[0] - 0.5 * (sorted_lat[1] - sorted_lat[0])
    bounds[-1] = sorted_lat[-1] + 0.5 * (sorted_lat[-1] - sorted_lat[-2])
    ds_sorted = EARTH_RADIUS_M * np.deg2rad(np.diff(bounds))
    ds = np.empty_like(ds_sorted)
    ds[order] = ds_sorted
    return SectionGeometry(
        longitude_degE=float(longitude_degE),
        latitude_degN=lat,
        ds_m=ds,
        latitude_bounds_degN=bounds,
    )


def fixed_layer_thickness(nt: int, nlat: int, dz_m: Sequence[float]) -> np.ndarray:
    """Broadcast fixed native ``dz`` to ``(time, latitude, depth)``."""

    dz = np.asarray(dz_m, dtype=np.float64)
    return np.broadcast_to(dz[np.newaxis, np.newaxis, :], (nt, nlat, dz.size)).copy()


def h1_partial_layer_thickness(
    h1_m: np.ndarray, top_m: Sequence[float], bottom_m: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Return H1-clipped native thickness and profile validity.

    Parameters
    ----------
    h1_m:
        Array shaped ``(time, latitude)`` in metres.
    top_m, bottom_m:
        Native midpoint-interface arrays for all available depth centers.

    Returns
    -------
    dz_eff, profile_valid:
        ``dz_eff`` is shaped ``(time, latitude, depth)``.  A finite H1 inside
        the available native bounds receives full layers plus one partial
        bottom layer.  NaN, negative, or deeper-than-available H1 profiles are
        returned as invalid with NaN thickness, never filled or extrapolated.
    """

    h = np.asarray(h1_m, dtype=np.float64)
    if h.ndim != 2:
        raise ValueError("H1 must have shape (time, latitude).")
    top = np.asarray(top_m, dtype=np.float64)
    bottom = np.asarray(bottom_m, dtype=np.float64)
    if top.ndim != 1 or bottom.shape != top.shape or np.any(bottom <= top):
        raise ValueError("Invalid native layer interfaces.")
    valid_profile = np.isfinite(h) & (h >= top[0]) & (h <= bottom[-1])
    lower = np.minimum(h[..., np.newaxis], bottom[np.newaxis, np.newaxis, :])
    dz = np.clip(lower - top[np.newaxis, np.newaxis, :], 0.0, bottom - top)
    dz[~valid_profile, :] = np.nan
    return dz, valid_profile


def build_cell_terms(
    thetao_degC: np.ndarray,
    normal_velocity_m_s: np.ndarray,
    ds_m: Sequence[float],
    dz_eff_m: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build signed/inflow cell contributions and the valid-cell mask.

    Input data are shaped ``(time, depth, latitude)`` while ``dz_eff_m`` is
    shaped ``(time, latitude, depth)``.  The output preserves depth-resolved
    terms before any spatial sum.
    """

    theta = np.asarray(thetao_degC, dtype=np.float64)
    normal = np.asarray(normal_velocity_m_s, dtype=np.float64)
    dz = np.asarray(dz_eff_m, dtype=np.float64)
    if theta.shape != normal.shape or theta.ndim != 3:
        raise ValueError("thetao and normal velocity must share (time, depth, latitude) shape.")
    expected_dz = (theta.shape[0], theta.shape[2], theta.shape[1])
    if dz.shape != expected_dz:
        raise ValueError(f"dz_eff must have shape {expected_dz}, got {dz.shape}.")
    ds = np.asarray(ds_m, dtype=np.float64)
    if ds.shape != (theta.shape[2],) or np.any(~np.isfinite(ds)) or np.any(ds <= 0):
        raise ValueError("ds must be positive and match the latitude dimension.")

    area = dz.transpose(0, 2, 1) * ds[np.newaxis, np.newaxis, :]
    valid = np.isfinite(theta) & np.isfinite(normal) & np.isfinite(area) & (area > 0)
    theta_valid = np.where(valid, theta, 0.0)
    normal_valid = np.where(valid, normal, 0.0)
    normal_plus = np.where(valid & (normal > 0.0), normal, 0.0)
    return {
        "thetao_degC": np.where(valid, theta, np.nan),
        "normal_velocity_m_s": np.where(valid, normal, np.nan),
        "normal_theta_m_s_degC": np.where(valid, normal * theta, np.nan),
        "dz_eff_m": dz.copy(),
        "cell_area_m2": area,
        "valid_cell": valid.astype(np.int8),
        "OVT_signed_m3s_cell": np.where(valid, normal_valid * area, np.nan),
        "OHT_signed_W_cell": np.where(valid, RHO_CP * normal_valid * theta_valid * area, np.nan),
        "OVT_inflow_m3s_cell": np.where(valid, normal_plus * area, np.nan),
        "OHT_inflow_W_cell": np.where(valid, RHO_CP * normal_plus * theta_valid * area, np.nan),
    }


def summarize_daily(
    dates: Sequence[pd.Timestamp],
    terms: Mapping[str, np.ndarray],
    mode: str,
    profile_valid: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Integrate cell terms while retaining depth-resolved contributions."""

    dates = pd.DatetimeIndex(dates)
    valid = terms["valid_cell"].astype(bool)
    area = terms["cell_area_m2"]
    total_measure = np.nansum(np.where(np.isfinite(area), area, 0.0), axis=(1, 2))
    valid_measure = np.nansum(np.where(valid, area, 0.0), axis=(1, 2))
    valid_count = valid.sum(axis=(1, 2)).astype(np.int64)
    expected_count = int(valid.shape[1] * valid.shape[2])
    theta_num = np.nansum(np.where(valid, terms["thetao_degC"] * area, 0.0), axis=(1, 2))
    normal_num = np.nansum(np.where(valid, terms["normal_velocity_m_s"] * area, 0.0), axis=(1, 2))
    theta_mean = np.divide(
        theta_num, valid_measure, out=np.full(len(dates), np.nan), where=valid_measure > 0
    )
    normal_mean = np.divide(
        normal_num, valid_measure, out=np.full(len(dates), np.nan), where=valid_measure > 0
    )

    def daily_sum(name: str, scale: float = 1.0) -> np.ndarray:
        return np.nansum(terms[name], axis=(1, 2)) * scale

    daily = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "mode": mode,
            "OVT_signed_Sv": daily_sum("OVT_signed_m3s_cell", M3S_TO_SV),
            "OVT_inflow_Sv": daily_sum("OVT_inflow_m3s_cell", M3S_TO_SV),
            "OHT_signed_PW": daily_sum("OHT_signed_W_cell", W_TO_PW),
            "OHT_inflow_PW": daily_sum("OHT_inflow_W_cell", W_TO_PW),
            "OHT_signed_TW": daily_sum("OHT_signed_W_cell", W_TO_PW * PW_TO_TW),
            "OHT_inflow_TW": daily_sum("OHT_inflow_W_cell", W_TO_PW * PW_TO_TW),
            "section_theta_mean_degC": theta_mean,
            "section_normal_velocity_mean_m_s": normal_mean,
            "valid_cell_count": valid_count,
            "expected_cell_count": expected_count,
            "missing_cell_fraction": 1.0 - valid_count / expected_count,
            "total_possible_section_measure_m2": total_measure,
            "valid_section_measure_m2": valid_measure,
            "profile_valid_count": (
                np.sum(profile_valid, axis=1).astype(np.int64)
                if profile_valid is not None
                else np.full(len(dates), expected_count, dtype=np.int64)
            ),
        }
    )
    depth = {
        "OVT_signed_Sv_by_depth": np.nansum(terms["OVT_signed_m3s_cell"], axis=2) * M3S_TO_SV,
        "OVT_inflow_Sv_by_depth": np.nansum(terms["OVT_inflow_m3s_cell"], axis=2) * M3S_TO_SV,
        "OHT_signed_PW_by_depth": np.nansum(terms["OHT_signed_W_cell"], axis=2) * W_TO_PW,
        "OHT_inflow_PW_by_depth": np.nansum(terms["OHT_inflow_W_cell"], axis=2) * W_TO_PW,
    }
    return daily, depth


class CalendarDayCellClimatology:
    """Old-formal same-calendar-day cell climatology accumulator.

    Values are accumulated per cell only when that cell is valid.  February
    29 is excluded exactly as in the old formal producer.  The class stores
    velocity, temperature, and velocity-temperature products so the S3 four
    terms can be calculated from the same cell products rather than from a
    separately reconstructed regional mean.
    """

    def __init__(self, depth_count: int, latitude_count: int) -> None:
        self.month_days = [
            f"{month:02d}-{day:02d}"
            for month in range(1, 13)
            for day in range(1, 32)
            if not (month == 2 and day == 29)
        ]
        self.index = {value: i for i, value in enumerate(self.month_days)}
        shape = (len(self.month_days), depth_count, latitude_count)
        self.sum_v = np.zeros(shape, dtype=np.float64)
        self.sum_t = np.zeros(shape, dtype=np.float64)
        self.sum_vt = np.zeros(shape, dtype=np.float64)
        self.sum_v_inflow = np.zeros(shape, dtype=np.float64)
        self.sum_vt_inflow = np.zeros(shape, dtype=np.float64)
        self.count = np.zeros(shape, dtype=np.int16)

    def add(self, dates: Sequence[pd.Timestamp], terms: Mapping[str, np.ndarray]) -> None:
        v = terms["normal_velocity_m_s"]
        t = terms["thetao_degC"]
        vt = terms["normal_theta_m_s_degC"]
        valid = terms["valid_cell"].astype(bool)
        for it, date in enumerate(pd.DatetimeIndex(dates)):
            idx = self.index.get(f"{date.month:02d}-{date.day:02d}")
            if idx is None:
                continue
            good = valid[it]
            self.sum_v[idx] += np.where(good, v[it], 0.0)
            self.sum_t[idx] += np.where(good, t[it], 0.0)
            self.sum_vt[idx] += np.where(good, vt[it], 0.0)
            self.sum_v_inflow[idx] += np.where(good & (v[it] > 0.0), v[it], 0.0)
            self.sum_vt_inflow[idx] += np.where(good & (v[it] > 0.0), vt[it], 0.0)
            self.count[idx] += good.astype(np.int16)

    def mean_for_dates(self, dates: Sequence[pd.Timestamp]) -> dict[str, np.ndarray]:
        dates = pd.DatetimeIndex(dates)
        shape = (len(dates), self.count.shape[1], self.count.shape[2])
        v = np.full(shape, np.nan, dtype=np.float64)
        t = np.full(shape, np.nan, dtype=np.float64)
        vt = np.full(shape, np.nan, dtype=np.float64)
        v_inflow = np.full(shape, np.nan, dtype=np.float64)
        vt_inflow = np.full(shape, np.nan, dtype=np.float64)
        count_out = np.zeros(shape, dtype=np.int16)
        for it, date in enumerate(dates):
            idx = self.index.get(f"{date.month:02d}-{date.day:02d}")
            if idx is None:
                continue
            count = self.count[idx]
            good = count > 0
            denom = np.where(good, count, 1)
            v[it] = np.where(good, self.sum_v[idx] / denom, np.nan)
            t[it] = np.where(good, self.sum_t[idx] / denom, np.nan)
            vt[it] = np.where(good, self.sum_vt[idx] / denom, np.nan)
            v_inflow[it] = np.where(good, self.sum_v_inflow[idx] / denom, np.nan)
            vt_inflow[it] = np.where(good, self.sum_vt_inflow[idx] / denom, np.nan)
            count_out[it] = count
        return {
            "normal_velocity_clim_m_s": v,
            "thetao_clim_degC": t,
            "normal_theta_clim_m_s_degC": vt,
            "normal_velocity_inflow_clim_m_s": v_inflow,
            "normal_theta_inflow_clim_m_s_degC": vt_inflow,
            "baseline_count_cell": count_out,
        }


def four_term_decomposition(
    v25: np.ndarray,
    t25: np.ndarray,
    vt25: np.ndarray,
    vclim: np.ndarray,
    tclim: np.ndarray,
    vtclim: np.ndarray,
    area_m2: np.ndarray,
    baseline_count_cell: np.ndarray | None = None,
) -> dict[str, np.ndarray | float]:
    """Apply the old S3 four-term algebra at every valid cell.

    ``area_m2`` must be the same target/climatology integration geometry for
    the comparison being decomposed.  This is automatic for fixed native depth
    and must be an explicit, documented geometry policy for an H1 baseline.
    The function refuses no geometry policy silently; it simply applies the
    exact old formula and returns closure diagnostics.
    """

    arrays = [v25, t25, vt25, vclim, tclim, vtclim, area_m2]
    shapes = {np.asarray(a).shape for a in arrays}
    if len(shapes) != 1:
        raise ValueError(f"Four-term inputs must have identical shapes; got {shapes}.")
    valid = np.ones_like(v25, dtype=bool)
    for array in arrays:
        valid &= np.isfinite(array)
    if baseline_count_cell is not None:
        valid &= np.asarray(baseline_count_cell) > 0
    valid &= area_m2 > 0
    v_prime = v25 - vclim
    t_prime = t25 - tclim
    cov_2025 = vt25 - v25 * t25
    cov_clim = vtclim - vclim * tclim
    dyn = np.where(valid, RHO_CP * v_prime * tclim * area_m2, np.nan)
    therm = np.where(valid, RHO_CP * vclim * t_prime * area_m2, np.nan)
    interaction = np.where(valid, RHO_CP * v_prime * t_prime * area_m2, np.nan)
    covariance = np.where(valid, RHO_CP * (cov_2025 - cov_clim) * area_m2, np.nan)
    direct = np.where(valid, RHO_CP * (vt25 - vtclim) * area_m2, np.nan)
    total = dyn + therm + interaction + covariance
    closure = total - direct
    return {
        "DYN_W_cell": dyn,
        "THERM_W_cell": therm,
        "INT_W_cell": interaction,
        "COV_W_cell": covariance,
        "direct_delta_OHT_W_cell": direct,
        "four_term_sum_W_cell": total,
        "closure_W_cell": closure,
        "valid_cell": valid.astype(np.int8),
        "closure_max_abs_W": (
            float(np.nanmax(np.abs(closure))) if np.any(np.isfinite(closure)) else float("nan")
        ),
        "closure_rmse_W": (
            float(np.sqrt(np.nanmean(closure**2))) if np.any(np.isfinite(closure)) else float("nan")
        ),
    }
