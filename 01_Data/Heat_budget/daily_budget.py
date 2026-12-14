"""Daily 2025 mixed-layer budget. Equations (4)–(7) operate on the prepared daily fields."""

from __future__ import annotations

import importlib.util
import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from ocean_inputs import temperature_paths
from eq04_temperature_tendency import centered_tendency
from eq05_shortwave import transmission
from eq06_surface_flux import DAY, CP, RHO0, depth_coefficients, flux_components, net_flux
from eq07_horizontal_advection import horizontal_advection, layer_integral

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
_config_spec = importlib.util.spec_from_file_location("r145_config", PAPER / "config.py")
assert _config_spec and _config_spec.loader
config = importlib.util.module_from_spec(_config_spec)
_config_spec.loader.exec_module(config)
MLD = (
    PAPER
    / "01_MLD_DIAGNOSTIC"
    / "density_1C_equiv_202412_202509"
    / "intermediate"
    / "mld_density_1Ceq_20241201_20250930.nc"
)
LEGACY = Path("historical_method_reference/HB_full_native_GLORYS_202412_202509/")
JRA_RAW = config.JRA3Q_HEATFLUX_ROOT
GLORYS = config.GLORYS_1062_ROOT
EXPERIMENT = HERE / "HB_Hrho1Ceq_202504_202509"
OUT = EXPERIMENT / "intermediate"
DAILY_2D = OUT / "daily_2d"
OCEAN_SOURCE = "current"
H_FIELD_NAME = "H_rho_1Ceq"
HALO_TEMP_DROP_C = 1.0

START, END = pd.Timestamp("2025-04-01"), pd.Timestamp("2025-09-30")
# Defaults preserve the established central-in-time interior plus a one-day
# preceding H halo and a backward one-sided final endpoint.  Optional modes
# below are only for independently stored windows whose raw record starts or
# ends at a calendar boundary.
H_START, H_END = START - pd.Timedelta(days=1), END
INITIAL_TENDENCY_MODE, FINAL_TENDENCY_MODE = "centered", "backward-one-sided"
PARENT = dict(lat_min=30.0, lat_max=47.0, lon_min=143.0, lon_max=182.0)
REGION = dict(lat_min=32.0, lat_max=45.0, lon_min=145.0, lon_max=180.0)
KH, KV = 100.0, 1.0e-5
EARTH_RADIUS_M = 6_371_000.0


def canon(ds: xr.Dataset) -> xr.Dataset:
    rename = {
        a: b for a, b in {"latitude": "lat", "longitude": "lon"}.items() if a in ds and b not in ds
    }
    return ds.rename(rename).sortby("lat").sortby("lon")


def h1(theta: np.ndarray, z: np.ndarray, drop_c: float = 1.0) -> np.ndarray:
    """Audited H1 helper, used only for the two-degree gradient halo.

    Reported cells are overwritten from the frozen MLD product below.  This
    halo is necessary for the inherited wet-neighbour horizontal operators;
    it is not a new MLD product and is never written as one.
    """
    wet = np.isfinite(theta)
    first = wet.argmax(1)
    has_wet = wet.any(1)
    ref = np.take_along_axis(theta, first[:, None], 1)[:, 0]
    target = ref - drop_c
    level = np.arange(theta.shape[1])[None, :, None, None]
    crossed = wet & (theta <= target[:, None]) & (level > first[:, None])
    hit = crossed.any(1)
    hi = crossed.argmax(1)
    lo = np.maximum(hi - 1, first)
    t0 = np.take_along_axis(theta, lo[:, None], 1)[:, 0]
    t1 = np.take_along_axis(theta, hi[:, None], 1)[:, 0]
    out = z[lo] + (target - t0) * (z[hi] - z[lo]) / (t1 - t0)
    out[(~has_wet) | (~hit) | ~np.isfinite(out)] = np.nan
    return out


def at_h(a: np.ndarray, z: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    zz = np.r_[0.0, z]
    f = np.concatenate((a[:, :1], a), axis=1)
    hi = np.clip(np.searchsorted(zz, H, side="right"), 1, len(zz) - 1)
    lo = hi - 1
    low = np.take_along_axis(f, lo[:, None], 1)[:, 0]
    high = np.take_along_axis(f, hi[:, None], 1)[:, 0]
    value = low + (high - low) * (H - zz[lo]) / (zz[hi] - zz[lo])
    grad = (high - low) / (zz[hi] - zz[lo])
    bad = ~np.isfinite(H) | (H <= 0) | (H > z[-1])
    value[bad] = np.nan
    grad[bad] = np.nan
    return value, grad


def derivative(a: np.ndarray, coord: np.ndarray, axis: int) -> np.ndarray:
    """Audited centred/one-sided immediate-wet-neighbour derivative."""
    a = np.asarray(a, float)
    out = np.full_like(a, np.nan)
    for i in range(a.shape[axis]):
        ix = [slice(None)] * a.ndim
        ix[axis] = i
        mid = a[tuple(ix)]
        if i > 0:
            im = ix.copy()
            im[axis] = i - 1
            left, dl = a[tuple(im)], coord[i] - coord[i - 1]
        else:
            left = None
        if i < a.shape[axis] - 1:
            ip = ix.copy()
            ip[axis] = i + 1
            right, dr = a[tuple(ip)], coord[i + 1] - coord[i]
        else:
            right = None
        if left is not None and right is not None:
            both = np.isfinite(left) & np.isfinite(mid) & np.isfinite(right)
            out[tuple(ix)][both] = ((right - left) / (dl + dr))[both]
        if right is not None:
            one = np.isfinite(mid) & np.isfinite(right) & ~np.isfinite(out[tuple(ix)])
            out[tuple(ix)][one] = ((right - mid) / dr)[one]
        if left is not None:
            one = np.isfinite(mid) & np.isfinite(left) & ~np.isfinite(out[tuple(ix)])
            out[tuple(ix)][one] = ((mid - left) / dl)[one]
    return out


def gradients(a: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dlon, dlat = np.deg2rad(lon), np.deg2rad(lat)
    gx = derivative(a, dlon, -1) / (EARTH_RADIUS_M * np.cos(dlat)[:, None])
    gy = derivative(a, dlat, -2) / EARTH_RADIUS_M
    return gx, gy


def divergence(fx: np.ndarray, fy: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    return gradients(fx, lat, lon)[0] + gradients(fy, lat, lon)[1]


class FrozenHrho1Ceq:
    """Read the qualified MLD diagnostic; it is authoritative in the target grid."""

    def __init__(self) -> None:
        with xr.open_dataset(MLD) as ds:
            q = ds.sel(
                time=slice(H_START, H_END),
                lat=slice(REGION["lat_min"], REGION["lat_max"]),
                lon=slice(REGION["lon_min"], REGION["lon_max"]),
            ).load()
        if H_FIELD_NAME not in q:
            raise KeyError(f"qualified H input lacks requested variable {H_FIELD_NAME!r}")
        self.h = q[H_FIELD_NAME].transpose("time", "lat", "lon")
        self.area = q.cell_area_m2.transpose("lat", "lon")
        self.ocean = q.official_surface_ocean_mask.transpose("lat", "lon").astype(bool)
        self.lat = self.h.lat.values
        self.lon = self.h.lon.values
        expected = pd.date_range(H_START, H_END, freq="D")
        if not self.h.time.to_index().equals(expected):
            raise RuntimeError(
                "H_rho_1Ceq intermediate lacks the requested temporal stencil and daily sequence"
            )
        if self.h.attrs.get("units") != "m":
            raise RuntimeError("H_rho_1Ceq units must be metres")

    def day(self, date: pd.Timestamp) -> np.ndarray:
        return self.h.sel(time=date).values.astype(float)


class FluxInput:
    """Rebuild only the missing wider JRA3Q cache using its audited remap.

    The pre-existing 2025 1-degree cache ends at 34N and cannot supply the
    new 32--45N region.  This reads the same precomputed JRA3Q four-flux files,
    daily-averages them, and applies the same documented linear lat/lon
    interpolation only to the required 32--45N, 145--180E centres.
    """

    names = ("QSRF", "QLRF", "QLHF", "QSHF")

    def __init__(self) -> None:
        target_lat, target_lon = np.unique(bins(frozen.lat, frozen.lon)[0]), np.unique(
            bins(frozen.lat, frozen.lon)[1]
        )
        monthly = []
        for period in pd.period_range(START, END, freq="M"):
            month = period.month
            path = JRA_RAW / f"JRA3Q_NP_{period.year}{month:02d}_heatflux_native_Wm2.nc"
            with xr.open_dataset(path) as ds:
                q = (
                    canon(ds)[list(self.names)]
                    .resample(time="1D")
                    .mean()
                    .interp(lat=target_lat, lon=target_lon, method="linear")
                    .load()
                )
            expected = pd.date_range(f"{period.year}-{month:02d}-01", periods=len(q.time), freq="D")
            q = q.assign_coords(time=expected)
            monthly.append(q)
        self.q = xr.concat(monthly, "time")
        self.q = self.q.sel(time=slice(START, END))
        expected = pd.date_range(START, END, freq="D")
        if not self.q.time.to_index().equals(expected):
            raise RuntimeError("JRA3Q cache does not provide the requested daily sequence")

    def day(self, date: pd.Timestamp) -> xr.Dataset:
        return self.q.sel(time=date)


def bins(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.floor(lat + 0.5).astype(int), np.floor(lon + 0.5).astype(int)


def flux_terms(
    date: pd.Timestamp, H: np.ndarray, area: np.ndarray, src: FluxInput
) -> dict[str, np.ndarray]:
    """Recreate the audited fine-H JRA3Q surface-flux decomposition locally.

    For every 1-degree JRA cell, H-dependent coefficients are the official
    GLORYS-area mean over the part of that cell inside the new study region.
    They are then mapped to native target cells for exact target-region means.
    """
    lat, lon = frozen.lat, frozen.lon
    latbin, lonbin = bins(lat, lon)
    fields = {
        "QSRF_minus_Qz": np.full(H.shape, np.nan),
        "QLRF": np.full(H.shape, np.nan),
        "QLHF": np.full(H.shape, np.nan),
        "QSHF": np.full(H.shape, np.nan),
    }
    valid = frozen.ocean.values & np.isfinite(H) & (H > 0)
    jra = src.day(date)
    f = transmission(H)
    for la in np.unique(latbin):
        jm = latbin == la
        for lo in np.unique(lonbin):
            mask = jm[:, None] & (lonbin[None, :] == lo) & valid
            weight = np.where(mask, area, 0.0)
            den = weight.sum()
            if den <= 0:
                continue
            # Do not allow land/no-H NaNs to enter a 0-weight sum: IEEE
            # arithmetic would otherwise turn 0/NaN into a spurious NaN.
            invh, swcoef = depth_coefficients(H, f, mask, weight, den)
            try:
                q = jra.sel(lat=la, lon=lo)
            except KeyError as exc:
                raise RuntimeError(
                    f"JRA3Q 1-degree cache has no required cell ({la}, {lo})"
                ) from exc
            values = flux_components(q, invh, swcoef)
            cell = jm[:, None] & (lonbin[None, :] == lo)
            for name, value in values.items():
                fields[name][cell] = value
    fields["QFLUX"] = net_flux(fields)
    return fields


def target_slice(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ji = np.flatnonzero((lat >= REGION["lat_min"]) & (lat <= REGION["lat_max"]))
    ii = np.flatnonzero((lon >= REGION["lon_min"]) & (lon <= REGION["lon_max"]))
    if (
        ji.size != frozen.lat.size
        or ii.size != frozen.lon.size
        or not np.array_equal(lat[ji], frozen.lat)
        or not np.array_equal(lon[ii], frozen.lon)
    ):
        raise RuntimeError(
            "Raw GLORYS target coordinates do not exactly match H_rho_1Ceq coordinates"
        )
    return ji, ii


def state(date: pd.Timestamp, flux: FluxInput, audit: dict[str, float]) -> dict[str, np.ndarray]:
    if OCEAN_SOURCE == "current":
        month = date.strftime("%Y%m")
        with ExitStack() as stack:
            fields = []
            for variable, names in (("thetao", ["thetao"]), ("uo_vo", ["uo", "vo"])):
                parts = []
                for tpath in temperature_paths(month):
                    path = Path(str(tpath).replace("CMEMS_thetao_", f"CMEMS_{variable}_"))
                    if not path.is_file():
                        raise FileNotFoundError(f"Missing ocean source for {date:%Y-%m-%d}: {path}")
                    ds = stack.enter_context(xr.open_dataset(path))
                    parts.append(
                        ds[names].sel(
                            time=date,
                            latitude=slice(PARENT["lat_min"], PARENT["lat_max"]),
                            longitude=slice(PARENT["lon_min"], PARENT["lon_max"]),
                        )
                    )
                fields.append(
                    parts[0] if len(parts) == 1 else xr.concat(parts, dim="depth", join="exact")
                )
            raw = canon(xr.merge(fields, join="exact")).load()
            if raw.sizes["depth"] != 36 or not np.all(np.diff(raw.depth.values) > 0):
                raise RuntimeError(f"Unexpected 0–1062 m depth grid for {date:%Y-%m-%d}")
    elif OCEAN_SOURCE == "historical_0_266m":
        year = date.year
        tp = GLORYS / str(year) / f"CMEMS_thetao_{year}_0_300m_FullYear_120E240E_20N60N.nc"
        up = GLORYS / str(year) / f"CMEMS_uo_vo_{year}_0_300m_FullYear_120E240E_20N60N.nc"
        if not tp.is_file() or not up.is_file():
            raise FileNotFoundError(f"Missing ocean source files for {date:%Y-%m-%d}: {tp}; {up}")
        with xr.open_dataset(tp) as a, xr.open_dataset(up) as b:
            raw = (
                canon(xr.merge((a[["thetao"]], b[["uo", "vo"]])))
                .sel(
                    time=date,
                    lat=slice(PARENT["lat_min"], PARENT["lat_max"]),
                    lon=slice(PARENT["lon_min"], PARENT["lon_max"]),
                )
                .load()
            )
    else:
        raise ValueError(f"Unsupported ocean source mode: {OCEAN_SOURCE}")
    z, lat, lon = (
        raw.depth.values.astype(float),
        raw.lat.values.astype(float),
        raw.lon.values.astype(float),
    )
    T, U, V = (raw[name].values.astype(float)[None] for name in ("thetao", "uo", "vo"))
    jj, ii = target_slice(lat, lon)
    H = h1(T, z, HALO_TEMP_DROP_C)[0]
    Hf = frozen.day(date)
    probe = H[np.ix_(jj, ii)]
    paired = np.isfinite(probe) & np.isfinite(Hf)
    audit["raw_h1_vs_hrho_pair_count"] += int(paired.sum())
    audit["raw_h1_vs_hrho_nan_mask_mismatch_count"] += int(
        np.logical_xor(np.isfinite(probe), np.isfinite(Hf)).sum()
    )
    if paired.any():
        audit["raw_h1_vs_hrho_max_abs_difference_m"] = max(
            audit["raw_h1_vs_hrho_max_abs_difference_m"],
            float(np.abs(probe[paired] - Hf[paired]).max()),
        )
    # H_rho_1Ceq covers the exact study domain. Keep the inherited H1-only
    # outer stencil so the audited gradient operator at the boundary is not
    # altered; every reported grid cell uses H_rho_1Ceq directly.
    H[np.ix_(jj, ii)] = Hf
    intT, intU, intV = (layer_integral(x, z, H[None])[0] for x in (T, U, V))
    Tm, um, vm = intT / H, intU / H, intV / H
    _, dTdz = at_h(T, z, H[None])
    dTdz = dTdz[0]
    T3, U3, V3 = T[0], U[0], V[0]
    dTdx = np.array([gradients(T3[k], lat, lon)[0] for k in range(len(z))])
    dTdy = np.array([gradients(T3[k], lat, lon)[1] for k in range(len(z))])
    # Formal HADV order: take native-grid 3-D centre/one-sided wet-neighbour
    # derivatives on the GLORYS halo, then crop and integrate with target H.
    # Hence HADV never needs an MLD field outside the reported study domain.
    hadv = horizontal_advection(U3, V3, dTdx, dTdy, jj, ii, z, Hf)
    upm, vpm, tpm = U3 - um[None], V3 - vm[None], T3 - Tm[None]
    fx = layer_integral((upm * tpm)[None], z, H[None])[0]
    fy = layer_integral((vpm * tpm)[None], z, H[None])[0]
    dfx, dfy = gradients(fx, lat, lon)[0], gradients(fy, lat, lon)[1]
    lap = np.array([divergence(*gradients(T3[k], lat, lon), lat, lon) for k in range(len(z))])
    # Like HADV, HDIF's horizontal derivatives are complete before the target
    # crop; its local 0--H integral therefore needs only target H.
    hdif = KH * layer_integral(lap[:, jj][:, :, ii][None], z, Hf[None])[0] / Hf * DAY
    # H_START/H_END are the qualified temporal stencil.  For an explicitly
    # requested first-day one-sided run H_START equals START, which makes ENT
    # use H(t+1)-H(t), consistent with the first-day TENDENCY treatment.
    hprev = frozen.day(max(date - pd.Timedelta(days=1), H_START))
    hnext = frozen.day(min(date + pd.Timedelta(days=1), H_END))
    Ttarget = T[:, :, jj[:, None], ii]
    tm_prev = layer_integral(Ttarget, z, hprev[None])[0] / hprev
    tm_next = layer_integral(Ttarget, z, hnext[None])[0] / hnext
    out = {
        "Tm": Tm[np.ix_(jj, ii)],
        "HADV": hadv,
        "COV": (-(dfx + dfy) / H)[np.ix_(jj, ii)] * DAY,
        "HDIF": hdif,
        "VDIF": (KV * dTdz / H)[np.ix_(jj, ii)] * DAY,
        "ENT": ((tm_next - tm_prev) / 2.0),
        "H": Hf,
    }
    # A requested next-day H halo is used only for temporal differencing; it
    # does not require (or emit) a next-day surface-flux product.
    if START <= date <= END:
        out.update(flux_terms(date, Hf, frozen.area.values, flux))
    else:
        out.update(
            {
                name: np.full_like(Hf, np.nan)
                for name in ("QFLUX", "QSRF_minus_Qz", "QLRF", "QLHF", "QSHF")
            }
        )
    return out


def mean_and_fraction(a: np.ndarray, H: np.ndarray) -> tuple[float, float]:
    base = frozen.ocean.values
    good = base & np.isfinite(H) & np.isfinite(a)
    w = frozen.area.values
    den = w[base].sum()
    if not good.any():
        return np.nan, 0.0
    return float((a[good] * w[good]).sum() / w[good].sum()), float(w[good].sum() / den)


def resolved_terms(core: dict[str, np.ndarray], tend: np.ndarray) -> dict[str, np.ndarray]:
    terms = {
        "TENDENCY": tend,
        **{
            name: core[name]
            for name in (
                "QFLUX",
                "QSRF_minus_Qz",
                "QLRF",
                "QLHF",
                "QSHF",
                "HADV",
                "COV",
                "HDIF",
                "VDIF",
                "ENT",
            )
        },
    }
    resolved = (
        terms["QFLUX"] + terms["HADV"] + terms["COV"] + terms["HDIF"] + terms["VDIF"] + terms["ENT"]
    )
    terms["RES"] = terms["TENDENCY"] - resolved
    return terms


def write_row(
    core: dict[str, np.ndarray],
    tend: np.ndarray,
    date: pd.Timestamp,
    rows: list[dict],
    coverage: list[dict],
) -> dict[str, np.ndarray]:
    terms = resolved_terms(core, tend)
    row = {"date": date.strftime("%Y-%m-%d")}
    for name, field in terms.items():
        value, fraction = mean_and_fraction(field, core["H"])
        row[name] = value
        coverage.append({"date": row["date"], "component": name, "valid_area_fraction": fraction})
    _, hfrac = mean_and_fraction(np.ones_like(core["H"]), core["H"])
    row["Hrho1Ceq_valid_area_fraction"] = hfrac
    rows.append(row)
    return terms


def write_daily_2d(
    core: dict[str, np.ndarray], terms: dict[str, np.ndarray], dHdt: np.ndarray, date: pd.Timestamp
) -> None:
    """Write one immutable, target-grid daily product for later spatial subsets."""
    DAILY_2D.mkdir(parents=True, exist_ok=True)
    fields = {"H": core["H"], "dHdt": dHdt, **terms}
    data_vars = {
        name: (
            ("lat", "lon"),
            np.asarray(value, dtype=np.float32),
            {"units": "m" if name == "H" else "m day-1" if name == "dHdt" else "degC day-1"},
        )
        for name, value in fields.items()
    }
    data_vars["abs_dHdt_gt100"] = (
        ("lat", "lon"),
        (np.abs(dHdt) > 100.0).astype(np.uint8),
        {"units": "1", "description": "1 where |dHdt| > 100 m day-1"},
    )
    data_vars["abs_dHdt_gt250"] = (
        ("lat", "lon"),
        (np.abs(dHdt) > 250.0).astype(np.uint8),
        {"units": "1", "description": "1 where |dHdt| > 250 m day-1"},
    )
    ds = xr.Dataset(
        data_vars,
        coords={"lat": frozen.lat, "lon": frozen.lon},
        attrs={
            "experiment": "Hrho1Ceq HB CANDIDATE",
            "H_source": str(MLD),
            "boundary_halo": "Inherited raw H1 helper is used only outside 145-180E,32-45N for unchanged horizontal stencils.",
            "formula": "TENDENCY = QFLUX + HADV + COV + HDIF + VDIF + ENT + RES",
        },
    ).expand_dims(time=[date])
    ds.to_netcdf(DAILY_2D / f"HB_daily_2d_Hrho1Ceq_{date:%Y%m%d}.nc", mode="w")


def main() -> None:
    global START, END, H_START, H_END, INITIAL_TENDENCY_MODE, FINAL_TENDENCY_MODE
    global frozen, MLD, GLORYS, OUT, DAILY_2D, OCEAN_SOURCE, H_FIELD_NAME, HALO_TEMP_DROP_C
    parser = argparse.ArgumentParser(
        description="Run the Hrho1Ceq HB candidate without modifying H1 products."
    )
    parser.add_argument("--start", default="2025-04-01", help="inclusive YYYY-MM-DD")
    parser.add_argument("--end", default="2025-09-30", help="inclusive YYYY-MM-DD")
    parser.add_argument(
        "--mld-file", type=Path, default=MLD, help="qualified H_rho_1Ceq NetCDF input"
    )
    parser.add_argument(
        "--ocean-root", type=Path, default=GLORYS, help="root for the selected ocean-source mode"
    )
    parser.add_argument(
        "--ocean-source",
        choices=("current", "historical_0_266m"),
        default="current",
        help="raw thetao/uo/vo file layout",
    )
    parser.add_argument(
        "--out-root", type=Path, default=OUT, help="independent intermediate output directory"
    )
    parser.add_argument(
        "--h-variable", default=H_FIELD_NAME, help="name of the qualified target-grid H field"
    )
    parser.add_argument(
        "--halo-temp-drop-c",
        type=float,
        default=HALO_TEMP_DROP_C,
        help="temperature drop used for the outer COV-stencil H halo",
    )
    parser.add_argument(
        "--initial-tendency",
        choices=("centered", "forward-one-sided"),
        default="centered",
        help="temporal treatment on the first reported day",
    )
    parser.add_argument(
        "--final-tendency",
        choices=("backward-one-sided", "centered-with-next"),
        default="backward-one-sided",
        help="temporal treatment on the last reported day",
    )
    args = parser.parse_args()
    START, END = pd.Timestamp(args.start), pd.Timestamp(args.end)
    if END < START:
        raise ValueError("--end must not precede --start")
    INITIAL_TENDENCY_MODE, FINAL_TENDENCY_MODE = args.initial_tendency, args.final_tendency
    H_START = (
        START if INITIAL_TENDENCY_MODE == "forward-one-sided" else START - pd.Timedelta(days=1)
    )
    H_END = END + pd.Timedelta(days=1) if FINAL_TENDENCY_MODE == "centered-with-next" else END
    MLD, GLORYS, OUT, DAILY_2D, OCEAN_SOURCE, H_FIELD_NAME, HALO_TEMP_DROP_C = (
        args.mld_file,
        args.ocean_root,
        args.out_root,
        args.out_root / "daily_2d",
        args.ocean_source,
        args.h_variable,
        args.halo_temp_drop_c,
    )
    if HALO_TEMP_DROP_C <= 0:
        raise ValueError("--halo-temp-drop-c must be positive")
    if not MLD.is_file():
        raise FileNotFoundError(f"Missing qualified H_rho_1Ceq input: {MLD}")
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = FrozenHrho1Ceq()
    flux = FluxInput()
    dates = pd.date_range(H_START, H_END, freq="D")
    rows: list[dict] = []
    coverage: list[dict] = []
    audit = {
        "raw_h1_vs_hrho_pair_count": 0,
        "raw_h1_vs_hrho_nan_mask_mismatch_count": 0,
        "raw_h1_vs_hrho_max_abs_difference_m": 0.0,
    }
    if INITIAL_TENDENCY_MODE == "forward-one-sided":
        previous = state(dates[0], flux, audit)
        current = state(dates[1], flux, audit)
        first_tend = current["Tm"] - previous["Tm"]
        first_dHdt = current["H"] - previous["H"]
        first_terms = write_row(previous, first_tend, START, rows, coverage)
        write_daily_2d(previous, first_terms, first_dHdt, START)
        print(f"completed {START.date()}", flush=True)
        loop_dates = dates[2:]
    else:
        previous = state(dates[0], flux, audit)
        current = state(dates[1], flux, audit)
        loop_dates = dates[2:]
    for date in loop_dates:
        following = state(date, flux, audit)
        outdate = date - pd.Timedelta(days=1)
        tend = centered_tendency(previous["Tm"], following["Tm"])
        dHdt = (following["H"] - previous["H"]) / 2.0
        terms = write_row(current, tend, outdate, rows, coverage)
        write_daily_2d(current, terms, dHdt, outdate)
        previous, current = current, following
        print(f"completed {outdate.date()}", flush=True)
    if FINAL_TENDENCY_MODE == "backward-one-sided":
        endpoint_tend = current["Tm"] - previous["Tm"]
        endpoint_dHdt = current["H"] - previous["H"]
        endpoint_terms = write_row(current, endpoint_tend, END, rows, coverage)
        write_daily_2d(current, endpoint_terms, endpoint_dHdt, END)
    daily = pd.DataFrame(rows)
    expected = pd.date_range(START, END, freq="D")
    if (
        len(daily) != len(expected)
        or daily.date.iloc[0] != START.strftime("%Y-%m-%d")
        or daily.date.iloc[-1] != END.strftime("%Y-%m-%d")
    ):
        raise RuntimeError("Output did not retain the requested period")
    # Preserve enough precision for strict component-sum algebra in the CSV
    # verification, rather than letting text rounding masquerade as closure.
    label = f"{START:%Y%m%d}_{END:%Y%m%d}"
    daily.to_csv(
        OUT / f"HB_daily_regional_mean_Hrho1Ceq_{label}.csv", index=False, float_format="%.17g"
    )
    pd.DataFrame(coverage).to_csv(
        OUT / f"HB_daily_valid_area_fraction_Hrho1Ceq_{label}.csv",
        index=False,
        float_format="%.17g",
    )
    means = (
        daily.drop(columns="date").mean().rename_axis("component").reset_index(name="mean_degC_day")
    )
    means.to_csv(OUT / f"HB_period_mean_Hrho1Ceq_{label}.csv", index=False, float_format="%.17g")
    metadata = {
        "status": "Hrho1Ceq HB CANDIDATE",
        "period": [str(START.date()), str(END.date())],
        "region": "145-180E, 32-45N",
        "units": "degC day-1",
        "frozen_MLD": "new-project H_rho_1Ceq from the MLD density-equivalent diagnostic; no crossing is NaN",
        "formula": "TENDENCY = QFLUX + HADV + COV + HDIF + VDIF + ENT + RES",
        "components": {
            "HADV": "(1/H) integral_0^H[-u*dT/dx-v*dT/dy] dz * 86400; 3-D GLORYS native metric wet-neighbour gradients are evaluated on the halo before target crop",
            "COV": "-(1/H) div[int_0^H((u-um)(T-Tm),(v-vm)(T-Tm)) dz] * 86400",
            "HDIF": "KH/H * int_0^H laplacian(T) dz * 86400; 3-D laplacian is evaluated on the GLORYS halo before target crop; KH=100 m2 s-1",
            "VDIF": "+KV/H*dT/ddepth|H * 86400; KV=1e-5 m2 s-1 (audited corrected sign)",
            "ENT": "[Tm_profile(t,H(t+1))-Tm_profile(t,H(t-1))]/2 day in the interior; it follows temporal_tendency one-sided modes at requested boundaries",
            "QFLUX": "JRA3Q fine-H QSRF-Qz + QLRF + QLHF + QSHF; positive warms the ocean",
        },
        "inputs": {
            "H_rho_1Ceq": str(MLD),
            "GLORYS_3D": str(GLORYS),
            "JRA3Q_native_monthly": str(JRA_RAW),
            "audited_method_source_read_only": str(LEGACY),
        },
        "spatial_mean": "official e1t*e2t attached to the MLD intermediate; H-valid plus each component's finite mask",
        "raw_h1_vs_hrho_boundary_audit": audit,
        "two_d_provenance": f"Daily target-grid 2-D terms are retained separately in {DAILY_2D}; the inherited raw-H1 outer stencil is used only beyond the reported 145-180E,32-45N grid.",
        "temporal_tendency": {
            "initial": INITIAL_TENDENCY_MODE,
            "interior": "centered",
            "final": FINAL_TENDENCY_MODE,
        },
    }
    (OUT / f"HB_component_metadata_Hrho1Ceq_{label}.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print("WROTE", OUT, flush=True)


if __name__ == "__main__":
    main()
