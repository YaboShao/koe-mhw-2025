"""Regression against the actual failed 1999-04-18 formal HADV and mask."""

import sys

sys.dont_write_bytecode = True
import netCDF4 as nc
import numpy as np
import pandas as pd
import xarray as xr
import hadv_attribution as c


def main():
    year = 1999
    d = pd.Timestamp("2025-04-18")
    g = c.grid()
    arrays = []
    legacy = []
    decoding = []
    for kind, names in [("thetao", ["thetao"]), ("uo_vo", ["uo", "vo"])]:
        p = c.rawfile(year, d.month, kind)
        with xr.open_dataset(p) as ds, nc.Dataset(p) as raw:
            for name in names:
                a = c.read(ds, name, d.day, g)
                b = np.asarray(
                    np.ma.filled(raw[name][d.day - 1, :, g["js"], g["ins"]], np.nan), float
                )
                recovered = np.isfinite(a) & ~np.isfinite(b)
                arrays.append(a)
                legacy.append(b)
                decoding.append(
                    dict(
                        variable=name,
                        legacy_extra_masked_cells=int(recovered.sum()),
                        recovered_min=float(a[recovered].min()) if recovered.any() else None,
                        recovered_max=float(a[recovered].max()) if recovered.any() else None,
                        source_attrs={
                            n: np.asarray(raw[name].getncattr(n)).tolist()
                            for n in raw[name].ncattrs()
                            if n
                            in (
                                "_FillValue",
                                "valid_min",
                                "valid_max",
                                "scale_factor",
                                "add_offset",
                            )
                        },
                    )
                )
    with xr.open_dataset(c.historical_file(year, d)) as ds:
        H, S = (ds[n].values.astype(float).squeeze() for n in ("H", "HADV"))

    def total(fields):
        T, U, V = fields
        gx, gy = c.production.gradients(T, g["lat"], g["lon"])
        return c.integral((-(U * gx + V * gy))[:28], g["z"][:28], H, g)

    new, old = total(arrays), total(legacy)
    newcheck, oldcheck = c.compare(new, S), c.compare(old, S)
    rounding = c.compare(new.astype("float32").astype(float), S)
    # Match production's explicit per-depth implementation as another check
    # on use of the generic production gradient with a stacked depth axis.
    T, U, V = arrays
    grad = [c.production.gradients(T[k], g["lat"], g["lon"]) for k in range(28)]
    explicit = c.integral(
        -(U[:28] * np.stack([p[0] for p in grad]) + V[:28] * np.stack([p[1] for p in grad])),
        g["z"][:28],
        H,
        g,
    )
    implementation = c.compare(new, explicit)
    checks = dict(
        known_failed_day_formal_mask_reproduced=newcheck["mask_mismatch"] == 0,
        known_failed_day_formal_values_reproduced=newcheck["max_abs"] <= c.SAVED_TOL_C_DAY,
        legacy_mask_error_reproduced=oldcheck["mask_mismatch"] == 5,
        production_per_depth_gradient_equivalence=implementation["max_abs"] <= c.CLOSURE_TOL_C_DAY
        and implementation["mask_mismatch"] == 0,
    )
    result = dict(
        status="PASS" if all(checks.values()) else "FAIL",
        checks=checks,
        date="1999-04-18",
        legacy_reproduction=oldcheck,
        production_decoding_reproduction=newcheck,
        after_same_float32_storage_comparison=rounding,
        per_depth_gradient_comparison=implementation,
        decoding=decoding,
        finding="netCDF4 default auto-mask additionally masks valid_min/max excursions; the formal xarray reader retains them. All v2 scientific reads now use xarray directly.",
        v1_results="Invalidated by this counterexample; retained separately, not reused",
    )
    c.dump(c.QC / "PRODUCTION_DECODING_REGRESSION.json", result)
    print(__import__("json").dumps(result, indent=2))
    if not all(checks.values()):
        raise RuntimeError("Production-decoding regression failed")


if __name__ == "__main__":
    main()
