"""Independent saved-product closure and formal-reproduction gates."""

from __future__ import annotations
import argparse
import hashlib
import json
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import xarray as xr
import hadv_attribution as c
from hadv_attribution_context import REFERENCE


def run(dates, pilot=False, artifacts=False):
    prefix = "pilot_" if pilot else ""
    yearly = []
    for y in c.YEARS:
        for d in dates:
            path = c.QC / "yearly" / str(y) / f"{d:%m%d}.json"
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["status"] != "PASS":
                raise RuntimeError(f"Year/day QC FAIL: {path}")
            for route, checks in record["checks"].items():
                for level in ("algebra_3d", "vertical_daily_grid", "source_reproduction"):
                    yearly.append(
                        dict(year=y, date=str(d.date()), route=route, level=level, **checks[level])
                    )
    frame = pd.DataFrame(yearly)
    frame.to_csv(c.TABLES / f"{prefix}yearly_qc_statistics.csv", index=False, float_format="%.17g")
    daily = pd.read_csv(c.TABLES / f"{prefix}daily.csv")
    summary = pd.read_csv(c.TABLES / f"{prefix}cumulative.csv")
    yreg = pd.read_csv(c.TABLES / f"{prefix}yearly_daily.csv")
    formal = pd.read_csv(c.TABLES / f"{prefix}formal_comparisons.csv")
    algebra = frame[frame.level == "algebra_3d"]
    vertical = frame[frame.level == "vertical_daily_grid"]
    source = frame[(frame.level == "source_reproduction") & (frame.route == "A")]
    checks = {
        "year_day_records_complete": len(frame) == len(c.YEARS) * len(dates) * 2 * 3,
        "algebra_3d_machine_precision": algebra.max_abs.max() <= c.ALGEBRA_TOL_C_S
        and algebra.mask_mismatch.max() == 0,
        "vertical_daily_grid_machine_precision": vertical.max_abs.max() <= c.CLOSURE_TOL_C_DAY
        and vertical.mask_mismatch.max() == 0,
        "route_A_reproduces_each_formal_year": source.max_abs.max() <= c.SAVED_TOL_C_DAY
        and source.mask_mismatch.max() == 0,
        "yearly_regional_closure": yreg.closure_residual.abs().max() <= c.CLOSURE_TOL_C_DAY,
        "daily_region_rows_complete": len(daily) == len(dates) * 2 * 3,
        "no_formal_valid_cells_discarded": bool(
            (daily.valid_cells == daily.formal_valid_cells).all()
        ),
        "regional_cumulative_internal_closure": summary.closure_residual.abs().max()
        <= c.CLOSURE_TOL_C_DAY * len(dates),
        "regional_cumulative_four_physical_terms": np.max(
            abs(summary.HADV_anom - summary[list(c.PHYSICAL)].sum(axis=1))
        )
        <= c.CLOSURE_TOL_C_DAY * len(dates),
    }
    decoding = json.loads(
        (c.QC / "PRODUCTION_DECODING_REGRESSION.json").read_text(encoding="utf-8")
    )
    checks["known_failed_day_production_decoding_regression"] = decoding["status"] == "PASS"
    f = formal[
        (formal.route == "A")
        & formal.comparison.isin(["anomaly_vs_formal", "clim_vs_formal", "2025_vs_formal"])
    ]
    checks["route_A_formal_anomaly_clim_2025_grid"] = (
        f.max_abs.max() <= c.SAVED_TOL_C_DAY and f.mask_mismatch.max() == 0
    )
    av = summary[summary.route == "A"]
    checks["route_A_cumulative_formal_match"] = (
        max(abs(av.HADV_anom - av.formal_HADV_own_mask)) <= c.CUMULATIVE_SAVED_TOL_C
    )
    pooled = []
    errors = []
    h_max = 0.0
    h_masks = 0
    for d in dates:
        with xr.open_dataset(c.OUT / "yearly" / "2025" / f"{d:%m%d}.nc") as yds, xr.open_dataset(
            c.MLD
        ) as hds:
            hc = c.compare(yds.H.values, hds.H_rho_1Ceq.sel(time=d).values)
            h_max = max(h_max, hc["max_abs"])
            h_masks = max(h_masks, hc["mask_mismatch"])
        with xr.open_dataset(c.OUT / "daily_anomaly" / f"{d:%Y%m%d}.nc") as ds:
            for route in c.ROUTES:
                a = ds.HADV_anom.sel(route=route).values
                b = ds.components_anom.sel(route=route).values.sum(axis=0)
                e = a - b
                result = c.compare(a, b)
                pooled.append(dict(date=str(d.date()), route=route, **result))
                errors.append(e[np.isfinite(e)])
    es = c.stats(np.concatenate(errors))
    checks["saved_anomaly_grid_closure"] = (
        es["max_abs"] <= c.CLOSURE_TOL_C_DAY and max(p["mask_mismatch"] for p in pooled) == 0
    )
    checks["current_H_matches_frozen_Hrho1Ceq"] = h_max <= 1e-6 and h_masks == 0
    protected = json.loads(
        (c.BASE_QC / "PROTECTED_ARTIFACT_HASHES.json").read_text(encoding="utf-8")
    )
    mismatches = [
        p
        for p, h in protected.items()
        if not __import__("pathlib").Path(p).is_file()
        or hashlib.sha256(__import__("pathlib").Path(p).read_bytes()).hexdigest() != h
    ]
    checks["protected_existing_artifacts_unchanged"] = not mismatches
    inputs = json.loads((c.QC / "PREFLIGHT.json").read_text(encoding="utf-8"))["files"]
    raw_changed = []
    from pathlib import Path

    for record in inputs:
        p = Path(record["path"])
        if (
            not p.is_file()
            or p.stat().st_size != record["bytes"]
            or p.stat().st_mtime_ns != record["mtime_ns"]
        ):
            raw_changed.append(str(p))
    checks["monthly_raw_file_metadata_unchanged_since_preflight"] = not raw_changed
    if not pilot:
        expected = json.loads(REFERENCE.read_text(encoding="utf-8"))["region_results"]
        for region in ("high_value", "non_high_value", "whole_region"):
            a = float(av.set_index("region").loc[region, "HADV_anom"])
            target = expected[region]["cumulative_C"]
            checks[f"{region}_frozen_formal_cumulative_match"] = (
                abs(a - target) <= c.CUMULATIVE_SAVED_TOL_C
            )
    if artifacts:
        files = list((c.HERE / "figures").glob("*.png"))
        from PIL import Image

        checks["required_figures_present"] = len(files) >= 4 and all(
            p.stat().st_size > 15000 for p in files
        )
        for p in files:
            with Image.open(p) as image:
                image.verify()
        checks["report_present"] = (c.HERE / "EXACT_HADV_ATTRIBUTION_REPORT.md").is_file()
        immutable = json.loads(
            (c.BASE_QC / "IMMUTABLE_SOURCE_final.json").read_text(encoding="utf-8")
        )
        checks["immutable_baseline_files_unchanged"] = (
            not immutable["changed"]
            and not immutable["removed"]
            and immutable["unchanged_since_start"]
        )
    pooled_year = []
    for (route, level), ff in frame.groupby(["route", "level"]):
        n = ff.n.sum()
        pooled_year.append(
            dict(
                route=route,
                level=level,
                n=int(n),
                mean=float((ff["mean"] * ff.n).sum() / n),
                rmse=float(np.sqrt((ff.rmse**2 * ff.n).sum() / n)),
                max_abs=float(ff.max_abs.max()),
                maximum_of_record_p95_abs=float(ff.p95_abs.max()),
                p95_note="Individual year/day exact P95 in yearly_qc_statistics.csv; this summary is maximum of those P95 values, not pooled P95",
            )
        )
    result = dict(
        status="PASS" if all(checks.values()) else "FAIL",
        checks={k: bool(v) for k, v in checks.items()},
        period=[str(dates[0].date()), str(dates[-1].date())],
        n_days=len(dates),
        thresholds=dict(
            algebra_C_s=c.ALGEBRA_TOL_C_S,
            closure_C_day=c.CLOSURE_TOL_C_DAY,
            saved_float32_C_day=c.SAVED_TOL_C_DAY,
            saved_cumulative_C=c.CUMULATIVE_SAVED_TOL_C,
        ),
        anomaly_grid_error_statistics_C_day=es,
        yearly_pooled_statistics=pooled_year,
        formal_route_A_max_abs_C_day=float(f.max_abs.max()),
        protected_artifact_mismatches=mismatches,
        raw_files_changed_since_preflight=raw_changed,
    )
    c.dump(c.QC / ("PILOT_QC.json" if pilot else "FINAL_QC.json"), result)
    print(json.dumps(result, indent=2), flush=True)
    if not all(checks.values()):
        raise RuntimeError("Required QC gate failed")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--artifacts", action="store_true")
    a = ap.parse_args()
    run(c.DATES[:1] if a.pilot else c.DATES, a.pilot, a.artifacts)
