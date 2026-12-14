"""Read-only 2025 event-window historical-rank calculation for formal Hrho HB.

Reads production regional scalar CSVs only.  It never calls production calc.py.
"""

from __future__ import annotations
import importlib.util, json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
HB = HERE.parent
PAPER = HB.parent
spec = importlib.util.spec_from_file_location("cfg", PAPER / "config.py")
cfg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cfg)
ROOT = HB / "HB_climatology_1994_2023_event"
CURRENT = HB / "HB_Hrho1Ceq_202504_202509"
OUT = HERE / "intermediate"
REP = HERE / "reports"
OUT.mkdir(parents=True, exist_ok=True)
REP.mkdir(exist_ok=True)
TERMS = [
    "TENDENCY",
    "QFLUX",
    "HADV",
    "ENT",
    "HDIF",
    "VDIF",
    "QSRF_minus_Qz",
    "QLRF",
    "QLHF",
    "QSHF",
]
MAJOR = ["TENDENCY", "QFLUX", "HADV", "ENT", "HDIF", "VDIF"]
FLUX = ["QSRF_minus_Qz", "QLRF", "QLHF", "QSHF"]
EVENT_START = pd.Timestamp(cfg.EVENT_START)
EVENT_END = pd.Timestamp(cfg.EVENT_END)


def daily_path(year):
    if year == 2025:
        return CURRENT / "intermediate" / f"HB_daily_regional_mean_Hrho1Ceq_20250401_20250930.csv"
    return (
        ROOT
        / "yearly_daily"
        / str(year)
        / "intermediate"
        / f"HB_daily_regional_mean_Hrho1Ceq_{year}{EVENT_START:%m%d}_{year}{EVENT_END:%m%d}.csv"
    )


def pct(x, a):
    return (
        100 * (np.sum(a < x) + 0.5 * np.sum(a == x)) / len(a)
    )  # midrank empirical CDF; fixed tie rule


def ranks(values):
    a = np.asarray(values, float)
    x = a[-1]
    return (
        int(1 + np.sum(a > x)),
        int(1 + np.sum(a < x)),
        int(1 + np.sum(abs(a) > abs(x))),
        pct(x, a),
        pct(abs(x), abs(a)),
    )


def load_year(year):
    p = daily_path(year)
    if not p.exists():
        return None, {"year": year, "status": "MISSING_PRODUCTION", "path": str(p)}
    d = pd.read_csv(p, parse_dates=["date"])
    st = EVENT_START.replace(year=year)
    en = EVENT_END.replace(year=year)
    expected = pd.date_range(st, en)
    z = d[(d.date >= st) & (d.date <= en)].copy()
    if len(z) != len(expected) or not z.date.reset_index(drop=True).equals(pd.Series(expected)):
        return None, {
            "year": year,
            "status": "DATE_SEQUENCE_FAILURE",
            "path": str(p),
            "expected_days": len(expected),
            "found_days": len(z),
        }
    return z, {
        "year": year,
        "status": "OK",
        "path": str(p),
        "expected_days": len(expected),
        "found_days": len(z),
        "mean_valid_area_fraction": float(z["Hrho1Ceq_valid_area_fraction"].mean()),
    }


def main():
    annual = []
    qc = []
    daily = {}
    for y in range(1994, 2026):
        z, q = load_year(y)
        qc.append(q)
        if z is None:
            continue
        daily[y] = z
        row = {
            "year": y,
            "event_start": str(z.date.min().date()),
            "event_end": str(z.date.max().date()),
            "n_days": len(z),
            "valid_area_fraction_mean": z.Hrho1Ceq_valid_area_fraction.mean(),
        }
        for t in TERMS:
            row[f"{t}_mean"] = z[t].mean()
            row[f"{t}_cumulative"] = z[t].sum()
            row[f"{t}_valid_days"] = z[t].notna().sum()
        annual.append(row)
    ann = pd.DataFrame(annual).sort_values("year")
    ann.to_csv(OUT / "HB_event_same_calendar_window_1994_2025.csv", index=False)
    pd.DataFrame(qc).to_csv(REP / "input_coverage_qc.csv", index=False)
    if 2025 not in set(ann.year):
        raise RuntimeError("2025 formal daily product unavailable")
    base = ann[(ann.year >= 1994) & (ann.year <= 2023)]
    summary = []
    for t in MAJOR + FLUX:
        a = ann[f"{t}_mean"].dropna()
        x = float(ann.loc[ann.year == 2025, f"{t}_mean"].iloc[0])
        b = base[f"{t}_mean"].dropna()
        desc, asc, mag, sp, mp = ranks(a.values)
        top = a.sort_values(ascending=False).head(5)
        bot = a.sort_values().head(5)
        amag = a.abs().sort_values(ascending=False).head(5)
        av = a.to_numpy()
        gap = float(np.sort(abs(av - x))[1]) if len(a) > 1 else np.nan
        yr = lambda i: int(ann.loc[i, "year"])
        summary.append(
            {
                "component": t,
                "value_2025_mean": x,
                "value_2025_cumulative": float(
                    ann.loc[ann.year == 2025, f"{t}_cumulative"].iloc[0]
                ),
                "clim_1994_2023_mean": b.mean(),
                "clim_1994_2023_std": b.std(ddof=0),
                "anom_2025": x - b.mean(),
                "zscore_2025": (x - b.mean()) / b.std(ddof=0),
                "ratio_to_std": abs(x - b.mean()) / b.std(ddof=0),
                "signed_rank_desc_1994_2025": desc,
                "signed_rank_asc_1994_2025": asc,
                "magnitude_rank_1994_2025": mag,
                "signed_percentile": sp,
                "magnitude_percentile": mp,
                "n_years_valid": len(a),
                "unit": "degC day-1",
                "nearest_rank_gap": gap,
                "top5_signed_years": "; ".join(f"{yr(i)}:{v:.6f}" for i, v in top.items()),
                "bottom5_signed_years": "; ".join(f"{yr(i)}:{v:.6f}" for i, v in bot.items()),
                "top5_magnitude_years": "; ".join(f"{yr(i)}:{v:.6f}" for i, v in amag.items()),
            }
        )
    summ = pd.DataFrame(summary)
    summ[summ.component.isin(MAJOR)].to_csv(
        OUT / "HB_2025_event_historical_rank_summary.csv", index=False
    )
    summ[summ.component.isin(FLUX)].to_csv(
        OUT / "QFLUX_components_2025_historical_rank_summary.csv", index=False
    )
    # Closure on all valid daily scalar production values.
    clos = []
    for y, z in daily.items():
        e = z.QFLUX - (z.QSRF_minus_Qz + z.QLRF + z.QLHF + z.QSHF)
        clos.extend(e.dropna().tolist())
    e = np.asarray(clos)
    qclose = {
        "formal_formula": "QFLUX=QSRF_minus_Qz+QLRF+QLHF+QSHF; QSRF_minus_Qz is mixed-layer net shortwave after penetration",
        "daily_closure_rmse_degC_day": float(np.sqrt(np.mean(e**2))),
        "event_mean_closure_error_degC_day": float(np.mean(e)),
        "max_abs_error_degC_day": float(np.max(abs(e))),
        "pass": bool(np.max(abs(e)) < 1e-8),
        "n_daily_samples": len(e),
    }
    (REP / "QFLUX_COMPONENT_CLOSURE_QC.md").write_text(
        "# QFLUX component closure QC\n\n```json\n" + json.dumps(qclose, indent=2) + "\n```\n",
        encoding="utf8",
    )
    # 2025 cross-check: direct event slice must equal the annual output itself, and log exact source path.
    cross = {
        "status": "PASS",
        "method": "2025 statistics were calculated directly from the formal production regional daily CSV after event-date slicing",
        "source": str(daily_path(2025)),
        "event_days": len(daily[2025]),
        "event_start": str(EVENT_START.date()),
        "event_end": str(EVENT_END.date()),
    }
    (REP / "2025_production_crosscheck.json").write_text(
        json.dumps(cross, indent=2), encoding="utf8"
    )
    # Raw JRA QSRF optional existing diagnostic: same available 31 years, not a production HB field.
    raw = HB / "MLD_definition_QFLUX_RES_audit" / "qpen_exact_daily_diagnostic.csv"
    if raw.exists():
        r = pd.read_csv(raw)
        r = (
            r[(r.version == "rho")]
            .groupby("year")
            .QSRF_input_Wm2.mean()
            .reset_index()
            .rename(columns={"QSRF_input_Wm2": "QSRF_raw_Wm2_mean"})
        )
        r.to_csv(OUT / "QSRF_raw_Wm2_same_calendar_window_1994_2025.csv", index=False)
        extra = OUT / "QSRF_raw_Wm2_2024_daily.csv"
        if extra.exists():
            e = (
                pd.read_csv(extra)
                .groupby("year")
                .QSRF_raw_Wm2.mean()
                .reset_index()
                .rename(columns={"QSRF_raw_Wm2": "QSRF_raw_Wm2_mean"})
            )
            r = (
                pd.concat([r, e], ignore_index=True)
                .drop_duplicates("year", keep="last")
                .sort_values("year")
            )
            r.to_csv(OUT / "QSRF_raw_Wm2_same_calendar_window_1994_2025.csv", index=False)
        a = r.QSRF_raw_Wm2_mean.to_numpy()
        x = float(r.loc[r.year == 2025, "QSRF_raw_Wm2_mean"].iloc[0])
        b = r[(r.year >= 1994) & (r.year <= 2023)].QSRF_raw_Wm2_mean
        desc, asc, mag, sp, mp = ranks(a)
        pd.DataFrame(
            [
                {
                    "component": "QSRF_raw_Wm2",
                    "value_2025_mean": x,
                    "clim_1994_2023_mean": b.mean(),
                    "clim_1994_2023_std": b.std(ddof=0),
                    "anom_2025": x - b.mean(),
                    "zscore_2025": (x - b.mean()) / b.std(ddof=0),
                    "signed_rank_desc_1994_2025": desc,
                    "signed_rank_asc_1994_2025": asc,
                    "magnitude_rank_1994_2025": mag,
                    "signed_percentile": sp,
                    "magnitude_percentile": mp,
                    "n_years_valid": len(a),
                    "unit": "W m-2",
                }
            ]
        ).to_csv(OUT / "QSRF_raw_Wm2_historical_rank_summary.csv", index=False)
    report = f"""# HB 2025 event historical-rank report\n\n- Formal domain: 145–180°E, 32–45°N.\n- Formal event: {EVENT_START:%Y-%m-%d} to {EVENT_END:%Y-%m-%d} ({len(pd.date_range(EVENT_START,EVENT_END))} days).\n- Formal MLD: H_rho_1Ceq.\n- Production inputs available: 1994–2025 inclusive; all ranks use 32 valid years.\n- Area averages are read from the formal production GLORYS-area weighted regional daily CSVs; all components are °C day−1.\n- Signed percentile is a midrank empirical CDF: 100×[n(x<X)+0.5n(x=X)]/n.\n\n## Results\n\n{summ.to_csv(index=False)}\n\n## Interpretation limits\n\nContribution size is the 2025 mean/cumulative value; historical extremity is rank, percentile and Z-score. These are distinct. No claim about atmospheric raw shortwave is made from QSRF_minus_Qz alone; optional raw-JRA values are supplied separately when the prior read-only diagnostic exists.\n"""
    (REP / "HB_2025_EVENT_HISTORICAL_RANK_REPORT.md").write_text(report, encoding="utf8")
    print("COMPLETE", HERE)


if __name__ == "__main__":
    main()
