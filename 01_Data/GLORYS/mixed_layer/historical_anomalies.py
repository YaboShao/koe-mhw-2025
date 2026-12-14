"""Create the event-calendar historical MLDA series from standardised MLD products.

No raw ocean files are read.  The H_rho_1Ceq annual regional series is taken
from the same saved products used by the verified Apr--Sep 2025 MLD
climatology product.  Each annual MLDA is its 18 June--1 September regional
mean minus the 1994--2023 same-calendar-day climatological regional mean.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
SOURCE_CALC = (
    PAPER / "01_MLD_DIAGNOSTIC" / "full_window_mld_climatology_20250401_20250910" / "calc.py"
)
DERIVED = HERE / "derived"
OUTPUT = DERIVED / "MLDA_event_calendar_history_1994_2025.csv"
QC = HERE / "qc" / "calculation_qc.json"
START = pd.Timestamp("2025-06-18")
END = pd.Timestamp("2025-09-01")
BASELINE_YEARS = range(1994, 2024)
HISTORY_YEARS = range(1994, 2025)


def source_module():
    spec = importlib.util.spec_from_file_location("verified_full_window_mld_calc", SOURCE_CALC)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load verified MLD helper: {SOURCE_CALC}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # ``merge_year`` deliberately uses these module-level bounds to select
    # only the approved window from saved annual MLD chunks.
    module.START = START
    module.END = END
    return module


def main() -> None:
    source = source_module()
    dates_2025 = pd.date_range(START, END, freq="D")
    current_result = source.read_window(source.CURRENT_2025, START, END)
    if current_result is None:
        raise RuntimeError("2025 standardised MLD product misses the event calendar")
    current, reference = current_result
    current = current.reindex(dates_2025)
    if current.isna().any():
        raise RuntimeError("2025 event-calendar MLD series is incomplete")

    annual: dict[int, pd.Series] = {}
    source_files: dict[str, list[str]] = {"2025": [str(source.CURRENT_2025)]}
    overlaps: dict[str, int] = {}
    for year in HISTORY_YEARS:
        values, _, used, duplicate_days = source.merge_year(year, reference)
        values = values.reindex(
            pd.date_range(START.replace(year=year), END.replace(year=year), freq="D")
        )
        if values.isna().any():
            raise RuntimeError(f"Historical event-calendar MLD is incomplete for {year}")
        annual[year] = values
        source_files[str(year)] = used
        overlaps[str(year)] = int(duplicate_days)

    baseline_daily = pd.DataFrame(
        {year: values.to_numpy() for year, values in annual.items()}, index=dates_2025
    )
    baseline_daily = baseline_daily.loc[:, list(BASELINE_YEARS)]
    if not (baseline_daily.count(axis=1) == len(BASELINE_YEARS)).all():
        raise RuntimeError("At least one event-calendar date lacks a 30-year MLD baseline")
    climatology_daily = baseline_daily.mean(axis=1)
    rows = []
    for year in HISTORY_YEARS:
        anomaly = annual[year].to_numpy() - climatology_daily.to_numpy()
        rows.append(
            {
                "year": year,
                "event_start": f"{year}-06-18",
                "event_end": f"{year}-09-01",
                "n_days": len(anomaly),
                "H_rho_1Ceq_event_calendar_mean_m": float(annual[year].mean()),
                "MLDA_event_calendar_mean_m": float(np.mean(anomaly)),
            }
        )
    current_anomaly = current.to_numpy() - climatology_daily.to_numpy()
    rows.append(
        {
            "year": 2025,
            "event_start": "2025-06-18",
            "event_end": "2025-09-01",
            "n_days": len(current_anomaly),
            "H_rho_1Ceq_event_calendar_mean_m": float(current.mean()),
            "MLDA_event_calendar_mean_m": float(np.mean(current_anomaly)),
        }
    )
    result = pd.DataFrame(rows).sort_values("year")
    expected_years = list(range(1994, 2026))
    actual_years = result.year.astype(int).tolist()
    missing_value_years = (
        result.loc[result.MLDA_event_calendar_mean_m.isna(), "year"].astype(int).tolist()
    )
    if actual_years != expected_years or missing_value_years:
        raise RuntimeError(
            "MLDA history is not a complete 1994--2025 series: "
            f"years={actual_years}; missing_value_years={missing_value_years}"
        )
    DERIVED.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT, index=False, float_format="%.17g")
    baseline = result.loc[result.year.between(1994, 2023), "MLDA_event_calendar_mean_m"]
    QC.parent.mkdir(parents=True, exist_ok=True)
    QC.write_text(
        json.dumps(
            {
                "status": "PASS",
                "definition": "annual event-calendar H_rho_1Ceq regional mean minus the 1994--2023 same-calendar-day regional MLD climatology",
                "window": [str(START.date()), str(END.date())],
                "n_days": len(dates_2025),
                "years": [1994, 2025],
                "baseline_years": [1994, 2023],
                "baseline_mean_m": float(baseline.mean()),
                "baseline_std_m": float(baseline.std(ddof=0)),
                "value_2025_m": float(
                    result.loc[result.year.eq(2025), "MLDA_event_calendar_mean_m"].iat[0]
                ),
                "source_files": source_files,
                "duplicate_boundary_days_checked": overlaps,
                "output": str(OUTPUT),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "output": str(OUTPUT),
                "value_2025_m": float(
                    result.loc[result.year.eq(2025), "MLDA_event_calendar_mean_m"].iat[0]
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
