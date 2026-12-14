"""Create auditable mean-MLHB stage tables from saved daily products.

This calculation deliberately reads only standardized regional daily MLHB
products.  It does not access raw oceanic or atmospheric input data.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
PAPER = PACKAGE.parent
ACTUAL = (
    PAPER
    / "02_HEAT_BUDGET"
    / "HB_Hrho1Ceq_202504_202509"
    / "intermediate"
    / "HB_daily_regional_mean_Hrho1Ceq_20250401_20250930.csv"
)
ANOMALY = (
    PAPER
    / "02_HEAT_BUDGET"
    / "HB_clim_Hrho_0401_0910"
    / "anomaly_2025"
    / "HB_daily_regional_mean_anomaly_2025_0401_0910.csv"
)
OUT = PACKAGE / "data" / "full_region_mean_mlhb_pre_event_event_2025.csv"
TERMS = (
    "TENDENCY",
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
    "RES",
)
STAGES = (
    (
        "pre_event",
        "Pre-event: 1 Apr–17 Jun",
        pd.Timestamp("2025-04-01"),
        pd.Timestamp("2025-06-17"),
        78,
    ),
    ("event", "Event: 18 Jun–1 Sep", pd.Timestamp("2025-06-18"), pd.Timestamp("2025-09-01"), 76),
)


def _read(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, parse_dates=["date"])
    if not set(TERMS).issubset(data):
        raise RuntimeError(f"{path} lacks required MLHB terms")
    return data


def main() -> None:
    rows: list[dict[str, object]] = []
    for quantity, path in (("actual", ACTUAL), ("anomaly", ANOMALY)):
        daily = _read(path)
        for stage_id, label, start, end, n_days in STAGES:
            subset = daily.loc[daily.date.between(start, end)]
            if len(subset) != n_days or not pd.DatetimeIndex(subset.date).equals(
                pd.date_range(start, end, freq="D")
            ):
                raise RuntimeError(
                    f"{quantity} {stage_id} does not have its required {n_days}-day daily sequence"
                )
            for term in TERMS:
                rows.append(
                    {
                        "quantity": quantity,
                        "stage_id": stage_id,
                        "stage_label": label,
                        "start_date": start.date().isoformat(),
                        "end_date": end.date().isoformat(),
                        "n_days": n_days,
                        "term": term,
                        "mean_degC_day": float(subset[term].mean()),
                    }
                )
    table = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False, float_format="%.12g")
    print(OUT)


if __name__ == "__main__":
    main()
