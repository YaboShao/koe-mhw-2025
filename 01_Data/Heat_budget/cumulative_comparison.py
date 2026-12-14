"Final Figure 3 pre-event cumulative table from qualified daily anomalies. Drawing is in figures/fig03.py."
from __future__ import annotations

import importlib.util

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent

PAPER = HERE.parent

CANDIDATES = PAPER / "regional_comparison"

FIG3C_DIR = CANDIDATES / "C_pre_event_HB_anomaly_compare"

HIGH_DAILY = (
    HERE
    / "high_value_anomalies"
    / "data"
    / "high_value_boxes_daily_hb_anomaly_20250401_20250901.csv"
)

NONHIGH_DAILY = (
    HERE
    / "non_high_value_anomalies"
    / "data"
    / "non_high_value_daily_hb_anomaly_20250401_20250901.csv"
)

PRE_START = "2025-04-01"

PRE_END = "2025-06-17"

EVENT_START = "2025-06-18"

EVENT_END = "2025-09-01"

COMPONENTS = ("TENDENCY", "QFLUX", "HADV", "RES")

SOURCE_RELATIVE = {
    "high-value": "02_HEAT_BUDGET/high_value_anomalies/data/high_value_boxes_daily_hb_anomaly_20250401_20250901.csv",
    "non-high-value": "02_HEAT_BUDGET/non_high_value_anomalies/data/non_high_value_daily_hb_anomaly_20250401_20250901.csv",
}


def load_config():
    spec = importlib.util.spec_from_file_location("r145_3_3_config", PAPER / "config.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load study/config.py")
    config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config)
    return config


def read_frozen_daily(path: Path, label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, parse_dates=["date"])
    required = {"date", "TENDENCY", "QFLUX", "HADV", "RES_recomputed"}
    if set(frame.columns) != required:
        raise ValueError(f"Unexpected columns in {path}: {list(frame.columns)}")
    expected = pd.date_range(PRE_START, EVENT_END, freq="D")
    if not frame["date"].equals(pd.Series(expected)):
        raise ValueError(f"{label} daily dates are not the complete formal 154-day window")
    if frame.loc[:, list(required - {"date"})].isna().any().any():
        raise ValueError(f"{label} daily anomaly series contains missing values")
    return frame.rename(columns={"RES_recomputed": "RES"})


def assert_formal_definitions() -> None:
    config = load_config()
    dates = (config.PRE_EVENT_START, config.PRE_EVENT_END, config.EVENT_START, config.EVENT_END)
    if dates != (PRE_START, PRE_END, EVENT_START, EVENT_END):
        raise ValueError(f"Config dates do not match formal 3.3 dates: {dates}")
    boxes = tuple(config.HIGH_VALUE_BOXES)
    expected_boxes = (
        ("western_high_value_box", 156.0, 164.0, 37.0, 43.0),
        ("eastern_high_value_box", 166.5, 176.0, 37.0, 41.0),
    )
    if boxes != expected_boxes:
        raise ValueError(f"Config high-value-box definition changed: {boxes}")
    forbidden_legacy_root = "ppt_evidence_replot_1007"
    if (
        forbidden_legacy_root in str(HIGH_DAILY).lower()
        or forbidden_legacy_root in str(NONHIGH_DAILY).lower()
    ):
        raise ValueError("A prohibited legacy-1007 numerical source was selected")


def pre_event_cumulative(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for region, frame in frames.items():
        subset = frame.loc[frame["date"].between(PRE_START, PRE_END)].copy()
        if len(subset) != 78:
            raise ValueError(f"{region} pre-event window has {len(subset)} days, expected 78")
        for component in COMPONENTS:
            rows.append(
                {
                    "region": region,
                    "component": component,
                    "cumulative_anomaly_degC": float(subset[component].sum()),
                    "start_date": PRE_START,
                    "end_date": PRE_END,
                    "source_intermediate": SOURCE_RELATIVE[region],
                    "qc_status": "PASS; direct sum of frozen degC day-1 values; no 86400 conversion; RES=TENDENCY-QFLUX-HADV",
                }
            )
    return pd.DataFrame(rows)
