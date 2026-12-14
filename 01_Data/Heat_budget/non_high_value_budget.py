"""Create non-high-value regional HB products from saved 2-D HB intermediates.

This is a spatial-statistical extraction only.  It never opens raw GLORYS,
flux, or atmospheric files, and it does not recalculate the heat budget.  The
domain is the formal 145–180°E, 32–45°N study region after removing the frozen
union of ``config.HIGH_VALUE_BOXES`` and retaining the saved official ocean
mask.  Area weights are the saved ``cell_area_m2`` field.

Outputs deliberately use the reduced closure shared by the existing combined
high-value-box product: TENDENCY, QFLUX, HADV, and
RES_recomputed = TENDENCY - QFLUX - HADV.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from eq03_heat_budget import residual
import xarray as xr


HERE = Path(__file__).resolve().parent
BUDGET = HERE.parent
PAPER = BUDGET.parent
ACTUAL_DIR = BUDGET / "HB_Hrho1Ceq_202504_202509" / "intermediate" / "daily_2d"
ANOMALY_DIR = BUDGET / "HB_clim_Hrho_0401_0910" / "anomaly_2025" / "daily_2d"
AREA_GRID = (
    PAPER
    / "01_MLD_DIAGNOSTIC"
    / "density_1C_equiv_202412_202509"
    / "intermediate"
    / "mld_density_1Ceq_20241201_20250930.nc"
)
HIGH_ACTUAL = (
    BUDGET
    / "HB_Hrho1Ceq_202504_202509"
    / "intermediate"
    / "HB_daily_regional_mean_Hrho1Ceq_combined_high_value_boxes_20250401_20250930.csv"
)
HIGH_ANOMALY_STAGE = (
    BUDGET
    / "high_value_anomalies"
    / "data"
    / "high_value_boxes_hb_anomaly_stage_means_20250401_20250901.csv"
)
DATA = HERE / "data"
QC = HERE / "qc"
TERMS = ("TENDENCY", "QFLUX", "HADV")
START = pd.Timestamp("2025-04-01")
EVENT_START = pd.Timestamp("2025-06-18")
EVENT_END = pd.Timestamp("2025-09-01")
ACTUAL_END = pd.Timestamp("2025-09-30")
VALIDATION_ATOL = 1.0e-10


def load_config():
    spec = importlib.util.spec_from_file_location("r145_non_high_config", PAPER / "config.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def region_and_high_masks(
    lat: np.ndarray, lon: np.ndarray, config
) -> tuple[np.ndarray, np.ndarray]:
    region = (
        (lat[:, None] >= config.REGION_LAT_MIN)
        & (lat[:, None] <= config.REGION_LAT_MAX)
        & (lon[None, :] >= config.REGION_LON_MIN)
        & (lon[None, :] <= config.REGION_LON_MAX)
    )
    high = np.zeros(region.shape, dtype=bool)
    for _, lon_min, lon_max, lat_min, lat_max in config.HIGH_VALUE_BOXES:
        high |= (
            (lat[:, None] >= lat_min)
            & (lat[:, None] <= lat_max)
            & (lon[None, :] >= lon_min)
            & (lon[None, :] <= lon_max)
        )
    return region, high


def weighted_daily_series(
    directory: Path, pattern: str, dates: pd.DatetimeIndex, mask: np.ndarray, area: np.ndarray
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for date in dates:
        source = directory / pattern.format(date=date)
        if not source.is_file():
            raise FileNotFoundError(source)
        with xr.open_dataset(source) as opened:
            data = opened[list(TERMS)].load().squeeze("time", drop=True)
        row: dict[str, object] = {"date": date}
        for term in TERMS:
            values = data[term].values.astype(float)
            valid = mask & np.isfinite(values)
            if not valid.any():
                raise ValueError(f"no valid cells: {date:%Y-%m-%d}, {term}")
            row[term] = float(np.sum(values[valid] * area[valid]) / np.sum(area[valid]))
        rows.append(row)
    output = pd.DataFrame(rows)
    output["RES_recomputed"] = residual(output.TENDENCY, output.QFLUX, output.HADV)
    return output


def stage_table(daily: pd.DataFrame) -> pd.DataFrame:
    periods = (
        ("pre_event", "2025-04-01 to 2025-06-17", daily[daily.date < EVENT_START], 78),
        (
            "event",
            "2025-06-18 to 2025-09-01",
            daily[(daily.date >= EVENT_START) & (daily.date <= EVENT_END)],
            76,
        ),
    )
    rows = []
    for stage_id, label, subset, expected_days in periods:
        if len(subset) != expected_days:
            raise ValueError(f"{stage_id} has {len(subset)} days; expected {expected_days}")
        for term in (*TERMS, "RES_recomputed"):
            rows.append(
                {
                    "stage_id": stage_id,
                    "stage_label": label,
                    "n_days": expected_days,
                    "term": term,
                    "mean_degC_day": float(subset[term].mean()),
                }
            )
    return pd.DataFrame(rows)


def validate_high_value_reproduction(
    config, area: np.ndarray, official_ocean: np.ndarray, lat: np.ndarray, lon: np.ndarray
) -> dict[str, float]:
    region, high = region_and_high_masks(lat, lon, config)
    high_mask = region & high & official_ocean
    actual_dates = pd.date_range(START, ACTUAL_END, freq="D")
    reproduced = weighted_daily_series(
        ACTUAL_DIR, "HB_daily_2d_Hrho1Ceq_{date:%Y%m%d}.nc", actual_dates, high_mask, area
    )
    expected = pd.read_csv(HIGH_ACTUAL, parse_dates=["date"])
    joined = reproduced.merge(
        expected, on="date", suffixes=("_reproduced", "_saved"), validate="one_to_one"
    )
    if len(joined) != len(actual_dates):
        raise ValueError("saved high-value actual series date coverage mismatch")
    result = {}
    for term in TERMS:
        difference = np.abs(joined[f"{term}_reproduced"] - joined[f"{term}_saved"])
        maximum = float(difference.max())
        result[term] = maximum
        if maximum > VALIDATION_ATOL:
            raise ValueError(f"high-value actual reproduction failed for {term}: {maximum}")
    return result


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    QC.mkdir(parents=True, exist_ok=True)
    config = load_config()
    with xr.open_dataset(AREA_GRID) as opened:
        grid = opened[["cell_area_m2", "official_surface_ocean_mask"]].load()
    area = grid.cell_area_m2.values.astype(float)
    ocean = grid.official_surface_ocean_mask.values.astype(bool)
    region, high = region_and_high_masks(grid.lat.values, grid.lon.values, config)
    non_high = region & (~high) & ocean
    if not non_high.any():
        raise ValueError("non-high-value mask has no official ocean cells")
    actual_dates = pd.date_range(START, ACTUAL_END, freq="D")
    anomaly_dates = pd.date_range(START, EVENT_END, freq="D")
    high_reproduction = validate_high_value_reproduction(
        config, area, ocean, grid.lat.values, grid.lon.values
    )
    actual = weighted_daily_series(
        ACTUAL_DIR, "HB_daily_2d_Hrho1Ceq_{date:%Y%m%d}.nc", actual_dates, non_high, area
    )
    anomaly = weighted_daily_series(
        ANOMALY_DIR, "HB_daily_2d_Hrho1Ceq_anomaly_{date:%Y%m%d}.nc", anomaly_dates, non_high, area
    )
    actual_stages = stage_table(actual)
    anomaly_stages = stage_table(anomaly)
    actual_path = DATA / "non_high_value_daily_hb_actual_20250401_20250930.csv"
    anomaly_path = DATA / "non_high_value_daily_hb_anomaly_20250401_20250901.csv"
    actual_stage_path = DATA / "non_high_value_hb_actual_stage_means_20250401_20250901.csv"
    anomaly_stage_path = DATA / "non_high_value_hb_anomaly_stage_means_20250401_20250901.csv"
    actual.to_csv(actual_path, index=False, float_format="%.12g")
    anomaly.to_csv(anomaly_path, index=False, float_format="%.12g")
    actual_stages.to_csv(actual_stage_path, index=False, float_format="%.12g")
    anomaly_stages.to_csv(anomaly_stage_path, index=False, float_format="%.12g")
    payload = {
        "status": "PASS",
        "operation": "saved-grid spatial statistical extraction only",
        "formal_region": "145-180E;32-45N",
        "non_high_definition": "formal region intersect official ocean mask minus union of frozen high-value boxes",
        "high_value_boxes": list(config.HIGH_VALUE_BOXES),
        "area_weight_source": str(AREA_GRID),
        "input_sha256": {
            str(AREA_GRID): sha256(AREA_GRID),
            str(HIGH_ACTUAL): sha256(HIGH_ACTUAL),
            str(HIGH_ANOMALY_STAGE): sha256(HIGH_ANOMALY_STAGE),
        },
        "actual_input_directory": str(ACTUAL_DIR),
        "anomaly_input_directory": str(ANOMALY_DIR),
        "actual_day_count": int(len(actual)),
        "anomaly_day_count": int(len(anomaly)),
        "non_high_ocean_cell_count": int(non_high.sum()),
        "high_value_actual_reproduction_max_abs_difference_degC_day": high_reproduction,
        "reduced_closure": "RES_recomputed = TENDENCY - QFLUX - HADV",
        "outputs": [
            str(actual_path),
            str(anomaly_path),
            str(actual_stage_path),
            str(anomaly_stage_path),
        ],
    }
    (QC / "calculation_qc.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
