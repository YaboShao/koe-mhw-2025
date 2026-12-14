"""Extend the Fig. 4 OHT/OVT table from saved face-transport layers.

The original verified boundary series through 1 September is retained. Only
2--30 September is aggregated from the completed 0--300 m face-transport
library, using the original box geometry and strict partial-layer 0--266 m
depth limit. No raw ocean fields are read or transport fluxes recalculated.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER))
import config  # noqa: E402


OLD_ROOT = PAPER / "OHT_OVT_high_value_box_boundaries" / "production" / "intermediate"
OLD_TABLE = OLD_ROOT / "apr01_sep01" / "daily_raw_clim.csv"
GEOMETRY = OLD_ROOT / "high_value_box_boundary_geometry.csv"
LIBRARY = Path(str(__import__("analysis_paths").product_path("face_transport")))
RAW = LIBRARY / "raw_2025" / "face_transport_layers_2025_202509_0_300m.nc"
CLIM = LIBRARY / "climatology_1994_2023" / "face_transport_layers_1994_2023_202509_0_300m.nc"
LIBRARY_VERIFICATION = (
    PAPER
    / "research_domain_face_transport_library"
    / "production"
    / "qc"
    / "september_extension_final_verification.json"
)
OUTPUT = HERE / "intermediates" / "Fig4_boundary_transport_20250401_20250930.csv"
TARGET_DEPTH_M = 266.0
OVERLAP_TOLERANCE_PW = (
    1e-6  # Allows float32 saved-layer rounding; much smaller than plotted values.
)


def exact_index(values: np.ndarray, target: float) -> int:
    index = int(np.argmin(abs(values - target)))
    if abs(float(values[index]) - target) > 1e-5:
        raise RuntimeError(f"Native grid lacks the formal boundary coordinate {target}")
    return index


def boundary_indexers(row: pd.Series, data: xr.Dataset) -> dict[str, object]:
    component = row.component
    normal_coordinate = "longitude" if component == "uo" else "latitude"
    along_coordinate = "latitude" if component == "uo" else "longitude"
    normal = float(row.nominal_longitude_degE if component == "uo" else row.nominal_latitude_degN)
    along_values = data[along_coordinate].values.astype(float)
    along_indices = np.flatnonzero(
        (along_values >= float(row.along_min_config_deg) - 1e-8)
        & (along_values < float(row.along_max_config_deg) - 1e-8)
    )
    if len(along_indices) != int(row.native_along_count):
        raise RuntimeError(f"Section grid differs for {row.box_id} {row.boundary}")
    return {
        normal_coordinate: exact_index(data[normal_coordinate].values, normal),
        along_coordinate: along_indices,
    }


def section_values(
    data: xr.Dataset,
    variable: str,
    indexers: dict[str, object],
    fractions: np.ndarray,
    scale: float,
) -> np.ndarray:
    cells = data[variable].isel(**indexers).values.astype(np.float64)
    if cells.ndim != 3 or not np.isfinite(cells[:, fractions > 0, :]).all():
        raise RuntimeError(f"Incomplete boundary layer data for {variable}")
    return (
        np.sum(cells[:, fractions > 0, :] * fractions[None, fractions > 0, None], axis=(1, 2))
        * scale
    )


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite Fig. 4 intermediate: {OUTPUT}")
    manifest = json.loads((LIBRARY / "manifest.json").read_text(encoding="utf-8"))
    verification = json.loads(LIBRARY_VERIFICATION.read_text(encoding="utf-8"))
    expected_window = ["2025-04-01", "2025-09-30"]
    if (
        manifest.get("status") != "COMPLETE"
        or manifest.get("window") != expected_window
        or verification.get("status") != "PASS"
        or verification.get("window") != expected_window
    ):
        raise RuntimeError("The extended face-transport library is not fully verified")

    old = pd.read_csv(OLD_TABLE, parse_dates=["date"])
    old_dates = pd.date_range(config.PRE_EVENT_START, config.EVENT_END, freq="D")
    if len(old) != 8 * len(old_dates):
        raise RuntimeError("The original boundary OHT table is incomplete")
    geometry = pd.read_csv(GEOMETRY)
    if len(geometry) != 8 or not geometry.integration_depth_m.eq(TARGET_DEPTH_M).all():
        raise RuntimeError("Original boundary geometry is incomplete or has another depth limit")
    configured = {box[0]: box[1:] for box in config.HIGH_VALUE_BOXES}
    for row in geometry.itertuples(index=False):
        lo, hi, la, lb = configured[row.box_id]
        expected = {
            "west": ("uo", lo, la, lb, "eastward into box"),
            "east": ("uo", hi, la, lb, "westward into box"),
            "south": ("vo", la, lo, hi, "northward into box"),
            "north": ("vo", lb, lo, hi, "southward into box"),
        }[row.boundary]
        actual = (
            row.component,
            row.nominal_longitude_degE if row.component == "uo" else row.nominal_latitude_degN,
            row.along_min_config_deg,
            row.along_max_config_deg,
            row.positive_normal,
        )
        if actual != expected:
            raise RuntimeError(f"Boundary geometry changed: {row.box_id} {row.boundary}")

    with xr.open_dataset(RAW) as raw, xr.open_dataset(CLIM) as clim:
        dates = pd.DatetimeIndex(raw.time.values)
        if not dates.equals(
            pd.date_range("2025-09-01", "2025-09-30", freq="D")
        ) or not pd.DatetimeIndex(clim.time.values).equals(dates):
            raise RuntimeError("September face-transport calendars differ")
        for coordinate in ("depth", "latitude", "longitude"):
            if not np.array_equal(raw[coordinate].values, clim[coordinate].values):
                raise RuntimeError(f"Raw and climatological {coordinate} grids differ")
        thickness = raw.dz_eff_m.values.astype(float)
        depth_top = raw.depth_top_m.values.astype(float)
        depth_bottom = raw.depth_bottom_m.values.astype(float)
        fractions = (
            np.clip(np.minimum(depth_bottom, TARGET_DEPTH_M) - depth_top, 0, None) / thickness
        )
        if not np.isclose(float(np.sum(fractions * thickness)), TARGET_DEPTH_M, rtol=0, atol=1e-5):
            raise RuntimeError("Layer fractions do not integrate to exactly 266 m")
        records = []
        max_overlap_difference = 0.0
        for _, row in geometry.iterrows():
            indexers = boundary_indexers(row, raw)
            sign = 1 if row.boundary in ("west", "south") else -1
            prefix = "u_eastward" if row.component == "uo" else "v_northward"
            series = {}
            for quantity, base_unit, scale, unit in (
                ("OHT", "W", 1e-15, "PW"),
                ("OVT", "m3s", 1e-6, "Sv"),
            ):
                raw_col = f"{quantity}_{prefix}_{base_unit}_layer"
                clim_col = f"{quantity}_{prefix}_{base_unit}_climatology_layer"
                series[f"{quantity}_signed_{unit}"] = sign * section_values(
                    raw, raw_col, indexers, fractions, scale
                )
                series[f"{quantity}_signed_clim_{unit}"] = sign * section_values(
                    clim, clim_col, indexers, fractions, scale
                )
            counts = clim.sample_count.isel(**indexers).values
            if not np.all(counts[:, fractions > 0, :] == 30):
                raise RuntimeError(f"Climatology lacks 30 samples at {row.box_id} {row.boundary}")
            previous = old.loc[
                (old.box_id == row.box_id) & (old.boundary == row.boundary) & (old.date == dates[0])
            ]
            if len(previous) != 1:
                raise RuntimeError("The original 1 September bridge is missing")
            for column, values in series.items():
                difference = abs(float(values[0]) - float(previous.iloc[0][column]))
                if column.startswith("OHT"):
                    max_overlap_difference = max(max_overlap_difference, difference)
                    tolerance = OVERLAP_TOLERANCE_PW
                else:
                    tolerance = (
                        1e-4  # Float32 face layers are expressed in m3/s before Sv conversion.
                    )
                if difference > tolerance:
                    raise RuntimeError(f"Library and original 1 September {column} disagree")
            for i, date in enumerate(dates[1:], start=1):
                record = {
                    "date": date,
                    "box_id": row.box_id,
                    "boundary": row.boundary,
                    "missing_cell_fraction": 0.0,
                }
                record.update({column: float(values[i]) for column, values in series.items()})
                records.append(record)

    columns = [
        "date",
        "box_id",
        "boundary",
        "OHT_signed_PW",
        "OHT_signed_clim_PW",
        "OVT_signed_Sv",
        "OVT_signed_clim_Sv",
        "missing_cell_fraction",
    ]
    combined = pd.concat([old[columns], pd.DataFrame(records)[columns]], ignore_index=True)
    combined = combined.sort_values(["box_id", "boundary", "date"])
    full_dates = pd.date_range(config.PRE_EVENT_START, "2025-09-30", freq="D")
    if len(combined) != len(full_dates) * 8 or any(
        not pd.DatetimeIndex(group.date).equals(full_dates)
        for _, group in combined.groupby(["box_id", "boundary"])
    ):
        raise RuntimeError("Extended OHT/OVT table is incomplete")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUTPUT, index=False)
    print(f"output={OUTPUT}")
    print(f"rows={len(combined)} date_range={full_dates[0]:%Y-%m-%d}..{full_dates[-1]:%Y-%m-%d}")
    print(f"max_1sep_overlap_difference_PW={max_overlap_difference:.12g}")
    print(f"OHT_range_PW={combined.OHT_signed_PW.min():.12g}..{combined.OHT_signed_PW.max():.12g}")
    print(f"OVT_range_Sv={combined.OVT_signed_Sv.min():.12g}..{combined.OVT_signed_Sv.max():.12g}")


if __name__ == "__main__":
    main()
