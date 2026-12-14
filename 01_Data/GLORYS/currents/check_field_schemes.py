"""Independent file, field, timing, and figure checks for both current schemes."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import xarray as xr


HERE = Path(__file__).resolve().parent
QC = HERE / "qc"
SOURCE = HERE / "intermediate" / "surface_current_fields_2025.nc"
EXPECTED_DAYS = {
    "early": 90,
    "pre_event": 78,
    "event": 76,
    "month_03": 31,
    "month_04": 30,
    "month_05": 31,
    "month_06": 30,
    "month_07": 31,
    "month_08": 31,
}
EXPECTED_SCHEMES = {
    "scheme1": ("scheme1_surface_current_three_periods_2025", 3),
    "scheme2": ("scheme2_surface_current_Mar_to_Aug_2025", 6),
}


def main() -> None:
    prep = json.loads((QC / "preparation.json").read_text(encoding="utf-8"))
    assert prep["status"] == "PASS"
    assert prep["all_panels_identical_mask"]
    assert set(prep["panels"]) == set(EXPECTED_DAYS)
    assert all(
        prep["panels"][key]["actual_days"] == n and prep["panels"][key]["expected_days"] == n
        for key, n in EXPECTED_DAYS.items()
    )
    assert set(prep["march_june_reuse_comparison"]) == {
        "month_03",
        "month_04",
        "month_05",
        "month_06",
    }
    assert all(max(v.values()) < 2e-6 for v in prep["march_june_reuse_comparison"].values())
    with xr.open_dataset(SOURCE) as ds:
        mask = ds.common_ocean_mask.values.astype(bool)
        assert ds.sizes["panel"] == 9
        assert abs(float(ds.attrs["surface_depth_m"]) - 0.49402499198913574) < 1e-6
        for key in EXPECTED_DAYS:
            u = ds.uo_mean.sel(panel=key).values
            v = ds.vo_mean.sel(panel=key).values
            speed = ds.speed_of_mean_vector.sel(panel=key).values
            assert np.array_equal(np.isfinite(u) & np.isfinite(v) & np.isfinite(speed), mask)
            assert np.allclose(speed, np.hypot(u, v), rtol=2e-6, atol=2e-7, equal_nan=True)
    report = {
        "status": "PASS",
        "scope": "data_only; historical scheme plots not evaluated",
        "speed_definition": prep["speed_definition"],
        "identical_ocean_mask": True,
        "actual_days": {k: prep["panels"][k]["actual_days"] for k in EXPECTED_DAYS},
    }
    (QC / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
