"""Run the audited 1°C-equivalent-density MLD calculation for Dec 2024--Sep 2025."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
SUMMER = HERE.parent / "density_1C_equiv_summer" / "calc.py"
spec = importlib.util.spec_from_file_location("density_engine", SUMMER)
assert spec and spec.loader
engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine)

engine.START = pd.Timestamp("2024-12-01")
engine.END = pd.Timestamp("2025-09-30")
engine.INTERMEDIATE = HERE / "intermediate"
engine.QC = HERE / "qc"
engine.OUT = engine.INTERMEDIATE / "mld_density_1Ceq_20241201_20250930.nc"
engine.OVERALL_PERIOD_LABEL = "FULL_20241201_20250930"

if __name__ == "__main__":
    engine.main()
