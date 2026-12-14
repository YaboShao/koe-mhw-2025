"Final Figure 1 displayed heat-budget table; original detailed closure terms are summed without changing the budget."
from __future__ import annotations

from pathlib import Path

import sys

import pandas as pd
from eq03_heat_budget import combined_residual

HERE = Path(__file__).resolve().parent

PACKAGE = HERE.parent

TABLE = PACKAGE / "data" / "full_region_mean_mlhb_pre_event_event_2025.csv"

sys.path.insert(0, str(HERE))

ORDER = ("TENDENCY", "QFLUX", "QSRF_minus_Qz", "QLRF", "QLHF", "QSHF", "HADV", "RES_star")


def _write_display_table(table: pd.DataFrame) -> None:
    """Write the bar-chart values and the explicit RES* definition."""
    rows: list[dict[str, object]] = []
    for (quantity, stage_id), group in table.groupby(["quantity", "stage_id"], sort=False):
        selected = group.set_index("term")
        for term in ORDER[:-1]:
            rows.append(
                {
                    "quantity": quantity,
                    "stage_id": stage_id,
                    "term": term,
                    "mean_degC_day": float(selected.loc[term, "mean_degC_day"]),
                    "definition": term,
                }
            )
        rows.append(
            {
                "quantity": quantity,
                "stage_id": stage_id,
                "term": "RES_star",
                "mean_degC_day": combined_residual(selected),
                "definition": "COV + HDIF + VDIF + ENT + RES",
            }
        )
    pd.DataFrame(rows).to_csv(
        PACKAGE / "data" / "full_region_mean_mlhb_pre_event_event_2025_display_merged_RES.csv",
        index=False,
        float_format="%.12g",
    )
