"""Fixed scientific domains and windows from the active paper config.

Only path roots are configurable. No raw-data bindings belong to this plotting release.
"""

from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("PAPER_INTERMEDIATE_ROOT", ROOT / "01_Data/processed"))
OUTPUT_ROOT = Path(os.environ.get("PAPER_OUTPUT_ROOT", ROOT / "output"))
NATURAL_EARTH_10M_LAND = (
    Path(os.environ["PAPER_NATURAL_EARTH_10M_LAND"])
    if os.environ.get("PAPER_NATURAL_EARTH_10M_LAND")
    else None
)
NATURAL_EARTH_10M_COASTLINE = (
    Path(os.environ["PAPER_NATURAL_EARTH_10M_COASTLINE"])
    if os.environ.get("PAPER_NATURAL_EARTH_10M_COASTLINE")
    else None
)

REGION_ID = "R145_180E_32_45N"
REGION_LON_MIN = 145.0
REGION_LON_MAX = 180.0
REGION_LAT_MIN = 32.0
REGION_LAT_MAX = 45.0

# Fixed subregions used for the two-box high-value SST sensitivity diagnostic.
# Tuple fields are: identifier, lon_min, lon_max, lat_min, lat_max.
HIGH_VALUE_BOXES = (
    ("western_high_value_box", 156.0, 164.0, 37.0, 43.0),
    ("eastern_high_value_box", 166.5, 176.0, 37.0, 41.0),
)

# Existing active-project Heat Budget hotspot box, retained here so all later
# new-region diagnostics use one explicit definition.
HOTSPOT_ID = "hotspot_155_165E_38_42N"
HOTSPOT_LON_MIN = 155.0
HOTSPOT_LON_MAX = 165.0
HOTSPOT_LAT_MIN = 38.0
HOTSPOT_LAT_MAX = 42.0

# Legacy plotting convention retained only as a display extent, if needed.
DISPLAY_LON_MIN = 120.0
DISPLAY_LON_MAX = 240.0
DISPLAY_LAT_MIN = 20.0
DISPLAY_LAT_MAX = 60.0

CLIM_START_YEAR = 1994
CLIM_END_YEAR = 2023

# Frozen from the 145--180E, 32--45N regional-SST diagnostic.  Daily regional
# SST was above the regional 90th threshold from 2025-06-18 to 2025-08-03 and
# from 2025-08-05 to 2025-09-01.  The one valid intervening day is merged
# under the validated maximum two-day gap criterion.
EVENT_START = "2025-06-18"
EVENT_END = "2025-09-01"
PEAK_DATE = "2025-08-26"
EVENT_DURATION_DAYS = 76
EVENT_INTERNAL_GAP_DAYS = 1

# Fixed antecedent-conditioning window used for pre-event SST and heat-budget
# displays.  It begins after the late-winter reference period and ends on the
# day immediately before the frozen regional MHW event.
PRE_EVENT_START = "2025-04-01"
PRE_EVENT_END = "2025-06-17"
