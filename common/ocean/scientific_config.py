"""Minimal configuration for the new 145–180°E, 32–45°N study domain.

This file intentionally contains no legacy event dates and no legacy result,
cache, or derived-output paths. Raw-data roots are supplied by environment
variables when available; no data are downloaded or processed by this file.
"""

from pathlib import Path
import os


PROJECT_ROOT = Path(__file__).resolve().parent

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

# Generic skeleton roots retained from project bootstrap. They are not a
# substitute for the audited canonical bindings below.
RAW_DATA_ROOT = Path(
    os.environ.get("R145_180E_32_45N_RAW_DATA_ROOT", str(PROJECT_ROOT / "data" / "raw"))
)
ERA5_RAW_ROOT = Path(os.environ.get("R145_180E_32_45N_ERA5_RAW_ROOT", str(RAW_DATA_ROOT / "era5")))
OISST_RAW_ROOT = Path(
    os.environ.get("R145_180E_32_45N_OISST_RAW_ROOT", str(RAW_DATA_ROOT / "oisst"))
)

# Ocean raw data
# One shared full-50-level GLORYS binding for both MLD and Heat Budget.
GLORYS_1062_ROOT = Path(str(__import__("analysis_paths").raw_path("glorys_history") / ""))
CMEMS_MLOTST_ROOT = Path(str(__import__("analysis_paths").raw_path("mlotst_optional") / ""))
GLORYS_STATIC_GRID_ROOT = Path(str(__import__("analysis_paths").raw_path("glorys_static") / ""))
JRA3Q_HEATFLUX_ROOT = Path(str(__import__("analysis_paths").raw_path("jra3q") / ""))

# Atmospheric raw data
# These roots were recovered from the provenance recorded by the active
# new-project 03_ATMOSPHERE_Z500_TCC intermediate metadata.
NCEP_Z500_ROOT = Path(str(__import__("analysis_paths").raw_path("z500") / ""))
ERA5_TCC_ROOT = Path(str(__import__("analysis_paths").raw_path("tcc") / ""))
# Audited ERA5 daily 10-m wind archive.  The variables are stored separately
# as ``ERA5_daily_mean_{u10|v10}_{year}.nc`` on the native 0.25-degree grid.
ERA5_WIND10_ROOT = Path(str(__import__("analysis_paths").raw_path("wind_optional") / ""))
ERA5_WIND10_PATTERN = "ERA5_daily_mean_{variable}_{year}.nc"
# MSLP is held beside the audited 10-m wind archive.  It is kept as a
# distinct binding so atmospheric circulation tasks share one provenance
# location instead of embedding a machine path in their own scripts.
ERA5_MSLP_ROOT = ERA5_WIND10_ROOT
ERA5_MSLP_PATTERN = "ERA5_daily_mean_msl_{year}.nc"

# This complete 1994--2025 archive contains the 28 native GLORYS levels from
# approximately 0.5 m through the 266.0-m centre.  It is the authorised input
# for the event MLD anomaly: no deeper product is silently substituted.
GLORYS_MLD_0_266_ROOT = Path(str(__import__("analysis_paths").raw_path("glorys_history") / ""))
GLORYS_MLD_0_266_PATTERN = "{year}/CMEMS_thetao_{year}_0_300m_FullYear_120E240E_20N60N.nc"

# Historical native-grid salinity for the 1994--2023 event-date Heat Budget
# baseline.  ``year`` and ``month`` are resolved by the production reader;
# this binding is deliberately separate from the 2024--2025 full-50-level
# source above and never replaces it.
GLORYS_HISTORICAL_SO_ROOT = Path(str(__import__("analysis_paths").raw_path("glorys_salinity") / ""))
GLORYS_HISTORICAL_SO_MONTHLY_PATTERN = (
    "{year}/monthly_chunks/GLORYS_so_{year}{month:02d}_0_to_1062m_120E240E_20N60N.nc"
)

# MHW reference inputs
# No current, auditable binding was available for these inputs during the
# dependency consolidation. Environment variables remain an explicit override;
# do not assign a path or recompute until provenance becomes PASS.
OISST_DAILY_ROOT: Path | None = None
GLORYS_COORD_GRID_FILE: Path | None = None
MHW_CLIMATOLOGY_FILE: Path | None = None
MHW_THRESHOLD_FILE: Path | None = None
OISST_NOLEAP_CACHE_ROOT: Path | None = None

# Cartographic asset. Bind with R145_NATURAL_EARTH_LAND_SHAPEFILE when a map
# requiring explicit land and coastline geometry is rendered.
NATURAL_EARTH_LAND_SHAPEFILE: Path | None = (
    Path(os.environ["R145_NATURAL_EARTH_LAND_SHAPEFILE"])
    if os.environ.get("R145_NATURAL_EARTH_LAND_SHAPEFILE")
    else None
)

# Public pipeline bindings; calculations and constants above are unchanged.
from analysis_paths import raw_path, product_path

OISST_DAILY_ROOT = raw_path("oisst")
GLORYS_COORD_GRID_FILE = (
    raw_path("glorys_history") / "2025/CMEMS_thetao_2025_0_300m_FullYear_120E240E_20N60N.nc"
)
MHW_CLIMATOLOGY_FILE = (
    product_path("mhw_baseline") / "rebuilt_NP_climatology1994_2023_hobday11_smooth31.nc"
)
MHW_THRESHOLD_FILE = (
    product_path("mhw_baseline") / "rebuilt_NP_threshold1994_2023_hobday11_smooth31.nc"
)
OISST_NOLEAP_CACHE_ROOT = product_path("oisst_cache")
