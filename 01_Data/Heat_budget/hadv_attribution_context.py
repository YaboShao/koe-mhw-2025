"""Runtime bindings for the independent pre-event HADV attribution."""

from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "common/workflow"))
sys.path.insert(0, str(ROOT / "02_Equations"))
from analysis_paths import product_path, raw_path

if not os.environ.get("PAPER_ANALYSIS_RUN_ROOT"):
    raise RuntimeError("Set PAPER_ANALYSIS_RUN_ROOT to a completed core workflow run")
RUN = Path(os.environ["PAPER_ANALYSIS_RUN_ROOT"]).resolve()
if os.name == "nt" and not str(RUN).startswith("\\\\?\\"):
    RUN = Path("\\\\?\\" + str(RUN))
os.environ["PAPER_ANALYSIS_RUN_ROOT"] = str(RUN)
PAPER = RUN / "analysis/runtime/study"
if not (PAPER / "02_HEAT_BUDGET/calc.py").is_file():
    raise FileNotFoundError("The selected run lacks the staged heat-budget producer")
HERE = product_path("hadv_attribution")
RUN_VERSION = "production_decode_v2"
BASE_QC = HERE / "qc"
QC = BASE_QC / RUN_VERSION
OUT = HERE / "intermediate" / RUN_VERSION
TABLES = HERE / "tables" / RUN_VERSION
BACKGROUND_CACHE = OUT / "climatology_arrays"
RAW = raw_path("hadv_glorys_1062")
REFERENCE = ROOT / "common/checks/analysis_specs/hadv_reference.json"
