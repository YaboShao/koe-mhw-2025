"""Publication entrypoint; implementation lives in common/workflow/."""

from pathlib import Path
import runpy
import sys

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "common" / "workflow"))
if __name__ == "__main__":
    runpy.run_path(str(root / "common" / "workflow" / "run_pipeline.py"), run_name="__main__")
