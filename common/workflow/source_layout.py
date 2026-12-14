"""Map readable publication source names to the isolated execution layout."""

from pathlib import Path
import json
import shutil

ROOT = Path(__file__).resolve().parents[2]


def mappings():
    return json.loads(
        (ROOT / "common/workflow/runtime_source_map.json").read_text(encoding="utf-8")
    )


def source_for_runtime(relative):
    return ROOT / mappings()[relative.replace("\\", "/")]


def stage_sources(run):
    for runtime, source in mappings().items():
        target = Path(run) / runtime
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / source, target)
