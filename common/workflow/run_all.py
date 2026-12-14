"""Reproduce all 13 figures from packaged intermediates; never replace references."""

from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]
NAMES = [f"Fig{i:02d}" for i in range(1, 7)] + [f"FigS{i:02d}" for i in range(1, 8)]


def figure_dir(name):
    section = "04_Supplement" if name.startswith("FigS") else "03_Figures"
    return ROOT / section / name


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def preflight(data, land, coast, compare_generated=False):
    problems = []
    versions = {}
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        name, expected = line.split("==")
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            problems.append(f"Missing Python package: {name}")
    if compare_generated:
        from compare_products import compare

        comparison = compare(data)
        if comparison["status"] != "PASS":
            problems.extend(
                "Generated input comparison failed: " + r["file"]
                for r in comparison["products"]
                if r["status"] != "PASS"
            )
    else:
        for row in csv.DictReader(
            (ROOT / "common/checks/DATA_MANIFEST.csv").open(encoding="utf-8")
        ):
            p = data / row["file"]
            if not p.is_file() or digest(p) != row["sha256"]:
                problems.append(f"Missing or changed standardized input: {p}")
    for name in NAMES:
        if not (figure_dir(name) / "plot.py").is_file():
            problems.append(f"Missing entry point: {name}")
    for label, path in (("land", land), ("coastline", coast)):
        if not path:
            problems.append(
                f"Set --{label if label == 'land' else 'coast'} or its PAPER_NATURAL_EARTH_10M environment variable"
            )
            continue
        for suffix in (".shp", ".shx", ".dbf"):
            if not Path(path).with_suffix(suffix).is_file():
                problems.append(f"Missing shapefile component: {Path(path).with_suffix(suffix)}")
    if not problems:
        from matplotlib import font_manager

        try:
            font_manager.findfont("Arial", fallback_to_default=False)
        except ValueError:
            problems.append("Arial is not installed")
    refs = list(
        csv.DictReader((ROOT / "common/checks/FINAL_REFERENCE_MANIFEST.csv").open(encoding="utf-8"))
    )
    for row in refs:
        p = figure_dir(Path(row["file"]).stem) / row["file"]
        if not p.is_file() or digest(p) != row["sha256"]:
            problems.append(f"Missing or modified final reference: {p}")
    return problems, versions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--land", default=os.environ.get("PAPER_NATURAL_EARTH_10M_LAND"))
    parser.add_argument("--coast", default=os.environ.get("PAPER_NATURAL_EARTH_10M_COASTLINE"))
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(os.environ.get("PAPER_INTERMEDIATE_ROOT", ROOT / "01_Data/processed")),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Check setup and hashes without running any figure",
    )
    parser.add_argument(
        "--compare-generated",
        action="store_true",
        help="Require exact decoded-value comparison for regenerated inputs instead of NetCDF byte equality",
    )
    args = parser.parse_args()
    data = args.data.resolve()
    problems, versions = preflight(data, args.land, args.coast, args.compare_generated)
    if problems:
        print(json.dumps({"status": "PREFLIGHT_FAILED", "problems": problems}, indent=2))
        return 1
    if args.preflight_only:
        print(
            json.dumps(
                {
                    "status": "PREFLIGHT_PASS",
                    "python": sys.version,
                    "packages": versions,
                    "figure_execution": "NOT_RUN",
                },
                indent=2,
            )
        )
        return 0
    output = (
        args.output or ROOT / "output" / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    ).resolve()
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    # Never permit output inside input/reference/source locations.
    protected = [
        data,
        *(
            ROOT / key
            for key in ("01_Data", "02_Equations", "03_Figures", "04_Supplement", "common")
        ),
    ]
    if output == ROOT or any(output == p or output.is_relative_to(p) for p in protected):
        raise ValueError("Output must be a separate new directory")
    output.mkdir(parents=True)
    logs = output / "logs"
    logs.mkdir()
    env = os.environ.copy()
    env.update(
        PAPER_INTERMEDIATE_ROOT=str(data),
        PAPER_OUTPUT_ROOT=str(output),
        PAPER_NATURAL_EARTH_10M_LAND=str(Path(args.land).resolve()),
        PAPER_NATURAL_EARTH_10M_COASTLINE=str(Path(args.coast).resolve()),
        MPLBACKEND="Agg",
        PYTHONDONTWRITEBYTECODE="1",
    )
    from PIL import Image, ImageChops

    results = []
    for name in NAMES:
        script = figure_dir(name) / "plot.py"
        print(f"Running {name} ...", flush=True)
        with (logs / f"{name}.log").open("w", encoding="utf-8") as stream:
            completed = subprocess.run(
                [sys.executable, str(script)],
                cwd=ROOT,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        png, pdf = output / f"{name}.png", output / f"{name}.pdf"
        row = {"figure": name, "returncode": completed.returncode, "status": "FAILED"}
        if completed.returncode == 0 and png.is_file() and pdf.is_file():
            with Image.open(png) as actual, Image.open(figure_dir(name) / png.name) as ref:
                exact = (
                    actual.size == ref.size
                    and ImageChops.difference(actual.convert("RGB"), ref.convert("RGB")).getbbox()
                    is None
                )
                row.update(
                    status="PASS" if exact else "REVIEW_REQUIRED",
                    pixels_equal=exact,
                    actual_size=list(actual.size),
                    reference_size=list(ref.size),
                    png_sha256=digest(png),
                )
        results.append(row)
        (output / "RUN_REPORT.json").write_text(
            json.dumps({"status": "RUNNING", "figures": results}, indent=2)
        )
    input_problems, _ = preflight(data, args.land, args.coast, args.compare_generated)
    status = (
        "FAILED"
        if input_problems or any(r["status"] == "FAILED" for r in results)
        else "REVIEW_REQUIRED" if any(r["status"] != "PASS" for r in results) else "PASS"
    )
    report = {
        "status": status,
        "python": sys.version,
        "packages": versions,
        "reference": "Reference PNGs in the individual figure folders",
        "figures": results,
        "input_or_reference_changes": input_problems,
        "scope": "13 figure renders from standardized products; no raw-data calculations",
    }
    (output / "RUN_REPORT.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "RUN_REPORT.md").write_text(
        "# Figure reproduction report\n\nStatus: "
        + status
        + "\n\n| Figure | Status |\n|---|---|\n"
        + "\n".join(f"| {r['figure']} | {r['status']} |" for r in results)
        + "\n\nREVIEW_REQUIRED means rendered pixels differ from the fixed reference; it is not silently accepted. See logs and JSON.\n",
        encoding="utf-8",
    )
    print(f"{status}: {output / 'RUN_REPORT.md'}")
    return 0 if status == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
