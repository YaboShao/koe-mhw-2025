"""Run the core raw-data workflow and combine explicitly supplied standardized inputs."""

from pathlib import Path
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pipeline_definition import STAGES, PRODUCTS, PROVIDED_PRODUCTS
from source_layout import mappings, source_for_runtime, stage_sources

ROOT = Path(__file__).resolve().parents[2]
ADAPTERS = {"verify_baseline", "hb_2024", "fig1_display", "fig3_cumulative", "transport_initial"}


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def windows_long_path(path):
    text = str(path)
    if os.name == "nt" and not text.startswith("\\\\?\\"):
        return (
            Path("\\\\?\\UNC\\" + text[2:]) if text.startswith("\\\\") else Path("\\\\?\\" + text)
        )
    return path


def code_fingerprint():
    folders = ("01_Data", "02_Equations", "03_Figures", "04_Supplement", "common")
    paths = [
        p
        for folder in folders
        for p in (ROOT / folder).rglob("*")
        if p.is_file() and p.suffix in (".py", ".json", ".csv", ".txt")
    ]
    paths += list(ROOT.glob("*.py"))
    return hashlib.sha256(
        json.dumps(
            {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}, sort_keys=True
        ).encode()
    ).hexdigest()


def preflight(raw_config=None):
    problems = []
    paper = ROOT / "analysis/runtime/study"
    source_rows = list(
        csv.DictReader((ROOT / "common/checks/UPSTREAM_CODE_MANIFEST.csv").open(encoding="utf-8"))
    )
    for row in source_rows:
        path = ROOT / row["release"]
        if not path.is_file() or digest(path) != row["release_sha256"]:
            problems.append("Missing/modified packaged upstream source: " + str(path))
    files = [
        p
        for part in ("01_Data", "02_Equations", "03_Figures", "04_Supplement", "common")
        for p in (ROOT / part).rglob("*.py")
    ] + list(ROOT.glob("*.py"))
    for path in files:
        try:
            compile(path.read_text(encoding="utf-8-sig"), str(path), "exec")
        except Exception as exc:
            problems.append(str(exc))
    for name, script, args in STAGES:
        if script.startswith("@"):
            if script[1:] not in ADAPTERS:
                problems.append("Unknown adapter: " + name)
        elif not source_for_runtime("analysis/runtime/study/" + script).is_file():
            problems.append("Missing stage source: " + script)
    expected = {
        r["file"]
        for r in csv.DictReader((ROOT / "common/checks/DATA_MANIFEST.csv").open(encoding="utf-8"))
    }
    if (set(PRODUCTS) | set(PROVIDED_PRODUCTS)) != expected:
        problems.append("Generated/provided product bindings do not cover DATA_MANIFEST exactly")
    for entry in csv.DictReader((ROOT / "common/checks/DATA_MANIFEST.csv").open(encoding="utf-8")):
        p = ROOT / "01_Data/processed" / entry["file"]
        if not p.is_file() or digest(p) != entry["sha256"]:
            problems.append("Missing/modified standardized reference: " + entry["file"])
    code_problems = list(problems)
    packages = {}
    requirements = (
        (ROOT / "01_Data/requirements-analysis.txt").read_text()
        + "\n"
        + (ROOT / "requirements.txt").read_text()
    )
    for line in requirements.splitlines():
        if not line or line.startswith(("#", "-r")):
            continue
        name = line.split("==")[0]
        try:
            packages[name] = importlib.metadata.version(name)
            if "==" in line and packages[name] != line.split("==")[1]:
                problems.append(
                    "Version differs from recorded requirement: "
                    + line
                    + "; found "
                    + packages[name]
                )
        except importlib.metadata.PackageNotFoundError:
            problems.append("Missing package: " + name)
    if raw_config:
        raw = json.loads(Path(raw_config).read_text(encoding="utf-8-sig"))
        for key in (
            "oisst",
            "glorys_static",
            "glorys_history",
            "glorys_salinity",
            "jra3q",
            "z500",
            "tcc",
        ):
            value = raw.get(key)
            if not value or not Path(value).is_absolute() or not Path(value).is_dir():
                problems.append("Missing raw directory: " + key + "=" + str(value))
    return {
        "status": "PREFLIGHT_PASS" if not problems else "PREFLIGHT_FAILED",
        "problems": problems,
        "code_status": "PASS" if not code_problems else "FAIL",
        "code_problems": code_problems,
        "stages": len(STAGES),
        "mapped_inputs": len(PRODUCTS),
        "compiled_files": len(files),
        "packages": packages,
        "raw_directories_checked": bool(raw_config),
        "scientific_execution": "NOT_RUN",
        "full_acceptance": "NOT_EVALUATED",
        "provided_products": list(PROVIDED_PRODUCTS),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--raw-config", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--run", action="store_true")
    parser.add_argument(
        "--resume",
        type=Path,
        help="Existing isolated run folder; source/config fingerprint must match",
    )
    parser.add_argument(
        "--output", type=Path, help="New run folder; default release/runs/TIMESTAMP"
    )
    parser.add_argument(
        "--through", choices=[s[0] for s in STAGES], help="Stop after this completed stage"
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Render 13 figures after the generated/provided inputs pass exact comparison",
    )
    parser.add_argument("--land")
    parser.add_argument("--coast")
    args = parser.parse_args()
    if args.plan or not (args.run or args.preflight):
        for name, script, flags in STAGES:
            print(
                name,
                (
                    str(source_for_runtime("analysis/runtime/study/" + script).relative_to(ROOT))
                    if not script.startswith("@")
                    else script
                ),
                " ".join(flags),
            )
        print(
            "Then: collect generated inputs plus declared supplied tables -> exact comparison -> optional 13 figures"
        )
        return 0
    result = preflight(args.raw_config)
    if args.report:
        write(args.report, result)
    print(json.dumps(result, indent=2))
    if result["problems"]:
        return 1
    if not args.run:
        return 0
    if not args.raw_config:
        parser.error("--run requires --raw-config")
    if args.plot and not (args.land and args.coast):
        parser.error("--plot requires --land and --coast")
    if args.resume and args.output:
        parser.error("--resume and --output are mutually exclusive")
    raw = args.raw_config.resolve()
    fingerprint = {"code": code_fingerprint(), "raw_config": digest(raw)}
    run = (
        args.resume or args.output or ROOT / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    ).resolve()
    # Validate ordinary absolute paths before adding the Windows long-path prefix.
    normal = str(run)
    if normal.startswith("\\\\?\\UNC\\"):
        normal = "\\\\" + normal[8:]
    elif normal.startswith("\\\\?\\"):
        normal = normal[4:]
    run = Path(normal)
    workspace = ROOT.resolve()
    if not run.is_relative_to(workspace):
        raise ValueError("Run directory must stay in this project")
    for protected in (
        ROOT / key for key in ("01_Data", "02_Equations", "03_Figures", "04_Supplement", "common")
    ):
        if run.is_relative_to(protected):
            raise ValueError("Run directory overlaps protected code/reference/output tree")
    run = windows_long_path(run)
    if args.resume:
        state = json.loads((run / "PIPELINE_STATE.json").read_text(encoding="utf-8"))
        if state["fingerprint"] != fingerprint:
            raise ValueError("Source/config changed; use a new run directory")
        if digest(run / "raw_paths.json") != fingerprint["raw_config"]:
            raise ValueError("Run raw configuration changed")
        for runtime, relative in mappings().items():
            source = ROOT / relative
            staged = run / runtime
            if not staged.is_file() or digest(source) != digest(staged):
                raise ValueError("Staged calculation source changed: " + str(staged))
    else:
        # All new outputs must remain in this project and outside code/raw trees.
        if run.exists():
            raise ValueError("Use a new run directory inside this project")
        for p in json.loads(raw.read_text(encoding="utf-8-sig")).values():
            if p and Path(normal).is_relative_to(Path(p).resolve()):
                raise ValueError("Run directory overlaps raw data")
        run.mkdir(parents=True)
        shutil.copy2(raw, run / "raw_paths.json")
        stage_sources(run)
        state = {
            "status": "READY",
            "fingerprint": fingerprint,
            "completed": [],
            "commands": [],
            "run": str(run),
        }
        write(run / "PIPELINE_STATE.json", state)
    paper = run / "analysis/runtime/study"
    pdo = paper / PRODUCTS["pdo_jjas_lm_1994_2025.csv"]
    pdo.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "01_Data/processed/pdo_jjas_lm_1994_2025.csv", pdo)
    env = os.environ.copy()
    # Avoid accidental environment overrides pointing to old intermediates.
    for key in list(env):
        if key.startswith("R145_"):
            env.pop(key)
    env.update(
        PAPER_RAW_CONFIG=str(run / "raw_paths.json"),
        PAPER_ANALYSIS_RUN_ROOT=str(run),
        PYTHONPATH=os.pathsep.join(
            [
                str(paper),
                str(paper.parent),
                str(ROOT / "02_Equations"),
                str(ROOT / "common/workflow"),
                str(ROOT),
            ]
        ),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONIOENCODING="utf-8",
        MPLBACKEND="Agg",
    )
    logs = run / "logs"
    logs.mkdir(exist_ok=True)
    try:
        for name, script, flags in STAGES:
            if name not in state["completed"]:
                command = (
                    [sys.executable, str(ROOT / "common/workflow/analysis_tasks.py"), script[1:]]
                    if script.startswith("@")
                    else [sys.executable, str(paper / script), *flags]
                )
                state.update(status="RUNNING", current_stage=name)
                state["commands"].append(
                    {"stage": name, "command": command, "log": str(logs / (name + ".log"))}
                )
                write(run / "PIPELINE_STATE.json", state)
                print("RUNNING", name, flush=True)
                with (logs / (name + ".log")).open("a", encoding="utf-8") as log:
                    completed = subprocess.run(
                        command, cwd=paper, env=env, stdout=log, stderr=subprocess.STDOUT
                    )
                if completed.returncode:
                    raise RuntimeError(f'{name} failed; see {logs / (name+".log")}')
                state["completed"].append(name)
                write(run / "PIPELINE_STATE.json", state)
            if name == args.through:
                state.update(
                    status="PARTIAL_COMPLETE",
                    next_stage=(
                        STAGES[STAGES.index((name, script, flags)) + 1][0]
                        if name != STAGES[-1][0]
                        else "collect_and_compare"
                    ),
                )
                write(run / "PIPELINE_STATE.json", state)
                return 0
        data = run / "generated_data"
        data.mkdir(exist_ok=True)
        if code_fingerprint() != fingerprint["code"]:
            raise RuntimeError("Release code changed during execution; do not mix versions")
        input_origins = {}
        expected_inputs = [
            r["file"]
            for r in csv.DictReader(
                (ROOT / "common/checks/DATA_MANIFEST.csv").open(encoding="utf-8")
            )
        ]
        for filename in expected_inputs:
            if filename in PROVIDED_PRODUCTS:
                source = ROOT / "01_Data/processed" / filename
                input_origins[filename] = (
                    "supplied standardized input; not recomputed by core stages"
                )
            else:
                source = paper / PRODUCTS[filename]
                input_origins[filename] = "generated by core stages"
            if not source.is_file():
                raise FileNotFoundError("Required input missing: " + str(source))
            shutil.copy2(source, data / filename)
        state["input_origins"] = input_origins
        write(run / "PIPELINE_STATE.json", state)
        from compare_products import compare

        comparison = compare(data)
        write(run / "PRODUCT_COMPARISON.json", comparison)
        if comparison["status"] != "PASS":
            state.update(
                status="REVIEW_REQUIRED",
                reason="Regenerated products differ; inspect PRODUCT_COMPARISON.json",
            )
            write(run / "PIPELINE_STATE.json", state)
            return 1
        if args.plot:
            command = [
                sys.executable,
                str(ROOT / "run_figures.py"),
                "--data",
                str(data),
                "--compare-generated",
                "--output",
                str(run / ("figures_" + datetime.now().strftime("%H%M%S_%f"))),
                "--land",
                args.land,
                "--coast",
                args.coast,
            ]
            state["commands"].append({"stage": "43_figures", "command": command})
            plot_env = env.copy()
            plot_env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "common/workflow"), str(ROOT)])
            completed = subprocess.run(command, cwd=ROOT, env=plot_env)
            if completed.returncode:
                raise RuntimeError("Figure reproduction did not pass; see figure RUN_REPORT.json")
        state.update(
            status="PASS" if args.plot else "CORE_CALCULATIONS_PASS_WITH_SUPPLIED_INPUTS",
            current_stage=None,
        )
        write(run / "PIPELINE_STATE.json", state)
        print("Finished:", run)
        return 0
    except BaseException as exc:
        state.update(
            status="INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED", error=str(exc)
        )
        write(run / "PIPELINE_STATE.json", state)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
