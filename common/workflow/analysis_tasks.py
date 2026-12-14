"""Small orchestration adapters calling preserved upstream implementations."""

from pathlib import Path
import importlib.util
import os
import sys


def load(relative):
    paper = Path(os.environ["PAPER_ANALYSIS_RUN_ROOT"]) / "analysis/runtime/study"
    path = paper / relative
    sys.path.insert(0, str(paper))
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("public_task_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main(task):
    if task == "verify_baseline":
        from analysis_paths import product_path, verify_baseline_contract

        for name in ("climatology", "threshold"):
            print(
                verify_baseline_contract(
                    product_path("mhw_baseline")
                    / f"rebuilt_NP_{name}1994_2023_hobday11_smooth31.nc"
                )
            )
    elif task == "hb_2024":
        module = load("02_HEAT_BUDGET/run_hb_baseline_1994_2023.py")
        # Same qualified annual engine; 2024 is NOT added to the baseline years.
        module.run_year(2024)
    elif task == "fig1_display":
        import pandas as pd

        module = load("regional_heat_budget/plot/plot_full_region_cumulative_hb.py")
        module._write_display_table(pd.read_csv(module.TABLE))
    elif task == "fig3_cumulative":
        module = load("02_HEAT_BUDGET/regional_comparison.py")
        module.assert_formal_definitions()
        frames = {
            "high-value": module.read_frozen_daily(module.HIGH_DAILY, "high-value"),
            "non-high-value": module.read_frozen_daily(module.NONHIGH_DAILY, "non-high-value"),
        }
        values = module.pre_event_cumulative(frames)
        module.FIG3C_DIR.mkdir(parents=True, exist_ok=True)
        values.to_csv(
            module.FIG3C_DIR / "F3C_high_vs_nonhigh_pre_event_cumulative_HB_anomaly_values.csv",
            index=False,
            float_format="%.15g",
        )
    elif task == "transport_initial":
        import pandas as pd

        module = load(
            "research_domain_face_transport_library/production/build_layer_resolved_face_transport_library.py"
        )
        # Recreate the original first stage, so the existing September extension
        # and its first-day preservation verifier execute without fabricated QC.
        module.WINDOW = pd.date_range("2025-04-01", "2025-09-01", freq="D")
        module.OUT.mkdir(parents=True, exist_ok=True)
        module.full(module.common.geometry())
    else:
        raise ValueError(task)


if __name__ == "__main__":
    main(sys.argv[1])
