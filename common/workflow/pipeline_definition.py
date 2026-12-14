"""Ordered original-data producers and explicit figure-input bindings."""

REG = "00_REGION_EVENT_DEFINITION"
PRE = REG + "/test_pre_event_threshold_excess"
HB = "02_HEAT_BUDGET"
DIAG = HB + "/MLD_definition_QFLUX_RES_audit/temperature_anomaly_tendency_diagnostic"
MLD = "01_MLD_DIAGNOSTIC"
TRANSPORT = "research_domain_face_transport_library/production"

# Each row is id, relative Python source (or @adapter), and command arguments.
STAGES = [
    (
        "01_mhw_baseline",
        "MHW_climatology_threshold/01_rebuild_hobday_clim_threshold_1994_2023.py",
        [],
    ),
    ("02_baseline_contract", "@verify_baseline", []),
    ("03_mhw_history", REG + "/calc.py", ["--recompute"]),
    ("04_event_map", REG + "/calc.py", ["--event-map"]),
    ("05_daily_sst_margin", "threshold_diagnostics/build_daily_threshold_margin.py", []),
    ("06_regional_sst", REG + "/calc.py", ["--regional-sst-dec2024"]),
    ("07_pre_event_map", PRE + "/calc.py", []),
    ("08_box_sst_overlap", PRE + "/calc.py", ["--box-high-timeseries"]),
    ("09_box_sst_full", PRE + "/regional_sst/calc.py", []),
    ("10_density_mld", MLD + "/density_1C_equiv_202412_202509/calc.py", []),
    ("11_hb_2025", HB + "/calc.py", []),
    ("12_hb_baseline", HB + "/run_hb_baseline_1994_2023.py", []),
    ("13_hb_2024", "@hb_2024", []),
    ("14_hb_event_climatology", HB + "/assemble_hb_climatology_and_anomaly.py", []),
    ("15_hb_june", DIAG + "/run_pre_event_hb_climatology.py", []),
    ("16_hb_april_september", DIAG + "/run_apr_may_pre_event_hb.py", []),
    ("17_mld_full_window", MLD + "/full_window_mld_climatology_20250401_20250910/calc.py", []),
    ("18_mld_history", MLD + "/historical_event_calendar_mlda/calc.py", []),
    ("19_hb_high_actual", HB + "/extract_combined_high_value_boxes.py", []),
    ("20_hb_high_anomaly", HB + "/high_value_anomalies/plot.py", []),
    ("21_hb_nonhigh", HB + "/non_high_value_anomalies/calc.py", []),
    ("22_hb_cumulative", "@fig3_cumulative", []),
    ("23_hb_stage_means", "regional_heat_budget/plot/calc_full_region_cumulative_hb.py", []),
    ("24_hb_display", "@fig1_display", []),
    ("25_qsrf_rho", HB + "/MLD_definition_QFLUX_RES_audit/diagnose_qpen_exact.py", []),
    ("26_qsrf_2024", HB + "/historical_event_rank_2025/compute_2024_raw_qsrf.py", []),
    ("27_hb_qsrf_history", HB + "/historical_event_rank_2025/calc.py", []),
    ("28_atmosphere", "03_ATMOSPHERE_Z500_TCC/calc.py", []),
    ("29_tcc_large_domain", "cloud_cover/calc_tcc_large_domain_recomputed.py", []),
    ("30_qsrf_map", "03_ATMOSPHERE_QSRF_EVENT_MEAN_2025/calc.py", []),
    (
        "31_boundary_transport",
        "OHT_OVT_high_value_box_boundaries/production/run_apr_sep01_pipeline.py",
        [],
    ),
    ("32_face_transport_initial", "@transport_initial", []),
    (
        "33_face_transport_september",
        TRANSPORT + "/build_layer_resolved_face_transport_library.py",
        ["--extend-september"],
    ),
    ("34_transport_verification", TRANSPORT + "/verify_layer_resolved_september_extension.py", []),
    ("35_boundary_september", "boundary_transport/prepare_boundary_transport_sep30.py", []),
    ("36_daily_current", "daily_currents/production/calc.py", []),
    (
        "37_period_current",
        "mean_currents/pre_event_vs_event_current_screening/full_periods/calc_full_periods.py",
        [],
    ),
    ("38_current_march_june", "Kuroshio_velocity_axis_validation_2025/prepare.py", []),
    ("39_current_schemes", "surface_current_field_schemes_2025/prepare.py", []),
    ("40_current_data_verification", "surface_current_field_schemes_2025/verify.py", []),
    ("41_current_january_february", "kuroshio_path_transition/prepare.py", []),
    ("42_current_final", "surface_current_main_and_supporting_2025/prepare.py", []),
]

PRODUCTS = {
    "Figure1a_event_mean_MHW_intensity.nc": REG
    + "/intermediate/mean_mhw_intensity_event_20250618_20250901.nc",
    "mean_mhw_intensity_event_20250618_20250901.nc": REG
    + "/intermediate/mean_mhw_intensity_event_20250618_20250901.nc",
    "Figure1b_regional_SST_20241201_20250930.csv": REG
    + "/intermediate/regional_sst_climatology_threshold_20241201_20250930.csv",
    "Figure1c_annual_cumulative_MHW_activity_1994_2025.csv": REG
    + "/intermediate/annual_cumulative_mhw_activity_1994_2025.csv",
    "Figure1c_annual_MHW_area_fraction_1994_2025_glorys.csv": REG
    + "/intermediate/annual_mhw_area_fraction_1994_2025_glorys.csv",
    "Figure1d_MLHB_display_values.csv": "regional_heat_budget/data/full_region_mean_mlhb_pre_event_event_2025_display_merged_RES.csv",
    "QSRF_raw_Wm2_same_calendar_window_1994_2025.csv": HB
    + "/historical_event_rank_2025/intermediate/QSRF_raw_Wm2_same_calendar_window_1994_2025.csv",
    "HB_event_same_calendar_window_1994_2025.csv": HB
    + "/historical_event_rank_2025/intermediate/HB_event_same_calendar_window_1994_2025.csv",
    "QSRF_event_mean_anomaly_20250618_20250901_vs_1994_2023.nc": "03_ATMOSPHERE_QSRF_EVENT_MEAN_2025/intermediate/QSRF_event_mean_anomaly_20250618_20250901_vs_1994_2023.nc",
    "Z500_map_field_JJAS_2025.nc": "03_ATMOSPHERE_Z500_TCC/intermediate/Z500_map_field_JJAS_2025.nc",
    "Z500_interannual_event_20250618_20250901.csv": "03_ATMOSPHERE_Z500_TCC/intermediate/Z500_interannual_event_20250618_20250901.csv",
    "Z500_area_weighted_anomaly_interannual_event_20250618_20250901.csv": "03_ATMOSPHERE_Z500_TCC/intermediate/Z500_area_weighted_anomaly_interannual_event_20250618_20250901.csv",
    "TCC_interannual_event_20250618_20250901.csv": "03_ATMOSPHERE_Z500_TCC/intermediate/TCC_interannual_event_20250618_20250901.csv",
    "TCC_map_field_event_2025_large_domain.nc": "cloud_cover/intermediates/regional_cloud_cover/TCC_map_field_event_2025_large_domain.nc",
    "pre_event_mean_sst_minus_threshold_20250401_20250617.nc": PRE
    + "/derived/pre_event_mean_sst_minus_threshold_20250401_20250617.nc",
    "pre_event_mean_sst_minus_threshold_summary.json": PRE
    + "/derived/pre_event_mean_sst_minus_threshold_summary.json",
    "box_sst_20241201_20250930.csv": PRE + "/regional_sst/data/box_sst_20241201_20250930.csv",
    "F3C_high_vs_nonhigh_pre_event_cumulative_HB_anomaly_values.csv": "regional_comparison/C_pre_event_HB_anomaly_compare/F3C_high_vs_nonhigh_pre_event_cumulative_HB_anomaly_values.csv",
    "Fig4_boundary_transport_20250401_20250930.csv": "boundary_transport/intermediates/Fig4_boundary_transport_20250401_20250930.csv",
    "mean_current_full_pre_event_and_event.nc": "mean_currents/pre_event_vs_event_current_screening/full_periods/mean_current_full_pre_event_and_event.nc",
    "surface_current_pre_event_event_Jan_Aug_2025.nc": "surface_current_main_and_supporting_2025/intermediate/surface_current_pre_event_event_Jan_Aug_2025.nc",
    "MLDA_event_calendar_history_1994_2025.csv": MLD
    + "/historical_event_calendar_mlda/derived/MLDA_event_calendar_history_1994_2025.csv",
    "mld_regional_daily_2025_climatology_anomaly_20250401_20250910.csv": MLD
    + "/full_window_mld_climatology_20250401_20250910/derived/mld_regional_daily_2025_climatology_anomaly_20250401_20250910.csv",
    "pdo_jjas_lm_1994_2025.csv": "PDO_JJAS_LM_years_1994_2025/intermediate/pdo_jjas_lm_1994_2025.csv",
}

# These standardized inputs are supplied separately; they are not generated by STAGES.
PROVIDED_PRODUCTS = (
    "cumulative_hadv_attribution.csv",
    "pdo_jjas_lm_1994_2025.csv",
    "Figure1c_annual_cumulative_MHW_activity_1994_2025.csv",
    "Figure1c_annual_MHW_area_fraction_1994_2025_glorys.csv",
    "QSRF_raw_Wm2_same_calendar_window_1994_2025.csv",
    "TCC_interannual_event_20250618_20250901.csv",
)

# Event-period regional and attribution products are provided independently.
PROVIDED_PRODUCTS += ("FigS04_event_cumulative_anomalies.csv", "event_hadv_attribution.csv")

# Independently verified S1 extension; the core stages do not calculate this 33-year table.
PROVIDED_PRODUCTS += ("S1_SW_event_calendar_1994_2026.csv",)

# Verified NOAA PSL PDO extension with the original LM grouping rule; supplied independently.
PROVIDED_PRODUCTS += ("pdo_jjas_lm_1994_2026.csv",)
