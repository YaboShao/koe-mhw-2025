# Data for each figure

The links below open the files used by the plotting scripts. The packaged inputs are read-only. Several annual tables retain historical filenames ending in 2025. Their year columns include 2026. Figure 1 uses the annual series in panel b and the regional SST series in panel c.

The event window runs from 18 June through 1 September 2025. The pre-event period runs from 1 April through 17 June 2025. The climatological reference period is 1994–2023.

## Figure 1 · Event intensity, summer activity, SST and heat balance

- [Figure1a_event_mean_MHW_intensity.nc](processed/Figure1a_event_mean_MHW_intensity.nc)
- [Figure1c_annual_cumulative_MHW_activity_1994_2025.csv](processed/Figure1c_annual_cumulative_MHW_activity_1994_2025.csv)
- [Figure1c_annual_MHW_area_fraction_1994_2025_glorys.csv](processed/Figure1c_annual_MHW_area_fraction_1994_2025_glorys.csv)
- [Figure1b_regional_SST_20241201_20250930.csv](processed/Figure1b_regional_SST_20241201_20250930.csv)
- [Figure1d_MLHB_display_values.csv](processed/Figure1d_MLHB_display_values.csv)

For panel d, [stage means](Heat_budget/regional_tables/stage_means.csv) give the five terms grouped as RES. Because valid areas can differ by term, subtracting the regional means need not reproduce their grouped value.

## Figure 2 · Solar radiation, Z500 and cloud cover

- [QSRF_raw_Wm2_same_calendar_window_1994_2025.csv](processed/QSRF_raw_Wm2_same_calendar_window_1994_2025.csv)
- [QSRF_event_mean_anomaly_20250618_20250901_vs_1994_2023.nc](processed/QSRF_event_mean_anomaly_20250618_20250901_vs_1994_2023.nc)
- [Z500_map_field_JJAS_2025.nc](processed/Z500_map_field_JJAS_2025.nc)
- [TCC_map_field_event_2025_large_domain.nc](processed/TCC_map_field_event_2025_large_domain.nc)

## Figure 3 · Spring preconditioning and regional heat budgets

- [pre_event_mean_sst_minus_threshold_20250401_20250617.nc](processed/pre_event_mean_sst_minus_threshold_20250401_20250617.nc)
- [pre_event_mean_sst_minus_threshold_summary.json](processed/pre_event_mean_sst_minus_threshold_summary.json)
- [mean_mhw_intensity_event_20250618_20250901.nc](processed/mean_mhw_intensity_event_20250618_20250901.nc)
- [box_sst_20241201_20250930.csv](processed/box_sst_20241201_20250930.csv)
- [F3C_high_vs_nonhigh_pre_event_cumulative_HB_anomaly_values.csv](processed/F3C_high_vs_nonhigh_pre_event_cumulative_HB_anomaly_values.csv)

Panel c sums the saved daily anomalies in the [high-value](Heat_budget/regional_tables/high-value_daily.csv) and [non-high-value](Heat_budget/regional_tables/non-high-value_daily.csv) regions. The daily residual is computed before CSV rounding.

## Figure 4 · Pre-event advection anomaly · Eq. 8

- [cumulative_hadv_attribution.csv](processed/cumulative_hadv_attribution.csv)

## Figure 5 · Mean currents before and during the event

- [mean_current_full_pre_event_and_event.nc](processed/mean_current_full_pre_event_and_event.nc)

## Figure 6 · Summer PDO and current patterns

- [pdo_jjas_lm_1994_2026.csv](processed/pdo_jjas_lm_1994_2026.csv)
- [surface_current_pre_event_event_Jan_Aug_2025.nc](processed/surface_current_pre_event_event_Jan_Aug_2025.nc)

## Figure S1 · Shortwave warming of the mixed layer

- [S1_SW_event_calendar_1994_2026.csv](processed/S1_SW_event_calendar_1994_2026.csv)

## Figure S2 · Positive Z500 anomaly coverage

- [Z500_interannual_event_20250618_20250901.csv](processed/Z500_interannual_event_20250618_20250901.csv)

## Figure S3 · Cloud cover anomaly

- [TCC_interannual_event_20250618_20250901.csv](processed/TCC_interannual_event_20250618_20250901.csv)

## Figure S4 · Pre-event dynamic term · Eq. S1

- [cumulative_hadv_attribution.csv](processed/cumulative_hadv_attribution.csv)

## Figure S5 · Event advection anomaly · Eq. 8

- [event_hadv_attribution.csv](processed/event_hadv_attribution.csv)

## Figure S6 · Event dynamic term · Eq. S1

- [event_hadv_attribution.csv](processed/event_hadv_attribution.csv)

## Figure S7 · Monthly currents from January to August

- [surface_current_pre_event_event_Jan_Aug_2025.nc](processed/surface_current_pre_event_event_Jan_Aug_2025.nc)

## Optional upstream calculations

The [workflow definition](../common/workflow/pipeline_definition.py) lists the calculation steps and the supplied products. It uses the following precomputed tables, including the two attribution tables. A core run therefore still uses supplied data.

- [cumulative_hadv_attribution.csv](processed/cumulative_hadv_attribution.csv)
- [pdo_jjas_lm_1994_2025.csv](processed/pdo_jjas_lm_1994_2025.csv)
- [Figure1c_annual_cumulative_MHW_activity_1994_2025.csv](processed/Figure1c_annual_cumulative_MHW_activity_1994_2025.csv)
- [Figure1c_annual_MHW_area_fraction_1994_2025_glorys.csv](processed/Figure1c_annual_MHW_area_fraction_1994_2025_glorys.csv)
- [QSRF_raw_Wm2_same_calendar_window_1994_2025.csv](processed/QSRF_raw_Wm2_same_calendar_window_1994_2025.csv)
- [TCC_interannual_event_20250618_20250901.csv](processed/TCC_interannual_event_20250618_20250901.csv)
- [FigS04_event_cumulative_anomalies.csv](processed/FigS04_event_cumulative_anomalies.csv)
- [event_hadv_attribution.csv](processed/event_hadv_attribution.csv)
- [S1_SW_event_calendar_1994_2026.csv](processed/S1_SW_event_calendar_1994_2026.csv)
- [pdo_jjas_lm_1994_2026.csv](processed/pdo_jjas_lm_1994_2026.csv)

For an upstream run, install the extra dependencies with `python -m pip install -r 01_Data/requirements-analysis.txt`. Copy [the template](raw_paths.template.json) to `01_Data/raw_paths.local.json` and set the local data directories. The original data archives are external. Run from the repository root.

```sh
python run_pipeline.py --plan
python run_pipeline.py --preflight --raw-config 01_Data/raw_paths.local.json
python run_pipeline.py --run --raw-config 01_Data/raw_paths.local.json
```

The plan shows the order of the data processing scripts. The launcher supplies their working folders and imports. The release check covers rendering from processed inputs. The upstream workflow was checked without executing the raw-data calculations.
