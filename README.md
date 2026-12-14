# Kuroshio Extension Reconfiguration Modulates the Record-Breaking 2025 Marine Heatwave in the Northwestern Pacific Ocean

Yabo Shao, Zhenya Song, Qi Shu, Zhiyuan Kuang, Rongrong Pan, Xiongbo Zheng, and Yan He (corresponding author)

[中文阅读指南](README.zh-CN.md) · [Inputs by figure](01_Data/README.md) · [Citation](CITATION.cff)

**Read Figure 4** · Open the [finished figure](03_Figures/Fig04/Fig04.png) and its [contribution table](01_Data/processed/cumulative_hadv_attribution.csv). The [calculation](03_Figures/Fig04/calc.py) reconstructs the advection anomaly from the four terms of [Eq. 8](02_Equations/eq08_advection_anomaly.py). The [plot](03_Figures/Fig04/plot.py) reads the same table.

## 01 · Data processing (Section 2.1)

The region spans 145–180°E and 32–45°N. The reference period is 1994–2023. We compare 1 April–17 June with 18 June–1 September 2025.

| Source | Quantity | File |
|---|---|---|
| NOAA OISST | SST, thresholds and marine heatwave metrics | [regional_events.py](01_Data/OISST/regional_events.py) |
| GLORYS12V1 | Mixed-layer depth | [density_depth.py](01_Data/GLORYS/mixed_layer/density_depth.py) |
| GLORYS12V1 | Surface current vectors | [final_current_products.py](01_Data/GLORYS/currents/final_current_products.py) |
| JRA-3Q | Shortwave radiation | [shortwave_anomaly_map.py](01_Data/JRA3Q/shortwave_anomaly_map.py) |
| NOAA CORe | 500 hPa geopotential height | [core_z500.py](01_Data/CORe/core_z500.py) |
| ERA5 | Total cloud cover | [cloud_cover_map.py](01_Data/ERA5/cloud_cover_map.py) |
| NOAA PSL | PDO monthly values and seasonal means | [pdo_jjas_lm_1994_2026.csv](01_Data/processed/pdo_jjas_lm_1994_2026.csv) |
| GLORYS12V1 + JRA-3Q | Daily heat budget | [daily_budget.py](01_Data/Heat_budget/daily_budget.py) |
| GLORYS12V1 | Advection contributions | [hadv_attribution.py](01_Data/Heat_budget/hadv_attribution.py) |

## 02 · Equations (Sections 2.2, 2.3 and supplement)

| Equation | Quantity | Code |
|---|---|---|
| (1) | JJAS activity · sum intensity × cell area × one day over qualifying cells and days | [eq01_mhw_activity.py](02_Equations/eq01_mhw_activity.py) |
| (2) | Mixed-layer depth · density threshold equivalent to 1 °C cooling | [eq02_density_mld.py](02_Equations/eq02_density_mld.py) |
| (3) | Heat balance · TENDENCY = QFLUX + HADV + RES | [eq03_heat_budget.py](02_Equations/eq03_heat_budget.py) |
| (4) | Temperature tendency · centered difference over two days | [eq04_temperature_tendency.py](02_Equations/eq04_temperature_tendency.py) |
| (5) | Shortwave flux below the mixed layer · two exponential attenuation scales | [eq05_shortwave.py](02_Equations/eq05_shortwave.py) |
| (6) | QFLUX · convert net absorbed flux to °C per day | [eq06_surface_flux.py](02_Equations/eq06_surface_flux.py) |
| (7) | HADV · integrate −u · ∇T over the mixed layer | [eq07_horizontal_advection.py](02_Equations/eq07_horizontal_advection.py) |
| (8) | HADV′ · background, dynamic, thermal and interaction terms | [eq08_advection_anomaly.py](02_Equations/eq08_advection_anomaly.py) |
| (S1) | Dynamic contribution · separate zonal and meridional components | [eqS1_directional_advection.py](02_Equations/eqS1_directional_advection.py) |

## 03 · Main figures

Each `calc.py` computes or checks key quantities from existing products. Each `plot.py` reads prepared inputs directly and can run independently.

| Figure | Subject | Calculation | Plot | Image |
|---|---|---|---|---|
| 1 | §3.1 · Event intensity, summer activity, SST and heat balance | [calc.py](03_Figures/Fig01/calc.py) | [plot.py](03_Figures/Fig01/plot.py) | [PNG](03_Figures/Fig01/Fig01.png) |
| 2 | §3.2 · Solar radiation, Z500 and cloud cover | [calc.py](03_Figures/Fig02/calc.py) | [plot.py](03_Figures/Fig02/plot.py) | [PNG](03_Figures/Fig02/Fig02.png) |
| 3 | §3.3 · Spring preconditioning and regional heat budgets | [calc.py](03_Figures/Fig03/calc.py) | [plot.py](03_Figures/Fig03/plot.py) | [PNG](03_Figures/Fig03/Fig03.png) |
| 4 | §3.4 · Pre-event advection anomaly · Eq. 8 | [calc.py](03_Figures/Fig04/calc.py) | [plot.py](03_Figures/Fig04/plot.py) | [PNG](03_Figures/Fig04/Fig04.png) |
| 5 | §3.4 · Mean currents before and during the event | [calc.py](03_Figures/Fig05/calc.py) | [plot.py](03_Figures/Fig05/plot.py) | [PNG](03_Figures/Fig05/Fig05.png) |
| 6 | Summer PDO and current patterns | [calc.py](03_Figures/Fig06/calc.py) | [plot.py](03_Figures/Fig06/plot.py) | [PNG](03_Figures/Fig06/Fig06.png) |

## 04 · Supplementary figures

| Figure | Subject | Calculation | Plot | Image |
|---|---|---|---|---|
| S1 | Shortwave warming of the mixed layer | [calc.py](04_Supplement/FigS01/calc.py) | [plot.py](04_Supplement/FigS01/plot.py) | [PNG](04_Supplement/FigS01/FigS01.png) |
| S2 | Positive Z500 anomaly coverage | [calc.py](04_Supplement/FigS02/calc.py) | [plot.py](04_Supplement/FigS02/plot.py) | [PNG](04_Supplement/FigS02/FigS02.png) |
| S3 | Cloud cover anomaly | [calc.py](04_Supplement/FigS03/calc.py) | [plot.py](04_Supplement/FigS03/plot.py) | [PNG](04_Supplement/FigS03/FigS03.png) |
| S4 | Pre-event dynamic term · Eq. S1 | [calc.py](04_Supplement/FigS04/calc.py) | [plot.py](04_Supplement/FigS04/plot.py) | [PNG](04_Supplement/FigS04/FigS04.png) |
| S5 | Event advection anomaly · Eq. 8 | [calc.py](04_Supplement/FigS05/calc.py) | [plot.py](04_Supplement/FigS05/plot.py) | [PNG](04_Supplement/FigS05/FigS05.png) |
| S6 | Event dynamic term · Eq. S1 | [calc.py](04_Supplement/FigS06/calc.py) | [plot.py](04_Supplement/FigS06/plot.py) | [PNG](04_Supplement/FigS06/FigS06.png) |
| S7 | Monthly currents from January to August | [calc.py](04_Supplement/FigS07/calc.py) | [plot.py](04_Supplement/FigS07/plot.py) | [PNG](04_Supplement/FigS07/FigS07.png) |

## Shared code and reproduction

[Heatwave detection](common/mhw.py) · [Domain and periods](common/config.py) · [Style](common/paper_style.py) · [Advection bars](common/plot_attribution.py) · [Directional bars](common/plot_directions.py) · [Shared calculations](common/figure_values.py)

Use Python 3.13 and Arial. From the repository root, check Figure 4 and draw it from the packaged table. New renders go to `output/`. The reference PNGs stay in their figure folders.

```sh
python -m pip install -r requirements.txt
python 03_Figures/Fig04/calc.py
python 03_Figures/Fig04/plot.py
```

All 13 figures require the Natural Earth 1:10m land and coastline shapefiles. Replace the two example paths below and keep each .shx and .dbf alongside its .shp. The runner compares each rendered PNG with its reference.

```sh
python run_figures.py --land maps/ne_10m_land.shp --coast maps/ne_10m_coastline.shp
```

The [MIT license](LICENSE) covers the code. Refer to the source providers for their data terms. See [data notes](01_Data/README.md) for the supplied tables and optional upstream workflow.
