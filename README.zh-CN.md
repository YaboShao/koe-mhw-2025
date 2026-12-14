# Kuroshio Extension Reconfiguration Modulates the Record-Breaking 2025 Marine Heatwave in the Northwestern Pacific Ocean

**从图 4 开始读**　先看 [成品图](03_Figures/Fig04/Fig04.png)，再打开 [平流贡献表](01_Data/processed/cumulative_hadv_attribution.csv)。[calc.py](03_Figures/Fig04/calc.py) 用表里的四项重构平流距平。[公式 8](02_Equations/eq08_advection_anomaly.py) 写出每一项如何计算。[plot.py](03_Figures/Fig04/plot.py) 读取同一张表画图。

研究区为 145–180°E、32–45°N。气候态基准期为 1994–2023 年。2025 年 4 月 1 日至 6 月 17 日为事件前期，6 月 18 日至 9 月 1 日为事件期。

## 01　数据处理 · 论文 2.1

[逐图输入文件](01_Data/README.md)　[已处理数据](01_Data/processed/)

| 数据 | 处理内容 | 入口 |
|---|---|---|
| NOAA OISST | 海温、阈值和海洋热浪指标 | [regional_events.py](01_Data/OISST/regional_events.py) |
| GLORYS12V1 | 混合层深度 | [density_depth.py](01_Data/GLORYS/mixed_layer/density_depth.py) |
| GLORYS12V1 | 表层流速和流向 | [final_current_products.py](01_Data/GLORYS/currents/final_current_products.py) |
| JRA-3Q | 短波辐射距平 | [shortwave_anomaly_map.py](01_Data/JRA3Q/shortwave_anomaly_map.py) |
| NOAA CORe | 500 hPa 位势高度 | [core_z500.py](01_Data/CORe/core_z500.py) |
| ERA5 | 总云量 | [cloud_cover_map.py](01_Data/ERA5/cloud_cover_map.py) |
| NOAA PSL | PDO 月值与夏季平均 | [pdo_jjas_lm_1994_2026.csv](01_Data/processed/pdo_jjas_lm_1994_2026.csv) |
| GLORYS12V1 + JRA-3Q | 逐日混合层热收支 | [daily_budget.py](01_Data/Heat_budget/daily_budget.py) |
| GLORYS12V1 | 水平平流分解 | [hadv_attribution.py](01_Data/Heat_budget/hadv_attribution.py) |

## 02　公式计算 · 论文 2.2、2.3 和补充材料

| 公式 | 计算内容 | 代码 |
|---|---|---|
| (1) | 6–9 月海洋热浪累积活动量 | [eq01_mhw_activity.py](02_Equations/eq01_mhw_activity.py) |
| (2) | 按降温 1 °C 等效密度差确定混合层深度 | [eq02_density_mld.py](02_Equations/eq02_density_mld.py) |
| (3) | 混合层热收支和残差 | [eq03_heat_budget.py](02_Equations/eq03_heat_budget.py) |
| (4) | 混合层平均温度的时间变化率 | [eq04_temperature_tendency.py](02_Equations/eq04_temperature_tendency.py) |
| (5) | 穿透混合层底部的短波辐射 | [eq05_shortwave.py](02_Equations/eq05_shortwave.py) |
| (6) | 热通量换算为混合层升温率 | [eq06_surface_flux.py](02_Equations/eq06_surface_flux.py) |
| (7) | 混合层水平平流 | [eq07_horizontal_advection.py](02_Equations/eq07_horizontal_advection.py) |
| (8) | 平流距平的背景项、动力项、热力项和非线性交互项 | [eq08_advection_anomaly.py](02_Equations/eq08_advection_anomaly.py) |
| (S1) | 动力项分解为纬向和经向分量 | [eqS1_directional_advection.py](02_Equations/eqS1_directional_advection.py) |

## 03　正文图

每张图的 `calc.py` 从中间产物计算或核对关键量，`plot.py` 直接读已处理的数据。可以单独出图。图 1d 汇总五个残差分项，图 3c 累加已保存的逐日残差。

| 图 | 内容 | 计算 | 绘图 | 成品 |
|---|---|---|---|---|
| 1 | §3.1 · 海洋热浪强度、夏季活动量、海温与热收支 | [calc.py](03_Figures/Fig01/calc.py) | [plot.py](03_Figures/Fig01/plot.py) | [PNG](03_Figures/Fig01/Fig01.png) |
| 2 | §3.2 · 短波辐射、500 hPa 位势高度和总云量 | [calc.py](03_Figures/Fig02/calc.py) | [plot.py](03_Figures/Fig02/plot.py) | [PNG](03_Figures/Fig02/Fig02.png) |
| 3 | §3.3 · 春季热预调节与区域热收支对比 | [calc.py](03_Figures/Fig03/calc.py) | [plot.py](03_Figures/Fig03/plot.py) | [PNG](03_Figures/Fig03/Fig03.png) |
| 4 | §3.4 · 事件前的平流距平分解，公式 8 | [calc.py](03_Figures/Fig04/calc.py) | [plot.py](03_Figures/Fig04/plot.py) | [PNG](03_Figures/Fig04/Fig04.png) |
| 5 | §3.4 · 事件前和事件期的平均海流 | [calc.py](03_Figures/Fig05/calc.py) | [plot.py](03_Figures/Fig05/plot.py) | [PNG](03_Figures/Fig05/Fig05.png) |
| 6 | 夏季 PDO 指数与表层海流 | [calc.py](03_Figures/Fig06/calc.py) | [plot.py](03_Figures/Fig06/plot.py) | [PNG](03_Figures/Fig06/Fig06.png) |

## 04　补充图

| 图 | 内容 | 计算 | 绘图 | 成品 |
|---|---|---|---|---|
| S1 | 混合层短波增温率 | [calc.py](04_Supplement/FigS01/calc.py) | [plot.py](04_Supplement/FigS01/plot.py) | [PNG](04_Supplement/FigS01/FigS01.png) |
| S2 | 正位势高度距平覆盖率 | [calc.py](04_Supplement/FigS02/calc.py) | [plot.py](04_Supplement/FigS02/plot.py) | [PNG](04_Supplement/FigS02/FigS02.png) |
| S3 | 总云量距平 | [calc.py](04_Supplement/FigS03/calc.py) | [plot.py](04_Supplement/FigS03/plot.py) | [PNG](04_Supplement/FigS03/FigS03.png) |
| S4 | 事件前动力项的纬向和经向贡献 | [calc.py](04_Supplement/FigS04/calc.py) | [plot.py](04_Supplement/FigS04/plot.py) | [PNG](04_Supplement/FigS04/FigS04.png) |
| S5 | 事件期的平流距平分解，公式 8 | [calc.py](04_Supplement/FigS05/calc.py) | [plot.py](04_Supplement/FigS05/plot.py) | [PNG](04_Supplement/FigS05/FigS05.png) |
| S6 | 事件期动力项的纬向和经向贡献 | [calc.py](04_Supplement/FigS06/calc.py) | [plot.py](04_Supplement/FigS06/plot.py) | [PNG](04_Supplement/FigS06/FigS06.png) |
| S7 | 1–8 月逐月海流 | [calc.py](04_Supplement/FigS07/calc.py) | [plot.py](04_Supplement/FigS07/plot.py) | [PNG](04_Supplement/FigS07/FigS07.png) |

## 共享代码与复现

[热浪识别](common/mhw.py)　[区域及日期](common/config.py)　[绘图样式](common/paper_style.py)　[平流柱状图](common/plot_attribution.py)　[方向分解柱状图](common/plot_directions.py)　[共享计算](common/figure_values.py)

在项目根目录运行下面三条命令，即可核对图 4 的数值并重新出图。新图写入 `output/`，各图目录下保留论文成品。

```sh
python -m pip install -r requirements.txt
python 03_Figures/Fig04/calc.py
python 03_Figures/Fig04/plot.py
```

全部 13 张图需要 Arial 字体与 Natural Earth 1:10m 陆地和海岸线文件。把下面两个路径换成本机的 .shp 路径，同目录保留 .shx 和 .dbf。程序会逐张比对成品 PNG。

```sh
python run_figures.py --land maps/ne_10m_land.shp --coast maps/ne_10m_coastline.shp
```

本版从中间产物验证出图。原始数据处理流程只做代码和依赖检查。具体随附的表格见[数据说明](01_Data/README.md)。代码采用 [MIT 许可](LICENSE)。
