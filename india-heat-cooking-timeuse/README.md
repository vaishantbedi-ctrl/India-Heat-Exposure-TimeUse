# Extreme Heat, Clean Cooking Energy, and Gendered Time Allocation in India

**Empirical & Spatial Evidence from MoSPI Time Use Survey 2024 and SHRUG District Climate Data**  
**Author:** Vaishant Bedi (MA Economics, Azim Premji University, Bengaluru)  
**Stack:** Python (constant-memory SPSS `.sav` streaming, exact FWL multi-way FE WLS, pure-Python ESRI Shapefile spatial joins & choropleth maps) · R (300-DPI graphics) · QGIS-ready Shapefile export

---

## Executive Summary & Key Findings

Streaming all **10,211,477 24-hour activity episodes** from India's **Time Use Survey (TUS) 2024** (`139,489` households, `450,457` individuals, **100.00% exact 1,440-minute major-activity diary verification**, yielding **354,246 working-age adults age 15–64**) and spatially joining **629 Census 2011 districts** from Development Data Lab's **SHRUG v2.1** climate and shapefile layers, this study investigates two core climate-and-energy labor questions:

1. **A Compounded Heat–Energy "Double Burden" Across India's Districts:** Across India, **95.6%** of urban adults use clean cooking fuel (LPG, natural gas, biogas, or electricity) versus only **55.8%** of rural adults. Crucially, **high-heat districts ($\ge 42^\circ\text{C}$ peak summer temperature)** have **15.9 percentage points lower** clean cooking adoption (**63.5%**) than cooler districts (**79.4%**), concentrating biomass cooking heat and smoke exposure inside India's hottest states (Rajasthan, Madhya Pradesh, Uttar Pradesh, Bihar, Jharkhand, Odisha, Chhattisgarh).
2. **Pillar 1 — Seasonal Heat Exposure (District FE + Sub-Round FE DiD, 629 District Clusters):** Comparing peak summer (`Sub_Round == 2`, Apr–Jun 2024) against non-summer quarters across hotter vs. cooler districts, **agricultural workers** ($N = 54,283$, 604 districts) reduce outdoor paid work by **-10.8 minutes/day per +1 SD higher district peak temperature** ($SE = 6.1$, $p = 0.077$; **-13.5 min/day** in binary $\ge 42^\circ\text{C}$ DiD), while aggregate all-adult outdoor time dips modestly (**-4.1 min/day**, $p = 0.105$) and sleep/rest rises slightly (**+4.1 min/day**). Quarterly aggregation attenuates acute heatwave-day spikes, underscoring the value of high-frequency daily weather linkages.
3. **Pillar 2 — Clean Cooking Fuel Saves Women ~21 Minutes/Day (~127 Hours/Year) of Unpaid Work:** Within the same district, season, and day of week—controlling for log household MPCE, mechanical clothes washing, household size, age, education, marital status, and social group ($N = 148,723$ women across 629 districts)—women in clean-cooking households spend **-8.03 min/day less on firewood & water collection** ($SE = 0.56, p < 0.001$), **-22.67 min/day less on own-use production goods** ($SE = 1.28, p < 0.001$), and **-20.96 min/day less on total unpaid domestic + own-use work** ($SE = 2.01, p < 0.001$; **-20.93 min/day** in rural India).
4. **Where Does the Clean-Cooking Time Dividend Go?** Saved time flows almost **one-for-one into Leisure & Personal Time (+20.27 min/day, $SE = 1.41, p < 0.001$; +18.10 min/day in rural India)** rather than paid market work (**-17.36 min/day**)—reflecting India's well-documented household income-selection pattern in female labor force participation rather than a direct labor-supply expansion from fuel switching alone.

---

## Visual & Spatial Highlights

### 1. India 641-District Choropleth Maps: Peak Heat vs. Clean Cooking Energy
![India District Heat and Clean Cooking Maps](output/figures/fig1_india_heat_and_clean_cooking_maps.png)

### 2. Pillar 1: Seasonal Heat DiD Effects (District FE + Sub-Round FE, 95% CI)
![Seasonal Heat DiD](output/figures/fig2_seasonal_heat_did_effects.png)

### 3. Pillar 2: Clean Cooking Energy Transition & Women's Time Use (Within-District FE, 95% CI)
![Clean Cooking Time Dividend](output/figures/fig3_clean_cooking_time_dividend.png)

---

## QGIS Spatial Layer (`output/maps/`)

This pipeline automatically exports an enriched, Census 2011-keyed ESRI Shapefile ready for drag-and-drop analysis in **QGIS**:
- `output/maps/india_districts_tus2024_climate.shp` (`.dbf`, `.shx`, `.prj`, `.cpg`) + `india_districts_tus2024_climate.csv`
- Joined attributes across **641 districts**: `max_temp` (°C), `high_heat`, `avg_rain` (mm), `n_adults`, `clean_pct` (%), `fem_unpaid` (min/day), `fem_cook` (min/day), and `sum_shift` (summer outdoor paid work shift).

---

## Repository Architecture

```text
.
├── code/
│   ├── 00_master.py                           # Push-button master script (relative paths only)
│   ├── 01_build_district_climate_crosswalk.py # SHRUG Census 2011 climate panel & TUS crosswalk
│   ├── 02_stream_clean_tus2024.py             # Constant-memory streaming of 10.21M .sav episodes
│   ├── 03_tables_and_regressions.py           # Exact FWL 629-District FE WLS + clustered SEs
│   ├── 04_spatial_maps_and_figures.py         # Dual India choropleth maps + QGIS shapefile export
│   └── 04_figures.R                           # 300-DPI econometric coefficient plots (base R)
├── data/
│   ├── raw/                                   # MoSPI TUS 2024 & SHRUG v2.1 (excluded from git)
│   └── clean/                                 # Cleaned 354,246-adult panel (excluded from git)
├── output/
│   ├── tables/                                # Tables 1–4 (summary, heat DiD, clean cooking, district panel)
│   ├── figures/                               # 300-DPI India district maps & coefficient plots
│   └── maps/                                  # QGIS-ready joined India district shapefile
└── paper/
    └── research_brief.pdf                     # 3-page empirical climate-economics research brief
```

---

## How to Reproduce (Push-Button)

1. Place **MoSPI TUS 2024** (`tus106HH.sav`, `tus106PER.sav`) and **SHRUG v2.1** (`shrug-pc11dist-poly-shp/`, `shrug-pc11state-poly-shp/`, `shrug-td11-csv/`, `shrug-vd11-csv/`) inside `data/raw/`.
2. Run from the repository root:
   ```bash
   python code/00_master.py
   ```
   All 10.21M episodes stream in constant memory (~200 MB RAM), regenerating every table, map, QGIS shapefile, and chart automatically.
