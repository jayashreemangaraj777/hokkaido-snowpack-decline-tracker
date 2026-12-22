# Cryosphere & Mountain Snowpack Decline Tracker (Ishikari River Basin, Hokkaido)

An end-to-end environmental machine learning project analyzing **21 years (2005–2025)** of daily historical climate data for Hokkaido's Ishikari River Basin to quantify how temperature and precipitation drive monthly snowfall—and to simulate the impact of future warming scenarios (`+1°C` to `+3°C`).

## Research Question
How sensitive is monthly snowfall in Hokkaido's Ishikari River Basin to warming temperatures during mid-winter versus spring, and which climate variables best explain seasonal snowpack variability?

## Study Site & Dataset
* **Location:** Ishikari River Basin, Hokkaido, Japan (`43.5°N, 142.3°E`)
* **Data Source:** ERA5-Land historical climate reanalysis via the Open-Meteo Archive API
* **Timeframe:** January 1, 2005 – December 31, 2025 (`7,670` daily records)
* **Variables:** Daily mean temperature (`temperature_2m_mean`), snowfall (`snowfall_sum`), and total precipitation (`precipitation_sum`)

## Methodology
1. **Exploratory Data Analysis (EDA):** Aggregated daily winter–spring records (Jan–Apr) to evaluate long-term seasonal trends, yielding a **-0.54** correlation between average temperature and total snowfall.
2. **Feature Engineering:** Grouped cold-season records (Nov–Apr; `126` monthly rows) to predict monthly snowfall (`Total_Snow_cm`) from temperature (`Avg_Temp_C`), total moisture (`Total_Precip_mm`), and seasonality (`Month`).
3. **Model Evaluation:** Trained and compared three regressors on an 80/20 train/test split (`random_state=42`): a baseline Linear Regression (temperature only), a Random Forest Regressor, and a Gradient Boosting Regressor.
4. **Climate Warming Simulation:** Evaluated predicted monthly snowfall across baseline (`+0°C`) and warming scenarios (`+1°C`, `+2°C`, `+3°C`) while holding average precipitation constant for January, March, and April.

## Key Results

### Model Comparison
| Model | Features Used | MAE (cm) | R² Score |
| :--- | :--- | :---: | :---: |
| **Linear Regression (Baseline)** | Temperature only | 11.07 | 0.23 |
| **Random Forest Regressor** | Temp + Precip + Month | 5.34 | 0.80 |
| **Gradient Boosting Regressor** | Temp + Precip + Month | 5.30 | 0.79 |

Incorporating precipitation alongside temperature more than halved prediction error (`11.07 cm` → `~5.3 cm`) and increased explained variance from **0.23** to **~0.80**.

### Feature Importance (Random Forest)
* **`Avg_Temp_C`:** `59.1%` (acts as the phase switch between snow and rain)
* **`Total_Precip_mm`:** `38.6%` (determines total moisture available)
* **`Month`:** `2.3%` (minimal effect once temperature and moisture are accounted for)

### Warming Simulation: The "Spring Snow-to-Rain Cliff"
| Month | Typical Temp | Typical Precip | Baseline (+0°C) | +3°C Warming | Snowfall Change |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **January** | -9.4°C | 68.9 mm | 49.8 cm | 48.1 cm | **-3.4%** |
| **March** | -3.6°C | 83.7 mm | 43.5 cm | 41.9 cm | **-3.7%** |
| **April** | +2.6°C | 90.6 mm | 19.3 cm | 10.7 cm | **-44.6%** |

Mid-winter stays cold enough that even `+3°C` of warming keeps precipitation primarily as snow. By contrast, April sits near the freezing threshold, causing warming to sharply flip precipitation from snow to rain.

## Visualizations
* ## Visualizations
### Warming Scenario Curves
![Simulated Impact of Warming on Monthly Snowfall](warming_impact.png)

* **Interactive Study-Site Map:** Included inside the Jupyter/Colab notebook using **Folium** with Esri World Imagery tiles centered on `43.5°N, 142.3°E`.
## Limitations & Future Work
* Tree-based models trained on `126` monthly records exhibit minor step-like non-monotonic fluctuations during extrapolation (e.g., March predictions shifting slightly between `+1°C` and `+3°C`).
* Future iterations can expand the analysis to multiple basins/coordinates, incorporate daily temporal models (such as LSTM), and integrate satellite snow-depth or albedo datasets (e.g., MODIS).

## Tech Stack
`Python` • `Pandas` • `Scikit-Learn` • `Matplotlib` • `Folium` • `Open-Meteo ERA5 API` • `Google Colab`

## How to Run
1. Open the notebook (`.ipynb`) in Google Colab or Jupyter.
2. Run all cells sequentially—no API keys are required for the Open-Meteo archive or Esri satellite basemap.
   
### v2 Validation: Chronological Holdout & Multi-Basin Comparison
To rigorously test forward generalization without random time-leakage, a physical indicator (**`Freezing_Days`** — days per month with mean temperature `≤ 0°C`) was added, and models were trained strictly on **2005–2020** and evaluated on unseen future years **2021–2025**.

| Model | Validation Strategy | MAE (cm) | R² Score |
| :--- | :--- | :---: | :---: |
| **Random Forest (v2)** | Chronological (`2005–2020 → 2021–2025`) | 6.55 | 0.83 |
| **Gradient Boosting (v2)** | Chronological (`2005–2020 → 2021–2025`) | 6.28 | 0.84 |

Comparing the interior **Ishikari Basin** against coastal/urban **Sapporo** (`43.06°N, 141.35°E`) provides a real-world spatial analog to the `+3°C` warming simulation:

| Site | MAE (cm) | R² Score | Avg Apr Temp (°C) | Avg Apr Snow (cm) |
| :--- | :---: | :---: | :---: | :---: |
| **Ishikari Basin (Interior)** | 6.28 | 0.84 | 2.6 | 19.9 |
| **Sapporo (Coastal/Urban)** | 9.45 | 0.71 | 5.5 | 10.9 |

The **+2.9°C** natural warming shift from Ishikari to Sapporo corresponds to a **~45% lower April snowfall**, closely mirroring the simulated `+3°C` cliff (`19.3 cm → 10.7 cm`). Lower predictability in Sapporo (`R² = 0.71`) likely reflects stronger coastal/maritime moisture variability and urban heat-island effects.   
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jayashreemangaraj777/hokkaido-snowpack-decline-tracker/blob/main/hokkaido_snowpack_tracker.ipynb)
https://hokkaido-snowpack-decline-tracker.streamlit.app/
## Limitations & Methodological Notes
* **Reanalysis vs. gauge observations:** Open-Meteo's ERA5 `snowfall_sum` is derived from reanalysis model parameterizations rather than direct ground-station snow-depth or Snow Water Equivalent (SWE) gauges.
* **Tree-model extrapolation bounds:** Gradient Boosting cannot extrapolate beyond the temperature range seen during the 2005–2020 training period; extreme warming scenarios (`+3°C` to `+4°C`) may flatten at the edge of observed leaves.
* **Confounded spatial comparison:** Comparing interior Ishikari Basin with coastal/urban Sapporo captures temperature differences alongside maritime moisture effects and urban heat-island influences—so it is an illustrative microclimate contrast rather than a controlled temperature-only experiment.
* **Sample size:** The 2021–2025 cold-season holdout contains 30 monthly observations per site; results should be read alongside the naive seasonal mean baseline shown in the interactive app.
