# Smart City AQI Forecasting & GRAP Command Centre

Explainable machine-learning system that forecasts **next-day mean PM2.5** from real CPCB continuous monitoring stations in Delhi, converts forecasts to the Indian National AQI scale, and recommends **GRAP (Graded Response Action Plan)** actions **one day before** Very Poor / Severe episodes.

## Highlights

| Component | Detail |
|-----------|--------|
| **Data** | Real CPCB CAAQMS daily PM2.5 (+ RH, WS, AT where available) for 5 priority Delhi stations (2023–2025) via [XKDR India Air Quality Database](https://airquality.xkdr.org/) |
| **Warehouse** | DuckDB AQI warehouse (`data/warehouse/aqi_warehouse.duckdb`) with PostgreSQL-compatible schema (`sql/schema.sql`) |
| **Features** | 30 engineered features: PM2.5 lags (`1/2/3/7/14`), rolling stats (`mean/std/max` over `3/7/14` days), deltas, meteorology (`RH`, `WS`, `AT` + lags/rolling), and calendar/seasonal flags (`is_winter`, `is_diwali_window`) |
| **Models** | LightGBM + XGBoost + weighted Ensemble (`0.55` LightGBM + `0.45` XGBoost) for 24h-ahead regression |
| **Hold-out (450 station-days, cutoff `2025-08-02`)** | Ensemble MAE **16.20 µg/m³**, RMSE **27.81**, **R² 0.7933**; LightGBM Very Poor recall **0.817** |
| **Explainability** | TreeSHAP (`models/shap_global_importance.csv`) – dominant drivers: current `pm25`, 3/7/14-day rolling means, wind speed (`WS`), `month`, `is_winter`, and `is_diwali_window` |
| **Operations** | Interactive Streamlit Command Centre (`dashboard/app.py`): station forecasts, city-wide alert density, GRAP stage playbook, and SHAP feature importance |

## Monitored Delhi Stations

| Station ID | Location |
|------------|----------|
| `site_301` | Anand Vihar |
| `site_1420` | Ashok Vihar |
| `site_1560` | Bawana |
| `site_5024` | Alipur |
| `site_103` | CRRI Mathura Road |

## Quick Start

```bash
pip install -r requirements.txt

# Run full pipeline (warehouse -> features -> train -> SHAP)
PYTHONPATH=. python -m src.pipeline

# Launch Streamlit Command Centre
python -m streamlit run dashboard/app.py
```

On Windows PowerShell:

```powershell
$env:PYTHONPATH="."; python -m src.pipeline
python -m streamlit run dashboard/app.py
```

## Model Performance (Time-Based Hold-Out)

Evaluated on **450** station-days from `2025-08-02` onward (Very Poor true rate: `20.7%`, Severe true rate: `5.1%`):

| Model | MAE (µg/m³) | RMSE | R² | Very Poor Recall | Severe Recall |
|-------|-------------|------|----|------------------|---------------|
| **LightGBM** | 15.94 | 27.68 | 0.7952 | **0.817** | 0.130 |
| **XGBoost** | 16.80 | 28.44 | 0.7838 | 0.731 | 0.130 |
| **Ensemble (Champion)** | 16.20 | 27.81 | 0.7933 | 0.742 | 0.130 |

See [reports/MODEL_CARD_AND_INSIGHTS.md](reports/MODEL_CARD_AND_INSIGHTS.md) for the full model card, SHAP breakdown, and operational guidance.

## Top Global SHAP Drivers (LightGBM)

1. `pm25` (41.17) – current-day concentration persistence
2. `pm25_roll_mean_3` (5.95) & `pm25_roll_mean_7` (4.67) – short-term accumulation
3. `WS` (4.14) – wind speed dispersion
4. `month` (3.56) & `is_winter` (3.04) – seasonal regime
5. `is_diwali_window` (2.42) – episodic festival spike indicator

## AQI & GRAP Mapping (CPCB / CAQM)

| AQI | Category | GRAP Stage |
|-----|----------|------------|
| 0–200 | Good → Moderately Polluted | Stage 0 (routine) |
| 201–300 | Poor | Stage I |
| 301–400 | Very Poor | Stage II |
| 401–450 | Severe | Stage III |
| >450 | Severe+ | Stage IV |

Forecasted Stage ≥ II triggers early-warning cards and recommended CAQM actions in the dashboard.

## Project Layout

```
SmartCity_AQI_Forecasting_Platform/
├── config/
│   └── settings.yaml                 # AQI breakpoints, GRAP stages, model hyperparams
├── data/
│   ├── raw/                          # CPCB-derived station CSVs (PM2.5, RH, WS, AT)
│   ├── processed/                    # Engineered feature matrix (CSV & Parquet)
│   └── warehouse/
│       └── aqi_warehouse.duckdb      # Local DuckDB warehouse
├── sql/
│   └── schema.sql                    # PostgreSQL-compatible DDL
├── src/
│   ├── data/ingest.py                # Load raw CSVs -> DuckDB warehouse
│   ├── features/
│   │   ├── aqi_utils.py              # PM2.5 -> AQI & GRAP stage mapping
│   │   └── build_features.py         # Lags, rolling stats, calendar, meteo features
│   ├── models/train.py               # LightGBM, XGBoost & Ensemble training
│   ├── explain/shap_explain.py       # TreeSHAP global & local explanations
│   └── pipeline.py                   # End-to-end orchestration
├── models/                           # Saved models (.joblib), metrics.json, SHAP & test predictions
├── dashboard/
│   └── app.py                        # Streamlit Command Centre
├── reports/
│   └── MODEL_CARD_AND_INSIGHTS.md    # Model card & operational insights
└── requirements.txt
```

## Extending to PostgreSQL

Apply `sql/schema.sql` on PostgreSQL 14+, then replace the DuckDB connection in `src/data/ingest.py` with `psycopg2` or SQLAlchemy. Fact tables for forecasts and SHAP explanations are already defined.

## Data Credit

Station measurements compiled by XKDR Forum from CPCB CAAQMS and US Embassy monitors (CC BY 4.0). Cite CPCB and XKDR when publishing results.

## Disclaimer

This is a decision-support prototype. Operational GRAP invocation remains with CAQM and implementing agencies. Forecasts are statistical and should be combined with IMD/IITM meteorological guidance.
