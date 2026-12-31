# Model Card & Business Insights – Smart City AQI 24h Forecast

**Project:** Smart City AQI Forecasting & GRAP Command Centre  
**Date:** 2026-12-31  
**Data window:** 2023-01 → 2025-11 (daily aggregates)  
**Stations:** site_301 (Anand Vihar), site_1420 (Ashok Vihar), site_1560 (Bawana), site_5024 (Alipur), site_103 (CRRI Mathura Road)

---

## 1. Intended use

- Forecast next-day mean PM2.5 at CPCB stations.
- Convert to National AQI and flag **Very Poor (AQI ≥ 301)** and **Severe (AQI ≥ 401)** days **one day early**.
- Surface GRAP stage recommendations so Smart City / CAQM operations can prepare Stage II–IV measures before the episode peaks.

**Out of scope:** Legal invocation of GRAP, real-time 15-min control, satellite-only nowcasting.

---

## 2. Data

| Item | Detail |
|------|--------|
| Source | XKDR India Air Quality API (CPCB CAAQMS cleaned hourly → daily mean) |
| Pollutants | PM2.5 (target), RH, WS, AT (features where available) |
| Granularity | Daily station means |
| Rows in feature matrix | 4,992 station-days after lag construction |
| Train / test | Time split; cutoff 2025-08-02 → ~4.5k train / 450 test |

Missing meteo values are median-imputed at train time; stations without RH/WS still contribute PM2.5 persistence features.

---

## 3. Model performance (hold-out)

| Model | MAE (µg/m³) | RMSE | R² | Very Poor recall | Severe recall |
|-------|-------------|------|-----|------------------|---------------|
| LightGBM | 16.1 | 27.2 | 0.802 | **0.839** | 0.174 |
| XGBoost | 17.1 | 28.2 | 0.787 | 0.720 | 0.130 |
| Ensemble (0.55 LGB + 0.45 XGB) | 16.4 | 27.4 | 0.799 | 0.763 | 0.130 |

- **Very Poor true rate** in test ≈ 21%; **Severe** ≈ 5%.
- LightGBM is preferred when the operational priority is catching Very Poor days early.
- Severe-day recall is lower because such days are rare and often driven by sharp, hard-to-predict emission / meteorology shocks; the system still raises Stage II alerts on the climb into Severe.

---

## 4. Explainability (SHAP – LightGBM)

Top global drivers by mean |SHAP|:

1. **pm25** (current day) – strong persistence  
2. **pm25_roll_mean_3 / 7 / 14** – short-term level  
3. **WS (wind speed)** – dispersion; low wind raises predicted PM2.5  
4. **month / is_winter / is_diwali_window** – seasonal and festival regimes  
5. **pm25_lag_14, pm25_delta_1** – longer memory and day-to-day change  

Interpretation for operators: if SHAP attributes a high forecast mainly to low wind + already elevated PM2.5 + winter flag, expect a multi-day episode and consider earlier Stage II measures.

---

## 5. Operational recommendations

1. **Alert threshold:** Treat predicted AQI ≥ 301 as a **Stage II preparatory** signal; ≥ 401 as **Stage III watch**.
2. **Station priority:** Anand Vihar and traffic/corridor stations often lead city-wide peaks – use them as early indicators.
3. **Combine with meteorology:** Pair this statistical forecast with IMD/IITM wind and boundary-layer guidance before formal GRAP escalation.
4. **Retrain cadence:** Monthly or after each major winter season; keep the strict time-based validation protocol.
5. **Warehouse:** Promote DuckDB schema to PostgreSQL for multi-agency access and audit logging of recommended vs invoked stages.

---

## 6. Limitations

- Daily (not hourly) horizon; intra-day peaks may be missed.
- Demo API row limits constrained full-city multi-year hourly training; production should use unrestricted bulk Parquet / own CPCB feed.
- Severe-day sample size is small → higher variance on Stage III/IV recall.
- No explicit emission inventory or fire (stubble) satellite features in this version.

---

## 7. Reproducibility

```bash
PYTHONPATH=. python -m src.pipeline   # rebuild warehouse, features, models, SHAP
streamlit run dashboard/app.py
```

Artefacts: `models/lgbm_pm25.joblib`, `models/xgb_pm25.joblib`, `models/metrics.json`, `models/shap_global_importance.csv`, `models/test_predictions.parquet`.
