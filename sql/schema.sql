-- PostgreSQL-compatible AQI warehouse schema
-- Can be applied to PostgreSQL 14+ or executed via DuckDB with minor type adjustments

CREATE SCHEMA IF NOT EXISTS aqi;

-- Station dimension
CREATE TABLE IF NOT EXISTS aqi.dim_station (
    station_id      VARCHAR(32) PRIMARY KEY,
    station_name    VARCHAR(256) NOT NULL,
    state_name      VARCHAR(64),
    city_name       VARCHAR(64),
    source          VARCHAR(32),
    latitude        DOUBLE PRECISION,
    longitude       DOUBLE PRECISION,
    first_seen      TIMESTAMP,
    last_seen       TIMESTAMP,
    is_active       BOOLEAN DEFAULT TRUE
);

-- Daily measurements fact (aggregated)
CREATE TABLE IF NOT EXISTS aqi.fact_daily_measurement (
    measurement_id  BIGSERIAL PRIMARY KEY,
    station_id      VARCHAR(32) REFERENCES aqi.dim_station(station_id),
    measure_date    DATE NOT NULL,
    parameter_name  VARCHAR(32) NOT NULL,
    unit            VARCHAR(16),
    mean_value      DOUBLE PRECISION,
    min_value       DOUBLE PRECISION,
    max_value       DOUBLE PRECISION,
    n_obs           INTEGER,
    UNIQUE (station_id, measure_date, parameter_name)
);

CREATE INDEX IF NOT EXISTS idx_fact_daily_station_date
    ON aqi.fact_daily_measurement (station_id, measure_date);

-- Daily AQI & category
CREATE TABLE IF NOT EXISTS aqi.fact_daily_aqi (
    station_id      VARCHAR(32) REFERENCES aqi.dim_station(station_id),
    measure_date    DATE NOT NULL,
    pm25_mean       DOUBLE PRECISION,
    aqi_value       INTEGER,
    aqi_category    VARCHAR(32),
    is_very_poor    BOOLEAN,
    is_severe       BOOLEAN,
    PRIMARY KEY (station_id, measure_date)
);

-- Model forecasts (24h ahead)
CREATE TABLE IF NOT EXISTS aqi.fact_forecast (
    forecast_id     BIGSERIAL PRIMARY KEY,
    station_id      VARCHAR(32) REFERENCES aqi.dim_station(station_id),
    forecast_for    DATE NOT NULL,          -- the day being predicted
    generated_at    TIMESTAMP NOT NULL,
    model_name      VARCHAR(32) NOT NULL,   -- lightgbm | xgboost | ensemble
    pm25_pred       DOUBLE PRECISION,
    aqi_pred        INTEGER,
    aqi_category_pred VARCHAR(32),
    is_very_poor_pred BOOLEAN,
    is_severe_pred  BOOLEAN,
    grap_stage_pred INTEGER,
    confidence_low  DOUBLE PRECISION,
    confidence_high DOUBLE PRECISION,
    UNIQUE (station_id, forecast_for, model_name)
);

-- SHAP feature contributions (top drivers)
CREATE TABLE IF NOT EXISTS aqi.fact_shap (
    forecast_id     BIGINT REFERENCES aqi.fact_forecast(forecast_id),
    feature_name    VARCHAR(64),
    shap_value      DOUBLE PRECISION,
    feature_value   DOUBLE PRECISION,
    PRIMARY KEY (forecast_id, feature_name)
);

-- GRAP action log (recommended / invoked)
CREATE TABLE IF NOT EXISTS aqi.grap_action_log (
    log_id          BIGSERIAL PRIMARY KEY,
    station_id      VARCHAR(32),
    action_date     DATE,
    recommended_stage INTEGER,
    recommended_at  TIMESTAMP,
    actions_json    TEXT,
    status          VARCHAR(32) DEFAULT 'recommended'  -- recommended | invoked | revoked
);

-- Helpful views
CREATE OR REPLACE VIEW aqi.v_latest_forecast AS
SELECT f.*, s.station_name, s.latitude, s.longitude
FROM aqi.fact_forecast f
JOIN aqi.dim_station s ON s.station_id = f.station_id
WHERE f.forecast_for >= CURRENT_DATE - INTERVAL '7 days'
ORDER BY f.forecast_for DESC, f.station_id;

CREATE OR REPLACE VIEW aqi.v_alert_very_poor_severe AS
SELECT *
FROM aqi.fact_forecast
WHERE is_very_poor_pred OR is_severe_pred
ORDER BY forecast_for DESC;