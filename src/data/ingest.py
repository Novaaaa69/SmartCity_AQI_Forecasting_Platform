"""Ingest CPCB-derived station data into the AQI warehouse (DuckDB)."""
from __future__ import annotations

import glob
from pathlib import Path

import duckdb
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config():
    with open(ROOT / "config" / "settings.yaml") as f:
        return yaml.safe_load(f)


def _read_pm25_files(raw_dir: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(raw_dir.glob("pm25_site_*.csv")):
        df = pd.read_csv(path)
        if df.empty:
            continue
        df["measure_date"] = pd.to_datetime(df["period_start"]).dt.date
        df = df.rename(
            columns={
                "mean": "mean_value",
                "min": "min_value",
                "max": "max_value",
                "n": "n_obs",
            }
        )
        frames.append(
            df[
                [
                    "station_id",
                    "parameter_name",
                    "unit",
                    "measure_date",
                    "mean_value",
                    "min_value",
                    "max_value",
                    "n_obs",
                ]
            ]
        )
    if not frames:
        raise FileNotFoundError("No pm25_site_*.csv files found in raw data")
    return pd.concat(frames, ignore_index=True)


def _read_meteo(raw_dir: Path, param: str) -> pd.DataFrame:
    frames = []
    for path in sorted(raw_dir.glob(f"{param}_site_*.csv")):
        df = pd.read_csv(path)
        if df.empty:
            continue
        df["measure_date"] = pd.to_datetime(df["period_start"]).dt.date
        df = df.rename(columns={"mean": "mean_value"})
        frames.append(df[["station_id", "measure_date", "mean_value"]].assign(parameter_name=param))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def build_warehouse(force: bool = False) -> Path:
    cfg = load_config()
    raw_dir = ROOT / cfg["data"]["raw_dir"]
    warehouse = ROOT / cfg["data"]["warehouse_path"]
    warehouse.parent.mkdir(parents=True, exist_ok=True)

    if warehouse.exists() and not force:
        print(f"Warehouse already exists: {warehouse}")
        return warehouse

    stations = pd.read_csv(raw_dir / "delhi_stations.csv")
    stations = stations[
        [
            "station_id",
            "station_name",
            "state_name",
            "city_name",
            "source",
            "latitude",
            "longitude",
            "first_seen",
            "last_seen",
        ]
    ].copy()
    stations["is_active"] = True

    pm25 = _read_pm25_files(raw_dir)
    rh = _read_meteo(raw_dir, "RH")
    ws = _read_meteo(raw_dir, "WS")
    at = _read_meteo(raw_dir, "AT")
    meteo = pd.concat([rh, ws, at], ignore_index=True) if not rh.empty else pd.DataFrame()

    con = duckdb.connect(str(warehouse))
    con.execute("CREATE SCHEMA IF NOT EXISTS aqi")

    con.execute("DROP TABLE IF EXISTS aqi.dim_station")
    con.execute(
        """
        CREATE TABLE aqi.dim_station AS
        SELECT * FROM stations
        """
    )

    # Daily measurements (PM2.5 + meteo)
    all_meas = pm25.copy()
    if not meteo.empty:
        meteo = meteo.rename(columns={"mean_value": "mean_value"})
        meteo["unit"] = None
        meteo["min_value"] = None
        meteo["max_value"] = None
        meteo["n_obs"] = None
        all_meas = pd.concat(
            [
                all_meas,
                meteo[
                    [
                        "station_id",
                        "parameter_name",
                        "unit",
                        "measure_date",
                        "mean_value",
                        "min_value",
                        "max_value",
                        "n_obs",
                    ]
                ],
            ],
            ignore_index=True,
        )

    con.execute("DROP TABLE IF EXISTS aqi.fact_daily_measurement")
    con.execute(
        """
        CREATE TABLE aqi.fact_daily_measurement AS
        SELECT
            row_number() OVER () AS measurement_id,
            station_id,
            CAST(measure_date AS DATE) AS measure_date,
            parameter_name,
            unit,
            mean_value,
            min_value,
            max_value,
            n_obs
        FROM all_meas
        """
    )

    # AQI from PM2.5
    from src.features.aqi_utils import pm25_to_aqi

    pm25_only = pm25[pm25["parameter_name"] == "PM2.5"].copy()
    pm25_only["aqi_value"] = pm25_only["mean_value"].apply(lambda x: pm25_to_aqi(x)[0])
    pm25_only["aqi_category"] = pm25_only["mean_value"].apply(lambda x: pm25_to_aqi(x)[1])
    pm25_only["is_very_poor"] = pm25_only["aqi_value"] >= 301
    pm25_only["is_severe"] = pm25_only["aqi_value"] >= 401

    aqi_df = pm25_only[
        [
            "station_id",
            "measure_date",
            "mean_value",
            "aqi_value",
            "aqi_category",
            "is_very_poor",
            "is_severe",
        ]
    ].rename(columns={"mean_value": "pm25_mean"})

    con.execute("DROP TABLE IF EXISTS aqi.fact_daily_aqi")
    con.execute(
        """
        CREATE TABLE aqi.fact_daily_aqi AS
        SELECT
            station_id,
            CAST(measure_date AS DATE) AS measure_date,
            pm25_mean,
            aqi_value,
            aqi_category,
            is_very_poor,
            is_severe
        FROM aqi_df
        """
    )

    # Empty forecast / shap tables for later
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS aqi.fact_forecast (
            forecast_id INTEGER,
            station_id VARCHAR,
            forecast_for DATE,
            generated_at TIMESTAMP,
            model_name VARCHAR,
            pm25_pred DOUBLE,
            aqi_pred INTEGER,
            aqi_category_pred VARCHAR,
            is_very_poor_pred BOOLEAN,
            is_severe_pred BOOLEAN,
            grap_stage_pred INTEGER,
            confidence_low DOUBLE,
            confidence_high DOUBLE
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS aqi.fact_shap (
            forecast_id INTEGER,
            feature_name VARCHAR,
            shap_value DOUBLE,
            feature_value DOUBLE
        )
        """
    )

    n_stations = con.execute("SELECT COUNT(*) FROM aqi.dim_station").fetchone()[0]
    n_meas = con.execute("SELECT COUNT(*) FROM aqi.fact_daily_measurement").fetchone()[0]
    n_aqi = con.execute("SELECT COUNT(*) FROM aqi.fact_daily_aqi").fetchone()[0]
    con.close()

    print(f"Warehouse built → {warehouse}")
    print(f"  Stations : {n_stations}")
    print(f"  Daily meas: {n_meas}")
    print(f"  Daily AQI : {n_aqi}")
    return warehouse


if __name__ == "__main__":
    build_warehouse(force=True)