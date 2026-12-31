"""Feature engineering for 24h-ahead PM2.5 forecasting."""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config():
    with open(ROOT / "config" / "settings.yaml") as f:
        return yaml.safe_load(f)


def load_daily_panel(warehouse: Path) -> pd.DataFrame:
    con = duckdb.connect(str(warehouse), read_only=True)
    pm = con.execute(
        """
        SELECT station_id, measure_date, mean_value AS pm25
        FROM aqi.fact_daily_measurement
        WHERE parameter_name = 'PM2.5'
        ORDER BY station_id, measure_date
        """
    ).fetchdf()
    meteo = con.execute(
        """
        SELECT station_id, measure_date, parameter_name, mean_value
        FROM aqi.fact_daily_measurement
        WHERE parameter_name IN ('RH', 'WS', 'AT')
        """
    ).fetchdf()
    con.close()

    pm["measure_date"] = pd.to_datetime(pm["measure_date"])
    if not meteo.empty:
        meteo["measure_date"] = pd.to_datetime(meteo["measure_date"])
        pivot = meteo.pivot_table(
            index=["station_id", "measure_date"],
            columns="parameter_name",
            values="mean_value",
        ).reset_index()
        pm = pm.merge(pivot, on=["station_id", "measure_date"], how="left")
    else:
        pm["RH"] = np.nan
        pm["WS"] = np.nan
        pm["AT"] = np.nan
    return pm.sort_values(["station_id", "measure_date"]).reset_index(drop=True)


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["dow"] = d["measure_date"].dt.dayofweek
    d["month"] = d["measure_date"].dt.month
    d["day"] = d["measure_date"].dt.day
    d["is_weekend"] = (d["dow"] >= 5).astype(int)
    # Winter peak season (Oct–Feb) important for Delhi smog
    d["is_winter"] = d["month"].isin([10, 11, 12, 1, 2]).astype(int)
    d["is_diwali_window"] = (
        ((d["month"] == 10) & (d["day"] >= 20)) | ((d["month"] == 11) & (d["day"] <= 15))
    ).astype(int)
    return d


def add_lag_rolling(df: pd.DataFrame) -> pd.DataFrame:
    """Per-station lags and rolling statistics of PM2.5 (and meteo)."""
    frames = []
    for sid, g in df.groupby("station_id", sort=False):
        g = g.sort_values("measure_date").copy()
        # Target: next day's PM2.5 (24h ahead of current day mean)
        g["pm25_next"] = g["pm25"].shift(-1)

        for lag in [1, 2, 3, 7, 14]:
            g[f"pm25_lag_{lag}"] = g["pm25"].shift(lag)
        for w in [3, 7, 14]:
            g[f"pm25_roll_mean_{w}"] = g["pm25"].rolling(w, min_periods=1).mean()
            g[f"pm25_roll_std_{w}"] = g["pm25"].rolling(w, min_periods=1).std()
            g[f"pm25_roll_max_{w}"] = g["pm25"].rolling(w, min_periods=1).max()

        # Trend: recent change
        g["pm25_delta_1"] = g["pm25"] - g["pm25_lag_1"]
        g["pm25_delta_7"] = g["pm25"] - g["pm25_lag_7"]

        for col in ["RH", "WS", "AT"]:
            if col in g.columns:
                g[f"{col}_lag_1"] = g[col].shift(1)
                g[f"{col}_roll_mean_3"] = g[col].rolling(3, min_periods=1).mean()

        frames.append(g)
    return pd.concat(frames, ignore_index=True)


def build_feature_matrix(force: bool = False) -> pd.DataFrame:
    cfg = load_config()
    warehouse = ROOT / cfg["data"]["warehouse_path"]
    out_path = ROOT / cfg["data"]["processed_dir"] / "feature_matrix.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    csv_fallback = out_path.with_suffix(".csv")
    if out_path.exists() and out_path.stat().st_size > 0 and not force:
        return pd.read_parquet(out_path)
    if csv_fallback.exists() and csv_fallback.stat().st_size > 0 and not force:
        return pd.read_csv(csv_fallback, parse_dates=["measure_date"])

    panel = load_daily_panel(warehouse)
    panel = add_calendar_features(panel)
    panel = add_lag_rolling(panel)

    # Drop rows without target or essential lags
    panel = panel.dropna(subset=["pm25_next", "pm25_lag_1", "pm25_lag_7"])
    panel = panel.replace([np.inf, -np.inf], np.nan)

    panel.to_csv(csv_fallback, index=False)
    try:
        panel.to_parquet(out_path, index=False)
    except Exception as e:
        print(f"Parquet write failed ({e}); CSV fallback ready")
    print(f"Feature matrix → {out_path}  shape={panel.shape}")
    return panel


FEATURE_COLS = [
    "pm25",
    "pm25_lag_1",
    "pm25_lag_2",
    "pm25_lag_3",
    "pm25_lag_7",
    "pm25_lag_14",
    "pm25_roll_mean_3",
    "pm25_roll_mean_7",
    "pm25_roll_mean_14",
    "pm25_roll_std_3",
    "pm25_roll_std_7",
    "pm25_roll_max_3",
    "pm25_roll_max_7",
    "pm25_delta_1",
    "pm25_delta_7",
    "RH",
    "WS",
    "AT",
    "RH_lag_1",
    "WS_lag_1",
    "AT_lag_1",
    "RH_roll_mean_3",
    "WS_roll_mean_3",
    "AT_roll_mean_3",
    "dow",
    "month",
    "day",
    "is_weekend",
    "is_winter",
    "is_diwali_window",
]


if __name__ == "__main__":
    build_feature_matrix(force=True)