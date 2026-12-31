"""Train LightGBM & XGBoost 24h-ahead PM2.5 models and persist artefacts."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.features.build_features import FEATURE_COLS, build_feature_matrix
from src.features.aqi_utils import pm25_to_aqi, aqi_to_grap_stage

ROOT = Path(__file__).resolve().parents[2]


def load_config():
    with open(ROOT / "config" / "settings.yaml") as f:
        return yaml.safe_load(f)


def time_split(df: pd.DataFrame, test_days: int = 90):
    """Last `test_days` of global calendar as hold-out (avoids leakage)."""
    max_date = df["measure_date"].max()
    cutoff = max_date - pd.Timedelta(days=test_days)
    train = df[df["measure_date"] <= cutoff].copy()
    test = df[df["measure_date"] > cutoff].copy()
    return train, test, cutoff


def prepare_xy(df: pd.DataFrame):
    cols = [c for c in FEATURE_COLS if c in df.columns]
    X = df[cols].copy()
    # Simple median impute for remaining NaNs (meteo sparse on some stations)
    X = X.fillna(X.median(numeric_only=True))
    y = df["pm25_next"].values
    return X, y, cols


def evaluate(y_true, y_pred, label: str = "") -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)
    # Classification of alert days
    aqi_true = [pm25_to_aqi(v)[0] for v in y_true]
    aqi_pred = [pm25_to_aqi(v)[0] for v in y_pred]
    very_poor_true = np.array([a >= 301 for a in aqi_true])
    very_poor_pred = np.array([a >= 301 for a in aqi_pred])
    severe_true = np.array([a >= 401 for a in aqi_true])
    severe_pred = np.array([a >= 401 for a in aqi_pred])

    def _recall(yt, yp):
        if yt.sum() == 0:
            return float("nan")
        return float((yt & yp).sum() / yt.sum())

    metrics = {
        "label": label,
        "n": int(len(y_true)),
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
        "very_poor_recall": round(_recall(very_poor_true, very_poor_pred), 3),
        "severe_recall": round(_recall(severe_true, severe_pred), 3),
        "very_poor_true_rate": round(float(very_poor_true.mean()), 3),
        "severe_true_rate": round(float(severe_true.mean()), 3),
    }
    return metrics


def train_models(force: bool = False):
    cfg = load_config()
    model_dir = ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = model_dir / "metrics.json"

    if (model_dir / "lgbm_pm25.joblib").exists() and not force:
        print("Models already trained. Use force=True to retrain.")
        with open(metrics_path) as f:
            return json.load(f)

    df = build_feature_matrix(force=False)
    train_df, test_df, cutoff = time_split(df, cfg["model"]["test_size_days"])
    print(f"Train rows={len(train_df)}  Test rows={len(test_df)}  cutoff={cutoff.date()}")

    X_train, y_train, feat_cols = prepare_xy(train_df)
    X_test, y_test, _ = prepare_xy(test_df)

    # LightGBM
    lgbm = lgb.LGBMRegressor(**cfg["model"]["lgbm_params"], verbosity=-1)
    lgbm.fit(X_train, y_train)
    pred_lgb = lgbm.predict(X_test)
    m_lgb = evaluate(y_test, pred_lgb, "LightGBM")

    # XGBoost
    xgbm = xgb.XGBRegressor(**cfg["model"]["xgb_params"], objective="reg:squarederror")
    xgbm.fit(X_train, y_train)
    pred_xgb = xgbm.predict(X_test)
    m_xgb = evaluate(y_test, pred_xgb, "XGBoost")

    # Simple ensemble
    pred_ens = 0.55 * pred_lgb + 0.45 * pred_xgb
    m_ens = evaluate(y_test, pred_ens, "Ensemble")

    joblib.dump(lgbm, model_dir / "lgbm_pm25.joblib")
    joblib.dump(xgbm, model_dir / "xgb_pm25.joblib")
    joblib.dump(feat_cols, model_dir / "feature_cols.joblib")

    # Persist test predictions for dashboard / SHAP
    test_out = test_df[["station_id", "measure_date", "pm25", "pm25_next"]].copy()
    test_out["pred_lgbm"] = pred_lgb
    test_out["pred_xgb"] = pred_xgb
    test_out["pred_ensemble"] = pred_ens
    test_out["aqi_true"] = [pm25_to_aqi(v)[0] for v in test_out["pm25_next"]]
    test_out["aqi_pred"] = [pm25_to_aqi(v)[0] for v in test_out["pred_ensemble"]]
    test_out["grap_stage_pred"] = [aqi_to_grap_stage(a) for a in test_out["aqi_pred"]]
    test_out.to_parquet(model_dir / "test_predictions.parquet", index=False)

    metrics = {
        "cutoff": str(cutoff.date()),
        "feature_cols": feat_cols,
        "models": [m_lgb, m_xgb, m_ens],
        "champion": "Ensemble",
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    train_models(force=True)