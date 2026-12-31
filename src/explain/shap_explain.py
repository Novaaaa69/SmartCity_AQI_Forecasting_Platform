"""SHAP explanations for the champion ensemble / LightGBM model."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import yaml

from src.features.build_features import build_feature_matrix, FEATURE_COLS
from src.models.train import prepare_xy, time_split

ROOT = Path(__file__).resolve().parents[2]


def load_config():
    with open(ROOT / "config" / "settings.yaml") as f:
        return yaml.safe_load(f)


def compute_shap(n_samples: int = 400, force: bool = False) -> pd.DataFrame:
    model_dir = ROOT / "models"
    out_path = model_dir / "shap_values.parquet"
    if out_path.exists() and not force:
        return pd.read_parquet(out_path)

    lgbm = joblib.load(model_dir / "lgbm_pm25.joblib")
    feat_cols = joblib.load(model_dir / "feature_cols.joblib")

    df = build_feature_matrix(force=False)
    _, test_df, _ = time_split(df, load_config()["model"]["test_size_days"])
    X_test, _, _ = prepare_xy(test_df)
    X_test = X_test[feat_cols]

    # Sample for speed
    if len(X_test) > n_samples:
        X_s = X_test.sample(n_samples, random_state=42)
        meta = test_df.loc[X_s.index, ["station_id", "measure_date", "pm25_next"]].copy()
    else:
        X_s = X_test
        meta = test_df[["station_id", "measure_date", "pm25_next"]].copy()

    explainer = shap.TreeExplainer(lgbm)
    shap_vals = explainer.shap_values(X_s)

    # Global importance
    mean_abs = np.abs(shap_vals).mean(axis=0)
    importance = (
        pd.DataFrame({"feature": feat_cols, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    importance.to_csv(model_dir / "shap_global_importance.csv", index=False)

    # Local SHAP table
    shap_df = pd.DataFrame(shap_vals, columns=[f"shap_{c}" for c in feat_cols])
    shap_df = pd.concat(
        [meta.reset_index(drop=True), X_s.reset_index(drop=True), shap_df], axis=1
    )
    shap_df.to_parquet(out_path, index=False)
    print(f"SHAP computed → {out_path}  (n={len(shap_df)})")
    print("Top features by mean |SHAP|:")
    print(importance.head(12).to_string(index=False))
    return shap_df


if __name__ == "__main__":
    compute_shap(force=True)