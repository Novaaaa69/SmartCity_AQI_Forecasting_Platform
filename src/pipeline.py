"""End-to-end pipeline: ingest → features → train → SHAP → forecast table."""
from __future__ import annotations

from pathlib import Path

from src.data.ingest import build_warehouse
from src.features.build_features import build_feature_matrix
from src.models.train import train_models
from src.explain.shap_explain import compute_shap

ROOT = Path(__file__).resolve().parents[1]


def run_pipeline(force: bool = True):
    print("=" * 60)
    print("1. Building AQI warehouse from CPCB station data")
    print("=" * 60)
    build_warehouse(force=force)

    print("\n" + "=" * 60)
    print("2. Building feature matrix (lags, rolling, calendar, meteo)")
    print("=" * 60)
    build_feature_matrix(force=force)

    print("\n" + "=" * 60)
    print("3. Training LightGBM + XGBoost + Ensemble")
    print("=" * 60)
    metrics = train_models(force=force)

    print("\n" + "=" * 60)
    print("4. Computing SHAP explanations")
    print("=" * 60)
    compute_shap(force=force)

    print("\nPipeline complete.")
    return metrics


if __name__ == "__main__":
    run_pipeline(force=True)