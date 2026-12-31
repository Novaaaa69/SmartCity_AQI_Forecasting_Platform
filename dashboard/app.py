"""
Smart City Command Centre – AQI 24h Forecast & GRAP Recommendations
Run:  streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))

from src.features.aqi_utils import (
    pm25_to_aqi,
    aqi_to_grap_stage,
    grap_stage_name,
    grap_actions,
)

st.set_page_config(
    page_title="Smart City AQI Command Centre",
    page_icon="⛅",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_config():
    with open(ROOT / "config" / "settings.yaml") as f:
        return yaml.safe_load(f)


@st.cache_data
def load_metrics():
    path = ROOT / "models" / "metrics.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


@st.cache_data
def load_predictions():
    for name in ("test_predictions.parquet", "test_predictions.csv"):
        path = ROOT / "models" / name
        if path.exists() and path.stat().st_size > 0:
            if name.endswith(".csv"):
                df = pd.read_csv(path, parse_dates=["measure_date"])
            else:
                df = pd.read_parquet(path)
                df["measure_date"] = pd.to_datetime(df["measure_date"])
            return df
    joblib_path = ROOT / "models" / "test_predictions.joblib"
    if joblib_path.exists():
        df = joblib.load(joblib_path)
        df["measure_date"] = pd.to_datetime(df["measure_date"])
        return df
    return None


@st.cache_data
def load_shap_importance():
    path = ROOT / "models" / "shap_global_importance.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


@st.cache_data
def load_stations():
    path = ROOT / "data" / "raw" / "delhi_stations.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


@st.cache_data
def load_history():
    for name in ("feature_matrix.parquet", "feature_matrix.csv"):
        path = ROOT / "data" / "processed" / name
        if path.exists() and path.stat().st_size > 0:
            if name.endswith(".csv"):
                df = pd.read_csv(path, parse_dates=["measure_date"])
            else:
                df = pd.read_parquet(path)
                df["measure_date"] = pd.to_datetime(df["measure_date"])
            return df
    return None


def aqi_color(aqi: int) -> str:
    if aqi >= 401:
        return "#7e0023"
    if aqi >= 301:
        return "#99004c"
    if aqi >= 201:
        return "#ff0000"
    if aqi >= 101:
        return "#ff7e00"
    if aqi >= 51:
        return "#ffff00"
    return "#00e400"


def category_badge(cat: str) -> str:
    colors = {
        "Good": "🟢",
        "Satisfactory": "🟡",
        "Moderately Polluted": "🟠",
        "Poor": "🔴",
        "Very Poor": "🟣",
        "Severe": "⚫",
    }
    return f"{colors.get(cat, '⚪')} {cat}"


def main():
    cfg = load_config()
    st.title("🌫️ Smart City Command Centre")
    st.caption(
        "24-hour PM2.5 forecast from CPCB stations · Early warning for Very Poor / Severe days · GRAP action recommendations"
    )

    metrics = load_metrics()
    preds = load_predictions()
    shap_imp = load_shap_importance()
    stations = load_stations()
    history = load_history()

    if preds is None or metrics is None:
        st.error(
            "Models not trained yet. From project root run:\n\n"
            "`PYTHONPATH=. python -m src.pipeline`"
        )
        st.stop()

    # Sidebar
    st.sidebar.header("Station & View")
    station_ids = sorted(preds["station_id"].unique().tolist())
    station_names = {}
    if stations is not None:
        for _, r in stations.iterrows():
            station_names[r["station_id"]] = r["station_name"]
    labels = [f"{sid} — {station_names.get(sid, sid)}" for sid in station_ids]
    choice = st.sidebar.selectbox("Monitoring station", labels, index=0)
    selected = choice.split(" — ")[0]

    view = st.sidebar.radio(
        "Panel",
        ["Command Overview", "Forecast Detail", "Model Performance", "SHAP Explainability", "GRAP Playbook"],
    )

    sp = preds[preds["station_id"] == selected].sort_values("measure_date")
    hist = (
        history[history["station_id"] == selected].sort_values("measure_date")
        if history is not None
        else None
    )

    # Latest forecast snapshot
    latest = sp.iloc[-1] if len(sp) else None

    # ========== COMMAND OVERVIEW ==========
    if view == "Command Overview":
        st.subheader("Operational Snapshot (hold-out period)")
        c1, c2, c3, c4, c5 = st.columns(5)
        if latest is not None:
            aqi_p = int(latest["aqi_pred"])
            cat_p = pm25_to_aqi(latest["pred_ensemble"])[1]
            stage = int(latest["grap_stage_pred"])
            c1.metric("Forecast day", str(pd.Timestamp(latest["measure_date"]).date() + pd.Timedelta(days=1)))
            c2.metric("PM2.5 (µg/m³)", f"{latest['pred_ensemble']:.0f}")
            c3.metric("Predicted AQI", f"{aqi_p}", help=cat_p)
            c4.metric("Category", category_badge(cat_p))
            c5.metric("GRAP Stage", grap_stage_name(stage))

        st.markdown("---")
        st.subheader("Alert Board – Very Poor & Severe days (predicted)")
        alerts = sp[(sp["aqi_pred"] >= 301)].copy()
        if alerts.empty:
            st.success("No Very Poor / Severe days predicted in the evaluation window for this station.")
        else:
            alerts["forecast_for"] = alerts["measure_date"] + pd.Timedelta(days=1)
            alerts["category"] = alerts["aqi_pred"].apply(lambda a: pm25_to_aqi(a)[1] if False else ("Severe" if a >= 401 else "Very Poor"))
            # Fix category from aqi_pred properly
            alerts["category"] = ["Severe" if a >= 401 else "Very Poor" for a in alerts["aqi_pred"]]
            show = alerts[
                ["forecast_for", "pred_ensemble", "aqi_pred", "category", "grap_stage_pred", "pm25_next", "aqi_true"]
            ].rename(
                columns={
                    "forecast_for": "Date (forecast for)",
                    "pred_ensemble": "PM2.5 pred",
                    "aqi_pred": "AQI pred",
                    "pm25_next": "PM2.5 actual",
                    "aqi_true": "AQI actual",
                    "grap_stage_pred": "GRAP stage",
                }
            )
            st.dataframe(show, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader("City-wide alert density (all stations, evaluation window)")
        city_alerts = preds.copy()
        city_alerts["is_alert"] = city_alerts["aqi_pred"] >= 301
        city_alerts["forecast_for"] = city_alerts["measure_date"] + pd.Timedelta(days=1)
        daily = (
            city_alerts.groupby("forecast_for")
            .agg(n_stations=("station_id", "nunique"), n_alerts=("is_alert", "sum"), mean_aqi=("aqi_pred", "mean"))
            .reset_index()
        )
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=daily["forecast_for"],
                y=daily["n_alerts"],
                name="# stations predicted Very Poor+",
                marker_color="#99004c",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=daily["forecast_for"],
                y=daily["mean_aqi"],
                name="Mean predicted AQI",
                yaxis="y2",
                line=dict(color="#ff7e00", width=2),
            )
        )
        fig.update_layout(
            height=360,
            yaxis=dict(title="# alert stations"),
            yaxis2=dict(title="Mean AQI", overlaying="y", side="right"),
            legend=dict(orientation="h", y=1.12),
            margin=dict(l=40, r=40, t=40, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)

        if latest is not None and int(latest["grap_stage_pred"]) >= 1:
            st.markdown("---")
            st.subheader(f"Recommended GRAP actions — {grap_stage_name(int(latest['grap_stage_pred']))}")
            for a in grap_actions(int(latest["grap_stage_pred"])):
                st.markdown(f"- {a}")

    # ========== FORECAST DETAIL ==========
    elif view == "Forecast Detail":
        st.subheader(f"Station: {station_names.get(selected, selected)}")
        if hist is not None and len(hist) > 0:
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=hist["measure_date"],
                    y=hist["pm25"],
                    name="Observed PM2.5",
                    line=dict(color="#1f77b4", width=1.5),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=sp["measure_date"] + pd.Timedelta(days=1),
                    y=sp["pred_ensemble"],
                    name="24h-ahead forecast (ensemble)",
                    line=dict(color="#d62728", width=2, dash="dash"),
                )
            )
            fig.add_hline(y=121, line_dash="dot", line_color="#99004c", annotation_text="Very Poor threshold (PM2.5≈121)")
            fig.add_hline(y=250, line_dash="dot", line_color="#7e0023", annotation_text="Severe threshold (PM2.5≈250)")
            fig.update_layout(
                height=420,
                title="PM2.5 time series + 24h forecasts",
                yaxis_title="µg/m³",
                legend=dict(orientation="h"),
            )
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Predicted vs actual (evaluation window)")
        fig2 = go.Figure()
        fig2.add_trace(
            go.Scatter(
                x=sp["measure_date"] + pd.Timedelta(days=1),
                y=sp["pm25_next"],
                name="Actual next-day PM2.5",
                mode="lines+markers",
                line=dict(color="#2ca02c"),
            )
        )
        fig2.add_trace(
            go.Scatter(
                x=sp["measure_date"] + pd.Timedelta(days=1),
                y=sp["pred_ensemble"],
                name="Ensemble forecast",
                mode="lines+markers",
                line=dict(color="#d62728"),
            )
        )
        fig2.update_layout(height=380, yaxis_title="µg/m³", legend=dict(orientation="h"))
        st.plotly_chart(fig2, use_container_width=True)

        st.dataframe(
            sp[
                [
                    "measure_date",
                    "pm25",
                    "pm25_next",
                    "pred_lgbm",
                    "pred_xgb",
                    "pred_ensemble",
                    "aqi_true",
                    "aqi_pred",
                    "grap_stage_pred",
                ]
            ]
            .rename(
                columns={
                    "measure_date": "as_of_date",
                    "pm25": "PM2.5 today",
                    "pm25_next": "PM2.5 tomorrow (actual)",
                    "pred_ensemble": "PM2.5 tomorrow (pred)",
                }
            )
            .tail(30),
            use_container_width=True,
            hide_index=True,
        )

    # ========== MODEL PERFORMANCE ==========
    elif view == "Model Performance":
        st.subheader("Hold-out metrics (last ~90 days)")
        rows = metrics.get("models", [])
        mdf = pd.DataFrame(rows)
        st.dataframe(mdf, use_container_width=True, hide_index=True)

        st.markdown(
            f"**Champion:** {metrics.get('champion', 'Ensemble')}  ·  "
            f"Time-split cutoff: `{metrics.get('cutoff')}`"
        )
        st.info(
            "Very Poor / Severe **recall** is the key operational metric: "
            "share of true high-pollution days that the model flagged a day early."
        )

        # Residuals
        resid = sp["pm25_next"] - sp["pred_ensemble"]
        fig = px.histogram(resid, nbins=40, title="Forecast residuals (actual − predicted)")
        fig.update_layout(height=320, xaxis_title="µg/m³")
        st.plotly_chart(fig, use_container_width=True)

        fig2 = px.scatter(
            sp,
            x="pm25_next",
            y="pred_ensemble",
            color="aqi_true",
            color_continuous_scale="YlOrRd",
            title="Predicted vs actual PM2.5",
            labels={"pm25_next": "Actual", "pred_ensemble": "Predicted"},
        )
        fig2.add_shape(
            type="line",
            x0=sp["pm25_next"].min(),
            y0=sp["pm25_next"].min(),
            x1=sp["pm25_next"].max(),
            y1=sp["pm25_next"].max(),
            line=dict(dash="dash", color="gray"),
        )
        fig2.update_layout(height=400)
        st.plotly_chart(fig2, use_container_width=True)

    # ========== SHAP ==========
    elif view == "SHAP Explainability":
        st.subheader("What drives the 24h PM2.5 forecast?")
        if shap_imp is None:
            st.warning("SHAP importance file missing. Re-run pipeline.")
        else:
            top = shap_imp.head(15)
            fig = px.bar(
                top,
                x="mean_abs_shap",
                y="feature",
                orientation="h",
                title="Global feature importance (mean |SHAP|)",
                labels={"mean_abs_shap": "Mean |SHAP value|", "feature": ""},
            )
            fig.update_layout(height=480, yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)

            st.markdown(
                """
**Interpretation guide**
- **pm25 / lag / roll features** – persistence and recent trend of pollution (strongest drivers in Delhi winter).
- **is_winter / month / is_diwali_window** – seasonal and festival emission regimes.
- **RH / WS / AT** – meteorological dispersion (high RH + low wind → trapping).
- Positive SHAP pushes predicted PM2.5 **up**; negative pushes it **down**.
                """
            )

    # ========== GRAP PLAYBOOK ==========
    else:
        st.subheader("Graded Response Action Plan (GRAP) – NCR")
        st.markdown(
            """
Actions are aligned with the Commission for Air Quality Management (CAQM) graded framework.
The system recommends the **highest stage** implied by the **24h-ahead AQI forecast** so agencies can act **before** the smog episode peaks.
            """
        )
        stages = [
            (0, "0–200", "Good / Satisfactory / Moderate", grap_actions(0)),
            (1, "201–300", "Stage I – Poor", grap_actions(1)),
            (2, "301–400", "Stage II – Very Poor", grap_actions(2)),
            (3, "401–450", "Stage III – Severe", grap_actions(3)),
            (4, ">450", "Stage IV – Severe+", grap_actions(4)),
        ]
        for stage, rng, name, acts in stages:
            with st.expander(f"**{name}**  (AQI {rng})", expanded=(stage == 2)):
                for a in acts:
                    st.markdown(f"- {a}")

        st.markdown("---")
        st.subheader("How early warning works")
        st.markdown(
            """
1. Models forecast **next-day mean PM2.5** from CPCB station history + meteo + calendar.
2. PM2.5 → CPCB AQI → GRAP stage.
3. If predicted stage ≥ II (Very Poor) or ≥ III (Severe), the Command Centre surfaces the station and recommended actions **one day early**.
4. SHAP explains *why* the model expects high pollution (persistence, winter regime, low wind, etc.).
            """
        )


if __name__ == "__main__":
    main()