"""Run with: streamlit run app.py"""
import json
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import terra_dashboard
from pipeline import DATA, OUT, FEATURES, SITES, estimate_et0, load_model
from charts import MAP_METRICS, MODEL_LABELS, location_charts, weather_charts, forecast_chart, actual_vs_predicted_chart

st.set_page_config(page_title="Delta Water Watch", page_icon="🌱", layout="wide")
st.title("🌱 Delta Water Watch")
st.caption("Crop water-stress risk monitoring · Nile Delta · NASA POWER")
st.info("Weather-based screening: reference evapotranspiration (ET₀) estimates atmospheric water demand. "
        "Rainfall shortfall does not measure crop stress: irrigation, soil water and crop type are not included.")


@st.cache_data
def load_data(weather_stamp, metrics_stamp):
    return (pd.read_csv(DATA / "weather.csv", parse_dates=["date", "target_date"]),
            pd.read_csv(OUT / "metrics.csv"),
            pd.read_csv(OUT / "predictions.csv", parse_dates=["date", "target_date"]))

@st.cache_resource
def get_model(model_stamp):
    return load_model()

if not (DATA / "weather.csv").exists() or not (OUT / "metrics.csv").exists():
    if terra_dashboard.ready():
        st.info("The NASA six-point results were not found, so only the TerraClimate (Spark) results are shown. "
                "Run `python pipeline.py` to enable the other tabs.")
        terra_dashboard.render()
    else:
        st.warning("Run `python pipeline.py` (NASA six points) or `python terraclimate_pipeline.py` (TerraClimate, Spark) "
                   "in the project folder first.")
    st.stop()

weather, scores, predictions = load_data((DATA / "weather.csv").stat().st_mtime,
                                        (OUT / "metrics.csv").stat().st_mtime)
with st.sidebar:
    st.header("Explore the dataset")
    st.caption(f"Historical data: {weather.date.min():%d %b %Y} – {weather.date.max():%d %b %Y}")
    site = st.selectbox("Representative location", sorted(weather.site.unique()))
    year = st.selectbox("Year", sorted(weather.date.dt.year.unique(), reverse=True))
    st.caption("Six climate sampling points. These are not farm measurements or governorate averages.")

overview, evaluation, predict_tab, terra_tab = st.tabs(
    ["Water-demand map", "Model evaluation", "Test prediction", "TerraClimate (Spark)"])
with overview:
    subset = weather[weather.date.dt.year.eq(year)]
    available = sorted(subset.date.unique())
    date = st.select_slider("Map date", options=available, value=available[-1],
                            format_func=lambda x: pd.Timestamp(x).strftime("%d %b %Y"))
    snapshot = subset[subset.date.eq(date)].copy()
    metric = st.selectbox("Compare locations by", list(MAP_METRICS))
    col, label, _ = MAP_METRICS[metric]
    st.subheader(f"{metric} · {pd.Timestamp(date):%d %b %Y}")
    map_fig, comparison = location_charts(snapshot, subset, metric, site)
    left, right = st.columns([3, 2])
    left.plotly_chart(map_fig, width="stretch")
    right.plotly_chart(comparison, width="stretch")
    st.caption("Labels show exact values; the outlined point is your selected location. "
               "The color scale stays fixed across the selected year so different dates are comparable. "
               "Only the six sampled locations are shown.")
    values = snapshot[col].dropna()
    if values.empty:
        st.warning("No valid values for this metric on this date. Choose another date or metric.")
    else:
        highest = snapshot.loc[snapshot[col].idxmax()]
        lowest = snapshot.loc[snapshot[col].idxmin()]
        if values.max() - values.min() < 0.01:
            st.caption("All locations have almost the same value on this date. Try another date or metric to explore differences.")
        else:
            st.caption(f"Highest: {highest.site} ({highest[col]:.2f}) · "
                       f"Lowest: {lowest.site} ({lowest[col]:.2f}) · "
                       f"Difference: {values.max() - values.min():.2f}. Units: {label}.")
    st.caption("Seven-day rainfall shortfall adds max(water demand − rainfall, 0) over seven days. "
               "Higher values mean more demand unmet by rain, before considering irrigation or soil water.")
    selected = snapshot[snapshot.site.eq(site)].iloc[0]
    st.markdown(f"**{site} · {pd.Timestamp(date):%d %b %Y}**")
    a, b, c = st.columns(3)
    a.metric("Estimated water demand (ET₀)", "Unavailable" if pd.isna(selected.et0_mm) else f"{selected.et0_mm:.2f} mm/day")
    b.metric("Rainfall", "Unavailable" if pd.isna(selected.PRECTOTCORR) else f"{selected.PRECTOTCORR:.2f} mm/day")
    c.metric("Seven-day shortfall", "Unavailable" if pd.isna(selected.deficit_sum7) else f"{selected.deficit_sum7:.2f} mm")
    history = subset[subset.site.eq(site)]
    left, right = st.columns(2)
    temperature_fig, water_fig = weather_charts(history, site)
    left.plotly_chart(temperature_fig, width="stretch")
    right.plotly_chart(water_fig, width="stretch")
    st.caption("Orange line: estimated atmospheric water demand. Blue bars: rainfall. "
               "Hover over a date to compare values; click a legend label to hide or show a series.")
    latest = pd.read_csv(OUT / "latest_forecast.csv")
    row = latest[latest.site.eq(site)].iloc[0]
    st.write(f"**Historical next-day forecast:** {row['target_date'][:10]} · {row.forecast_et0_mm:.2f} mm/day ET₀")
    st.caption("Forecast issued after the final day in the downloaded dataset; it is not today's forecast.")
    st.download_button("Download selected year CSV", history.to_csv(index=False), f"delta_{year}.csv", "text/csv")

with evaluation:
    meta = json.loads((OUT / "experiment.json").read_text())
    st.info("**What the model predicts:** Tomorrow's (`t + 1`) reference evapotranspiration (**ET₀ in mm/day**) "
        "using today's (`t`) weather, 7-day history, and seasonal day-of-year features.")
    st.write(f"**Chronological split:** first 70% train, next 15% validation, last 15% test. "
             f"Test target dates: {meta['test_start']} to {meta['test_end']}.")
    score_labels = {"model": "Forecast method", "MAE": "MAE (mm/day)", "MSE": "MSE (mm²/day²)",
                    "RMSE": "RMSE (mm/day)"}
    scores = scores[["model", "MAE", "MSE", "RMSE"]]
    readable_scores = scores.assign(model=scores.model.replace(MODEL_LABELS)).rename(columns=score_labels)
    st.dataframe(readable_scores.round(4), hide_index=True, width="stretch")
    error_fig = px.bar(readable_scores, x="Forecast method", y="MAE (mm/day)", text_auto=".3f",
                       title="Average forecast error · lower is better")
    error_fig.update_layout(template="plotly_white")
    st.plotly_chart(error_fig, width="stretch")
    pred = predictions[predictions.site.eq(site)].tail(120)
    st.plotly_chart(forecast_chart(pred, site), width="stretch")
    st.caption("Last 120 test days. Silver: reference demand calculated from recorded weather, not a field measurement. "
               "Soft gold: repeat today's demand (persistence). Lavender: past seven days' average. "
               "Teal: gradient boosting forecast.")
    site_preds = predictions[predictions.site.eq(site)]
    st.plotly_chart(actual_vs_predicted_chart(site_preds, site), width="stretch")

    st.subheader(f"{site}: recent actual vs. predicted ET₀")
    recent = site_preds.tail(15).copy()
    recent["Target date"] = recent["target_date"].dt.strftime("%Y-%m-%d")
    recent["Error (mm/day)"] = recent["Gradient boosting"] - recent["target_et0"]
    recent_table = recent[["Target date", "target_et0", "Gradient boosting", "Persistence", "Seven-day mean", "Error (mm/day)"]].rename(columns={
        "target_et0": "Actual ET₀ (mm/day)",
        "Gradient boosting": "Predicted ET₀ (mm/day)",
        "Persistence": "Persistence (mm/day)",
        "Seven-day mean": "7-day mean (mm/day)",
    })
    st.dataframe(recent_table.round(3), hide_index=True, width="stretch")

    st.subheader("Next-day ET₀ forecast across all 6 locations")
    latest_all = pd.read_csv(OUT / "latest_forecast.csv")[["site", "date", "target_date", "et0_mm", "forecast_et0_mm"]].copy()
    latest_all["date"] = latest_all["date"].astype(str).str[:10]
    latest_all["target_date"] = latest_all["target_date"].astype(str).str[:10]
    latest_all = latest_all.rename(columns={
        "site": "Location",
        "date": "Last observed date",
        "target_date": "Forecast date",
        "et0_mm": "Today's ET₀ (mm/day)",
        "forecast_et0_mm": "Predicted tomorrow ET₀ (mm/day)",
    })
    st.dataframe(latest_all.round(3), hide_index=True, width="stretch")

    st.subheader("Per-location error metrics")
    regional = pd.read_csv(OUT / "metrics_by_site.csv")[["site", "model", "MAE", "MSE", "RMSE"]]
    regional["model"] = regional.model.replace(MODEL_LABELS)
    st.dataframe(regional.rename(columns={**score_labels, "site": "Location"}).round(4), hide_index=True, width="stretch")
    st.download_button("Download all model metrics", scores.to_csv(index=False), "metrics.csv", "text/csv")

with predict_tab:
    st.subheader("Test next-day ET₀ prediction with custom weather inputs")
    model_path = OUT / "model.joblib"
    if not model_path.exists():
        st.warning("Saved model (`outputs/model.joblib`) not found. Run `python pipeline.py` first.")
    else:
        saved_model = get_model(model_path.stat().st_mtime)
        pred_site = st.selectbox("Location (6 known Nile Delta sites)", sorted(SITES.keys()), key="pred_site")
        lat, lon = SITES[pred_site]
        st.caption(f"Coordinates: {lat:.2f}° N, {lon:.2f}° E")
        latest_row = weather[weather.site.eq(pred_site)].sort_values("date").iloc[-1]

        def _val(col, default=0.0):
            v = latest_row[col]
            return default if pd.isna(v) else float(v)

        with st.form(f"custom_prediction_form_{pred_site}"):
            obs_date = st.date_input("Observation date (today)", value=pd.Timestamp(latest_row["date"]).date())
            c1, c2, c3 = st.columns(3)
            t2m = c1.number_input("Mean temperature T2M (°C)", value=_val("T2M", 20.0), min_value=-60.0, max_value=60.0, step=0.5)
            t2m_min = c2.number_input("Min temperature T2M_MIN (°C)", value=_val("T2M_MIN", 15.0), min_value=-60.0, max_value=60.0, step=0.5)
            t2m_max = c3.number_input("Max temperature T2M_MAX (°C)", value=_val("T2M_MAX", 25.0), min_value=-60.0, max_value=60.0, step=0.5)

            c4, c5, c6 = st.columns(3)
            precip = c4.number_input("Rainfall PRECTOTCORR (mm/day)", value=_val("PRECTOTCORR", 0.0), min_value=0.0, max_value=1000.0, step=0.5)
            rh2m = c5.number_input("Relative humidity RH2M (%)", value=_val("RH2M", 50.0), min_value=0.0, max_value=100.0, step=1.0)
            ws2m = c6.number_input("Wind speed WS2M (m/s)", value=_val("WS2M", 2.0), min_value=0.0, max_value=100.0, step=0.2)

            with st.expander("Recent 7-day history (pre-filled from latest data)"):
                h1, h2, h3 = st.columns(3)
                et0_lag1 = h1.number_input("Yesterday's ET₀ (mm/day)", value=_val("et0_lag1", 3.0), min_value=0.0, step=0.1)
                et0_mean7 = h2.number_input("7-day mean ET₀ (mm/day)", value=_val("et0_mean7", 3.0), min_value=0.0, step=0.1)
                rain_sum7 = h3.number_input("7-day rainfall sum (mm)", value=_val("rain_sum7", 0.0), min_value=0.0, step=0.5)

            submitted = st.form_submit_button("Predict tomorrow's ET₀")

        if submitted:
            if not (t2m_min <= t2m <= t2m_max):
                st.error("Invalid temperatures: require T2M_MIN <= T2M <= T2M_MAX.")
            else:
                ts = pd.Timestamp(obs_date)
                angle = 2 * np.pi * (ts.dayofyear + 1) / 365.25
                et0_today = float(estimate_et0(pd.DataFrame({
                    "date": [ts], "lat": [lat], "T2M_MAX": [t2m_max], "T2M_MIN": [t2m_min]
                })).iloc[0])

                input_row = pd.DataFrame([{
                    "T2M": t2m, "T2M_MAX": t2m_max, "T2M_MIN": t2m_min,
                    "PRECTOTCORR": precip, "RH2M": rh2m, "WS2M": ws2m,
                    "lat": lat, "lon": lon,
                    "sin_doy": np.sin(angle), "cos_doy": np.cos(angle),
                    "et0_mm": et0_today, "et0_lag1": et0_lag1,
                    "et0_mean7": et0_mean7, "rain_sum7": rain_sum7,
                }])
                pred_et0 = float(saved_model.predict(input_row[FEATURES]).clip(0)[0])
                hist_mean = float(weather.loc[weather.site.eq(pred_site), "et0_mm"].mean())

                st.success(f"Prediction for **{pred_site}** on **{(ts + pd.Timedelta(days=1)).date()}**:")
                m1, m2, m3 = st.columns(3)
                m1.metric("Today's computed ET₀", f"{et0_today:.2f} mm/day")
                m2.metric("Predicted tomorrow ET₀", f"{pred_et0:.2f} mm/day", delta=f"{pred_et0 - et0_today:+.2f} vs today")
                m3.metric(f"{pred_site} historical avg ET₀", f"{hist_mean:.2f} mm/day")

with terra_tab:
    terra_dashboard.render()
