"""Dashboard tab for the Spark TerraClimate results (outputs/terraclimate/). Needs no Spark or Java."""
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from charts import TC_MODEL_COLORS, pixel_forecast_chart, pixel_map
from pipeline import OUT

TC_OUT = OUT / "terraclimate"
REQUIRED = ["metrics.csv", "error_by_pixel.csv", "predictions.csv", "latest_forecast.csv", "experiment.json"]
MODELS = list(TC_MODEL_COLORS)
LAYERS = ["Model forecast error (MAE)", "Seasonal baseline error (MAE)",
          "Model vs. seasonal baseline (MAE difference)", "Next-month forecast",
          "Model error in one test month"]


def ready():
    return all((TC_OUT / name).exists() for name in REQUIRED)


@st.cache_data
def load(stamp):
    return (pd.read_csv(TC_OUT / "metrics.csv"), pd.read_csv(TC_OUT / "error_by_pixel.csv"),
            pd.read_csv(TC_OUT / "predictions.csv", parse_dates=["date", "target_date"]),
            pd.read_csv(TC_OUT / "latest_forecast.csv", parse_dates=["date", "target_date"]),
            json.loads((TC_OUT / "experiment.json").read_text()),
            json.loads((TC_OUT / "run_info.json").read_text()) if (TC_OUT / "run_info.json").exists() else {})


def render():
    if not ready():
        st.warning("Run `python terraclimate_pipeline.py --input data/Nile_Delta_TerraClimate_Pixels_2010_2024.csv` "
                   "first. It writes the results this tab shows to `outputs/terraclimate/`.")
        return
    metrics, by_pixel, preds, latest, meta, info = load((TC_OUT / "metrics.csv").stat().st_mtime)
    st.info("**What is shown:** next month's climatic water deficit (`def`, mm/month) for every ~4 km TerraClimate "
            "pixel, predicted from information up to the current month. TerraClimate is a modelled product and its "
            "water balance has no irrigation term, so this is climatic demand minus rainfall-limited water use, "
            "not measured crop water use.")
    mode = meta.get("selected_mode", "level")
    st.write(f"**Chronological split:** test target months {meta['test_start'][:7]} to {meta['test_end'][:7]}. "
             f"Selected on validation only: **{'change from the same month last year' if mode == 'residual' else 'deficit level'}** "
             f"formulation, tree depth {meta['selected_max_depth']}, {meta.get('max_iter', '?')} boosting iterations.")

    # ---- headline numbers: honest comparison with the strongest simple baseline
    mae = dict(zip(metrics.model, metrics.MAE))
    better = (by_pixel["MAE Gradient boosting"] < by_pixel["MAE Seasonal naive"]).mean()
    a, b, c = st.columns(3)
    a.metric("Model MAE", f"{mae['Gradient boosting']:.2f} mm/month")
    b.metric("Seasonal baseline MAE", f"{mae['Seasonal naive']:.2f} mm/month",
             delta=f"{mae['Gradient boosting'] - mae['Seasonal naive']:+.2f} model vs baseline", delta_color="inverse")
    c.metric("Pixels where model beats baseline", f"{100 * better:.0f}%")
    st.caption("Seasonal baseline = same calendar month one year earlier. If the model is not clearly below it, "
               "report that: the baseline is hard to beat for a strongly seasonal quantity.")

    # ---- map
    st.subheader("Pixel map")
    left, right = st.columns([2, 3])
    layer = left.selectbox("Map layer", LAYERS)
    sites = sorted(by_pixel.site)
    centre = ((by_pixel.lat - 31.0) ** 2 + (by_pixel.lon - 31.0) ** 2).idxmin()
    site = right.selectbox("Pixel (type to search; the ringed square on the map)", sites,
                           index=sites.index(by_pixel.loc[centre, "site"]))
    shared_max = float(by_pixel[["MAE Gradient boosting", "MAE Seasonal naive"]].quantile(0.99).max())
    caption = ""
    if layer == LAYERS[0]:
        frame, col, label, scale, rng = by_pixel, "MAE Gradient boosting", "Model MAE (mm/month)", "YlOrRd", (0, shared_max)
        caption = "Average absolute error of the model on the test months. Lower is better."
    elif layer == LAYERS[1]:
        frame, col, label, scale, rng = by_pixel, "MAE Seasonal naive", "Baseline MAE (mm/month)", "YlOrRd", (0, shared_max)
        caption = "Same colour scale as the model map so the two can be compared directly."
    elif layer == LAYERS[2]:
        frame = by_pixel.assign(diff=by_pixel["MAE Gradient boosting"] - by_pixel["MAE Seasonal naive"])
        limit = max(float(frame["diff"].abs().quantile(0.99)), 0.01)
        col, label, scale, rng = "diff", "Model − baseline MAE (mm/month)", "RdBu_r", (-limit, limit)
        caption = "Blue: the model is more accurate than the seasonal baseline at that pixel. Red: the baseline is more accurate."
    elif layer == LAYERS[3]:
        frame, col, label, scale = latest, "forecast_def_mm", "Forecast deficit (mm/month)", "YlOrRd"
        rng = (float(latest[col].min()), float(latest[col].max()))
        caption = (f"Forecast for {latest.target_date.max():%B %Y}, issued after the last month in the dataset "
                   f"({latest.date.max():%B %Y}). It is a historical-data forecast, not a live service.")
    else:
        months = sorted(preds.target_date.unique())
        month = st.select_slider("Test month", options=months, value=months[-1],
                                 format_func=lambda x: pd.Timestamp(x).strftime("%b %Y"))
        preds = preds.assign(error=preds["Gradient boosting"] - preds.target_def)
        frame = preds[preds.target_date.eq(month)]
        limit = max(float(preds.error.abs().quantile(0.99)), 0.01)
        col, label, scale, rng = "error", "Model − actual (mm/month)", "RdBu_r", (-limit, limit)
        caption = "Signed error: red means the model over-predicted the deficit, blue means it under-predicted."
    plain = st.checkbox("Plain map (no coastlines, works without internet)", value=False)
    st.plotly_chart(pixel_map(frame, col, label, scale, site, rng, plain=plain), width="stretch")
    st.caption(caption + " Each square is one ~4 km TerraClimate pixel, not a farm.")

    # ---- selected pixel
    st.subheader(f"{site}")
    row = by_pixel[by_pixel.site.eq(site)].iloc[0]
    st.caption(f"{row.lat:.3f}° N, {row.lon:.3f}° E")
    cols = st.columns(len(MODELS))
    for box, name in zip(cols, MODELS):
        box.metric(f"{name} MAE", f"{row[f'MAE {name}']:.2f} mm/month")
    st.plotly_chart(pixel_forecast_chart(preds[preds.site.eq(site)].sort_values("target_date"), site), width="stretch")

    # ---- overall evaluation
    st.subheader("Overall evaluation")
    shown = metrics.rename(columns={"model": "Forecast method", "MAE": "MAE (mm/month)",
                                    "MSE": "MSE (mm²/month²)", "RMSE": "RMSE (mm/month)"})
    st.dataframe(shown.round(3), hide_index=True, width="stretch")
    fig = px.bar(shown, x="Forecast method", y="MAE (mm/month)", text_auto=".2f", color="Forecast method",
                 color_discrete_map=TC_MODEL_COLORS, title="Average forecast error · lower is better")
    fig.update_layout(template="plotly_white", showlegend=False)
    st.plotly_chart(fig, width="stretch")

    if info:
        with st.expander("Data scale and Spark run"):
            st.write(f"**{info['rows']:,} monthly rows** · {info['sites']:,} pixels · {info['date_min'][:7]} to "
                     f"{info['date_max'][:7]} · raw CSV {info['raw_input_mb']:.1f} MB · Parquet {info['parquet_mb']:.1f} MB")
            mode_label = info.get("execution_mode", f"local mode, {info.get('cores', 'unknown')} cores")
            st.write(f"Apache Spark {info['spark_version']} ({mode_label}). "
                     f"Stage seconds: {info['seconds']}")
    st.download_button("Download per-pixel errors", by_pixel.to_csv(index=False), "terraclimate_error_by_pixel.csv", "text/csv")
