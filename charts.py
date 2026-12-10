"""Readable dashboard charts with shared labels and units."""
import plotly.express as px
import plotly.graph_objects as go

MAP_METRICS = {
    "Seven-day rainfall shortfall": ("deficit_sum7", "Seven-day shortfall (mm)", "YlOrRd"),
    "Daily water demand (ET₀)": ("et0_mm", "Water demand (mm/day)", "YlOrRd"),
    "Daily rainfall": ("PRECTOTCORR", "Rainfall (mm/day)", "Blues"),
    "Daily temperature": ("T2M", "Temperature (°C)", "OrRd"),
}
MODEL_LABELS = {
    "Persistence": "Repeat today's demand",
    "Seven-day mean": "Past 7 days' average",
    "Gradient boosting": "Gradient boosting model",
}
MODEL_COLORS = {"Persistence": "#d9a66f", "Seven-day mean": "#b7a0dc",
                "Gradient boosting": "#79bdb1"}


def style_timeseries(fig, ylabel):
    fig.update_layout(template="plotly_white", height=370, hovermode="x unified",
        xaxis_title="Date", yaxis_title=ylabel, legend_title_text="",
        legend=dict(orientation="h", yanchor="top", y=-0.24, x=0),
        margin=dict(l=15, r=15, t=55, b=110))
    fig.update_xaxes(tickformat="%d %b", showgrid=False)
    fig.update_yaxes(gridcolor="#e5e7eb")
    return fig


def location_charts(snapshot, annual, metric, selected_site):
    col, label, colors = MAP_METRICS[metric]
    valid = snapshot.dropna(subset=[col]).copy()
    annual_values = annual[col].dropna()
    lo = min(0.0, float(annual_values.min())) if len(annual_values) else 0.0
    hi = max(lo + 1, float(annual_values.max())) if len(annual_values) else 1.0
    valid["point_label"] = valid.site.str.replace(" Delta ", " ", regex=False) + "<br>" + valid[col].map(lambda v: f"{v:.1f}")
    fig = px.scatter_geo(valid, lat="lat", lon="lon", color=col, text="point_label",
        hover_name="site", color_continuous_scale=colors, range_color=[lo, hi],
        labels={col: label}, hover_data={"lat": False, "lon": False, "point_label": False, col: ":.2f"})
    fig.update_traces(marker=dict(size=22, line=dict(color="#334155", width=1)),
        textposition="top center", textfont=dict(size=12, color="#0f172a"))
    selected = valid[valid.site.eq(selected_site)]
    fig.add_trace(go.Scattergeo(lat=selected.lat, lon=selected.lon, mode="markers",
        marker=dict(size=31, color="rgba(0,0,0,0)", line=dict(color="#0f172a", width=3)),
        hoverinfo="skip", showlegend=False))
    fig.update_geos(projection_type="mercator", lataxis_range=[30.05, 31.95], lonaxis_range=[29.9, 32.1],
        resolution=50, showland=True, landcolor="#f1f5f0", showocean=True, oceancolor="#dceef8",
        showcoastlines=True, coastlinecolor="#94a3b8", showcountries=True)
    fig.update_layout(template="plotly_white", height=500,
        margin=dict(l=0, r=0, t=25, b=0), coloraxis_colorbar=dict(title=dict(text=label, side="right"), thickness=14))
    ranked = valid.sort_values(col)
    bars = go.Figure(go.Bar(x=ranked[col], y=ranked.site, orientation="h",
        marker=dict(color=ranked[col], colorscale=colors, cmin=lo, cmax=hi,
                    line=dict(color="#334155", width=1)),
        text=ranked[col].map(lambda v: f"{v:.2f}"), textposition="outside",
        cliponaxis=False, hovertemplate="%{y}<br>" + label + ": %{x:.2f}<extra></extra>"))
    bars.update_layout(template="plotly_white", height=500, xaxis_title=label, yaxis_title="",
        margin=dict(l=0, r=65, t=25, b=45), xaxis=dict(range=[lo, hi * 1.15 if hi > 0 else 1]))
    return fig, bars


def weather_charts(history, site):
    temperature = go.Figure(go.Scatter(x=history.date, y=history.T2M,
        name="Mean temperature", line=dict(color="#c2410c", width=2),
        hovertemplate="%{y:.1f} °C<extra>Mean temperature</extra>"))
    temperature.update_layout(title=f"{site}: daily temperature")
    water = go.Figure()
    water.add_trace(go.Bar(x=history.date, y=history.PRECTOTCORR, name="Rainfall",
        marker_color="#60a5fa", hovertemplate="%{y:.2f} mm/day<extra>Rainfall</extra>"))
    water.add_trace(go.Scatter(x=history.date, y=history.et0_mm, name="Water demand (ET₀)",
        line=dict(color="#c2410c", width=2), hovertemplate="%{y:.2f} mm/day<extra>Water demand (ET₀)</extra>"))
    water.update_layout(title="Daily water demand and rainfall")
    return style_timeseries(temperature, "Temperature (°C)"), style_timeseries(water, "Water depth (mm/day)")


def forecast_chart(predictions, site):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=predictions.target_date, y=predictions.target_et0,
        name="Reference demand estimate", mode="lines", line=dict(color="#cbd5e1", width=2, dash="solid"),
        hovertemplate="%{y:.2f} mm/day<extra>Reference estimate</extra>"))
    for col in MODEL_LABELS:
        fig.add_trace(go.Scatter(x=predictions.target_date, y=predictions[col], name=MODEL_LABELS[col], mode="lines",
            line=dict(color=MODEL_COLORS[col], width=2, dash="solid"),
            hovertemplate="%{y:.2f} mm/day<extra>" + MODEL_LABELS[col] + "</extra>"))
    fig.update_layout(title=f"{site}: forecasts compared with reference demand")
    style_timeseries(fig, "Water demand (mm/day)")
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
        font=dict(color="#d6deeb"), hoverlabel=dict(bgcolor="#1c2431", font_color="#d6deeb"))
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.16)")
    return fig


def actual_vs_predicted_chart(predictions, site):
    valid = predictions.dropna(subset=["target_et0", "Gradient boosting"])
    lo = float(min(valid["target_et0"].min(), valid["Gradient boosting"].min()))
    hi = float(max(valid["target_et0"].max(), valid["Gradient boosting"].max()))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=valid["target_et0"],
        y=valid["Gradient boosting"],
        mode="markers",
        name="Test days",
        marker=dict(color="#79bdb1", opacity=0.6, size=6),
        customdata=valid["target_date"].dt.strftime("%Y-%m-%d"),
        hovertemplate="Target date: %{customdata}<br>Actual ET₀: %{x:.2f} mm/day<br>Predicted ET₀: %{y:.2f} mm/day<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[lo, hi],
        y=[lo, hi],
        mode="lines",
        name="Perfect prediction (y = x)",
        line=dict(color="#64748b", dash="dash", width=2),
        hoverinfo="skip",
    ))
    fig.update_layout(
        template="plotly_white",
        height=380,
        title=f"{site}: predicted vs. actual next-day ET₀",
        xaxis_title="Actual next-day ET₀ (mm/day)",
        yaxis_title="Predicted next-day ET₀ (mm/day)",
        legend=dict(orientation="h", yanchor="top", y=-0.2, x=0),
        margin=dict(l=15, r=15, t=55, b=80),
    )
    return fig


# ----------------------------------------------------------------------------- TerraClimate pixels
TC_MODEL_COLORS = {"Seasonal naive": "#d9a66f", "Persistence": "#b7a0dc",
                   "Three-month mean": "#94a3b8", "Gradient boosting": "#79bdb1"}


def pixel_map(frame, col, label, colorscale, selected_site=None, value_range=None, height=560, plain=False):
    """Map of ~4 km TerraClimate pixels coloured by one column; the selected pixel gets a ring.

    plain=True draws lon/lat squares without coastlines, so it works offline (e.g. in a demo room)."""
    valid = frame.dropna(subset=[col])
    kwargs = {"range_color": list(value_range)} if value_range else {}
    if plain:
        fig = px.scatter(valid, x="lon", y="lat", color=col, hover_name="site", color_continuous_scale=colorscale,
                         labels={col: label, "lon": "Longitude (°E)", "lat": "Latitude (°N)"},
                         hover_data={"lat": ":.3f", "lon": ":.3f", col: ":.2f"}, **kwargs)
        fig.update_traces(marker=dict(size=7, symbol="square", opacity=0.95))
        if selected_site is not None:
            chosen = valid[valid.site.eq(selected_site)]
            fig.add_trace(go.Scatter(x=chosen.lon, y=chosen.lat, mode="markers", hoverinfo="skip", showlegend=False,
                marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(color="#0f172a", width=3))))
        fig.update_yaxes(scaleanchor="x", scaleratio=1.17)       # 1 / cos(31 deg): roughly equal ground distance
        fig.update_layout(template="plotly_white", height=height, margin=dict(l=0, r=0, t=10, b=0),
            plot_bgcolor="#f1f5f9", coloraxis_colorbar=dict(title=dict(text=label, side="right"), thickness=14))
        return fig
    fig = px.scatter_geo(valid, lat="lat", lon="lon", color=col, hover_name="site",
                         color_continuous_scale=colorscale, labels={col: label},
                         hover_data={"lat": ":.3f", "lon": ":.3f", col: ":.2f"}, **kwargs)
    fig.update_traces(marker=dict(size=9, symbol="square", opacity=0.95))
    if selected_site is not None:
        chosen = valid[valid.site.eq(selected_site)]
        fig.add_trace(go.Scattergeo(lat=chosen.lat, lon=chosen.lon, mode="markers", hoverinfo="skip",
            showlegend=False, marker=dict(size=20, color="rgba(0,0,0,0)", line=dict(color="#0f172a", width=3))))
    fig.update_geos(projection_type="mercator",
        lataxis_range=[float(valid.lat.min()) - 0.08, float(valid.lat.max()) + 0.08],
        lonaxis_range=[float(valid.lon.min()) - 0.08, float(valid.lon.max()) + 0.08],
        resolution=50, showland=True, landcolor="#f1f5f0", showocean=True, oceancolor="#dceef8",
        showcoastlines=True, coastlinecolor="#94a3b8", showcountries=True)
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=0, r=0, t=10, b=0),
        coloraxis_colorbar=dict(title=dict(text=label, side="right"), thickness=14))
    return fig


def pixel_forecast_chart(predictions, site):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=predictions.target_date, y=predictions.target_def, name="TerraClimate value",
        line=dict(color="#cbd5e1", width=3), hovertemplate="%{y:.1f} mm/month<extra>TerraClimate value</extra>"))
    for name, color in TC_MODEL_COLORS.items():
        fig.add_trace(go.Scatter(x=predictions.target_date, y=predictions[name], name=name, mode="lines",
            line=dict(color=color, width=2), hovertemplate="%{y:.1f} mm/month<extra>" + name + "</extra>"))
    fig.update_layout(title=f"{site}: next-month water deficit, test period")
    style_timeseries(fig, "Water deficit (mm/month)")
    fig.update_xaxes(tickformat="%b %Y")
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
        font=dict(color="#d6deeb"), hoverlabel=dict(bgcolor="#1c2431", font_color="#d6deeb"))
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.16)")
    return fig
