"""dashboard/forecast_views.py -- Predictive Analytics, Virtual Speed, Clustering & What-If Simulator.

Provides interactive views for:
1. Short-Term Horizon (15-120 min) & Daily Macro Demand Forecasts
2. ML Virtual Speed Imputation (expanding visibility from 401 to 4,810 sensors)
3. K-Means Road-Regime Archetypes, Spatial Spillback & Corridor TTI / VHD / CO2
4. Interactive BPR Policy & Capacity Shock Simulator
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.theme import (
    PALETTE_DANGER,
    PALETTE_PRIMARY,
    PALETTE_SECONDARY,
    PALETTE_SUCCESS,
    PALETTE_WARNING,
    SCALE_CONGESTION,
    SCALE_FLOW,
    render_callout,
    render_chart_description,
    render_section_title,
    style_plot,
)
from dashboard.views import _format_district_options, _render_csv_download


def render_short_term_forecast_view(
    forecast_horizons: pd.DataFrame,
    daily_forecast: pd.DataFrame,
    forecast_metrics: dict,
):
    render_section_title(
        "Short-Term Traffic & Macro Demand Forecasting",
        "Walk-forward validated predictions across 15–120 minute horizons and a 30-day forward daily outlook.",
        icon_name="trending-up",
    )

    if forecast_horizons.empty and daily_forecast.empty:
        render_callout(
            "Forecast marts are not generated yet. Run <code>python src/ml/run_all.py</code> after exporting dashboard data.",
            kind="info",
            icon_name="info",
        )
        return

    # --- 1. Short-Term Horizon Evaluation ---
    if not forecast_horizons.empty:
        c1, c2 = st.columns([1.5, 1.5])
        with c1:
            horizons_avail = list(dict.fromkeys(forecast_horizons["horizon"].tolist()))
            sel_h = st.selectbox("Forecast Horizon", horizons_avail, index=min(1, len(horizons_avail) - 1), key="fc_horizon")
        with c2:
            sched = st.radio("Schedule Partition", ["All", "Weekday", "Weekend"], horizontal=True, key="fc_sched")

        df_h = forecast_horizons[forecast_horizons["horizon"] == sel_h].copy()
        if sched != "All":
            df_h = df_h[df_h["is_weekend"] == (sched == "Weekend")]

        h_metrics = (forecast_metrics or {}).get("short_term_horizons", {}).get(sel_h, {})
        spd_m = h_metrics.get("speed", {})
        flw_m = h_metrics.get("flow", {})
        ons_m = h_metrics.get("onset_classifier", {})

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Speed RMSE (Oct–Dec Test)", f"{spd_m.get('rmse', 0.0):.2f} km/h", delta=f"R² = {spd_m.get('r2', 0.0):.3f}")
        m2.metric("Flow RMSE (Oct–Dec Test)", f"{flw_m.get('rmse', 0.0):.1f} veh/h", delta=f"R² = {flw_m.get('r2', 0.0):.3f}")
        m3.metric("Congestion Onset AUC", f"{ons_m.get('roc_auc', 0.5):.3f}", delta=f"F1 = {ons_m.get('f1', 0.0):.3f}")
        m4.metric("Peak Onset Probability", f"{df_h['congestion_onset_prob'].max():.1f}%" if not df_h.empty else "—")

        if not df_h.empty:
            hr_agg = (
                df_h.groupby("hour")[["actual_speed", "pred_speed", "actual_flow", "pred_flow", "actual_cong_pct", "pred_cong_pct", "congestion_onset_prob"]]
                .mean()
                .reset_index()
            )
            col_l, col_r = st.columns(2)
            with col_l:
                fig_spd = go.Figure()
                fig_spd.add_trace(go.Scatter(x=hr_agg["hour"], y=hr_agg["actual_speed"], name="Observed Speed", mode="lines+markers", line=dict(color=PALETTE_PRIMARY, width=2.5)))
                fig_spd.add_trace(go.Scatter(x=hr_agg["hour"], y=hr_agg["pred_speed"], name=f"Predicted ({sel_h})", mode="lines+markers", line=dict(color=PALETTE_WARNING, width=2.5, dash="dash")))
                style_plot(fig_spd, height=330, title=f"Walk-Forward Speed Validation ({sel_h} Ahead)")
                fig_spd.update_xaxes(title_text="Hour of Day", dtick=2)
                fig_spd.update_yaxes(title_text="Speed (km/h)")
                st.plotly_chart(fig_spd, width="stretch")
                render_chart_description("Compares held-out Oct–Dec observed speed against lagged Ridge predictions.")

            with col_r:
                fig_prob = go.Figure()
                fig_prob.add_trace(go.Bar(x=hr_agg["hour"], y=hr_agg["congestion_onset_prob"], name="Onset Prob (%)", marker_color="#A8B8A2"))
                fig_prob.add_trace(go.Scatter(x=hr_agg["hour"], y=hr_agg["actual_cong_pct"], name="Actual Congested %", mode="lines+markers", line=dict(color=PALETTE_DANGER, width=2.5)))
                style_plot(fig_prob, height=330, title=f"Predicted Congestion Onset Risk ({sel_h} Ahead)")
                fig_prob.update_xaxes(title_text="Hour of Day", dtick=2)
                fig_prob.update_yaxes(title_text="Percentage (%)")
                st.plotly_chart(fig_prob, width="stretch")
                render_chart_description("Predicted probability of entering >=15% network congestion vs actual congestion share.")

    # --- 2. Daily Macro Demand Backtest & 30-Day Outlook ---
    if not daily_forecast.empty:
        st.markdown("---")
        render_section_title(
            "Daily Macro Demand Backtest & 30-Day Outlook",
            "Fourier seasonal + day-of-week + Madrid holiday decomposition with 95% residual prediction intervals.",
            icon_name="calendar",
        )
        d_m = (forecast_metrics or {}).get("daily_macro", {}).get("daily_congestion_test", {})
        if d_m:
            k1, k2, k3 = st.columns(3)
            k1.metric("Daily Test MAE", f"{d_m.get('mae', 0.0):.2f} pp")
            k2.metric("Daily Test RMSE", f"{d_m.get('rmse', 0.0):.2f} pp")
            k3.metric("Daily Test R²", f"{d_m.get('r2', 0.0):.3f}")

        df_d = daily_forecast.sort_values("date").copy()
        fig_d = go.Figure()
        fig_d.add_trace(
            go.Scatter(
                x=pd.concat([df_d["date"], df_d["date"][::-1]]),
                y=pd.concat([df_d["ci_upper_cong"], df_d["ci_lower_cong"][::-1]]),
                fill="toself",
                fillcolor="rgba(168, 184, 162, 0.25)",
                line=dict(color="rgba(255,255,255,0)"),
                name="95% Prediction Interval",
            )
        )
        hist_d = df_d[~df_d["is_forecast"]]
        fut_d = df_d[df_d["is_forecast"]]
        fig_d.add_trace(go.Scatter(x=hist_d["date"], y=hist_d["actual_pct_congested"], name="Observed 2024", mode="lines", line=dict(color=PALETTE_PRIMARY, width=1.8)))
        fig_d.add_trace(go.Scatter(x=hist_d["date"], y=hist_d["pred_pct_congested"], name="Model Fit / Test", mode="lines", line=dict(color=PALETTE_SECONDARY, width=1.5, dash="dot")))
        if not fut_d.empty:
            fig_d.add_trace(go.Scatter(x=fut_d["date"], y=fut_d["pred_pct_congested"], name="30-Day Forward Outlook", mode="lines+markers", line=dict(color=PALETTE_DANGER, width=2.2)))

        style_plot(fig_d, height=380, title="2024 Daily Network Congestion: Walk-Forward Backtest + 30-Day Outlook")
        fig_d.update_yaxes(title_text="Congested Share (%)")
        st.plotly_chart(fig_d, width="stretch")
        _render_csv_download(df_d, "daily_congestion_forecast.csv", key="dl_daily_fc")


def render_virtual_speed_view(virtual_net: pd.DataFrame, virtual_metrics: dict, sensor_limit: int):
    render_section_title(
        "ML Virtual Speed Imputation (100% Network Coverage)",
        "Predicts speed and congestion across flow-only loop detectors using spatial-CV models trained on metered stations.",
        icon_name="compass",
    )

    if virtual_net.empty:
        render_callout(
            "Virtual speed table unavailable. Run <code>python src/ml/virtual_speed.py</code> to generate it.",
            kind="info",
            icon_name="info",
        )
        return

    reg_cv = (virtual_metrics or {}).get("speed_regression_cv", {})
    clf_cv = (virtual_metrics or {}).get("congestion_hotspot_cv", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Network Sensors", f"{len(virtual_net):,}")
    c2.metric("ML-Imputed Stations", f"{int((virtual_net['speed_source'] == 'ML Imputed').sum()):,}")
    c3.metric("5-Fold Spatial CV RMSE", f"{reg_cv.get('rmse', virtual_net['uncertainty_rmse_kmh'].mean()):.2f} km/h", delta=f"R² = {reg_cv.get('r2', 0.0):.3f}")
    c4.metric("Hotspot Classifier AUC", f"{clf_cv.get('roc_auc', 0.5):.3f}")

    f1, f2 = st.columns([2, 1])
    with f1:
        src_filter = st.radio(
            "Sensor Coverage Mode",
            ["All Sensors (Direct + ML Imputed)", "Direct Metered Only", "ML Imputed Only"],
            horizontal=True,
            key="vs_source_mode",
        )
    with f2:
        dist_opts = _format_district_options(virtual_net["district"]) if "district" in virtual_net.columns else ["All Districts"]
        sel_dist = st.selectbox("District", dist_opts, key="vs_dist")

    df = virtual_net.copy()
    if src_filter == "Direct Metered Only":
        df = df[df["speed_source"] == "Direct Metered"]
    elif src_filter == "ML Imputed Only":
        df = df[df["speed_source"] == "ML Imputed"]
    if sel_dist != "All Districts" and "district" in df.columns:
        df = df[df["district"] == sel_dist]

    if df.empty:
        render_callout("No sensors match the selected coverage mode and district.", kind="info", icon_name="info")
        return

    map_df = df.dropna(subset=["latitude", "longitude"]).sort_values("unified_pct_congested", ascending=False).head(max(sensor_limit * 10, 400)).copy()
    if not map_df.empty:
        map_df["marker_size"] = map_df["unified_pct_congested"].clip(lower=2.0)
        fig_map = px.scatter_map(
            map_df,
            lat="latitude",
            lon="longitude",
            color="unified_pct_congested",
            size="marker_size",
            size_max=13,
            hover_name="sensor_id",
            hover_data={
                "speed_source": True,
                "osm_name": True,
                "effective_speed": ":.1f",
                "virtual_ref_speed": ":.1f",
                "unified_pct_congested": ":.2f",
                "marker_size": False,
            },
            color_continuous_scale=SCALE_CONGESTION,
            zoom=11.0,
            map_style="carto-positron",
        )
        fig_map.update_layout(margin=dict(l=0, r=0, t=36, b=0), height=480, title=f"Madrid City-Wide Congestion Map ({len(map_df):,} stations shown)")
        st.plotly_chart(fig_map, width="stretch")

    fig_hist = px.histogram(
        df,
        x="effective_speed",
        color="speed_source",
        nbins=30,
        barmode="overlay",
        color_discrete_sequence=[PALETTE_PRIMARY, PALETTE_SECONDARY],
        labels={"effective_speed": "Effective Mean Speed (km/h)", "speed_source": "Source"},
    )
    style_plot(fig_hist, height=300, title="Speed Distribution: Direct Metered vs ML-Imputed Stations")
    st.plotly_chart(fig_hist, width="stretch")

    top_tbl = df.sort_values("unified_pct_congested", ascending=False).head(sensor_limit)
    st.dataframe(
        top_tbl[["sensor_id", "osm_name", "district", "speed_source", "effective_speed", "virtual_ref_speed", "unified_pct_congested", "unified_pct_heavy"]],
        width="stretch",
        hide_index=True,
    )
    _render_csv_download(top_tbl, "virtual_speed_network_top.csv", key="dl_vs")


def render_clustering_and_spillback_view(
    clusters: pd.DataFrame,
    cluster_profiles: pd.DataFrame,
    spillback_edges: pd.DataFrame,
    corridor_metrics: pd.DataFrame,
    sensor_limit: int,
):
    render_section_title(
        "Corridor Archetypes, Spatial Spillback & Travel Time Impact",
        "Unsupervised K-Means road regimes, k-NN bottleneck spillover, and corridor Delay (VHD) / CO₂ footprint.",
        icon_name="layers",
    )

    if clusters.empty and spillback_edges.empty and corridor_metrics.empty:
        render_callout("Clustering and spatial spillback marts are unavailable.", kind="info", icon_name="info")
        return

    if not cluster_profiles.empty and not clusters.empty:
        c_l, c_r = st.columns([1.4, 1])
        with c_l:
            fig_prof = px.line(
                cluster_profiles,
                x="hour",
                y="flow_share_pct",
                color="archetype",
                markers=True,
                color_discrete_sequence=[PALETTE_PRIMARY, PALETTE_DANGER, PALETTE_SECONDARY, PALETTE_WARNING, PALETTE_SUCCESS, "#0D9488"],
                labels={"hour": "Hour of Day", "flow_share_pct": "Share of Daily Flow (%)", "archetype": "Archetype"},
            )
            style_plot(fig_prof, height=340, title="Discovered K-Means Diurnal Road Archetypes")
            fig_prof.update_xaxes(dtick=2)
            st.plotly_chart(fig_prof, width="stretch")
        with c_r:
            summary_c = (
                clusters.groupby("archetype")
                .agg(
                    Sensors=("sensor_id", "count"),
                    Mean_Speed=("effective_speed", "mean"),
                    Congested_Pct=("pct_congested", "mean"),
                )
                .round(1)
                .reset_index()
                .sort_values("Sensors", ascending=False)
            )
            st.markdown("**Archetype Summary**")
            st.dataframe(summary_c, width="stretch", hide_index=True)

    if not corridor_metrics.empty:
        st.markdown("---")
        render_section_title(
            "Corridor Travel Time Index (TTI), Delay & Excess CO₂",
            "Aggregates contiguous sensors per named road to estimate Travel Time Index, daily Vehicle-Hours of Delay, and CO₂ impact.",
            icon_name="gauge",
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Evaluated Named Corridors", f"{len(corridor_metrics):,}")
        m2.metric("Total Daily Delay (VHD)", f"{corridor_metrics['daily_vhd'].sum():,.0f} veh-hrs")
        m3.metric("Est. Excess CO₂ / Day", f"{corridor_metrics['daily_excess_co2_kg'].sum() / 1000.0:,.1f} tonnes")

        top_corr = corridor_metrics.head(sensor_limit)
        fig_tti = px.scatter(
            top_corr,
            x="tti",
            y="daily_vhd",
            size="mean_flow_veh_h",
            color="pct_congested",
            hover_name="osm_name",
            hover_data=["sensor_count", "corridor_km", "free_flow_kmh", "actual_kmh", "daily_excess_co2_kg"],
            color_continuous_scale=SCALE_CONGESTION,
            labels={"tti": "Travel Time Index (Free-Flow / Actual)", "daily_vhd": "Daily Vehicle-Hours of Delay"},
        )
        style_plot(fig_tti, height=340, title=f"Top {len(top_corr)} High-Delay Corridors: TTI vs Daily Delay")
        st.plotly_chart(fig_tti, width="stretch")
        st.dataframe(
            top_corr[["osm_name", "district", "sensor_count", "corridor_km", "tti", "pti", "daily_vhd", "daily_excess_co2_kg"]],
            width="stretch",
            hide_index=True,
        )
        _render_csv_download(top_corr, "corridor_tti_vhd_co2.csv", key="dl_corr_metrics")

    if not spillback_edges.empty:
        st.markdown("---")
        render_section_title(
            "Spatial Bottleneck Spillback Pairs (≤ 1.2 km)",
            "Quantifies diurnal synchronization and 1-hour lag correlation between congested hubs and nearby sensors.",
            icon_name="activity",
        )
        top_edges = spillback_edges.head(sensor_limit)
        st.dataframe(
            top_edges[["source_sensor", "source_road", "neighbor_sensor", "neighbor_road", "distance_m", "diurnal_sync_r", "lag_1h_spillback_r", "spillback_risk_score"]],
            width="stretch",
            hide_index=True,
        )
        _render_csv_download(top_edges, "spatial_spillback_edges.csv", key="dl_spillback")


def render_what_if_simulator_view(cap: pd.DataFrame, virtual_net: pd.DataFrame, corridor_metrics: pd.DataFrame):
    render_section_title(
        "Interactive 'What-If' Policy & Capacity Shock Simulator",
        "Simulate demand shifts, lane closures, and threshold adjustments using the Bureau of Public Roads (BPR) speed-flow curve.",
        icon_name="sliders",
    )

    base_df = virtual_net.copy() if not virtual_net.empty else cap.copy()
    if base_df.empty:
        render_callout("Insufficient network tables for policy simulation.", kind="info", icon_name="info")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        demand_delta_pct = st.slider("Demand Change (%)", -30, 40, 10, 5, key="sim_demand")
    with c2:
        cap_drop_pct = st.slider("Capacity Reduction (Lane Closure %)", 0, 40, 0, 5, key="sim_cap_drop")
    with c3:
        road_scope = st.selectbox("Target Road Class", ["All Roads", "M30 Only", "URB Only"], key="sim_scope")

    sim = base_df.copy()
    if road_scope == "M30 Only" and "element_type" in sim.columns:
        sim = sim[sim["element_type"] == "M30"]
    elif road_scope == "URB Only" and "element_type" in sim.columns:
        sim = sim[sim["element_type"] == "URB"]

    if sim.empty:
        render_callout("No sensors match the selected road class.", kind="info")
        return

    lanes = sim["lanes"].fillna(2.0).clip(lower=1.0) if "lanes" in sim.columns else 2.0
    if "capacity" in sim.columns:
        base_cap = sim["capacity"].fillna(lanes * 1800.0).clip(lower=400.0)
    else:
        base_cap = (lanes * 1800.0).clip(lower=400.0)

    base_flow = sim["mean_flow"].fillna(250.0).clip(lower=0.0) if "mean_flow" in sim.columns else pd.Series(250.0, index=sim.index)
    ff_speed = (
        sim["virtual_ref_speed"]
        if "virtual_ref_speed" in sim.columns
        else sim.get("ref_speed", pd.Series(55.0, index=sim.index))
    ).fillna(55.0).clip(lower=20.0)
    base_speed = (
        sim["effective_speed"]
        if "effective_speed" in sim.columns
        else ff_speed * 0.88
    ).fillna(48.0).clip(lower=5.0)

    # BPR link performance: v_sim = v_ff / (1 + 0.15 * (v/c)^4)
    sim_flow = base_flow * (1.0 + demand_delta_pct / 100.0)
    sim_cap = (base_cap * (1.0 - cap_drop_pct / 100.0)).clip(lower=200.0)
    vc_base = (base_flow / base_cap).clip(0.0, 2.0)
    vc_sim = (sim_flow / sim_cap).clip(0.0, 2.5)

    bpr_base = ff_speed / (1.0 + 0.15 * (vc_base ** 4))
    bpr_sim = ff_speed / (1.0 + 0.15 * (vc_sim ** 4))
    speed_delta_ratio = (bpr_sim / bpr_base.clip(lower=1.0)).clip(0.25, 1.35)
    sim_speed = (base_speed * speed_delta_ratio).clip(lower=5.0, upper=ff_speed * 1.1)

    base_cong_share = (
        sim["unified_pct_congested"].mean()
        if "unified_pct_congested" in sim.columns
        else float((vc_base >= 0.75).mean() * 100.0)
    )
    sim_overload_pct = float((vc_sim >= 0.85).mean() * 100.0)
    base_overload_pct = float((vc_base >= 0.85).mean() * 100.0)

    # Delay & CO2 change across 1 km nominal segment per station
    vhd_base = float(np.sum(base_flow * 24.0 * np.maximum(0.0, (1.0 / base_speed) - (1.0 / ff_speed))))
    vhd_sim = float(np.sum(sim_flow * 24.0 * np.maximum(0.0, (1.0 / sim_speed) - (1.0 / ff_speed))))
    co2_delta_t = (vhd_sim - vhd_base) * 1.85 / 1000.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Simulated Mean Speed", f"{sim_speed.mean():.1f} km/h", delta=f"{sim_speed.mean() - base_speed.mean():+.1f} km/h")
    k2.metric("Mean v/c Saturation", f"{(vc_sim.mean() * 100):.1f}%", delta=f"{(vc_sim.mean() - vc_base.mean()) * 100:+.1f} pp", delta_color="inverse")
    k3.metric("Saturated Links (v/c ≥ 85%)", f"{sim_overload_pct:.1f}%", delta=f"{sim_overload_pct - base_overload_pct:+.1f} pp", delta_color="inverse")
    k4.metric("Daily Delay / CO₂ Delta", f"{vhd_sim - vhd_base:+,.0f} VHD", delta=f"{co2_delta_t:+.2f} t CO₂/day", delta_color="inverse")

    comp = pd.DataFrame({
        "Scenario": ["Baseline (2024)", f"Simulated ({demand_delta_pct:+d}% flow, -{cap_drop_pct}% cap)"],
        "Mean Speed (km/h)": [round(float(base_speed.mean()), 2), round(float(sim_speed.mean()), 2)],
        "Mean Saturation (%)": [round(float(vc_base.mean() * 100.0), 2), round(float(vc_sim.mean() * 100.0), 2)],
        "Daily VHD (1km/station)": [round(vhd_base, 1), round(vhd_sim, 1)],
    })
    fig_sim = px.bar(
        comp,
        x="Scenario",
        y=["Mean Speed (km/h)", "Mean Saturation (%)"],
        barmode="group",
        color_discrete_sequence=[PALETTE_PRIMARY, PALETTE_DANGER],
    )
    style_plot(fig_sim, height=320, title=f"Policy Shock Impact ({road_scope} · {len(sim):,} stations)")
    st.plotly_chart(fig_sim, width="stretch")
    render_callout(
        f"<strong>Scenario Takeaway:</strong> Under <code>{demand_delta_pct:+d}%</code> demand and <code>-{cap_drop_pct}%</code> capacity on <strong>{road_scope}</strong> "
        f"(baseline network congestion {base_cong_share:.1f}%), mean speed shifts by <strong>{sim_speed.mean() - base_speed.mean():+.1f} km/h</strong> "
        f"and estimated network CO₂ changes by <strong>{co2_delta_t:+.2f} tonnes/day</strong>.",
        kind="note",
        icon_name="zap",
    )
