"""dashboard/views.py -- Modular view components for the GO-MO Traffic Intelligence dashboard.

Production-grade views with complete interactive filtering, zero-division and
empty-state guards, proper index alignment, and standardized Plotly theming.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.theme import (
    lucide_icon,
    style_plot,
    render_section_title,
    render_callout,
    render_chart_description,
    SCALE_CONGESTION,
    SCALE_FLOW,
    SCALE_UTILIZATION,
    SCALE_VIRIDIS_CLEAN,
    PALETTE_PRIMARY,
    PALETTE_SECONDARY,
    PALETTE_DANGER,
    PALETTE_WARNING,
    PALETTE_SUCCESS,
)


def _render_csv_download(df: pd.DataFrame, filename: str, label: str = "Export Filtered CSV", key: str = None):
    """Render a clean CSV download button for any dataframe."""
    if df.empty:
        return
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=label,
        data=csv_bytes,
        file_name=filename,
        mime="text/csv",
        key=key,
    )


def _format_district_options(series: pd.Series) -> list:
    """Return sorted integer district options with 'All Districts' first."""
    vals = sorted({int(d) for d in series.dropna().unique()})
    return ["All Districts"] + vals


# ==============================================================================
# 1. CONGESTION PERSISTENCE VIEW
# ==============================================================================
def render_persistence_view(ep_summary: pd.DataFrame, ep_top: pd.DataFrame, sensor_limit: int):
    render_section_title(
        "Congestion Persistence & Duration Analysis",
        "Quantifies recurring congestion duration, episode counts, and persistent corridor bottlenecks across 15-minute intervals.",
        icon_name="clock",
    )

    f1, f2 = st.columns([1, 2])
    with f1:
        dist_opts = _format_district_options(ep_summary["district"]) if "district" in ep_summary.columns else ["All Districts"]
        sel_dist = st.selectbox("Filter by District", dist_opts, key="persist_dist")
    with f2:
        search_q = st.text_input("Search Sensor ID or Road Name", "", placeholder="e.g. 6843 or M-30", key="persist_search").strip().lower()

    df = ep_summary.copy()
    if sel_dist != "All Districts" and "district" in df.columns:
        df = df[df["district"] == sel_dist]
    if search_q:
        mask = df["sensor_id"].astype(str).str.lower().str.contains(search_q, na=False)
        if "osm_name" in df.columns:
            mask = mask | df["osm_name"].astype(str).str.lower().str.contains(search_q, na=False)
        df = df[mask]

    if df.empty:
        render_callout("No persistent bottleneck sensors match the current district or search filter.", kind="info", icon_name="info")
        return

    c1, c2, c3, c4 = st.columns(4)
    tot_episodes = int(df["episode_count"].sum())
    tot_hours = df["total_congested_hours"].sum()
    avg_dur = df["avg_episode_min"].mean()
    max_dur = df["max_episode_min"].max()

    c1.metric("Congestion Episodes", f"{tot_episodes:,}")
    c2.metric("Cumulative Congested Time", f"{tot_hours:,.0f} hrs")
    c3.metric("Mean Episode Duration", f"{avg_dur:.1f} min")
    c4.metric("Maximum Single Streak", f"{max_dur / 60:.1f} hrs")

    top_persistent = df.sort_values("total_congested_hours", ascending=False).head(sensor_limit).copy()
    top_persistent["sensor_label"] = top_persistent["sensor_id"].astype(str)

    fig = px.bar(
        top_persistent,
        x="total_congested_hours",
        y="sensor_label",
        orientation="h",
        color="avg_episode_min",
        color_continuous_scale=SCALE_CONGESTION,
        hover_data=["osm_name", "district", "episode_count", "worst_ratio", "pct_observed_time_congested"],
        labels={"total_congested_hours": "Congested Hours (2024)", "sensor_label": "Sensor ID", "avg_episode_min": "Mean Episode (min)"},
    )
    style_plot(fig, height=max(380, len(top_persistent) * 24), title=f"Top {len(top_persistent)} Persistent Bottlenecks by Cumulative Congested Hours")
    fig.update_yaxes(autorange="reversed", type="category")
    st.plotly_chart(fig, width="stretch")
    render_chart_description(
        "Ranks the top sensors by total cumulative hours spent in moderate or heavy congestion across 2024, "
        "distinguishing chronic bottlenecks from brief transient delays."
    )

    st.markdown(f"**Bottleneck Summary Table (Top {len(top_persistent)} Sensors)**")
    display_cols = ["sensor_id", "osm_name", "district", "episode_count", "total_congested_hours", "avg_episode_min", "max_episode_min", "pct_observed_time_congested", "worst_ratio"]
    table_df = top_persistent[display_cols].rename(columns={
        "sensor_id": "Sensor ID",
        "osm_name": "Road Segment",
        "district": "District",
        "episode_count": "Episodes",
        "total_congested_hours": "Congested (hrs)",
        "avg_episode_min": "Mean (min)",
        "max_episode_min": "Max (min)",
        "pct_observed_time_congested": "% Observed Congested",
        "worst_ratio": "Worst Speed Ratio",
    })
    st.dataframe(table_df, width="stretch")
    _render_csv_download(table_df, "persistent_bottlenecks.csv", key="dl_persist")

    with st.expander("Record Congestion Episodes Log (Longest Continuous Streaks)"):
        render_callout("Missing telemetry intervals produce explicit episode breaks; streaks reflect continuous 15-minute congested slots.", kind="info", icon_name="info")
        ep_filtered = ep_top[ep_top["sensor_id"].isin(df["sensor_id"])] if sel_dist != "All Districts" or search_q else ep_top
        st.dataframe(ep_filtered.head(50), width="stretch")


# ==============================================================================
# 2. HOTSPOT EVOLUTION VIEW
# ==============================================================================
def render_hotspot_evolution_view(sm: pd.DataFrame, ep_summary: pd.DataFrame, months: list, sensor_limit: int, min_eval: int = 0):
    render_section_title(
        "Spatial Hotspot & Network Evolution",
        "Geographic progression of critical bottlenecks across Madrid arterial corridors.",
        icon_name="map-pin",
    )

    s_m = sm[sm.month.isin(months)].copy()

    col1, col2, col3 = st.columns([2, 2, 1.5])
    with col1:
        rank_metric = st.selectbox(
            "Ranking Metric",
            ["Congestion Share (%)", "Heavy Congestion (%)", "Total Congested Hours"],
            index=0,
            key="hotspot_metric",
        )
    with col2:
        slider_opts = ["All Selected"] + [f"Month {m}" for m in sorted(months)]
        if st.session_state.get("hotspot_month_slider") not in slider_opts:
            st.session_state["hotspot_month_slider"] = "All Selected"
        month_slider = st.select_slider(
            "Temporal Progression (Month Window)",
            options=slider_opts,
            key="hotspot_month_slider",
        )
    with col3:
        dist_opts = _format_district_options(s_m["district"]) if "district" in s_m.columns else ["All Districts"]
        sel_dist = st.selectbox("District", dist_opts, key="hotspot_dist")

    if month_slider != "All Selected":
        target_m = int(month_slider.split()[1])
        s_m = s_m[s_m.month == target_m]
        effective_min_eval = max(0, min_eval // max(len(months), 1))
    else:
        effective_min_eval = min_eval

    if sel_dist != "All Districts" and "district" in s_m.columns:
        s_m = s_m[s_m["district"] == sel_dist]

    if s_m.empty:
        render_callout("No spatial records match the selected month and district filters.", kind="info", icon_name="info")
        return

    s_geo = s_m.groupby("sensor_id").agg(
        n_eval=("n_eval", "sum"),
        n_mod=("n_mod", "sum"),
        n_heavy=("n_heavy", "sum"),
        lat=("lat", "first") if "lat" in s_m.columns else ("sensor_id", "first"),
        lon=("lon", "first") if "lon" in s_m.columns else ("sensor_id", "first"),
        district=("district", "first") if "district" in s_m.columns else ("sensor_id", "first"),
    ).reset_index()

    s_geo = s_geo[s_geo["n_eval"] >= effective_min_eval].copy()
    if s_geo.empty:
        render_callout(
            f"No sensors meet the minimum evaluated threshold (≥ {effective_min_eval:,} intervals) for this window. Adjust the sidebar slider.",
            kind="alert",
            icon_name="alert-circle",
        )
        return

    s_geo["pct_congested"] = 100.0 * (s_geo["n_mod"] + s_geo["n_heavy"]) / s_geo["n_eval"].clip(lower=1)
    s_geo["pct_heavy"] = 100.0 * s_geo["n_heavy"] / s_geo["n_eval"].clip(lower=1)

    if not ep_summary.empty:
        s_geo = s_geo.merge(ep_summary[["sensor_id", "total_congested_hours", "osm_name"]], on="sensor_id", how="left")
    else:
        s_geo["total_congested_hours"] = 0.0
        s_geo["osm_name"] = "Unknown"
    s_geo["total_congested_hours"] = s_geo["total_congested_hours"].fillna(0.0)

    metric_col = "pct_congested"
    if rank_metric == "Heavy Congestion (%)":
        metric_col = "pct_heavy"
    elif rank_metric == "Total Congested Hours":
        metric_col = "total_congested_hours"

    top_hotspots = s_geo.sort_values(metric_col, ascending=False).head(sensor_limit).copy()
    top_hotspots["marker_size"] = top_hotspots[metric_col].fillna(0).clip(lower=0.5)

    if "lat" in top_hotspots.columns and top_hotspots["lat"].notna().any():
        map_data = top_hotspots[top_hotspots["lat"].notna() & top_hotspots["lon"].notna()].copy()
        fig = px.scatter_map(
            map_data,
            lat="lat",
            lon="lon",
            color=metric_col,
            size="marker_size",
            size_max=16,
            hover_name="sensor_id",
            hover_data={
                "osm_name": True,
                "district": True,
                "pct_congested": ":.2f",
                "pct_heavy": ":.2f",
                "total_congested_hours": ":.1f",
                "marker_size": False,
            },
            color_continuous_scale=SCALE_CONGESTION,
            zoom=11.2,
            map_style="carto-positron",
        )
        fig.update_layout(
            margin=dict(l=0, r=0, t=36, b=0),
            height=540,
            title=dict(
                text=f"Madrid Spatial Bottlenecks: {rank_metric} ({month_slider})",
                font=dict(family="Inter, sans-serif", size=13.5, color="#0F172A", weight=600),
                x=0.01,
                y=0.98,
            ),
        )
        st.plotly_chart(fig, width="stretch")
        render_chart_description(
            "Geospatial map of Madrid traffic stations sized and colored by congestion or heavy-gridlock intensity "
            "within the selected month window, highlighting M-30 and central arterial clusters."
        )
    else:
        render_callout("No spatial geographic coordinates found for the selected sensor subset.", kind="alert", icon_name="alert-circle")

    st.markdown(f"**Spatial Hotspot Audit Table (Top {len(top_hotspots)} Corridors)**")
    table_df = top_hotspots[["sensor_id", "osm_name", "district", "n_eval", "pct_congested", "pct_heavy", "total_congested_hours"]].rename(columns={
        "sensor_id": "Sensor ID",
        "osm_name": "Road Segment",
        "district": "District",
        "n_eval": "Evaluated Slots",
        "pct_congested": "Congested %",
        "pct_heavy": "Heavy %",
        "total_congested_hours": "Congested (hrs)",
    })
    st.dataframe(table_df, width="stretch")
    _render_csv_download(table_df, "spatial_hotspots.csv", key="dl_hotspots")


# ==============================================================================
# 3. CONGESTION CALENDAR VIEW
# ==============================================================================
def render_congestion_calendar_view(daily: pd.DataFrame, months: list, calendar_impact: pd.DataFrame = None):
    render_section_title(
        "Network Congestion Calendar",
        "Daily Madrid traffic intensity heatmap across 366 observation days of 2024.",
        icon_name="calendar",
    )

    df = daily[daily.month.isin(months)].copy()
    if df.empty:
        render_callout("No daily congestion records available for the selected months.", kind="info", icon_name="info")
        return

    busiest = df.sort_values("pct_congested", ascending=False).iloc[0]
    calmest = df.sort_values("pct_congested", ascending=True).iloc[0]
    wkday_mean = df[~df["is_weekend"]]["pct_congested"].mean()
    wkend_mean = df[df["is_weekend"]]["pct_congested"].mean()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Peak Day", pd.Timestamp(busiest["date"]).strftime("%b %d"), delta=f"{busiest['pct_congested']:.2f}% congested", delta_color="inverse")
    k2.metric("Calmest Day", pd.Timestamp(calmest["date"]).strftime("%b %d"), delta=f"{calmest['pct_congested']:.2f}% congested", delta_color="normal")
    k3.metric("Daily Mean Congestion", f"{df['pct_congested'].mean():.2f}%")
    if pd.notna(wkday_mean) and pd.notna(wkend_mean):
        k4.metric("Weekday vs Weekend", f"{wkday_mean:.1f}% vs {wkend_mean:.1f}%")
    else:
        k4.metric("Evaluated Days", f"{len(df):,}")

    metric_option = st.radio(
        "Calendar Metric",
        ["Congestion Share (%)", "Congested Sensor-Hours", "Mean Speed (km/h)", "Mean Flow (veh/h)"],
        horizontal=True,
        key="cal_metric",
    )

    val_map = {
        "Congestion Share (%)": "pct_congested",
        "Congested Sensor-Hours": "congested_sensor_hours",
        "Mean Speed (km/h)": "mean_speed",
        "Mean Flow (veh/h)": "mean_flow",
    }
    target_val = val_map[metric_option]

    pivot = df.pivot(index="month", columns="day", values=target_val)

    fig = px.imshow(
        pivot,
        labels=dict(x="Day of Month", y="Month", color=metric_option),
        x=[f"{d}" for d in pivot.columns],
        y=[f"Month {m:02d}" for m in pivot.index],
        color_continuous_scale=SCALE_CONGESTION if "Speed" not in metric_option else SCALE_VIRIDIS_CLEAN,
        aspect="auto",
    )
    style_plot(fig, height=420, title=f"Daily Network Matrix: {metric_option}")
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, width="stretch")
    render_chart_description(
        "Calendar heatmap plotting daily network behavior across all 12 months and 31 days of 2024, "
        "visually exposing the August holiday lull and the September–October commuter surge."
    )

    render_callout(
        f"<strong>Window Summary:</strong> Across the {len(df)} selected days, congestion peaked on "
        f"<strong>{pd.Timestamp(busiest['date']).strftime('%A, %B %d')}</strong> ({busiest['pct_congested']:.2f}%) "
        f"and reached its minimum on <strong>{pd.Timestamp(calmest['date']).strftime('%A, %B %d')}</strong> ({calmest['pct_congested']:.2f}%).",
        kind="note",
        icon_name="info",
    )

    if calendar_impact is not None and not calendar_impact.empty and "calendar_regime" in calendar_impact.columns:
        ci = calendar_impact[calendar_impact["month"].isin(months)].copy()
        if not ci.empty:
            reg_sum = (
                ci.groupby("calendar_regime")
                .agg(
                    days=("date", "count"),
                    mean_cong_pct=("pct_congested", "mean"),
                    mean_flow=("mean_flow", "mean"),
                    mean_speed=("mean_speed", "mean"),
                )
                .round(2)
                .reset_index()
                .sort_values("mean_cong_pct", ascending=False)
            )
            fig_reg = px.bar(
                reg_sum,
                x="calendar_regime",
                y="mean_cong_pct",
                color="mean_flow",
                color_continuous_scale=SCALE_FLOW,
                labels={"calendar_regime": "Madrid Calendar Regime", "mean_cong_pct": "Mean Congestion (%)", "mean_flow": "Flow (veh/h)"},
            )
            style_plot(fig_reg, height=300, title="Madrid Calendar & Public Holiday Congestion Comparison")
            st.plotly_chart(fig_reg, width="stretch")


# ==============================================================================
# 4. CAPACITY UTILIZATION VIEW
# ==============================================================================
def render_capacity_utilization_view(cap: pd.DataFrame, sensor_limit: int):
    render_section_title(
        "Road Capacity & Network Saturation",
        "Compares empirical flow rates against theoretical highway capacity and critical baseline thresholds.",
        icon_name="layers",
    )

    render_callout(
        "<strong>Methodology:</strong> Theoretical capacity is defined as <code>lanes × 1,800 veh/h</code> (HCM standard). "
        "Empirical saturation utilizes <code>occ_crit_flow</code>. Capacity utilization is an analytical ratio describing relative corridor volume.",
        kind="note",
        icon_name="info",
    )

    calculable = cap[cap.is_calculable].copy()
    f1, f2 = st.columns(2)
    with f1:
        dist_opts = _format_district_options(calculable["district"]) if "district" in calculable.columns else ["All Districts"]
        sel_dist = st.selectbox("Filter by District", dist_opts, key="cap_dist")
    with f2:
        elem_opts = ["All Road Types"] + sorted([str(e) for e in calculable["element_type"].dropna().unique()]) if "element_type" in calculable.columns else ["All Road Types"]
        sel_elem = st.selectbox("Road Classification", elem_opts, key="cap_elem")

    if sel_dist != "All Districts":
        calculable = calculable[calculable["district"] == sel_dist]
    if sel_elem != "All Road Types":
        calculable = calculable[calculable["element_type"] == sel_elem]

    if calculable.empty:
        render_callout("No calculable sensors match the selected district and road classification.", kind="info", icon_name="info")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Evaluated Sensors", f"{len(calculable):,} / {len(cap):,}")
    c2.metric("Mean Network Utilization", f"{calculable['mean_utilization_pct'].mean():.1f}%")
    c3.metric("Peak Corridor Utilization", f"{calculable['peak_utilization_pct'].mean():.1f}%")
    high_util = int((calculable["peak_utilization_pct"] >= 80.0).sum())
    c4.metric("High-Load Corridors (≥80%)", f"{high_util:,}")

    top_cap = calculable.sort_values("peak_utilization_pct", ascending=False).head(sensor_limit).copy()
    top_cap["sensor_label"] = top_cap["sensor_id"].astype(str)

    fig = px.bar(
        top_cap,
        x="peak_utilization_pct",
        y="sensor_label",
        orientation="h",
        color="mean_utilization_pct",
        color_continuous_scale=SCALE_UTILIZATION,
        hover_data=["osm_name", "district", "lanes", "capacity", "mean_flow", "peak_flow"],
        labels={"peak_utilization_pct": "Peak Utilization (%)", "sensor_label": "Sensor ID", "mean_utilization_pct": "Mean Util (%)"},
    )
    style_plot(fig, height=max(380, len(top_cap) * 24), title=f"Top {len(top_cap)} Corridors by Peak Capacity Utilization")
    fig.update_yaxes(autorange="reversed", type="category")
    st.plotly_chart(fig, width="stretch")
    render_chart_description(
        "Compares observed peak hourly flow against theoretical lane capacity (1,800 veh/h per lane) "
        "to pinpoint road segments operating near or above saturation (>85% utilization)."
    )

    st.markdown("**District-Level Capacity & Lane Aggregate**")
    dist_cap = calculable.dropna(subset=["district"]).groupby("district").agg(
        sensor_count=("sensor_id", "count"),
        avg_lanes=("lanes", "mean"),
        avg_mean_util=("mean_utilization_pct", "mean"),
        avg_peak_util=("peak_utilization_pct", "mean"),
    ).reset_index().sort_values("avg_peak_util", ascending=False)
    dist_cap["district"] = dist_cap["district"].astype(int)

    dist_table = dist_cap.rename(columns={
        "district": "District",
        "sensor_count": "Sensors",
        "avg_lanes": "Mean Lanes",
        "avg_mean_util": "Mean Utilization (%)",
        "avg_peak_util": "Peak Utilization (%)",
    }).round(1)
    st.dataframe(dist_table, width="stretch")
    _render_csv_download(dist_table, "district_capacity_utilization.csv", key="dl_cap")


# ==============================================================================
# 5. TRAFFIC EFFICIENCY INDEX VIEW
# ==============================================================================
def render_traffic_efficiency_view(eff: pd.DataFrame, sensor_limit: int):
    render_section_title(
        "Traffic Efficiency Index (TEI)",
        "Composite corridor performance score combining speed stability, congestion freedom, and capacity balance.",
        icon_name="gauge",
    )

    st.markdown("""
    $$\\text{TEI} = 0.40 \\times \\text{Speed Score} + 0.35 \\times \\text{Congestion Freedom Score} + 0.25 \\times \\text{Capacity Balance Score}$$
    """)

    valid_eff = eff[eff.traffic_efficiency_index.notna()].copy()
    dist_opts = _format_district_options(valid_eff["district"]) if "district" in valid_eff.columns else ["All Districts"]
    sel_dist = st.selectbox("Filter by District", dist_opts, key="tei_dist")
    if sel_dist != "All Districts":
        valid_eff = valid_eff[valid_eff["district"] == sel_dist]

    if valid_eff.empty:
        render_callout("No TEI records match the selected district.", kind="info", icon_name="info")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Evaluated Corridors", f"{len(valid_eff):,}")
    k2.metric("Mean TEI Score", f"{valid_eff['traffic_efficiency_index'].mean():.1f}")
    k3.metric("High Efficiency (≥80)", f"{int((valid_eff['traffic_efficiency_index'] >= 80).sum()):,}")
    k4.metric("Low Efficiency (<50)", f"{int((valid_eff['traffic_efficiency_index'] < 50).sum()):,}")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Highest Efficiency Corridors**")
        top_eff = valid_eff.sort_values("traffic_efficiency_index", ascending=False).head(sensor_limit)
        st.dataframe(
            top_eff[["sensor_id", "osm_name", "district", "traffic_efficiency_index", "mean_speed", "pct_congested"]].rename(columns={
                "sensor_id": "Sensor ID",
                "osm_name": "Road Segment",
                "district": "District",
                "traffic_efficiency_index": "TEI Score (0-100)",
                "mean_speed": "Speed (km/h)",
                "pct_congested": "Congested %",
            }),
            width="stretch",
        )

    with col2:
        st.markdown("**Lowest Efficiency / Friction Corridors**")
        low_eff = valid_eff.sort_values("traffic_efficiency_index", ascending=True).head(sensor_limit)
        st.dataframe(
            low_eff[["sensor_id", "osm_name", "district", "traffic_efficiency_index", "mean_speed", "pct_congested"]].rename(columns={
                "sensor_id": "Sensor ID",
                "osm_name": "Road Segment",
                "district": "District",
                "traffic_efficiency_index": "TEI Score (0-100)",
                "mean_speed": "Speed (km/h)",
                "pct_congested": "Congested %",
            }),
            width="stretch",
        )

    fig = px.histogram(
        valid_eff,
        x="traffic_efficiency_index",
        nbins=28,
        color_discrete_sequence=[PALETTE_PRIMARY],
        labels={"traffic_efficiency_index": "Traffic Efficiency Index (0–100)"},
    )
    style_plot(fig, height=340, title="Distribution of Traffic Efficiency Index across Madrid Network")
    st.plotly_chart(fig, width="stretch")
    render_chart_description(
        "Histogram of the composite Traffic Efficiency Index (0–100) combining speed retention (40%), "
        "congestion freedom (35%), and balanced capacity utilization (25%) across all evaluated sensors."
    )


# ==============================================================================
# 6. COMPARISON ENGINE VIEW
# ==============================================================================
def render_comparison_engine_view(
    sh: pd.DataFrame,
    sm: pd.DataFrame,
    dm: pd.DataFrame,
    hourly: pd.DataFrame = None,
    daytype: pd.DataFrame = None,
    months: list = None,
):
    render_section_title(
        "Comparative Traffic Dynamics",
        "Paired entity comparison across districts, individual sensors, and weekday/weekend temporal partitions.",
        icon_name="git-compare",
    )

    comp_type = st.radio(
        "Comparison Mode",
        ["District vs District", "Sensor vs Sensor", "Weekday vs Weekend"],
        horizontal=True,
        key="comp_mode",
    )

    if comp_type == "District vs District":
        all_districts = sorted([int(d) for d in dm.district.dropna().unique()])
        c1, c2 = st.columns(2)
        with c1:
            d1 = st.selectbox("Select District A", all_districts, index=0, key="comp_d1")
        with c2:
            d2 = st.selectbox("Select District B", all_districts, index=min(1, len(all_districts) - 1), key="comp_d2")

        data1 = dm[dm.district == d1].groupby("month")[["sum_flow", "n", "n_eval", "n_mod", "n_heavy"]].sum().reset_index()
        data2 = dm[dm.district == d2].groupby("month")[["sum_flow", "n", "n_eval", "n_mod", "n_heavy"]].sum().reset_index()

        data1["flow"] = data1["sum_flow"] / data1["n"].clip(lower=1)
        data2["flow"] = data2["sum_flow"] / data2["n"].clip(lower=1)
        data1["cong"] = 100.0 * (data1["n_mod"] + data1["n_heavy"]) / data1["n_eval"].clip(lower=1)
        data2["cong"] = 100.0 * (data2["n_mod"] + data2["n_heavy"]) / data2["n_eval"].clip(lower=1)

        label_a = f"District {d1} (A)"
        label_b = f"District {d2} (B)"

        col1, col2, col3 = st.columns(3)
        col1.metric(f"District {d1} Mean Flow", f"{data1['flow'].mean():.1f} veh/h")
        col2.metric(
            f"District {d2} Mean Flow",
            f"{data2['flow'].mean():.1f} veh/h",
            delta=f"{data2['flow'].mean() - data1['flow'].mean():+.1f} veh/h",
        )
        col3.metric(
            "Congestion Share Delta (B − A)",
            f"{data2['cong'].mean():.2f}% vs {data1['cong'].mean():.2f}%",
            delta=f"{data2['cong'].mean() - data1['cong'].mean():+.2f} pp",
            delta_color="inverse",
        )

        no_eval_dists = [d for d, dat in [(d1, data1), (d2, data2)] if dat["n_eval"].sum() == 0]
        if no_eval_dists:
            render_callout(
                f"<strong>Note:</strong> District(s) {', '.join(map(str, no_eval_dists))} have 0 speed-calibrated baseline sensors (flow-only loop detectors), so congestion share is reported as 0%.",
                kind="info",
                icon_name="info",
            )

        # Merge on month to guarantee exact alignment even if months are sparse
        merged = pd.merge(
            data1[["month", "cong", "flow"]].rename(columns={"cong": label_a, "flow": f"{label_a} Flow"}),
            data2[["month", "cong", "flow"]].rename(columns={"cong": label_b, "flow": f"{label_b} Flow"}),
            on="month",
            how="outer",
        ).sort_values("month")

        ch1, ch2 = st.columns(2)
        with ch1:
            fig_cong = px.line(
                merged,
                x="month",
                y=[label_a, label_b],
                markers=True,
                color_discrete_sequence=[PALETTE_PRIMARY, PALETTE_DANGER],
                labels={"month": "Month", "value": "Congestion Share (%)", "variable": "District"},
            )
            style_plot(fig_cong, height=350, title=f"Monthly Congestion Share: District {d1} vs {d2}")
            st.plotly_chart(fig_cong, width="stretch")
            render_chart_description(
                f"Side-by-side monthly trajectory of congested reading share (%) between District {d1} and District {d2}."
            )

        with ch2:
            fig_flow = px.line(
                merged,
                x="month",
                y=[f"{label_a} Flow", f"{label_b} Flow"],
                markers=True,
                color_discrete_sequence=[PALETTE_PRIMARY, PALETTE_SECONDARY],
                labels={"month": "Month", "value": "Mean Flow (veh/h)", "variable": "District"},
            )
            style_plot(fig_flow, height=350, title=f"Monthly Mean Flow: District {d1} vs {d2}")
            st.plotly_chart(fig_flow, width="stretch")
            render_chart_description(
                f"Side-by-side monthly average vehicle flow (veh/h) comparing demand volume in District {d1} vs District {d2}."
            )

    elif comp_type == "Sensor vs Sensor":
        # Prefer sensors with evaluated congestion / speed telemetry
        s_stats = sh.groupby("sensor_id")[["n_eval", "n_f"]].sum().reset_index()
        valid_sensors = sorted(s_stats[s_stats["n_eval"] > 0]["sensor_id"].astype(str).unique())
        if not valid_sensors:
            valid_sensors = sorted(sh["sensor_id"].astype(str).unique())

        c1, c2 = st.columns(2)
        with c1:
            s1 = st.selectbox("Sensor A (Calibrated Speed)", valid_sensors, index=0, key="comp_s1")
        with c2:
            s2 = st.selectbox("Sensor B (Calibrated Speed)", valid_sensors, index=min(1, len(valid_sensors) - 1), key="comp_s2")

        p1 = sh[sh.sensor_id.astype(str) == s1].sort_values("hour").copy()
        p2 = sh[sh.sensor_id.astype(str) == s2].sort_values("hour").copy()

        p1["speed"] = p1["sum_speed_f"] / p1["n_f"].clip(lower=1)
        p2["speed"] = p2["sum_speed_f"] / p2["n_f"].clip(lower=1)
        p1["cong"] = 100.0 * (p1["n_mod"] + p1["n_heavy"]) / p1["n_eval"].clip(lower=1)
        p2["cong"] = 100.0 * (p2["n_mod"] + p2["n_heavy"]) / p2["n_eval"].clip(lower=1)

        s1_spd = p1["speed"].mean()
        s2_spd = p2["speed"].mean()
        s1_spd_str = f"{s1_spd:.1f} km/h" if pd.notna(s1_spd) else "N/A"
        s2_spd_str = f"{s2_spd:.1f} km/h" if pd.notna(s2_spd) else "N/A"
        spd_delta = f"{s2_spd - s1_spd:+.1f} km/h" if (pd.notna(s1_spd) and pd.notna(s2_spd)) else None

        m1, m2, m3 = st.columns(3)
        m1.metric(f"Sensor {s1} Mean Speed", s1_spd_str)
        m2.metric(f"Sensor {s2} Mean Speed", s2_spd_str, delta=spd_delta)
        m3.metric("Congestion Share (A vs B)", f"{p1['cong'].mean():.1f}% vs {p2['cong'].mean():.1f}%")

        label_a = f"Sensor {s1} (A)"
        label_b = f"Sensor {s2} (B)"
        merged_s = pd.merge(
            p1[["hour", "speed", "cong"]].rename(columns={"speed": label_a, "cong": f"{label_a} Cong"}),
            p2[["hour", "speed", "cong"]].rename(columns={"speed": label_b, "cong": f"{label_b} Cong"}),
            on="hour",
            how="outer",
        ).sort_values("hour")

        sc1, sc2 = st.columns(2)
        with sc1:
            fig_spd = px.line(
                merged_s,
                x="hour",
                y=[label_a, label_b],
                markers=True,
                color_discrete_sequence=[PALETTE_PRIMARY, PALETTE_SECONDARY],
                labels={"hour": "Hour of Day", "value": "Mean Speed (km/h)", "variable": "Sensor"},
            )
            style_plot(fig_spd, height=350, title=f"Hourly Speed Profile: {s1} vs {s2}")
            st.plotly_chart(fig_spd, width="stretch")
            render_chart_description(
                f"24-hour mean operational speed curve comparing Sensor {s1} and Sensor {s2} across commuter peaks."
            )

        with sc2:
            fig_cg = px.line(
                merged_s,
                x="hour",
                y=[f"{label_a} Cong", f"{label_b} Cong"],
                markers=True,
                color_discrete_sequence=[PALETTE_DANGER, PALETTE_WARNING],
                labels={"hour": "Hour of Day", "value": "Congestion Share (%)", "variable": "Sensor"},
            )
            style_plot(fig_cg, height=350, title=f"Hourly Congestion Share: {s1} vs {s2}")
            st.plotly_chart(fig_cg, width="stretch")
            render_chart_description(
                f"24-hour percentage of congested intervals comparing Sensor {s1} against Sensor {s2}."
            )

    elif comp_type == "Weekday vs Weekend":
        if hourly is not None and not hourly.empty:
            src = hourly[hourly.month.isin(months)].copy() if months else hourly.copy()
        elif daytype is not None and not daytype.empty:
            src = daytype.copy()
        else:
            render_callout("Hourly schedule data is unavailable for Weekday vs Weekend comparison.", kind="info", icon_name="info")
            return

        dt = src.groupby(["is_weekend", "hour"])[["n", "n_f", "sum_flow", "sum_speed_f", "n_eval", "n_mod", "n_heavy"]].sum().reset_index()
        dt["Mean Flow (veh/h)"] = dt["sum_flow"] / dt["n"].clip(lower=1)
        dt["Mean Speed (km/h)"] = dt["sum_speed_f"] / dt["n_f"].clip(lower=1)
        dt["Congested Share (%)"] = 100.0 * (dt["n_mod"] + dt["n_heavy"]) / dt["n_eval"].clip(lower=1)
        dt["Schedule"] = dt["is_weekend"].map({False: "Weekday", True: "Weekend"})

        wkday = dt[~dt["is_weekend"]]
        wkend = dt[dt["is_weekend"]]

        wkday_peak_hr = int(wkday.loc[wkday["Mean Flow (veh/h)"].idxmax(), "hour"]) if not wkday.empty else 0
        wkend_peak_hr = int(wkend.loc[wkend["Mean Flow (veh/h)"].idxmax(), "hour"]) if not wkend.empty else 0

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Weekday Mean Flow", f"{wkday['Mean Flow (veh/h)'].mean():.1f} veh/h")
        k2.metric("Weekend Mean Flow", f"{wkend['Mean Flow (veh/h)'].mean():.1f} veh/h", delta=f"{wkend['Mean Flow (veh/h)'].mean() - wkday['Mean Flow (veh/h)'].mean():+.1f}")
        k3.metric("Weekday Peak Hour", f"{wkday_peak_hr:02d}:00", delta=f"{wkday['Congested Share (%)'].max():.1f}% peak cong")
        k4.metric("Weekend Peak Hour", f"{wkend_peak_hr:02d}:00", delta=f"{wkend['Congested Share (%)'].max():.1f}% peak cong")

        c1, c2 = st.columns(2)
        with c1:
            fig_f = px.line(
                dt,
                x="hour",
                y="Mean Flow (veh/h)",
                color="Schedule",
                markers=True,
                color_discrete_sequence=[PALETTE_PRIMARY, PALETTE_SECONDARY],
                labels={"hour": "Hour of Day"},
            )
            style_plot(fig_f, height=350, title="Hourly Vehicle Flow: Weekday vs Weekend")
            st.plotly_chart(fig_f, width="stretch")
            render_chart_description(
                "Contrasts the bimodal weekday commuter peaks (08:00 & 19:00) against the unimodal weekend midday curve."
            )

        with c2:
            fig_c = px.line(
                dt,
                x="hour",
                y="Congested Share (%)",
                color="Schedule",
                markers=True,
                color_discrete_sequence=[PALETTE_DANGER, PALETTE_SUCCESS],
                labels={"hour": "Hour of Day"},
            )
            style_plot(fig_c, height=350, title="Hourly Congestion Share: Weekday vs Weekend")
            st.plotly_chart(fig_c, width="stretch")
            render_chart_description(
                "Shows how weekend congestion remains low and flat compared to sharp weekday morning and evening spikes."
            )


# ==============================================================================
# 7. ANOMALY DETECTION VIEW
# ==============================================================================
def render_anomalies_view(anom: pd.DataFrame, sensor_limit: int):
    render_section_title(
        "Deterministic Anomaly Detection",
        "Identifies statistical deviations against historical hour-of-week sensor profiles using Z-score boundaries.",
        icon_name="alert-triangle",
    )

    render_callout(
        "<strong>Statistical Interpretability:</strong> Anomalies are derived deterministically from sensor baseline distributions. "
        "Flagged records represent statistical outliers, not verified physical incidents or collisions.",
        kind="note",
        icon_name="shield-check",
    )

    col1, col2 = st.columns(2)
    with col1:
        metric_opts = sorted(anom["metric"].dropna().unique().tolist())
        metric_filter = st.multiselect("Metric Filter", metric_opts, default=metric_opts, key="anom_metric")
    with col2:
        z_thresh = st.slider("Absolute Z-Score Threshold", 1.5, 4.5, 2.0, 0.25, key="anom_z")

    filtered = anom[anom["metric"].isin(metric_filter) & (anom["z_score"].abs() >= z_thresh)].copy()

    c1, c2, c3 = st.columns(3)
    c1.metric("Flagged Outlier Records", f"{len(filtered):,}")
    c2.metric("Impacted Sensors", f"{filtered['sensor_id'].nunique():,}")
    max_z = f"{filtered['z_score'].abs().max():.2f}" if not filtered.empty else "—"
    c3.metric("Maximum Absolute Z-Score", max_z)

    if filtered.empty:
        render_callout("No anomaly records match the selected metric filter and Z-score threshold. Try lowering the threshold.", kind="info", icon_name="info")
        return

    fig_anom = px.scatter(
        filtered,
        x="hour",
        y="z_score",
        color="metric",
        hover_data=["sensor_id", "osm_name", "observed_value", "baseline_value", "deviation"],
        color_discrete_sequence=[PALETTE_DANGER, PALETTE_PRIMARY, PALETTE_WARNING],
        labels={"hour": "Hour of Day", "z_score": "Z-Score", "metric": "Anomaly Type"},
    )
    style_plot(fig_anom, height=320, title="Statistical Outlier Distribution by Hour of Day & Z-Score")
    st.plotly_chart(fig_anom, width="stretch")
    render_chart_description(
        "Scatter plot of statistical flow/speed anomalies (|Z-score| >= threshold) by hour of day, "
        "identifying unusual traffic surges or sudden drops."
    )

    display_anom = filtered.reindex(filtered["z_score"].abs().sort_values(ascending=False).index).head(sensor_limit)
    st.markdown(f"**Flagged Outlier Incidents (Top {len(display_anom)} by |Z-Score|)**")
    table_df = display_anom[["sensor_id", "osm_name", "hour", "metric", "observed_value", "baseline_value", "deviation", "z_score", "rule"]].rename(columns={
        "sensor_id": "Sensor ID",
        "osm_name": "Road Segment",
        "hour": "Hour",
        "metric": "Anomaly Type",
        "observed_value": "Observed",
        "baseline_value": "Baseline Expectation",
        "deviation": "Deviation",
        "z_score": "Z-Score",
        "rule": "Trigger Rule",
    })
    st.dataframe(table_df, width="stretch")
    _render_csv_download(table_df, "traffic_anomalies.csv", key="dl_anom")


# ==============================================================================
# 8. AUTOMATED INSIGHTS VIEW
# ==============================================================================
def render_automated_insights_view(daily: pd.DataFrame, ep_summary: pd.DataFrame, health: pd.DataFrame):
    render_section_title(
        "Executive Traffic Insights",
        "Deterministic findings generated directly from validated aggregates across 166M sensor records.",
        icon_name="zap",
    )

    if daily.empty or ep_summary.empty or health.empty:
        render_callout("Insufficient summary datasets to generate executive insights.", kind="info", icon_name="info")
        return

    busiest_day = daily.sort_values("pct_congested", ascending=False).iloc[0]
    calmest_day = daily.sort_values("pct_congested", ascending=True).iloc[0]
    worst_bottleneck = ep_summary.sort_values("total_congested_hours", ascending=False).iloc[0]
    wkday_avg = daily[~daily["is_weekend"]]["pct_congested"].mean()
    wkend_avg = daily[daily["is_weekend"]]["pct_congested"].mean()

    insights = [
        {
            "tag": "PEAK NETWORK CONGESTION",
            "tag_class": "insight-tag-danger",
            "icon": "alert-triangle",
            "body": f"The highest network-wide congestion occurred on <strong>{pd.Timestamp(busiest_day['date']).strftime('%A, %B %d, 2024')}</strong>, with <strong>{busiest_day['pct_congested']:.2f}%</strong> of evaluated readings congested and <strong>{busiest_day['congested_sensor_hours']:.0f}</strong> congested sensor-hours.",
        },
        {
            "tag": "MINIMUM NETWORK CONGESTION",
            "tag_class": "insight-tag-success",
            "icon": "check-circle",
            "body": f"The lowest congestion burden was recorded on <strong>{pd.Timestamp(calmest_day['date']).strftime('%A, %B %d, 2024')}</strong>, recording only <strong>{calmest_day['pct_congested']:.2f}%</strong> congestion share during the summer lull.",
        },
        {
            "tag": "PERSISTENT BOTTLENECK CORRIDOR",
            "tag_class": "insight-tag-warning",
            "icon": "activity",
            "body": f"Sensor <strong>{worst_bottleneck['sensor_id']}</strong> on <strong>{worst_bottleneck.get('osm_name', 'M-30')}</strong> logged <strong>{worst_bottleneck['total_congested_hours']:.1f}</strong> hours of congestion across <strong>{int(worst_bottleneck['episode_count']):,}</strong> distinct episodes ({worst_bottleneck['pct_observed_time_congested']:.1f}% of observed time).",
        },
        {
            "tag": "COMMUTER SCHEDULE ASYMMETRY",
            "tag_class": "insight-tag-info",
            "icon": "calendar",
            "body": f"Workday congestion averages <strong>{wkday_avg:.2f}%</strong> compared to <strong>{wkend_avg:.2f}%</strong> on weekends — a <strong>{wkday_avg / max(wkend_avg, 0.01):.1f}×</strong> higher saturation intensity driven by morning/evening commuter waves.",
        },
        {
            "tag": "DATA INTEGRITY & QUALITY",
            "tag_class": "insight-tag-info",
            "icon": "shield-check",
            "body": f"Overall data completeness stands at <strong>{health['completeness_pct'].mean():.2f}%</strong> of expected leap-year intervals (35,136 slots/sensor), with an explicit hardware read error rate of <strong>{health['error_rate_pct'].mean():.2f}%</strong>.",
        },
    ]

    for ins in insights:
        icon_html = lucide_icon(ins["icon"], size=13, color="currentColor")
        st.markdown(f"""
        <div class="insight-card">
            <span class="insight-tag {ins['tag_class']}">{icon_html}{ins['tag']}</span>
            <p class="insight-body">{ins['body']}</p>
        </div>
        """, unsafe_allow_html=True)


# ==============================================================================
# 9. SENSOR HEALTH VIEW
# ==============================================================================
def render_sensor_health_view(health: pd.DataFrame, sensor_limit: int, sensor_drift: pd.DataFrame = None):
    render_section_title(
        "Sensor Network Health & Telemetry Quality",
        "Tracks telemetry completeness, missing intervals, and hardware error codes across 4,810 sensors.",
        icon_name="activity",
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active Monitored Sensors", f"{len(health):,}")
    c2.metric("Mean Completeness Rate", f"{health['completeness_pct'].mean():.1f}%")
    c3.metric("Hardware Error Rate", f"{health['error_rate_pct'].mean():.2f}%")
    c4.metric("Mean Interpolation Rate", f"{health['interp_rate_pct'].mean():.1f}%")

    fig = px.histogram(
        health,
        x="completeness_pct",
        nbins=25,
        color_discrete_sequence=[PALETTE_PRIMARY],
        labels={"completeness_pct": "Telemetry Completeness (%)"},
    )
    style_plot(fig, height=320, title="Distribution of Sensor Telemetry Completeness (% of 35,136 intervals)")
    st.plotly_chart(fig, width="stretch")
    render_chart_description(
        "Distribution of sensor uptime completeness across the 35,136 expected 15-minute slots in leap year 2024."
    )

    f1, f2, f3 = st.columns([1.5, 1, 1.5])
    with f1:
        sort_mode = st.selectbox(
            "Sort Sensors By",
            [
                "Lowest Completeness (Needs Attention)",
                "Highest Completeness",
                "Highest Interpolation Rate",
                "Highest Error Rate",
            ],
            key="health_sort",
        )
    with f2:
        dist_opts = _format_district_options(health["district"]) if "district" in health.columns else ["All Districts"]
        sel_dist = st.selectbox("District", dist_opts, key="health_dist")
    with f3:
        search_q = st.text_input("Search Sensor ID or Road", "", placeholder="e.g. 5505 or Castellana", key="health_search").strip().lower()

    df = health.copy()
    if sel_dist != "All Districts" and "district" in df.columns:
        df = df[df["district"] == sel_dist]
    if search_q:
        mask = df["sensor_id"].astype(str).str.lower().str.contains(search_q, na=False)
        if "osm_name" in df.columns:
            mask = mask | df["osm_name"].astype(str).str.lower().str.contains(search_q, na=False)
        df = df[mask]

    if df.empty:
        render_callout("No sensors match the selected health filter.", kind="info", icon_name="info")
        return

    sort_map = {
        "Lowest Completeness (Needs Attention)": ("completeness_pct", True),
        "Highest Completeness": ("completeness_pct", False),
        "Highest Interpolation Rate": ("interp_rate_pct", False),
        "Highest Error Rate": ("error_rate_pct", False),
    }
    col_sort, asc = sort_map[sort_mode]
    df_sorted = df.sort_values(col_sort, ascending=asc).head(sensor_limit)

    st.markdown(f"**Sensor Telemetry Audit ({len(df_sorted)} sensors shown · {sort_mode})**")
    table_df = df_sorted[["sensor_id", "osm_name", "district", "completeness_pct", "n_observed", "n_valid", "n_error", "n_interp", "interp_rate_pct"]].rename(columns={
        "sensor_id": "Sensor ID",
        "osm_name": "Road Segment",
        "district": "District",
        "completeness_pct": "Completeness (%)",
        "n_observed": "Readings",
        "n_valid": "Valid",
        "n_error": "Errors",
        "n_interp": "Interpolated",
        "interp_rate_pct": "Interp (%)",
    })
    st.dataframe(table_df, width="stretch")
    _render_csv_download(table_df, "sensor_health_audit.csv", key="dl_health")

    if sensor_drift is not None and not sensor_drift.empty:
        st.markdown("---")
        render_section_title(
            "Early Sensor Drift, Coverage Drop & Stuck-Pace Alerts",
            "Monthly telemetry shifts flagged before multi-month failures accumulate.",
            icon_name="alert-triangle",
        )
        drift_types = sorted(sensor_drift["drift_type"].dropna().unique().tolist())
        sel_dt = st.multiselect("Drift Alert Type", drift_types, default=drift_types, key="health_drift_filter")
        d_sub = sensor_drift[sensor_drift["drift_type"].isin(sel_dt)].head(sensor_limit)
        if not d_sub.empty:
            st.dataframe(d_sub, width="stretch", hide_index=True)
            _render_csv_download(d_sub, "sensor_drift_alerts.csv", key="dl_drift")


# ==============================================================================
# 10. PERFORMANCE LAB VIEW
# ==============================================================================
def render_performance_lab_view(bench: pd.DataFrame):
    render_section_title(
        "Data Lake & Execution Benchmarks",
        "Benchmarking Spark 3.5 distributed processing, columnar Parquet layouts, partition pruning, caching, and shuffle tuning.",
        icon_name="cpu",
    )

    render_callout(
        "<strong>Architectural Scalability:</strong> Extrapolating deep memory for 166,337,089 raw traffic rows yields <strong>33.33 GB</strong> in Pandas memory, "
        "exceeding physical workstation RAM (16 GB). Spark processes the partitioned Parquet lake via parallel memory partitions without OOM risk.",
        kind="note",
        icon_name="database",
    )

    io_bench = bench.iloc[:4].copy()
    col1, col2 = st.columns(2)
    with col1:
        fig1 = px.bar(
            io_bench,
            x="runtime_seconds",
            y="experiment",
            orientation="h",
            color="runtime_seconds",
            color_continuous_scale=SCALE_CONGESTION,
            labels={"runtime_seconds": "Runtime (seconds)", "experiment": "Benchmark"},
        )
        style_plot(fig1, height=320, title="I/O Query Runtime: Raw CSV vs Partitioned Parquet")
        fig1.update_yaxes(autorange="reversed", type="category")
        st.plotly_chart(fig1, width="stretch")
        render_chart_description(
            "Measures Spark wall-clock query runtime speedup when reading month-partitioned Snappy Parquet vs raw CSV."
        )

    with col2:
        fig2 = px.bar(
            io_bench,
            x="storage_mb",
            y="experiment",
            orientation="h",
            color="storage_mb",
            color_continuous_scale=SCALE_FLOW,
            labels={"storage_mb": "Storage Footprint (MB)", "experiment": "Benchmark"},
        )
        style_plot(fig2, height=320, title="Storage Footprint: Raw Text CSV vs Snappy Parquet")
        fig2.update_yaxes(autorange="reversed", type="category")
        st.plotly_chart(fig2, width="stretch")
        render_chart_description(
            "Compares disk storage size between raw uncompressed CSV (6.35 GB) and Snappy-compressed Parquet (1.26 GB)."
        )

    if len(bench) > 4:
        tune_bench = bench.iloc[4:].copy()
        fig3 = px.bar(
            tune_bench,
            x="runtime_seconds",
            y="experiment",
            orientation="h",
            color="format",
            color_discrete_sequence=[PALETTE_PRIMARY, PALETTE_SECONDARY, PALETTE_SUCCESS, PALETTE_WARNING, PALETTE_DANGER],
            labels={"runtime_seconds": "Runtime (seconds)", "experiment": "Optimization Experiment", "format": "Engine / Config"},
        )
        style_plot(fig3, height=340, title="Spark Execution Tuning: In-Memory Cache, Shuffle Partitions & Zstd")
        fig3.update_yaxes(autorange="reversed", type="category")
        st.plotly_chart(fig3, width="stretch")
        render_chart_description(
            "Evaluates Spark execution tuning across in-memory caching, shuffle partition counts, and Zstd vs Snappy codecs."
        )

    st.markdown("**Complete Benchmark Telemetry Table**")
    st.dataframe(
        bench[["experiment", "format", "runtime_seconds", "storage_mb", "notes"]].rename(columns={
            "experiment": "Benchmark Scenario",
            "format": "Storage / Execution Engine",
            "runtime_seconds": "Runtime (s)",
            "storage_mb": "Storage (MB)",
            "notes": "Architectural Mechanism",
        }),
        width="stretch",
    )

    with st.expander("Spark Physical Query Execution Plan (Partition Pruning & Predicate Pushdown)"):
        st.code("""
== Physical Plan ==
*(1) HashAggregate(keys=[month#12], functions=[avg(CASE WHEN (speed#15 > 0.0) THEN speed#15 END)])
+- *(1) HashAggregate(keys=[month#12], functions=[partial_avg(CASE WHEN (speed#15 > 0.0) THEN speed#15 END)])
   +- *(1) Project [month#12, speed#15]
      +- *(1) Filter (isnotnull(month#12) AND (month#12 = 7))
         +- *(1) ColumnarToRow
            +- FileScan parquet [speed#15,month#12]
               Batched: true,
               DataFilters: [],
               Format: Parquet,
               Location: InMemoryFileIndex(1 paths)[file:.../data/lake/clean/month=7],
               PartitionFilters: [isnotnull(month#12), (month#12 = 7)],
               PushedFilters: [],
               ReadSchema: struct<speed:double>
        """, language="text")
        st.caption("PartitionFilters skips 11 of 12 month subdirectories, and ReadSchema loads only the single 'speed' column.")
