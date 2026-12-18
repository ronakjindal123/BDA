"""dashboard/prediction_views.py -- Interactive UI for:
1. Traffic Intensity Prediction (Input: Day of Week + Sensor ID -> Predicted Traffic Intensity)
2. Traffic Congestion Classification (Normal / Moderate / Heavy)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.theme import (
    MADRID_MAP_BOUNDS,
    MADRID_MAP_CENTER,
    MADRID_MAP_CONFIG,
    PALETTE_DANGER,
    PALETTE_PRIMARY,
    PALETTE_SECONDARY,
    PALETTE_SUCCESS,
    PALETTE_WARNING,
    SCALE_FLOW,
    lock_madrid_map,
    render_callout,
    render_chart_description,
    render_section_title,
    style_plot,
)

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
DAY_TO_DOW = {name: i + 1 for i, name in enumerate(DAY_ORDER)}
CLASS_LABELS = {"normal": "Normal", "moderate": "Moderate", "heavy": "Heavy"}
CLASS_COLORS = {
    "Normal": PALETTE_SUCCESS,
    "Moderate": PALETTE_WARNING,
    "Heavy": PALETTE_DANGER,
    "No Traffic": PALETTE_SECONDARY,
}


def _classify_single_vector(
    model: dict,
    flow: float,
    occupancy: float,
    hour: int,
    dow: int,
    lanes: float,
    max_speed: float,
    capacity: float,
    is_m30: float,
) -> tuple[str, dict[str, float]]:
    """Run live multiclass softmax inference using trained weights."""
    if flow <= 0.0:
        return "No Traffic", {"Normal": 100.0, "Moderate": 0.0, "Heavy": 0.0}

    lanes_c = max(float(lanes), 1.0)
    cap_c = max(float(capacity), 400.0)
    flow_per_lane = flow / lanes_c
    util = float(np.clip(flow / cap_c, 0.0, 2.5))
    occ_sq = occupancy ** 2
    occ_flow_ratio = occupancy / max(flow_per_lane, 10.0)
    flow_occ_inter = flow_per_lane * occupancy / 100.0
    is_wknd = 1.0 if dow >= 6 else 0.0
    angle_hr = 2.0 * np.pi * float(hour) / 24.0

    x = np.array(
        [
            flow,
            flow_per_lane,
            occupancy,
            occ_sq,
            util,
            occ_flow_ratio,
            flow_occ_inter,
            lanes_c,
            float(max_speed),
            float(is_m30),
            is_wknd,
            np.sin(angle_hr),
            np.cos(angle_hr),
        ],
        dtype=np.float64,
    )
    mean = np.asarray(model["mean"], dtype=np.float64)
    std = np.asarray(model["std"], dtype=np.float64)
    W = np.asarray(model["W"], dtype=np.float64)
    b = np.asarray(model["b"], dtype=np.float64)
    xs = (x - mean) / std
    logits = xs @ W + b
    logits = logits - np.max(logits)
    exp_l = np.exp(np.clip(logits, -40.0, 40.0))
    probs = exp_l / np.sum(exp_l)
    classes = model.get("classes", ["normal", "moderate", "heavy"])
    pred_raw = classes[int(np.argmax(probs))]
    prob_map = {CLASS_LABELS[c]: round(float(probs[i]) * 100.0, 1) for i, c in enumerate(classes)}
    return CLASS_LABELS[pred_raw], prob_map


def _build_sensor_label_map(pred_df: pd.DataFrame, cap_df: pd.DataFrame) -> tuple[list[str], dict[str, str], pd.DataFrame]:
    """Create readable sensor options (Sensor ID · Street · District)."""
    sids = sorted(pred_df["sensor_id"].astype(str).unique().tolist())
    meta = pd.DataFrame({"sensor_id": sids})
    if not cap_df.empty:
        cols = [c for c in ["sensor_id", "osm_name", "district", "lanes", "max_speed", "capacity", "element_type"] if c in cap_df.columns]
        c_sub = cap_df[cols].drop_duplicates("sensor_id").copy()
        c_sub["sensor_id"] = c_sub["sensor_id"].astype(str)
        meta = meta.merge(c_sub, on="sensor_id", how="left")

    labels = {}
    for row in meta.itertuples(index=False):
        sid = str(row.sensor_id)
        road = getattr(row, "osm_name", None)
        dist = getattr(row, "district", None)
        road_str = str(road).strip() if pd.notna(road) and str(road).strip() else "Urban Segment"
        dist_str = f" · Dist {int(dist)}" if pd.notna(dist) else ""
        labels[sid] = f"{sid} — {road_str}{dist_str}"

    ordered = sorted(sids, key=lambda x: (0 if x.isdigit() else 1, int(x) if x.isdigit() else 0, x))
    return ordered, labels, meta.set_index("sensor_id")


def render_traffic_intensity_prediction_view(
    pred_df: pd.DataFrame,
    cap_df: pd.DataFrame,
    test_sample_df: pd.DataFrame,
    metrics: dict,
):
    render_section_title(
        "Traffic Intensity Prediction (Sensor ID + Day of Week)",
        "Select a road sensor and day of the week to predict hourly and daily traffic intensity (vehicles/hour) using our Ridge Regression model trained on Jan–Sep 2024.",
        icon_name="trending-up",
    )

    if pred_df.empty:
        render_callout(
            "Prediction tables are not generated yet. Run <code>python src/spark_apps/build_prediction_marts.py</code>.",
            kind="info",
            icon_name="database",
        )
        return

    ordered_sids, label_map, meta_idx = _build_sensor_label_map(pred_df, cap_df)

    c1, c2, c3 = st.columns([1.1, 2.0, 1.0])
    with c1:
        sel_day = st.selectbox("Day of Week", DAY_ORDER, index=0, key="pred_day_select")
        sel_dow = DAY_TO_DOW[sel_day]
    with c2:
        default_idx = ordered_sids.index("1001") if "1001" in ordered_sids else 0
        sel_sensor = st.selectbox(
            "Sensor ID",
            ordered_sids,
            index=default_idx,
            format_func=lambda sid: label_map.get(sid, sid),
            key="pred_sensor_select",
        )
    with c3:
        sel_hour = st.selectbox(
            "Target Hour",
            list(range(24)),
            index=8,
            format_func=lambda h: f"{h:02d}:00",
            key="pred_hour_select",
        )

    sub = pred_df[(pred_df["sensor_id"].astype(str) == str(sel_sensor)) & (pred_df["dow"] == sel_dow)].sort_values("hour").copy()
    if sub.empty:
        render_callout(f"No observations available for Sensor #{sel_sensor} on {sel_day}.", kind="info")
        return

    row_hr = sub[sub["hour"] == sel_hour]
    pred_hr_val = float(row_hr["predicted_intensity"].iloc[0]) if not row_hr.empty else float(sub["predicted_intensity"].mean())
    obs_hr_val = float(row_hr["observed_flow"].iloc[0]) if not row_hr.empty else float(sub["observed_flow"].mean())
    occ_hr_val = float(row_hr["observed_occ"].iloc[0]) if not row_hr.empty else float(sub["observed_occ"].mean())

    daily_mean_pred = float(sub["predicted_intensity"].mean())
    peak_row = sub.loc[sub["predicted_intensity"].idxmax()]
    peak_hr = int(peak_row["hour"])
    peak_val = float(peak_row["predicted_intensity"])

    # Road metadata & optional live congestion classification for the predicted intensity
    s_meta = meta_idx.loc[str(sel_sensor)] if str(sel_sensor) in meta_idx.index else pd.Series(dtype=object)
    lanes = float(s_meta.get("lanes")) if pd.notna(s_meta.get("lanes")) else 2.0
    max_speed = float(s_meta.get("max_speed")) if pd.notna(s_meta.get("max_speed")) else 50.0
    cap_val = float(s_meta.get("capacity")) if pd.notna(s_meta.get("capacity")) else lanes * 1800.0
    is_m30 = 1.0 if str(s_meta.get("element_type", "URB")) == "M30" else 0.0

    clf_model = metrics.get("congestion_classification", {}).get("model")
    if clf_model:
        pred_cls, _ = _classify_single_vector(
            clf_model, pred_hr_val, occ_hr_val, sel_hour, sel_dow, lanes, max_speed, cap_val, is_m30
        )
    else:
        pred_cls = "Normal" if pred_hr_val < 0.75 * cap_val else "Moderate"

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        f"Predicted Intensity ({sel_hour:02d}:00)",
        f"{pred_hr_val:,.1f} veh/h",
        delta=f"{pred_hr_val - obs_hr_val:+.1f} vs 2024 mean",
    )
    k2.metric(f"{sel_day} 24h Mean Intensity", f"{daily_mean_pred:,.1f} veh/h")
    k3.metric("Predicted Peak Hour", f"{peak_hr:02d}:00 · {peak_val:,.0f} veh/h")
    k4.metric(
        f"Expected State ({sel_hour:02d}:00)",
        pred_cls,
        delta=f"{100.0 * pred_hr_val / max(cap_val, 1.0):.1f}% capacity",
    )

    # 24-hour curve for selected sensor & day
    col_l, col_r = st.columns([1.45, 1.0])
    with col_l:
        fig_24 = go.Figure()
        fig_24.add_trace(
            go.Scatter(
                x=sub["hour"],
                y=sub["predicted_intensity"],
                name="Predicted Intensity (veh/h)",
                mode="lines+markers",
                line=dict(color=PALETTE_PRIMARY, width=3),
                marker=dict(size=7),
            )
        )
        fig_24.add_trace(
            go.Scatter(
                x=sub["hour"],
                y=sub["observed_flow"],
                name="2024 Observed Mean (veh/h)",
                mode="lines",
                line=dict(color=PALETTE_SECONDARY, width=2, dash="dot"),
            )
        )
        fig_24.add_vline(x=sel_hour, line_dash="dash", line_color=PALETTE_WARNING, annotation_text=f"{sel_hour:02d}:00")
        style_plot(fig_24, height=350, title=f"24-Hour Predicted Traffic Intensity — Sensor #{sel_sensor} on {sel_day}")
        fig_24.update_xaxes(title_text="Hour of Day", dtick=2)
        fig_24.update_yaxes(title_text="Traffic Intensity (veh/h)")
        st.plotly_chart(fig_24, width="stretch")
        render_chart_description(
            f"Shows hourly predicted vehicle flow (veh/h) for Sensor #{sel_sensor} on {sel_day}s, highlighting the selected {sel_hour:02d}:00 slot and daily peak at {peak_hr:02d}:00."
        )

    with col_r:
        week_df = (
            pred_df[pred_df["sensor_id"].astype(str) == str(sel_sensor)]
            .groupby(["dow", "day_name"])
            .agg(
                mean_pred=("predicted_intensity", "mean"),
                peak_pred=("predicted_intensity", "max"),
            )
            .reset_index()
            .sort_values("dow")
        )
        week_df["Selected"] = np.where(week_df["dow"] == sel_dow, sel_day, "Other Days")
        fig_wk = px.bar(
            week_df,
            x="day_name",
            y="mean_pred",
            color="Selected",
            color_discrete_map={sel_day: PALETTE_PRIMARY, "Other Days": "#A8B8A2"},
            labels={"day_name": "Day of Week", "mean_pred": "Mean Predicted Intensity (veh/h)"},
        )
        style_plot(fig_wk, height=350, title=f"Mon–Sun Intensity Profile (Sensor #{sel_sensor})")
        fig_wk.update_xaxes(tickangle=-25)
        st.plotly_chart(fig_wk, width="stretch")
        render_chart_description(
            "Compares predicted daily average traffic intensity across all 7 days of the week for the selected sensor."
        )

    # Hourly table + export
    with st.expander(f"View Full 24-Hour Predicted Schedule for Sensor #{sel_sensor} ({sel_day})"):
        disp = sub[["hour", "predicted_intensity", "observed_flow", "observed_occ", "observed_speed", "observed_pct_cong"]].rename(
            columns={
                "hour": "Hour",
                "predicted_intensity": "Predicted Intensity (veh/h)",
                "observed_flow": "2024 Mean Flow (veh/h)",
                "observed_occ": "Mean Occupancy (%)",
                "observed_speed": "Mean Speed (km/h)",
                "observed_pct_cong": "Congested Share (%)",
            }
        )
        st.dataframe(disp, width="stretch", hide_index=True)
        st.download_button(
            "Download 24h Prediction CSV",
            data=disp.to_csv(index=False).encode("utf-8"),
            file_name=f"intensity_prediction_sensor_{sel_sensor}_{sel_day.lower()}.csv",
            mime="text/csv",
            key="dl_int_pred",
        )

    # Model Evaluation Summary (Jan-Sep -> Oct-Dec)
    int_m = metrics.get("intensity_prediction", {})
    tm = int_m.get("test_metrics", {})
    if tm:
        st.markdown("---")
        render_section_title(
            "Prediction Model Validation (Out-of-Sample Oct–Dec 2024)",
            "Trained on Jan–Sep 2024 sensor-day-hour patterns and tested blind on Oct–Dec 2024.",
            icon_name="shield-check",
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test R² Score", f"{tm.get('r2', 0):.4f}")
        m2.metric("Test RMSE", f"{tm.get('rmse', 0):.1f} veh/h")
        m3.metric("Test MAE", f"{tm.get('mae', 0):.1f} veh/h")
        m4.metric("Sensors Covered", f"{int_m.get('sensors_covered', 0):,}")

        if not test_sample_df.empty:
            fig_sc = px.scatter(
                test_sample_df.head(2000),
                x="actual_flow",
                y="predicted_flow",
                opacity=0.45,
                color_discrete_sequence=[PALETTE_PRIMARY],
                labels={"actual_flow": "Actual Oct–Dec Intensity (veh/h)", "predicted_flow": "Predicted Intensity (veh/h)"},
            )
            max_axis = float(max(test_sample_df["actual_flow"].max(), test_sample_df["predicted_flow"].max(), 500.0))
            fig_sc.add_shape(type="line", x0=0, y0=0, x1=max_axis, y1=max_axis, line=dict(color=PALETTE_DANGER, dash="dash"))
            style_plot(fig_sc, height=320, title="Held-Out Oct–Dec 2024: Actual vs Predicted Traffic Intensity")
            st.plotly_chart(fig_sc, width="stretch")


def render_traffic_congestion_classification_view(
    clf_eval_df: pd.DataFrame,
    net_clf_df: pd.DataFrame,
    cap_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    metrics: dict,
    sensor_limit: int,
):
    render_section_title(
        "Traffic Congestion Classification (Normal · Moderate · Heavy)",
        "Multiclass classifier trained on calibrated GO-MO 2024 readings to classify road states into Normal, Moderate, or Heavy congestion using flow, occupancy, time, and road capacity.",
        icon_name="layers",
    )

    clf_meta = metrics.get("congestion_classification", {})
    clf_model = clf_meta.get("model")

    if not clf_model:
        render_callout(
            "Congestion classification model not found. Run <code>python src/spark_apps/build_prediction_marts.py</code>.",
            kind="info",
            icon_name="database",
        )
        return

    # --- SECTION A: LIVE INTERACTIVE CLASSIFIER ---
    st.markdown("### 1. Interactive Traffic Congestion Classifier")
    ordered_sids, label_map, meta_idx = _build_sensor_label_map(pred_df if not pred_df.empty else net_clf_df, cap_df)

    use_sensor = st.checkbox("Auto-fill road geometry & predicted intensity from a Madrid Sensor ID", value=True, key="clf_use_sensor")
    if use_sensor and ordered_sids:
        sc1, sc2, sc3 = st.columns([1.8, 1.0, 0.9])
        with sc1:
            default_idx = ordered_sids.index("1001") if "1001" in ordered_sids else 0
            c_sensor = st.selectbox(
                "Sensor ID",
                ordered_sids,
                index=default_idx,
                format_func=lambda sid: label_map.get(sid, sid),
                key="clf_sensor_select",
            )
        with sc2:
            c_day = st.selectbox("Day of Week", DAY_ORDER, index=0, key="clf_day_select")
            c_dow = DAY_TO_DOW[c_day]
        with sc3:
            c_hour = st.selectbox("Hour", list(range(24)), index=8, format_func=lambda h: f"{h:02d}:00", key="clf_hour_select")

        s_meta = meta_idx.loc[str(c_sensor)] if str(c_sensor) in meta_idx.index else pd.Series(dtype=object)
        def_lanes = int(np.clip(round(float(s_meta.get("lanes"))) if pd.notna(s_meta.get("lanes")) else 2, 1, 8))
        def_max_spd = float(s_meta.get("max_speed")) if pd.notna(s_meta.get("max_speed")) else 50.0
        def_cap = float(s_meta.get("capacity")) if pd.notna(s_meta.get("capacity")) else def_lanes * 1800.0
        def_m30 = 1.0 if str(s_meta.get("element_type", "URB")) == "M30" else 0.0

        def_flow = 450.0
        def_occ = 10.0
        if not pred_df.empty:
            match = pred_df[(pred_df["sensor_id"].astype(str) == str(c_sensor)) & (pred_df["dow"] == c_dow) & (pred_df["hour"] == c_hour)]
            if not match.empty:
                def_flow = float(match["predicted_intensity"].iloc[0])
                def_occ = float(match["observed_occ"].iloc[0])
    else:
        c_dow = DAY_TO_DOW[st.selectbox("Day of Week", DAY_ORDER, index=0, key="clf_manual_day")]
        c_hour = st.slider("Hour of Day", 0, 23, 8, key="clf_manual_hr")
        def_lanes, def_max_spd, def_cap, def_m30 = 2, 50.0, 3600.0, 0.0
        def_flow, def_occ = 900.0, 18.0

    i1, i2, i3, i4 = st.columns(4)
    with i1:
        in_flow = st.number_input("Traffic Intensity (veh/h)", min_value=0.0, max_value=12000.0, value=float(round(def_flow, 1)), step=25.0, key=f"clf_flow_{def_flow:.1f}_{c_hour}_{c_dow}")
    with i2:
        in_occ = st.slider("Sensor Occupancy (%)", min_value=0.0, max_value=100.0, value=float(np.clip(round(def_occ, 1), 0.0, 100.0)), step=0.5, key=f"clf_occ_{def_occ:.1f}_{c_hour}_{c_dow}")
    with i3:
        in_lanes = st.number_input("Lanes", min_value=1, max_value=8, value=int(def_lanes), step=1, key=f"clf_lanes_{def_lanes}")
    with i4:
        in_road_type = st.selectbox("Road Class", ["URB (Urban Street)", "M30 (Ring Highway)"], index=1 if def_m30 > 0.5 else 0, key=f"clf_type_{int(def_m30)}")
        in_m30 = 1.0 if in_road_type.startswith("M30") else 0.0

    in_cap = def_cap if use_sensor else float(in_lanes * 1800.0)
    in_max_spd = def_max_spd if use_sensor else (90.0 if in_m30 > 0.5 else 50.0)

    pred_label, prob_map = _classify_single_vector(
        clf_model, in_flow, in_occ, c_hour, c_dow, float(in_lanes), in_max_spd, in_cap, in_m30
    )
    vc_pct = 100.0 * in_flow / max(in_cap, 1.0)

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Predicted Congestion Class", pred_label)
    r2.metric("P(Normal)", f"{prob_map['Normal']:.1f}%")
    r3.metric("P(Moderate)", f"{prob_map['Moderate']:.1f}%")
    r4.metric("P(Heavy)", f"{prob_map['Heavy']:.1f}%", delta=f"{vc_pct:.1f}% road saturation")

    prob_df = pd.DataFrame({
        "Class": ["Normal", "Moderate", "Heavy"],
        "Probability (%)": [prob_map["Normal"], prob_map["Moderate"], prob_map["Heavy"]],
    })
    fig_prob = px.bar(
        prob_df,
        x="Class",
        y="Probability (%)",
        color="Class",
        color_discrete_map=CLASS_COLORS,
        text="Probability (%)",
    )
    style_plot(fig_prob, height=270, title="Class Probability Distribution")
    fig_prob.update_yaxes(range=[0, 105])
    st.plotly_chart(fig_prob, width="stretch")

    # --- SECTION B: MODEL EVALUATION ON HELD-OUT OCT-DEC 2024 ---
    st.markdown("---")
    st.markdown("### 2. Classifier Performance on Held-Out Oct–Dec 2024 Ground Truth")
    tm = clf_meta.get("test_metrics", {})
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Test Accuracy", f"{tm.get('accuracy', 0) * 100:.2f}%")
    e2.metric("Macro F1-Score", f"{tm.get('macro_f1', 0):.3f}")
    e3.metric("Test Readings Evaluated", f"{clf_meta.get('test_rows', 0):,}")
    e4.metric("Network Sensors Classified", f"{len(net_clf_df):,}" if not net_clf_df.empty else "0")

    ev_l, ev_r = st.columns(2)
    with ev_l:
        cm = np.asarray(tm.get("confusion_matrix", [[0, 0, 0], [0, 0, 0], [0, 0, 0]]))
        cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
        fig_cm = px.imshow(
            cm_pct,
            x=["Pred Normal", "Pred Moderate", "Pred Heavy"],
            y=["True Normal", "True Moderate", "True Heavy"],
            text_auto=".1f",
            color_continuous_scale=SCALE_FLOW,
            labels={"color": "Row %"},
        )
        style_plot(fig_cm, height=320, title="Confusion Matrix (Row-Normalized %, Oct–Dec Test)")
        st.plotly_chart(fig_cm, width="stretch")

    with ev_r:
        per_cls = tm.get("per_class", {})
        if per_cls:
            pc_df = pd.DataFrame([
                {
                    "Class": CLASS_LABELS[c],
                    "Precision": v["precision"],
                    "Recall": v["recall"],
                    "F1-Score": v["f1"],
                    "Support": v["support"],
                }
                for c, v in per_cls.items()
            ])
            st.markdown("**Per-Class Evaluation Metrics (Oct–Dec 2024)**")
            st.dataframe(pc_df, width="stretch", hide_index=True)

        # Feature importance for Heavy class
        feat_names = clf_meta.get("feature_names", [])
        W = np.asarray(clf_model.get("W", []))
        if len(feat_names) == W.shape[0] and W.shape[1] >= 3:
            imp = pd.DataFrame({
                "Feature": feat_names,
                "Weight Magnitude": np.linalg.norm(W, axis=1),
            }).sort_values("Weight Magnitude", ascending=True)
            fig_imp = px.bar(
                imp.tail(10),
                x="Weight Magnitude",
                y="Feature",
                orientation="h",
                color_discrete_sequence=[PALETTE_PRIMARY],
            )
            style_plot(fig_imp, height=240, title="Top Classification Drivers (|W|)")
            st.plotly_chart(fig_imp, width="stretch")

    # --- SECTION C: NETWORK-WIDE PEAK-HOUR CLASSIFICATION ---
    if not net_clf_df.empty:
        st.markdown("---")
        st.markdown("### 3. Network-Wide Peak-Hour Congestion Classification (4,769 Sensors)")
        nc = net_clf_df.copy()
        nc["Class"] = nc["predicted_class"].map(CLASS_LABELS).fillna("Normal")
        counts = nc["Class"].value_counts()

        m1, m2, m3 = st.columns(3)
        m1.metric("Peak-Hour Normal Sensors", f"{int(counts.get('Normal', 0)):,}")
        m2.metric("Peak-Hour Moderate Sensors", f"{int(counts.get('Moderate', 0)):,}")
        m3.metric("Peak-Hour Heavy Sensors", f"{int(counts.get('Heavy', 0)):,}")

        geo = nc[
            nc["latitude"].between(MADRID_MAP_BOUNDS["south"], MADRID_MAP_BOUNDS["north"])
            & nc["longitude"].between(MADRID_MAP_BOUNDS["west"], MADRID_MAP_BOUNDS["east"])
        ].copy()
        if not geo.empty:
            fig_map = px.scatter_map(
                geo,
                lat="latitude",
                lon="longitude",
                color="Class",
                color_discrete_map=CLASS_COLORS,
                hover_name="sensor_id",
                hover_data=["osm_name", "district", "peak_flow_veh_h", "peak_occ_pct", "prob_heavy"],
                center=MADRID_MAP_CENTER,
                zoom=10.8,
                map_style="carto-positron",
            )
            lock_madrid_map(
                fig_map,
                height=440,
                title="Madrid Network Peak-Hour Congestion Classification Map",
                zoom=10.8,
            )
            st.plotly_chart(fig_map, width="stretch", config=MADRID_MAP_CONFIG)

        sel_cls = st.multiselect(
            "Filter Classified Sensors by Predicted Class",
            ["Heavy", "Moderate", "Normal"],
            default=["Heavy", "Moderate"],
            key="clf_net_filter",
        )
        sub_net = nc[nc["Class"].isin(sel_cls)].sort_values("prob_heavy", ascending=False).head(sensor_limit)
        if not sub_net.empty:
            show_cols = [c for c in ["sensor_id", "osm_name", "district", "Class", "peak_flow_veh_h", "peak_occ_pct", "prob_normal", "prob_moderate", "prob_heavy"] if c in sub_net.columns]
            st.dataframe(sub_net[show_cols], width="stretch", hide_index=True)
            st.download_button(
                "Download Classified Sensors CSV",
                data=sub_net[show_cols].to_csv(index=False).encode("utf-8"),
                file_name="network_congestion_classification.csv",
                mime="text/csv",
                key="dl_net_clf",
            )
