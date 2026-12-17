"""dashboard/query_lab.py -- Complex Query Execution Lab & Live SQL Sandbox.

Provides:
1. Pre-executed Spark SQL & _mod comparison across 120+ queries (Groups A-F, T)
   with real wall-clock timings, row counts, and auto-visualizations.
2. Live Interactive Complex SQL Sandbox backed by an in-memory SQLite engine
   loaded from the Parquet analytical marts (supports CTEs, Window Functions,
   JOINs, GROUP BY, HAVING) for instant live demo execution.
"""
import os
import sqlite3
import subprocess
import sys
import time

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.theme import (
    PALETTE_PRIMARY,
    PALETTE_SECONDARY,
    SCALE_FLOW,
    render_callout,
    render_chart_description,
    render_section_title,
    style_plot,
)

QUERY_GROUPS = {
    "All Groups": None,
    "A · Data Quality & Hardware Anomalies": "A",
    "B · Diurnal & Flow Profiles": "B",
    "C · Seasonal & Monthly Dynamics": "C",
    "D · Spatial Chokepoints & Hotspots": "D",
    "E · Congestion Episodes & Persistence": "E",
    "F · Advanced Windowing & Ranking": "F",
    "T · Threshold Calibration": "T",
}

DEMO_PRESETS = {
    "1. Window Function: Peak Congestion Hour per District (CTE + ROW_NUMBER)": {
        "desc": "Uses a Common Table Expression (CTE) and ROW_NUMBER() OVER (PARTITION BY district ORDER BY pct_congested DESC) to identify each Madrid district's single worst congestion hour.",
        "sql": """WITH district_hourly AS (
    SELECT
        sm.district,
        sh.hour,
        ROUND(SUM(sh.sum_speed_f) * 1.0 / CASE WHEN SUM(sh.n_f) > 0 THEN SUM(sh.n_f) ELSE 1 END, 2) AS avg_speed,
        ROUND(100.0 * SUM(sh.n_mod + sh.n_heavy) / CASE WHEN SUM(sh.n_eval) > 0 THEN SUM(sh.n_eval) ELSE 1 END, 2) AS pct_congested
    FROM sensor_hour sh
    JOIN (SELECT DISTINCT sensor_id, district FROM sensor_month WHERE district IS NOT NULL) sm
        ON sh.sensor_id = sm.sensor_id
    GROUP BY sm.district, sh.hour
    HAVING SUM(sh.n_eval) >= 1000
),
ranked AS (
    SELECT
        district,
        hour AS peak_hour,
        avg_speed,
        pct_congested,
        ROW_NUMBER() OVER (PARTITION BY district ORDER BY pct_congested DESC) AS rn
    FROM district_hourly
)
SELECT district, peak_hour, avg_speed, pct_congested
FROM ranked
WHERE rn = 1
ORDER BY pct_congested DESC
LIMIT 15;""",
    },
    "2. Multi-Table JOIN: Bottlenecks (Capacity + Efficiency + Episodes)": {
        "desc": "Joins capacity_utilization, traffic_efficiency, and sensor_episodes to pinpoint corridors suffering simultaneous high saturation, low efficiency, and long episode durations.",
        "sql": """SELECT
    c.sensor_id,
    c.osm_name,
    c.district,
    ROUND(c.peak_utilization_pct, 1) AS peak_utilization_pct,
    ROUND(e.traffic_efficiency_index, 1) AS efficiency_index,
    ep.episode_count,
    ROUND(ep.max_episode_min, 0) AS max_episode_min
FROM capacity_utilization c
JOIN traffic_efficiency e ON c.sensor_id = e.sensor_id
JOIN sensor_episodes ep ON c.sensor_id = ep.sensor_id
WHERE c.is_calculable = 1
  AND ep.episode_count >= 50
ORDER BY c.peak_utilization_pct DESC, e.traffic_efficiency_index ASC
LIMIT 15;""",
    },
    "3. Temporal Windowing: Month-over-Month Congestion Delta (LAG)": {
        "desc": "Applies LAG() OVER (ORDER BY month) on monthly network aggregations to quantify the September–October post-summer congestion surge and August holiday drop.",
        "sql": """WITH monthly AS (
    SELECT
        month,
        SUM(n_eval) AS total_eval,
        ROUND(100.0 * SUM(n_mod + n_heavy) / CASE WHEN SUM(n_eval) > 0 THEN SUM(n_eval) ELSE 1 END, 2) AS pct_congested,
        ROUND(SUM(sum_flow) * 1.0 / CASE WHEN SUM(n) > 0 THEN SUM(n) ELSE 1 END, 1) AS mean_flow
    FROM hourly
    GROUP BY month
)
SELECT
    month,
    mean_flow,
    pct_congested,
    ROUND(pct_congested - LAG(pct_congested) OVER (ORDER BY month), 2) AS mom_congestion_delta
FROM monthly
ORDER BY month;""",
    },
    "4. Episode Persistence & DENSE_RANK Severity Audit": {
        "desc": "Filters corridors with >= 100 congestion episodes and ranks them using DENSE_RANK() by mean episode duration to separate chronic bottlenecks from transient spikes.",
        "sql": """SELECT
    sensor_id,
    osm_name,
    district,
    episode_count,
    ROUND(avg_episode_min, 1) AS avg_episode_min,
    ROUND(max_episode_min, 0) AS max_episode_min,
    DENSE_RANK() OVER (ORDER BY avg_episode_min DESC) AS persistence_rank
FROM sensor_episodes
WHERE episode_count >= 100
ORDER BY avg_episode_min DESC
LIMIT 15;""",
    },
    "5. Anomaly Z-Score Severity & Sensor Health Join": {
        "desc": "Combines statistical anomaly outliers (Z-score) with sensor completeness metrics to verify that extreme traffic spikes are genuine physical events rather than hardware errors.",
        "sql": """SELECT
    a.sensor_id,
    a.hour,
    a.metric,
    ROUND(a.z_score, 2) AS z_score,
    ROUND(a.observed_value, 1) AS observed_value,
    ROUND(a.baseline_value, 1) AS baseline_value,
    ROUND(h.completeness_pct, 1) AS completeness_pct,
    ROUND(h.error_rate_pct, 2) AS error_rate_pct
FROM anomalies a
LEFT JOIN sensor_health h ON a.sensor_id = h.sensor_id
WHERE ABS(a.z_score) >= 3.0
ORDER BY ABS(a.z_score) DESC
LIMIT 20;""",
    },
    "6. Predictive Network: ML-Imputed Speed & Corridor Delay Ranking": {
        "desc": "Joins ML virtual speed coverage with K-Means road archetypes and corridor TTI/VHD/CO2 impact metrics.",
        "sql": """SELECT
    c.osm_name AS corridor,
    c.district,
    c.sensor_count,
    c.tti,
    c.daily_vhd,
    c.daily_excess_co2_kg,
    ROUND(AVG(v.effective_speed), 1) AS avg_effective_speed
FROM corridor_metrics c
JOIN virtual_speed_network v ON c.osm_name = v.osm_name
GROUP BY c.osm_name, c.district, c.sensor_count, c.tti, c.daily_vhd, c.daily_excess_co2_kg
ORDER BY c.daily_vhd DESC
LIMIT 15;""",
    },
}


@st.cache_resource
def _get_live_sqlite_conn(data_dir: str) -> sqlite3.Connection:
    """Create an in-memory SQLite database loaded with Parquet analytical marts."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    tables = [
        "hourly",
        "dow_hour",
        "sensor_hour",
        "sensor_month",
        "sensor_episodes",
        "capacity_utilization",
        "traffic_efficiency",
        "sensor_health",
        "anomalies",
        "district_month",
        "daily_congestion",
        "virtual_speed_network",
        "sensor_clusters",
        "corridor_metrics",
        "forecast_horizons",
        "sensor_drift",
        "calendar_impact",
    ]
    for tbl in tables:
        path = os.path.join(data_dir, f"{tbl}.parquet")
        if os.path.exists(path):
            df = pd.read_parquet(path)
            df.to_sql(tbl, conn, if_exists="replace", index=False)
    return conn


def _auto_plot_df(df: pd.DataFrame, title: str):
    """Automatically generate an appropriate Plotly chart from a query result DataFrame."""
    if df.empty or len(df.columns) < 2:
        return None
    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols]
    if not num_cols:
        return None

    x_col = cat_cols[0] if cat_cols else num_cols[0]
    y_candidates = [c for c in num_cols if c != x_col]
    if not y_candidates:
        return None
    y_col = y_candidates[-1] if len(y_candidates) > 1 and "id" in y_candidates[0].lower() else y_candidates[0]

    plot_df = df.head(24).copy()
    plot_df[x_col] = plot_df[x_col].astype(str)

    if x_col.lower() in {"hour", "month", "date", "dow"} and len(plot_df) > 4:
        fig = px.line(
            plot_df,
            x=x_col,
            y=y_col,
            markers=True,
            color_discrete_sequence=[PALETTE_PRIMARY],
        )
    else:
        fig = px.bar(
            plot_df,
            x=x_col,
            y=y_col,
            color=y_col,
            color_continuous_scale=SCALE_FLOW,
        )
    style_plot(fig, height=320, title=title)
    return fig


def render_complex_query_lab(base_dir: str, data_dir: str):
    """Render the Complex Query Execution Lab tab."""
    render_section_title(
        "Complex Query Execution Lab & Live SQL Sandbox",
        "Execute multi-table JOINs, CTEs, and Window Functions live in-browser, or inspect 120+ Spark SQL & _mod benchmark runs.",
        icon_name="terminal",
    )

    mode = st.radio(
        "Execution Mode",
        ["Live Interactive SQL Sandbox (Demo)", "Spark SQL & _mod Benchmark Explorer (120+ Queries)"],
        horizontal=True,
        key="query_lab_mode",
    )

    if mode == "Live Interactive SQL Sandbox (Demo)":
        render_callout(
            "<strong>Live Demo Engine:</strong> Backed by an in-memory SQLite engine pre-loaded with all Parquet analytical marts "
            "(<code>hourly</code>, <code>sensor_hour</code>, <code>sensor_month</code>, <code>sensor_episodes</code>, "
            "<code>capacity_utilization</code>, <code>traffic_efficiency</code>, <code>anomalies</code>, <code>sensor_health</code>). "
            "Supports CTEs (<code>WITH</code>), Window Functions (<code>ROW_NUMBER</code>, <code>DENSE_RANK</code>, <code>LAG</code>), and multi-table <code>JOIN</code>s.",
            kind="note",
            icon_name="zap",
        )

        preset_name = st.selectbox(
            "Choose a Curated Complex Query Preset",
            list(DEMO_PRESETS.keys()),
            key="ql_preset_select",
        )
        preset = DEMO_PRESETS[preset_name]
        st.caption(f"Query Objective: {preset['desc']}")

        sql_input = st.text_area(
            "SQL Query Editor (Editable — modify or write your own SQL)",
            value=preset["sql"],
            height=220,
            key=f"ql_editor_{preset_name[:12]}",
        )

        col_btn, col_info = st.columns([1, 3])
        with col_btn:
            run_clicked = st.button("Execute Live Query", type="primary", key="ql_run_btn")

        if run_clicked or "ql_last_result" not in st.session_state:
            conn = _get_live_sqlite_conn(data_dir)
            t0 = time.perf_counter()
            try:
                res_df = pd.read_sql_query(sql_input, conn)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                st.session_state["ql_last_result"] = res_df
                st.session_state["ql_last_ms"] = elapsed_ms
                st.session_state["ql_last_err"] = None
            except Exception as exc:  # noqa: BLE001
                st.session_state["ql_last_err"] = str(exc)
                st.session_state["ql_last_result"] = pd.DataFrame()

        if st.session_state.get("ql_last_err"):
            render_callout(f"SQL Execution Error: {st.session_state['ql_last_err']}", kind="alert")
        else:
            res_df = st.session_state.get("ql_last_result", pd.DataFrame())
            elapsed_ms = st.session_state.get("ql_last_ms", 0.0)

            m1, m2, m3 = st.columns(3)
            m1.metric("Execution Latency", f"{elapsed_ms:.1f} ms")
            m2.metric("Rows Returned", f"{len(res_df):,}")
            m3.metric("Columns", f"{len(res_df.columns)}")

            fig = _auto_plot_df(res_df, title="Live Query Output Visualization")
            if fig is not None:
                st.plotly_chart(fig, width="stretch")
                render_chart_description(
                    f"Automatically plots the top {min(len(res_df), 24)} rows returned by your live SQL query, "
                    "highlighting the primary metric distribution across the selected grouping key."
                )

            st.dataframe(res_df, width="stretch", hide_index=True)
            if not res_df.empty:
                st.download_button(
                    "Export Query Result CSV",
                    data=res_df.to_csv(index=False).encode("utf-8"),
                    file_name="live_query_result.csv",
                    mime="text/csv",
                    key="ql_dl_live",
                )

    else:
        sql_dir = os.path.join(base_dir, "queries", "sql")
        out_dir = os.path.join(base_dir, "reports", "query_outputs")
        timings_path = os.path.join(out_dir, "timings.csv")

        if not os.path.exists(sql_dir):
            render_callout("queries/sql directory not found.", kind="alert")
            return

        all_sql_files = sorted(f for f in os.listdir(sql_dir) if f.endswith(".sql") and not f.endswith("_mod.sql"))
        grp_label = st.selectbox("Filter Query Group", list(QUERY_GROUPS.keys()), key="ql_grp")
        prefix = QUERY_GROUPS[grp_label]
        filtered = [f for f in all_sql_files if (prefix is None or f.startswith(prefix))]

        selected_file = st.selectbox(
            "Select Baseline Query",
            filtered,
            index=filtered.index("B01.sql") if "B01.sql" in filtered else 0,
            key="ql_sql_pick",
        )
        qid = selected_file.replace(".sql", "")
        mod_file = f"{qid}_mod.sql"
        has_mod = os.path.exists(os.path.join(sql_dir, mod_file))

        timings_df = pd.read_csv(timings_path) if os.path.exists(timings_path) else pd.DataFrame()
        t_map = {}
        if not timings_df.empty:
            for _, r in timings_df.iterrows():
                t_map[str(r["query"])] = (float(r["seconds"]), int(r["rows"]))

        c1, c2 = st.columns(2)
        with c1:
            base_sql = open(os.path.join(sql_dir, selected_file), encoding="utf-8").read()
            base_time, base_rows = t_map.get(qid, (0.0, 0))
            st.markdown(f"**Baseline Query: `{qid}`** · Spark Runtime: `{base_time:.2f}s` · Rows: `{base_rows:,}`")
            st.code(base_sql, language="sql")

        with c2:
            if has_mod:
                mod_sql = open(os.path.join(sql_dir, mod_file), encoding="utf-8").read()
                mod_time, mod_rows = t_map.get(f"{qid}_mod", (0.0, 0))
                st.markdown(f"**Modified Variant: `{qid}_mod`** · Spark Runtime: `{mod_time:.2f}s` · Rows: `{mod_rows:,}`")
                st.code(mod_sql, language="sql")
            else:
                st.info(f"No `_mod` variant for {qid}.")

        # Load verified CSV outputs
        base_csv = os.path.join(out_dir, f"{qid}.csv")
        mod_csv = os.path.join(out_dir, f"{qid}_mod.csv")

        res_tabs = st.tabs([f"{qid} Output", f"{qid}_mod Output" if has_mod else "Runtime Comparison"])
        with res_tabs[0]:
            if os.path.exists(base_csv):
                df_out = pd.read_csv(base_csv)
                fig_b = _auto_plot_df(df_out, title=f"Spark Execution Output: {qid}")
                if fig_b is not None:
                    st.plotly_chart(fig_b, width="stretch")
                    render_chart_description(
                        f"Visualizes the verified Spark SQL output for `{qid}` executed against the 166.3M-row GO-MO Parquet lake."
                    )
                st.dataframe(df_out.head(50), width="stretch", hide_index=True)
            else:
                render_callout(f"Output CSV for {qid} not found in reports/query_outputs/.", kind="info")

        with res_tabs[1]:
            if has_mod and os.path.exists(mod_csv):
                df_mod = pd.read_csv(mod_csv)
                fig_m = _auto_plot_df(df_mod, title=f"Modified Query Output: {qid}_mod")
                if fig_m is not None:
                    st.plotly_chart(fig_m, width="stretch")
                    render_chart_description(
                        f"Visualizes the modified `{qid}_mod` Spark SQL output, demonstrating how requirement changes alter analytical granularity or ranking."
                    )
                st.dataframe(df_mod.head(50), width="stretch", hide_index=True)
            elif not timings_df.empty:
                top_t = timings_df.sort_values("seconds", ascending=False).head(20)
                fig_t = px.bar(top_t, x="query", y="seconds", color="seconds", color_continuous_scale=SCALE_FLOW)
                style_plot(fig_t, height=300, title="Top 20 Longest-Running Spark SQL Queries")
                st.plotly_chart(fig_t, width="stretch")
                render_chart_description(
                    "Compares wall-clock Spark SQL execution times (seconds) across the 166.3M-row Parquet lake."
                )

        with st.expander("Run Selected .sql via Local Spark Engine (src/spark_apps/run_query.py)"):
            st.caption("Attempts live PySpark execution on the local Parquet lake. Note: Spark 3.5 requires Java 11/17/21.")
            if st.button(f"Run {selected_file} on Spark", key="ql_run_spark"):
                with st.spinner(f"Executing {selected_file} on Apache Spark..."):
                    proc = subprocess.run(
                        [sys.executable, os.path.join(base_dir, "src", "spark_apps", "run_query.py"), os.path.join(sql_dir, selected_file)],
                        cwd=base_dir,
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    if proc.returncode == 0:
                        st.success("Spark execution succeeded!")
                        st.text(proc.stdout[-2000:])
                    else:
                        render_callout(
                            f"Spark subprocess exited with code {proc.returncode}. Use the Live SQL Sandbox above for instant interactive execution. Error: {proc.stderr[-500:]}",
                            kind="alert",
                        )
