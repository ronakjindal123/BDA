"""spatial_spillback.py -- Spatial Spillback Graph & Corridor TTI / VHD / CO2 Metrics.

1. Builds a spatial k-NN graph (neighbors <= 1.2 km via Haversine distance) around
   Madrid bottlenecks and computes hourly diurnal congestion coupling & spillback
   risk scores.
2. Groups sensors along named corridors (osm_name) to compute Traffic-Engineering
   KPIs: Travel Time Index (TTI), Planning Time Index (PTI), daily Vehicle-Hours
   of Delay (VHD), and estimated excess CO2 emissions (kg/day).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.append(".")
from config.settings import DASHBOARD_DATA  # noqa: E402
from src.ml._models import haversine_km  # noqa: E402


# Standard urban fleet excess CO2 emission factor during congested delay (kg CO2 / veh-hr)
EXCESS_CO2_KG_PER_VHD = 1.85


def run_spatial_spillback(data_dir: str = DASHBOARD_DATA) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build spillback neighbor edges and corridor-level TTI/VHD/CO2 metrics."""
    sh_path = os.path.join(data_dir, "sensor_hour.parquet")
    vs_path = os.path.join(data_dir, "virtual_speed_network.parquet")
    cap_path = os.path.join(data_dir, "capacity_utilization.parquet")

    if not os.path.exists(sh_path):
        print("[spatial_spillback] sensor_hour.parquet missing; skipping.")
        return pd.DataFrame(), pd.DataFrame()

    sh = pd.read_parquet(sh_path)
    if os.path.exists(vs_path):
        nodes = pd.read_parquet(vs_path)
    elif os.path.exists(cap_path):
        nodes = pd.read_parquet(cap_path)
    else:
        return pd.DataFrame(), pd.DataFrame()

    nodes = nodes.copy()
    nodes["sensor_id"] = nodes["sensor_id"].astype(str)
    sh = sh.copy()
    sh["sensor_id"] = sh["sensor_id"].astype(str)

    if "unified_pct_congested" not in nodes.columns:
        nodes["unified_pct_congested"] = np.where(
            nodes.get("n_eval", 0) > 0,
            100.0 * (nodes.get("n_mod", 0) + nodes.get("n_heavy", 0)) / nodes.get("n_eval", 1).clip(lower=1),
            0.0,
        )
    if "effective_speed" not in nodes.columns:
        nodes["effective_speed"] = nodes.get("ref_speed", 50.0)
    if "virtual_ref_speed" not in nodes.columns:
        nodes["virtual_ref_speed"] = nodes.get("ref_speed", nodes["effective_speed"] * 1.15)
    if "mean_flow" not in nodes.columns:
        nodes["mean_flow"] = 250.0

    # --- 1. Spatial Spillback Graph around top bottleneck nodes ---
    geo_nodes = nodes.dropna(subset=["latitude", "longitude"]).drop_duplicates("sensor_id").copy()
    edges_df = pd.DataFrame()

    if len(geo_nodes) >= 2:
        # Hourly flow/congestion signal matrix for correlation calculation
        sh["signal"] = np.where(
            sh["n_eval"] > 0,
            100.0 * (sh["n_mod"] + sh["n_heavy"]) / sh["n_eval"].clip(lower=1),
            sh["sum_flow"] / sh["n"].clip(lower=1) if "sum_flow" in sh.columns else sh["n"].astype(float),
        )
        sig_piv = sh.pivot_table(index="sensor_id", columns="hour", values="signal", aggfunc="mean").fillna(0.0)

        lat_arr = geo_nodes["latitude"].to_numpy(dtype=np.float64)
        lon_arr = geo_nodes["longitude"].to_numpy(dtype=np.float64)
        sid_arr = geo_nodes["sensor_id"].to_numpy()
        cong_arr = geo_nodes["unified_pct_congested"].to_numpy(dtype=np.float64)
        osm_arr = geo_nodes.get("osm_name", pd.Series("Unknown", index=geo_nodes.index)).fillna("Unknown").to_numpy()
        dist_arr = geo_nodes.get("district", pd.Series(np.nan, index=geo_nodes.index)).to_numpy()

        # Focus on top 80 most congested bottleneck sources to keep edge table crisp & fast
        source_indices = np.argsort(-cong_arr)[: min(80, len(geo_nodes))]
        edge_rows = []
        for idx in source_indices:
            if cong_arr[idx] < 5.0:
                continue
            d_km = haversine_km(lat_arr[idx], lon_arr[idx], lat_arr, lon_arr)
            cand = np.where((d_km > 0.01) & (d_km <= 1.2))[0]
            if len(cand) == 0:
                continue
            # Top 5 nearest neighbors
            cand = cand[np.argsort(d_km[cand])[:5]]
            src_id = sid_arr[idx]
            src_sig = sig_piv.loc[src_id].to_numpy() if src_id in sig_piv.index else None

            for n_idx in cand:
                dst_id = sid_arr[n_idx]
                corr = 0.0
                lead_corr = 0.0
                if src_sig is not None and dst_id in sig_piv.index:
                    dst_sig = sig_piv.loc[dst_id].to_numpy()
                    if np.std(src_sig) > 1e-6 and np.std(dst_sig) > 1e-6:
                        corr = float(np.corrcoef(src_sig, dst_sig)[0, 1])
                    # 1-hour lag correlation (source at t vs neighbor at t+1)
                    s_lead, d_lag = src_sig[:-1], dst_sig[1:]
                    if np.std(s_lead) > 1e-6 and np.std(d_lag) > 1e-6:
                        lead_corr = float(np.corrcoef(s_lead, d_lag)[0, 1])

                same_road = (str(osm_arr[idx]) != "Unknown") and (str(osm_arr[idx]) == str(osm_arr[n_idx]))
                dist_m = float(d_km[n_idx] * 1000.0)
                proximity_w = max(0.0, 1.0 - dist_m / 1200.0)
                risk_score = (
                    0.45 * min(cong_arr[idx] / 50.0, 1.0)
                    + 0.30 * max(corr, lead_corr, 0.0)
                    + 0.15 * proximity_w
                    + 0.10 * (1.0 if same_road else 0.0)
                ) * 100.0

                edge_rows.append({
                    "source_sensor": src_id,
                    "neighbor_sensor": dst_id,
                    "source_road": str(osm_arr[idx]),
                    "neighbor_road": str(osm_arr[n_idx]),
                    "district": dist_arr[idx],
                    "distance_m": round(dist_m, 1),
                    "same_corridor": bool(same_road),
                    "source_cong_pct": round(float(cong_arr[idx]), 2),
                    "neighbor_cong_pct": round(float(cong_arr[n_idx]), 2),
                    "diurnal_sync_r": round(corr, 3),
                    "lag_1h_spillback_r": round(lead_corr, 3),
                    "spillback_risk_score": round(float(np.clip(risk_score, 0.0, 100.0)), 1),
                    "source_lat": float(lat_arr[idx]),
                    "source_lon": float(lon_arr[idx]),
                    "neighbor_lat": float(lat_arr[n_idx]),
                    "neighbor_lon": float(lon_arr[n_idx]),
                })

        if edge_rows:
            edges_df = (
                pd.DataFrame(edge_rows)
                .sort_values("spillback_risk_score", ascending=False)
                .reset_index(drop=True)
            )
            edges_df.to_parquet(os.path.join(data_dir, "spillback_edges.parquet"), index=False)

    # --- 2. Corridor Travel Time Index (TTI), VHD & CO2 ---
    corridor_df = pd.DataFrame()
    if "osm_name" in nodes.columns:
        valid_corr = nodes[nodes["osm_name"].notna() & (nodes["osm_name"].astype(str).str.strip() != "")].copy()
        if not valid_corr.empty:
            # Estimate corridor span via geo bounding box diagonal (km), clamped to realistic 0.5..10 km
            def _span_km(g: pd.DataFrame) -> float:
                pts = g.dropna(subset=["latitude", "longitude"])
                if len(pts) < 2:
                    return 0.6
                d = haversine_km(
                    float(pts["latitude"].min()),
                    float(pts["longitude"].min()),
                    float(pts["latitude"].max()),
                    float(pts["longitude"].max()),
                )
                return float(np.clip(d, 0.5, 10.0))

            spans = valid_corr.groupby("osm_name").apply(_span_km, include_groups=False).rename("corridor_km")
            corr_agg = (
                valid_corr.groupby("osm_name")
                .agg(
                    sensor_count=("sensor_id", "count"),
                    district=("district", "first"),
                    element_type=("element_type", "first"),
                    free_flow_kmh=("virtual_ref_speed", "mean"),
                    actual_kmh=("effective_speed", "mean"),
                    mean_flow_veh_h=("mean_flow", "mean"),
                    pct_congested=("unified_pct_congested", "mean"),
                )
                .reset_index()
                .merge(spans.reset_index(), on="osm_name", how="left")
            )
            corr_agg["free_flow_kmh"] = corr_agg["free_flow_kmh"].clip(lower=15.0)
            corr_agg["actual_kmh"] = corr_agg["actual_kmh"].clip(lower=5.0)
            corr_agg["tti"] = (corr_agg["free_flow_kmh"] / corr_agg["actual_kmh"]).clip(lower=1.0).round(3)
            # Planning Time Index (~ 95th percentile travel time ratio)
            corr_agg["pti"] = (corr_agg["tti"] * (1.0 + 0.35 * (corr_agg["pct_congested"] / 100.0))).round(3)

            # Daily Vehicle-Hours of Delay (VHD) across 24h on that corridor
            ff_time_h = corr_agg["corridor_km"] / corr_agg["free_flow_kmh"]
            act_time_h = corr_agg["corridor_km"] / corr_agg["actual_kmh"]
            delay_per_veh_h = np.maximum(0.0, act_time_h - ff_time_h)
            daily_veh = corr_agg["mean_flow_veh_h"] * 24.0
            corr_agg["daily_vhd"] = (daily_veh * delay_per_veh_h).round(1)
            corr_agg["daily_excess_co2_kg"] = (corr_agg["daily_vhd"] * EXCESS_CO2_KG_PER_VHD).round(1)
            corr_agg["free_flow_kmh"] = corr_agg["free_flow_kmh"].round(1)
            corr_agg["actual_kmh"] = corr_agg["actual_kmh"].round(1)
            corr_agg["pct_congested"] = corr_agg["pct_congested"].round(2)
            corr_agg["corridor_km"] = corr_agg["corridor_km"].round(2)

            corridor_df = corr_agg.sort_values("daily_vhd", ascending=False).reset_index(drop=True)
            corridor_df.to_parquet(os.path.join(data_dir, "corridor_metrics.parquet"), index=False)

    print(
        f"[spatial_spillback] Spillback edges={len(edges_df)} | Corridor TTI/VHD/CO2 rows={len(corridor_df)}"
    )
    return edges_df, corridor_df


if __name__ == "__main__":
    run_spatial_spillback()
