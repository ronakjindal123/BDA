"""corridor_clustering.py -- Unsupervised Road-Regime Archetyping (K-Means++).

Clusters Madrid traffic sensors by their normalized 24-hour diurnal demand
shape, morning/evening peak asymmetry, congestion intensity, and road metadata
to resolve the pooled correlation paradox across heterogeneous street types.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.append(".")
from config.settings import DASHBOARD_DATA, REPORTS  # noqa: E402
from src.ml._models import KMeansModel  # noqa: E402


def _name_cluster(centroid_row: pd.Series) -> str:
    """Assign an interpretable urban-mobility archetype name from centroid traits."""
    am_ratio = float(centroid_row["am_peak_share"])
    pm_ratio = float(centroid_row["pm_peak_share"])
    night_ratio = float(centroid_row["night_share"])
    m30_share = float(centroid_row["m30_share"])
    cong = float(centroid_row["pct_congested"])

    if m30_share >= 0.45:
        return "Express Ring Road (M-30)"
    if cong >= 18.0:
        return "Chronic Urban Bottleneck"
    if am_ratio - pm_ratio >= 0.025:
        return "Morning Inbound Commuter"
    if pm_ratio - am_ratio >= 0.025:
        return "Evening Outbound / Commercial"
    if night_ratio >= 0.075:
        return "Nightlife / Late-Activity Hub"
    return "Balanced Neighborhood Arterial"


def run_corridor_clustering(data_dir: str = DASHBOARD_DATA, reports_dir: str = REPORTS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cluster sensors into functional mobility archetypes."""
    sh_path = os.path.join(data_dir, "sensor_hour.parquet")
    vs_path = os.path.join(data_dir, "virtual_speed_network.parquet")
    cap_path = os.path.join(data_dir, "capacity_utilization.parquet")

    if not os.path.exists(sh_path):
        print("[corridor_clustering] sensor_hour.parquet missing; skipping.")
        return pd.DataFrame(), pd.DataFrame()

    sh = pd.read_parquet(sh_path)
    if sh.empty:
        return pd.DataFrame(), pd.DataFrame()

    sh = sh.copy()
    sh["sensor_id"] = sh["sensor_id"].astype(str)
    if "sum_flow" in sh.columns:
        sh["hourly_val"] = sh["sum_flow"] / sh["n"].clip(lower=1)
    else:
        sh["hourly_val"] = sh["n"].astype(float)

    # Pivot 24-hour sensor diurnal signature
    piv = sh.pivot_table(index="sensor_id", columns="hour", values="hourly_val", aggfunc="mean").fillna(0.0)
    for hr in range(24):
        if hr not in piv.columns:
            piv[hr] = 0.0
    piv = piv[list(range(24))]

    row_sums = piv.sum(axis=1).replace(0.0, 1.0)
    norm_prof = piv.div(row_sums, axis=0)

    # Peak window shares
    features = pd.DataFrame(index=norm_prof.index)
    features["am_peak_share"] = norm_prof[[7, 8, 9]].sum(axis=1)
    features["midday_share"] = norm_prof[[12, 13, 14, 15]].sum(axis=1)
    features["pm_peak_share"] = norm_prof[[17, 18, 19, 20]].sum(axis=1)
    features["night_share"] = norm_prof[[0, 1, 2, 3, 4]].sum(axis=1)
    features["peak_to_mean"] = piv.max(axis=1) / piv.mean(axis=1).replace(0.0, 1.0)

    # Merge virtual speed / metadata attributes if available
    if os.path.exists(vs_path):
        vs = pd.read_parquet(vs_path)
        vs["sensor_id"] = vs["sensor_id"].astype(str)
        meta_cols = [
            c for c in [
                "sensor_id", "effective_speed", "unified_pct_congested", "mean_flow",
                "element_type", "district", "osm_name", "latitude", "longitude",
            ]
            if c in vs.columns
        ]
        meta_df = vs[meta_cols].drop_duplicates("sensor_id").set_index("sensor_id")
        features = features.join(meta_df, how="left")
    elif os.path.exists(cap_path):
        cap = pd.read_parquet(cap_path)
        cap["sensor_id"] = cap["sensor_id"].astype(str)
        meta_cols = [
            c for c in ["sensor_id", "mean_flow", "element_type", "district", "osm_name", "latitude", "longitude"]
            if c in cap.columns
        ]
        meta_df = cap[meta_cols].drop_duplicates("sensor_id").set_index("sensor_id")
        features = features.join(meta_df, how="left")

    features["pct_congested"] = features.get("unified_pct_congested", pd.Series(10.0, index=features.index)).fillna(10.0)
    features["effective_speed"] = features.get("effective_speed", pd.Series(50.0, index=features.index)).fillna(50.0)
    features["mean_flow"] = features.get("mean_flow", pd.Series(250.0, index=features.index)).fillna(250.0)
    features["is_m30"] = (features.get("element_type", pd.Series("URB", index=features.index)).fillna("URB") == "M30").astype(float)

    # Build clustering matrix: normalized 24h profile + structural traits
    cluster_matrix = pd.concat(
        [
            norm_prof,
            features[["am_peak_share", "pm_peak_share", "night_share", "pct_congested", "effective_speed", "is_m30"]],
        ],
        axis=1,
    ).to_numpy(dtype=np.float64)

    # Select optimal k in {4, 5, 6} by silhouette score when enough sensors exist
    n_sensors = len(features)
    if n_sensors < 6:
        k_best = max(1, min(n_sensors, 3))
        km = KMeansModel(n_clusters=k_best, random_state=42)
        labels = km.fit_predict(cluster_matrix)
        sil = 0.0
    else:
        best_km, best_labels, best_sil, best_k = None, None, -1.0, 5
        for k_cand in (4, 5, 6):
            if k_cand >= n_sensors:
                continue
            km_cand = KMeansModel(n_clusters=k_cand, random_state=42)
            lbl_cand = km_cand.fit_predict(cluster_matrix)
            sil_cand = km_cand.silhouette_score(cluster_matrix)
            if sil_cand > best_sil:
                best_km, best_labels, best_sil, best_k = km_cand, lbl_cand, sil_cand, k_cand
        km, labels, sil, k_best = best_km, best_labels, best_sil, best_k

    features["cluster_id"] = labels
    centroids = (
        features.groupby("cluster_id")
        .agg(
            sensor_count=("cluster_id", "count"),
            am_peak_share=("am_peak_share", "mean"),
            pm_peak_share=("pm_peak_share", "mean"),
            midday_share=("midday_share", "mean"),
            night_share=("night_share", "mean"),
            pct_congested=("pct_congested", "mean"),
            effective_speed=("effective_speed", "mean"),
            mean_flow=("mean_flow", "mean"),
            m30_share=("is_m30", "mean"),
        )
        .reset_index()
    )

    # Ensure unique human-readable archetype names
    used_names: dict[str, int] = {}
    archetype_map: dict[int, str] = {}
    for _, crow in centroids.sort_values("pct_congested", ascending=False).iterrows():
        base_name = _name_cluster(crow)
        count = used_names.get(base_name, 0) + 1
        used_names[base_name] = count
        final_name = base_name if count == 1 else f"{base_name} #{count}"
        archetype_map[int(crow["cluster_id"])] = final_name

    features["archetype"] = features["cluster_id"].map(archetype_map)
    out_sensors = features.reset_index().rename(columns={"index": "sensor_id"})

    # Hourly centroid curves for radar/line plots
    norm_with_cluster = norm_prof.copy()
    norm_with_cluster["cluster_id"] = labels
    norm_with_cluster["archetype"] = norm_with_cluster["cluster_id"].map(archetype_map)
    prof_long = (
        norm_with_cluster.groupby(["cluster_id", "archetype"])[list(range(24))]
        .mean()
        .reset_index()
        .melt(id_vars=["cluster_id", "archetype"], var_name="hour", value_name="flow_share_pct")
    )
    prof_long["flow_share_pct"] = (prof_long["flow_share_pct"] * 100.0).round(2)

    out_sensors.to_parquet(os.path.join(data_dir, "sensor_clusters.parquet"), index=False)
    prof_long.to_parquet(os.path.join(data_dir, "cluster_profiles.parquet"), index=False)

    os.makedirs(reports_dir, exist_ok=True)
    with open(os.path.join(reports_dir, "clustering_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "n_sensors": int(n_sensors),
                "k_selected": int(k_best),
                "silhouette_score": round(float(sil), 4),
                "archetypes": centroids.assign(archetype=centroids["cluster_id"].map(archetype_map)).to_dict(orient="records"),
            },
            fh,
            indent=2,
        )

    print(f"[corridor_clustering] Clustered {n_sensors} sensors into k={k_best} archetypes (silhouette={sil:.3f})")
    return out_sensors, prof_long


if __name__ == "__main__":
    run_corridor_clustering()
