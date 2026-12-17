"""virtual_speed.py -- ML Virtual Speed & City-Wide Congestion Imputation.

GO-MO encodes missing speed as 0 on ~4,386 loop detectors that still report
positive traffic flow and occupancy. This module trains a physics-informed
Ridge + Fundamental Diagram regressor on the speed-reporting sensors (validated
via 5-fold Grouped Cross-Validation by sensor_id) and imputes operational speed,
speed_ratio, and congestion share across all 4,810 reporting stations.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.append(".")
from config.settings import DASHBOARD_DATA, REPORTS, T_HEAVY, T_MODERATE  # noqa: E402
from src.ml._models import RidgeModel, LogisticModel, classification_metrics, regression_metrics  # noqa: E402


def _build_sensor_hour_features(
    sh: pd.DataFrame,
    cap: pd.DataFrame,
    sm: pd.DataFrame,
) -> pd.DataFrame:
    """Assemble sensor-hour feature matrix using additive marts and road metadata."""
    df = sh.copy()
    df["sensor_id"] = df["sensor_id"].astype(str)

    # Observed flow & occupancy per sensor-hour (fallback to sensor mean if absent)
    if "sum_flow" in df.columns:
        df["mean_flow"] = df["sum_flow"] / df["n"].clip(lower=1)
    else:
        df["mean_flow"] = np.nan

    if "sum_occ" in df.columns:
        df["mean_occ"] = df["sum_occ"] / df["n"].clip(lower=1)
    else:
        df["mean_occ"] = np.nan

    df["obs_speed"] = np.where(df["n_f"] > 0, df["sum_speed_f"] / df["n_f"].clip(lower=1), np.nan)
    df["obs_pct_cong"] = np.where(
        df["n_eval"] > 0,
        100.0 * (df["n_mod"] + df["n_heavy"]) / df["n_eval"].clip(lower=1),
        np.nan,
    )

    # Join static road attributes & capacity
    keep_cap = [
        c
        for c in [
            "sensor_id",
            "lanes",
            "max_speed",
            "element_type",
            "district",
            "osm_name",
            "latitude",
            "longitude",
            "ref_speed",
            "occ_crit",
            "mean_flow",
            "mean_occ",
            "capacity",
            "mean_utilization_pct",
        ]
        if c in cap.columns
    ]
    cap_sub = cap[keep_cap].drop_duplicates("sensor_id").copy()
    cap_sub["sensor_id"] = cap_sub["sensor_id"].astype(str)
    cap_sub = cap_sub.rename(columns={"mean_flow": "sensor_mean_flow", "mean_occ": "sensor_mean_occ"})

    df = df.merge(cap_sub, on="sensor_id", how="left")

    # Coordinate fallback from sensor_month if missing in cap
    if ("latitude" not in df.columns or df["latitude"].isna().all()) and not sm.empty:
        geo_cols = [c for c in ["sensor_id", "lat", "lon", "district", "element_type"] if c in sm.columns]
        if len(geo_cols) >= 2:
            geo = sm[geo_cols].drop_duplicates("sensor_id").copy()
            geo["sensor_id"] = geo["sensor_id"].astype(str)
            df = df.merge(geo, on="sensor_id", how="left", suffixes=("", "_sm"))
            if "lat" in df.columns and "latitude" not in df.columns:
                df["latitude"] = df["lat"]
            if "lon" in df.columns and "longitude" not in df.columns:
                df["longitude"] = df["lon"]

    # Fill missing hourly flow/occ with sensor annual mean + diurnal multiplier
    hr_profile = df.groupby("hour")["mean_flow"].transform("mean")
    net_flow_mean = max(float(df["mean_flow"].mean(skipna=True)) if df["mean_flow"].notna().any() else 250.0, 1.0)
    diurnal_factor = (hr_profile / net_flow_mean).fillna(1.0).clip(0.15, 2.5)

    sensor_flow = df["sensor_mean_flow"] if "sensor_mean_flow" in df.columns else pd.Series(np.nan, index=df.index)
    sensor_occ = df["sensor_mean_occ"] if "sensor_mean_occ" in df.columns else pd.Series(np.nan, index=df.index)

    df["flow_est"] = df["mean_flow"].fillna(sensor_flow * diurnal_factor).fillna(250.0 * diurnal_factor)
    df["lanes_clean"] = df["lanes"].fillna(2.0).clip(lower=1.0, upper=8.0)
    df["max_speed_clean"] = df["max_speed"].fillna(50.0).clip(lower=20.0, upper=120.0)
    df["flow_per_lane"] = df["flow_est"] / df["lanes_clean"]
    df["occ_est"] = (
        df["mean_occ"]
        .fillna(sensor_occ * diurnal_factor)
        .fillna((df["flow_per_lane"] / 1800.0) * 32.0)
        .clip(0.0, 100.0)
    )
    df["utilization_ratio"] = (df["flow_est"] / df["capacity"].fillna(df["lanes_clean"] * 1800.0).clip(lower=100.0)).clip(0.0, 2.0)

    elem = df["element_type"].fillna("URB").astype(str)
    df["is_m30"] = (elem == "M30").astype(float)
    df["is_urb"] = (elem == "URB").astype(float)
    angle = 2.0 * np.pi * df["hour"].astype(float) / 24.0
    df["sin_hour"] = np.sin(angle)
    df["cos_hour"] = np.cos(angle)
    df["occ_sq"] = df["occ_est"] ** 2
    df["flow_occ_interact"] = df["flow_per_lane"] * df["occ_est"]
    # Greenshields physical anchor: v_free * (1 - occ / occ_jam)
    df["greenshields_anchor"] = df["max_speed_clean"] * np.clip(1.0 - df["occ_est"] / 65.0, 0.15, 1.0)
    return df


FEATURE_COLS = [
    "flow_per_lane",
    "occ_est",
    "occ_sq",
    "flow_occ_interact",
    "utilization_ratio",
    "max_speed_clean",
    "lanes_clean",
    "is_m30",
    "is_urb",
    "sin_hour",
    "cos_hour",
    "greenshields_anchor",
]


def run_virtual_speed(data_dir: str = DASHBOARD_DATA, reports_dir: str = REPORTS) -> tuple[pd.DataFrame, dict]:
    """Train & spatially validate virtual speed imputation across all sensors."""
    sh_path = os.path.join(data_dir, "sensor_hour.parquet")
    cap_path = os.path.join(data_dir, "capacity_utilization.parquet")
    sm_path = os.path.join(data_dir, "sensor_month.parquet")

    if not os.path.exists(sh_path) or not os.path.exists(cap_path):
        print("[virtual_speed] Required dashboard marts missing; skipping.")
        return pd.DataFrame(), {}

    sh = pd.read_parquet(sh_path)
    cap = pd.read_parquet(cap_path)
    sm = pd.read_parquet(sm_path) if os.path.exists(sm_path) else pd.DataFrame()
    if sh.empty or cap.empty:
        return pd.DataFrame(), {}

    feat_df = _build_sensor_hour_features(sh, cap, sm)

    # Training set: metered sensor-hours with valid speed observations
    train_mask = feat_df["obs_speed"].notna() & (feat_df["n_f"] >= 50) & (feat_df["obs_speed"] > 3.0)
    train_df = feat_df[train_mask].copy()

    if len(train_df) < 50:
        print("[virtual_speed] Too few speed-reporting observations to train.")
        return pd.DataFrame(), {}

    # 5-fold GroupKFold by sensor_id so evaluation measures generalization to unseen sensors
    unique_sensors = np.array(sorted(train_df["sensor_id"].unique()))
    rng = np.random.default_rng(42)
    shuffled = unique_sensors.copy()
    rng.shuffle(shuffled)
    n_folds = min(5, max(len(shuffled), 1))
    sensor_to_fold = {sid: int(i % n_folds) for i, sid in enumerate(shuffled)}
    folds = train_df["sensor_id"].map(sensor_to_fold).to_numpy()

    X_train = train_df[FEATURE_COLS].to_numpy(dtype=np.float64)
    y_speed = train_df["obs_speed"].to_numpy(dtype=np.float64)
    y_cong_bin = (train_df["obs_pct_cong"].fillna(0.0) >= 15.0).astype(int).to_numpy()

    oof_speed = np.full(len(train_df), np.nan, dtype=np.float64)
    oof_cong_prob = np.full(len(train_df), np.nan, dtype=np.float64)

    if n_folds >= 2:
        for f_idx in range(n_folds):
            val_m = folds == f_idx
            tr_m = ~val_m
            if not np.any(tr_m) or not np.any(val_m):
                continue
            reg = RidgeModel(alpha=10.0).fit(X_train[tr_m], y_speed[tr_m])
            pred = reg.predict(X_train[val_m])
            max_lim = train_df.iloc[val_m]["max_speed_clean"].to_numpy() * 1.25
            oof_speed[val_m] = np.clip(pred, 5.0, max_lim)

            if len(np.unique(y_cong_bin[tr_m])) >= 2:
                clf = LogisticModel(lr=0.15, alpha=2.0, max_iter=350).fit(X_train[tr_m], y_cong_bin[tr_m])
                oof_cong_prob[val_m] = clf.predict_proba(X_train[val_m])
            else:
                oof_cong_prob[val_m] = float(np.mean(y_cong_bin[tr_m]))
    else:
        reg = RidgeModel(alpha=10.0).fit(X_train, y_speed)
        oof_speed = np.clip(reg.predict(X_train), 5.0, train_df["max_speed_clean"].to_numpy() * 1.25)
        oof_cong_prob = np.full(len(train_df), float(np.mean(y_cong_bin)))

    reg_metrics = regression_metrics(y_speed, oof_speed)
    clf_metrics = classification_metrics(y_cong_bin, oof_cong_prob)

    # Fit final full models and predict across all sensor-hours
    final_reg = RidgeModel(alpha=10.0).fit(X_train, y_speed)
    X_all = feat_df[FEATURE_COLS].to_numpy(dtype=np.float64)
    raw_pred_speed = final_reg.predict(X_all)
    feat_df["pred_speed"] = np.clip(raw_pred_speed, 5.0, feat_df["max_speed_clean"] * 1.25)

    if len(np.unique(y_cong_bin)) >= 2:
        final_clf = LogisticModel(lr=0.15, alpha=2.0, max_iter=400).fit(X_train, y_cong_bin)
        feat_df["pred_cong_prob"] = final_clf.predict_proba(X_all)
    else:
        feat_df["pred_cong_prob"] = float(np.mean(y_cong_bin))

    # Effective speed uses direct metered speed when available, else ML-imputed speed
    feat_df["has_direct_speed"] = feat_df["obs_speed"].notna() & (feat_df["n_f"] >= 50)
    feat_df["effective_speed"] = np.where(feat_df["has_direct_speed"], feat_df["obs_speed"], feat_df["pred_speed"])

    # Per-sensor virtual free-flow P85 speed across its 24 hours and implied congestion share
    sensor_ref = (
        feat_df.groupby("sensor_id")["effective_speed"]
        .quantile(0.85)
        .rename("virtual_ref_speed")
        .reset_index()
    )
    feat_df = feat_df.merge(sensor_ref, on="sensor_id", how="left")
    feat_df["virtual_ref_speed"] = feat_df["ref_speed"].fillna(feat_df["virtual_ref_speed"]).clip(lower=15.0)
    feat_df["speed_ratio"] = feat_df["effective_speed"] / feat_df["virtual_ref_speed"]
    feat_df["hour_congested_est"] = (feat_df["speed_ratio"] < T_MODERATE).astype(float)
    feat_df["hour_heavy_est"] = (
        (feat_df["speed_ratio"] < T_HEAVY) & (feat_df["occ_est"] >= feat_df["occ_crit"].fillna(12.0))
    ).astype(float)

    # Aggregate to network-wide 4,810-sensor table
    agg_spec = {
        "n_obs": ("n", "sum"),
        "n_eval": ("n_eval", "sum"),
        "n_mod": ("n_mod", "sum"),
        "n_heavy": ("n_heavy", "sum"),
        "has_direct_speed": ("has_direct_speed", "any"),
        "mean_direct_speed": ("obs_speed", "mean"),
        "imputed_mean_speed": ("pred_speed", "mean"),
        "effective_speed": ("effective_speed", "mean"),
        "virtual_ref_speed": ("virtual_ref_speed", "first"),
        "mean_flow": ("flow_est", "mean"),
        "mean_occ": ("occ_est", "mean"),
        "pred_cong_prob": ("pred_cong_prob", "mean"),
        "est_congested_hours_share": ("hour_congested_est", "mean"),
        "est_heavy_hours_share": ("hour_heavy_est", "mean"),
        "lanes": ("lanes_clean", "first"),
        "max_speed": ("max_speed_clean", "first"),
        "element_type": ("element_type", "first"),
        "district": ("district", "first"),
        "osm_name": ("osm_name", "first"),
        "latitude": ("latitude", "first"),
        "longitude": ("longitude", "first"),
    }
    net = feat_df.groupby("sensor_id").agg(**agg_spec).reset_index()

    direct_pct_cong = np.where(
        net["n_eval"] > 0,
        100.0 * (net["n_mod"] + net["n_heavy"]) / net["n_eval"].clip(lower=1),
        np.nan,
    )
    ml_pct_cong = (0.5 * (net["est_congested_hours_share"] * 100.0) + 0.5 * (net["pred_cong_prob"] * 100.0)).clip(0.0, 100.0)

    net["speed_source"] = np.where(net["n_eval"] > 0, "Direct Metered", "ML Imputed")
    net["unified_pct_congested"] = np.where(net["n_eval"] > 0, direct_pct_cong, ml_pct_cong).round(2)
    net["unified_pct_heavy"] = np.where(
        net["n_eval"] > 0,
        100.0 * net["n_heavy"] / net["n_eval"].clip(lower=1),
        (net["est_heavy_hours_share"] * 100.0).clip(0.0, 100.0),
    ).round(2)
    net["effective_speed"] = net["effective_speed"].round(2)
    net["imputed_mean_speed"] = net["imputed_mean_speed"].round(2)
    net["virtual_ref_speed"] = net["virtual_ref_speed"].round(2)
    net["uncertainty_rmse_kmh"] = round(reg_metrics["rmse"], 2)

    out_pq = os.path.join(data_dir, "virtual_speed_network.parquet")
    net.to_parquet(out_pq, index=False)

    metrics = {
        "n_train_sensor_hours": int(len(train_df)),
        "n_train_sensors": int(len(unique_sensors)),
        "n_total_sensors": int(len(net)),
        "n_direct_metered_sensors": int((net["speed_source"] == "Direct Metered").sum()),
        "n_ml_imputed_sensors": int((net["speed_source"] == "ML Imputed").sum()),
        "cv_folds": int(n_folds),
        "speed_regression_cv": reg_metrics,
        "congestion_hotspot_cv": clf_metrics,
    }
    os.makedirs(reports_dir, exist_ok=True)
    with open(os.path.join(reports_dir, "virtual_speed_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    print(
        f"[virtual_speed] Saved {len(net)} sensors ({metrics['n_ml_imputed_sensors']} imputed) | "
        f"Spatial-CV RMSE={reg_metrics['rmse']} km/h, R2={reg_metrics['r2']}"
    )
    return net, metrics


if __name__ == "__main__":
    run_virtual_speed()
