"""build_prediction_marts.py -- Spark aggregation + ML training for:
1. Traffic Intensity Prediction (given sensor_id + day of week + hour)
2. Traffic Congestion Classification (Normal / Moderate / Heavy)

Runs Spark once over data/lake/congestion (1.2 GB) to build:
- dashboard/data/sensor_dow_hour.parquet (exact train/test additive stats per sensor, dow, hour)
- dashboard/data/prediction_sensor_dow.parquet (predicted traffic intensity for every sensor x dow x hour)
- dashboard/data/congestion_clf_eval.parquet (held-out Oct-Dec classification predictions & sensor profiles)
- reports/prediction_metrics.json (honest Jan-Sep -> Oct-Dec test metrics + model weights)
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.append(".")
from config.settings import DASHBOARD_DATA, REPORTS  # noqa: E402
from src.common import banner, get_spark  # noqa: E402
from src.spark_apps.views import load_views  # noqa: E402


DOW_NAMES = {
    1: "Monday",
    2: "Tuesday",
    3: "Wednesday",
    4: "Thursday",
    5: "Friday",
    6: "Saturday",
    7: "Sunday",
}
CLASSES = ["normal", "moderate", "heavy"]


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 5.0) -> dict:
    """Fit L2-regularized linear regression with standardization."""
    mean = np.nanmean(X, axis=0)
    std = np.nanstd(X, axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    Xs = (np.where(np.isnan(X), mean, X) - mean) / std
    intercept = float(np.mean(y))
    yc = y - intercept
    gram = Xs.T @ Xs + alpha * np.eye(Xs.shape[1], dtype=np.float64)
    coef = np.linalg.solve(gram, Xs.T @ yc)
    return {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "coef": coef.tolist(),
        "intercept": intercept,
    }


def _predict_ridge(model: dict, X: np.ndarray) -> np.ndarray:
    mean = np.asarray(model["mean"], dtype=np.float64)
    std = np.asarray(model["std"], dtype=np.float64)
    coef = np.asarray(model["coef"], dtype=np.float64)
    Xs = (np.where(np.isnan(X), mean, X) - mean) / std
    return model["intercept"] + Xs @ coef


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return {"mae": round(mae, 2), "rmse": round(rmse, 2), "r2": round(r2, 4)}


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(np.clip(z, -40.0, 40.0))
    return e / np.sum(e, axis=1, keepdims=True)


def _fit_multiclass_logistic(
    X: np.ndarray,
    y: np.ndarray,
    n_classes: int = 3,
    reg: float = 1.0,
    sample_weights: np.ndarray | None = None,
    max_iter: int = 350,
    lr: float = 0.25,
) -> dict:
    """Fit L2-regularized multinomial logistic regression via Adam + cosine LR."""
    mean = np.nanmean(X, axis=0)
    std = np.nanstd(X, axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    Xs = (np.where(np.isnan(X), mean, X) - mean) / std
    n, d = Xs.shape

    if sample_weights is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(sample_weights, dtype=np.float64)
    w = w / np.mean(w)

    Y_oh = np.eye(n_classes, dtype=np.float64)[y]
    W = np.zeros((d, n_classes), dtype=np.float64)
    b = np.zeros(n_classes, dtype=np.float64)

    # Adam optimizer for fast, deterministic convergence
    mW = np.zeros_like(W)
    vW = np.zeros_like(W)
    mb = np.zeros_like(b)
    vb = np.zeros_like(b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for step in range(1, max_iter + 1):
        probs = _softmax(Xs @ W + b)
        diff = (probs - Y_oh) * (w[:, None] / n)
        gW = Xs.T @ diff + (reg / n) * W
        gb = np.sum(diff, axis=0)

        mW = beta1 * mW + (1.0 - beta1) * gW
        vW = beta2 * vW + (1.0 - beta2) * (gW ** 2)
        mb = beta1 * mb + (1.0 - beta1) * gb
        vb = beta2 * vb + (1.0 - beta2) * (gb ** 2)

        mW_hat = mW / (1.0 - beta1 ** step)
        vW_hat = vW / (1.0 - beta2 ** step)
        mb_hat = mb / (1.0 - beta1 ** step)
        vb_hat = vb / (1.0 - beta2 ** step)

        W -= lr * mW_hat / (np.sqrt(vW_hat) + eps)
        b -= lr * mb_hat / (np.sqrt(vb_hat) + eps)

    return {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "W": W.tolist(),
        "b": b.tolist(),
        "classes": CLASSES,
    }


def _predict_multiclass(model: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.asarray(model["mean"], dtype=np.float64)
    std = np.asarray(model["std"], dtype=np.float64)
    W = np.asarray(model["W"], dtype=np.float64)
    b = np.asarray(model["b"], dtype=np.float64)
    Xs = (np.where(np.isnan(X), mean, X) - mean) / std
    probs = _softmax(Xs @ W + b)
    preds = np.argmax(probs, axis=1)
    return preds, probs


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    n_classes = len(CLASSES)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        cm[int(yt), int(yp)] += 1
    acc = float(np.mean(y_true == y_pred)) if len(y_true) else 0.0
    per_class = {}
    f1s = []
    for idx, cname in enumerate(CLASSES):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class[cname] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": int(cm[idx, :].sum()),
        }
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def _build_intensity_features(df: pd.DataFrame) -> np.ndarray:
    """Feature matrix for traffic intensity prediction (sensor + dow + hour)."""
    angle_hr = 2.0 * np.pi * df["hour"].to_numpy(dtype=np.float64) / 24.0
    angle_dow = 2.0 * np.pi * df["dow"].to_numpy(dtype=np.float64) / 7.0
    return np.column_stack([
        df["hist_dow_hr_flow"].to_numpy(dtype=np.float64),
        df["hist_hr_flow"].to_numpy(dtype=np.float64),
        df["hist_dow_flow"].to_numpy(dtype=np.float64),
        df["hist_sensor_flow"].to_numpy(dtype=np.float64),
        df["lanes_clean"].to_numpy(dtype=np.float64),
        df["max_speed_clean"].to_numpy(dtype=np.float64),
        df["is_m30"].to_numpy(dtype=np.float64),
        (df["dow"] >= 6).to_numpy(dtype=np.float64),
        np.sin(angle_hr),
        np.cos(angle_hr),
        np.sin(2.0 * angle_hr),
        np.cos(2.0 * angle_hr),
        np.sin(angle_dow),
        np.cos(angle_dow),
    ])


def _build_clf_features(df: pd.DataFrame) -> np.ndarray:
    """Feature matrix for 3-class congestion classification (no target speed leakage)."""
    flow = df["flow"].to_numpy(dtype=np.float64)
    occ = df["occupancy"].to_numpy(dtype=np.float64)
    lanes = df["lanes_clean"].to_numpy(dtype=np.float64)
    cap = df["capacity_clean"].to_numpy(dtype=np.float64)
    max_spd = df["max_speed_clean"].to_numpy(dtype=np.float64)
    is_m30 = df["is_m30"].to_numpy(dtype=np.float64)
    hr = df["hour"].to_numpy(dtype=np.float64)
    is_wknd = df["is_weekend"].to_numpy(dtype=np.float64)

    flow_per_lane = flow / np.maximum(lanes, 1.0)
    util = np.clip(flow / np.maximum(cap, 400.0), 0.0, 2.5)
    occ_sq = occ ** 2
    occ_flow_ratio = occ / np.maximum(flow_per_lane, 10.0)
    flow_occ_inter = flow_per_lane * occ / 100.0
    angle_hr = 2.0 * np.pi * hr / 24.0

    return np.column_stack([
        flow,
        flow_per_lane,
        occ,
        occ_sq,
        util,
        occ_flow_ratio,
        flow_occ_inter,
        lanes,
        max_spd,
        is_m30,
        is_wknd,
        np.sin(angle_hr),
        np.cos(angle_hr),
    ])


CLF_FEATURE_NAMES = [
    "flow",
    "flow_per_lane",
    "occupancy",
    "occupancy_sq",
    "utilization_ratio",
    "occ_to_flow_ratio",
    "flow_x_occupancy",
    "lanes",
    "max_speed",
    "is_m30",
    "is_weekend",
    "sin_hour",
    "cos_hour",
]


def main() -> None:
    t0 = time.perf_counter()
    spark = get_spark("build_prediction_marts")
    load_views(spark)
    os.makedirs(DASHBOARD_DATA, exist_ok=True)
    os.makedirs(REPORTS, exist_ok=True)

    # 1. Aggregate sensor x is_test x dow x hour from 166M-row congestion lake
    banner("1. AGGREGATING SENSOR x DOW x HOUR IN SPARK")
    sdh = spark.sql("""
      SELECT sensor_id,
             CASE WHEN month <= 9 THEN 0 ELSE 1 END AS is_test,
             dow,
             hour,
             COUNT(*) AS n,
             SUM(flow) AS sum_flow,
             SUM(occupancy) AS sum_occ,
             SUM(CASE WHEN speed > 0 THEN speed ELSE 0 END) AS sum_speed_f,
             SUM(CASE WHEN speed > 0 THEN 1 ELSE 0 END) AS n_f,
             SUM(CASE WHEN level = 'moderate' THEN 1 ELSE 0 END) AS n_mod,
             SUM(CASE WHEN level = 'heavy' THEN 1 ELSE 0 END) AS n_heavy,
             SUM(CASE WHEN level IN ('normal','moderate','heavy') THEN 1 ELSE 0 END) AS n_eval
      FROM congestion
      GROUP BY sensor_id, CASE WHEN month <= 9 THEN 0 ELSE 1 END, dow, hour
    """).toPandas()
    print(f"sensor_dow_hour split rows: {len(sdh):,}", flush=True)

    # 2. Sample real labeled readings from cong_eval (Jan-Sep train vs Oct-Dec test)
    banner("2. SAMPLING CONGESTION CLASSIFICATION DATASET IN SPARK")
    clf_sample = spark.sql("""
      WITH base AS (
        SELECT c.sensor_id,
               CASE WHEN c.month <= 9 THEN 0 ELSE 1 END AS is_test,
               c.dow,
               c.hour,
               CAST(c.is_weekend AS INT) AS is_weekend,
               c.flow,
               c.occupancy,
               c.speed,
               c.speed_ratio,
               c.level,
               COALESCE(CAST(s.lanes AS DOUBLE), 2.0) AS lanes,
               COALESCE(CAST(s.max_speed AS DOUBLE), 50.0) AS max_speed,
               CASE WHEN s.element_type = 'M30' THEN 1.0 ELSE 0.0 END AS is_m30,
               s.osm_name,
               s.district,
               b.ref_speed,
               b.occ_crit,
               b.occ_crit_flow
        FROM cong_eval c
        LEFT JOIN sensors s ON c.sensor_id = s.sensor_id
        LEFT JOIN sensor_baseline b ON c.sensor_id = b.sensor_id
        WHERE c.flow > 0
      ),
      numbered AS (
        SELECT *, ROW_NUMBER() OVER (PARTITION BY is_test, level ORDER BY rand(2024)) AS rn
        FROM base
      )
      SELECT * FROM numbered
      WHERE (is_test = 0 AND rn <= 35000)
         OR (is_test = 1 AND rn <= 15000)
    """).toPandas()
    print(f"Classification sample rows: {len(clf_sample):,}", flush=True)

    meta_df = spark.sql("""
      SELECT sensor_id,
             COALESCE(CAST(lanes AS DOUBLE), 2.0) AS lanes,
             COALESCE(CAST(max_speed AS DOUBLE), 50.0) AS max_speed,
             element_type,
             district,
             osm_name,
             lat AS latitude,
             lon AS longitude
      FROM sensors
    """).toPandas().drop_duplicates("sensor_id")
    spark.stop()

    # Load capacity_utilization if present for empirical capacity fallback
    cap_path = os.path.join(DASHBOARD_DATA, "capacity_utilization.parquet")
    if os.path.exists(cap_path):
        cap_df = pd.read_parquet(cap_path)[["sensor_id", "capacity", "ref_speed", "occ_crit"]].drop_duplicates("sensor_id")
        cap_df["sensor_id"] = cap_df["sensor_id"].astype(str)
    else:
        cap_df = pd.DataFrame(columns=["sensor_id", "capacity", "ref_speed", "occ_crit"])

    # -------------------------------------------------------------------------
    # FEATURE 1: TRAFFIC INTENSITY PREDICTION (sensor_id + dow -> veh/h)
    # -------------------------------------------------------------------------
    sdh["sensor_id"] = sdh["sensor_id"].astype(str)
    sdh["mean_flow"] = sdh["sum_flow"] / sdh["n"].clip(lower=1)
    sdh["mean_occ"] = sdh["sum_occ"] / sdh["n"].clip(lower=1)
    sdh["mean_speed"] = np.where(sdh["n_f"] > 0, sdh["sum_speed_f"] / sdh["n_f"].clip(lower=1), np.nan)
    sdh["pct_congested"] = np.where(
        sdh["n_eval"] > 0,
        100.0 * (sdh["n_mod"] + sdh["n_heavy"]) / sdh["n_eval"].clip(lower=1),
        np.nan,
    )

    print("Merging metadata and computing train/test priors...", flush=True)
    meta_df["sensor_id"] = meta_df["sensor_id"].astype(str)
    sdh = sdh.merge(meta_df[["sensor_id", "lanes", "max_speed", "element_type"]], on="sensor_id", how="left")
    sdh["lanes_clean"] = sdh["lanes"].fillna(2.0).clip(1.0, 8.0)
    sdh["max_speed_clean"] = sdh["max_speed"].fillna(50.0).clip(20.0, 120.0)
    sdh["is_m30"] = (sdh["element_type"].fillna("URB") == "M30").astype(float)

    tr_sdh = sdh[sdh["is_test"] == 0].copy()
    te_sdh = sdh[sdh["is_test"] == 1].copy()

    # Historical train priors (strictly from Jan-Sep)
    s_flow_tr = tr_sdh.groupby("sensor_id")["mean_flow"].mean().rename("hist_sensor_flow")
    sh_flow_tr = tr_sdh.groupby(["sensor_id", "hour"])["mean_flow"].mean().rename("hist_hr_flow")
    sd_flow_tr = tr_sdh.groupby(["sensor_id", "dow"])["mean_flow"].mean().rename("hist_dow_flow")
    sdh_flow_tr = tr_sdh.groupby(["sensor_id", "dow", "hour"])["mean_flow"].mean().rename("hist_dow_hr_flow")

    def _attach_priors(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.merge(s_flow_tr, on="sensor_id", how="left")
        out = out.merge(sh_flow_tr, on=["sensor_id", "hour"], how="left")
        out = out.merge(sd_flow_tr, on=["sensor_id", "dow"], how="left")
        out = out.merge(sdh_flow_tr, on=["sensor_id", "dow", "hour"], how="left")
        global_mean = float(tr_sdh["mean_flow"].mean()) if not tr_sdh.empty else 250.0
        out["hist_sensor_flow"] = out["hist_sensor_flow"].fillna(global_mean)
        out["hist_hr_flow"] = out["hist_hr_flow"].fillna(out["hist_sensor_flow"])
        out["hist_dow_flow"] = out["hist_dow_flow"].fillna(out["hist_sensor_flow"])
        out["hist_dow_hr_flow"] = out["hist_dow_hr_flow"].fillna(out["hist_hr_flow"])
        return out

    tr_feat = _attach_priors(tr_sdh)
    te_feat = _attach_priors(te_sdh)

    X_int_tr = _build_intensity_features(tr_feat)
    y_int_tr = tr_feat["mean_flow"].to_numpy(dtype=np.float64)
    # Use a sample if huge, or full 800k fits easily in NumPy
    int_model_eval = _fit_ridge(X_int_tr, y_int_tr, alpha=25.0)

    X_int_te = _build_intensity_features(te_feat)
    y_int_te = te_feat["mean_flow"].to_numpy(dtype=np.float64)
    pred_int_te = np.clip(_predict_ridge(int_model_eval, X_int_te), 0.0, 12000.0)
    int_metrics = _regression_metrics(y_int_te, pred_int_te)
    print(f"[Intensity Prediction Oct-Dec Test] {int_metrics}", flush=True)

    print("Building full-year sensor x dow x hour table...", flush=True)
    # Full-year combined (sensor_id, dow, hour) grid for live UI lookup & full-fit predictions
    full_sdh = (
        sdh.groupby(["sensor_id", "dow", "hour"])
        .agg(
            n=("n", "sum"),
            sum_flow=("sum_flow", "sum"),
            sum_occ=("sum_occ", "sum"),
            sum_speed_f=("sum_speed_f", "sum"),
            n_f=("n_f", "sum"),
            n_mod=("n_mod", "sum"),
            n_heavy=("n_heavy", "sum"),
            n_eval=("n_eval", "sum"),
            lanes_clean=("lanes_clean", "first"),
            max_speed_clean=("max_speed_clean", "first"),
            is_m30=("is_m30", "first"),
        )
        .reset_index()
    )
    full_sdh["observed_flow"] = (full_sdh["sum_flow"] / full_sdh["n"].clip(lower=1)).round(1)
    full_sdh["observed_occ"] = (full_sdh["sum_occ"] / full_sdh["n"].clip(lower=1)).round(2)
    full_sdh["observed_speed"] = np.where(
        full_sdh["n_f"] > 0,
        (full_sdh["sum_speed_f"] / full_sdh["n_f"].clip(lower=1)).round(1),
        np.nan,
    )
    full_sdh["observed_pct_cong"] = np.where(
        full_sdh["n_eval"] > 0,
        (100.0 * (full_sdh["n_mod"] + full_sdh["n_heavy"]) / full_sdh["n_eval"].clip(lower=1)).round(2),
        np.nan,
    )

    s_flow_full = full_sdh.groupby("sensor_id")["observed_flow"].mean().rename("hist_sensor_flow")
    sh_flow_full = full_sdh.groupby(["sensor_id", "hour"])["observed_flow"].mean().rename("hist_hr_flow")
    sd_flow_full = full_sdh.groupby(["sensor_id", "dow"])["observed_flow"].mean().rename("hist_dow_flow")
    full_sdh = (
        full_sdh.merge(s_flow_full, on="sensor_id", how="left")
        .merge(sh_flow_full, on=["sensor_id", "hour"], how="left")
        .merge(sd_flow_full, on=["sensor_id", "dow"], how="left")
    )
    full_sdh["hist_dow_hr_flow"] = full_sdh["observed_flow"]

    # Refit Ridge on full 2024 sensor-dow-hour table
    X_int_full = _build_intensity_features(full_sdh)
    y_int_full = full_sdh["observed_flow"].to_numpy(dtype=np.float64)
    int_model_full = _fit_ridge(X_int_full, y_int_full, alpha=25.0)
    full_sdh["predicted_intensity"] = np.round(np.clip(_predict_ridge(int_model_full, X_int_full), 0.0, 12000.0), 1)
    full_sdh["day_name"] = full_sdh["dow"].map(DOW_NAMES)

    # Save compact prediction mart + test sample comparison
    keep_cols = [
        "sensor_id",
        "dow",
        "day_name",
        "hour",
        "n",
        "predicted_intensity",
        "observed_flow",
        "observed_occ",
        "observed_speed",
        "observed_pct_cong",
    ]
    print("Saving prediction_sensor_dow.parquet...", flush=True)
    full_sdh[keep_cols].to_parquet(os.path.join(DASHBOARD_DATA, "prediction_sensor_dow.parquet"), index=False)

    # Save compact test sample for diagnostic scatter plot in dashboard
    te_sample = te_feat[["sensor_id", "dow", "hour", "mean_flow"]].copy()
    te_sample["predicted_flow"] = np.round(pred_int_te, 1)
    te_sample = te_sample.rename(columns={"mean_flow": "actual_flow"})
    if len(te_sample) > 5000:
        te_sample = te_sample.sample(n=5000, random_state=42)
    te_sample.to_parquet(os.path.join(DASHBOARD_DATA, "intensity_test_sample.parquet"), index=False)

    # -------------------------------------------------------------------------
    # FEATURE 2: TRAFFIC CONGESTION CLASSIFICATION (Normal / Moderate / Heavy)
    # -------------------------------------------------------------------------
    clf_sample["sensor_id"] = clf_sample["sensor_id"].astype(str)
    clf_sample["lanes_clean"] = clf_sample["lanes"].fillna(2.0).clip(1.0, 8.0)
    clf_sample["max_speed_clean"] = clf_sample["max_speed"].fillna(50.0).clip(20.0, 120.0)
    clf_sample["capacity_clean"] = clf_sample["occ_crit_flow"].fillna(clf_sample["lanes_clean"] * 1800.0).clip(lower=400.0)
    label_to_idx = {c: i for i, c in enumerate(CLASSES)}
    clf_sample["y"] = clf_sample["level"].map(label_to_idx).astype(int)

    clf_tr = clf_sample[clf_sample["is_test"] == 0].copy()
    clf_te = clf_sample[clf_sample["is_test"] == 1].copy()

    X_clf_tr = _build_clf_features(clf_tr)
    y_clf_tr = clf_tr["y"].to_numpy(dtype=int)
    # Mild square-root inverse class weighting so minority Heavy/Moderate classes are well recalled without wrecking accuracy
    counts = np.bincount(y_clf_tr, minlength=3).astype(np.float64)
    class_w = (np.sum(counts) / np.maximum(counts, 1.0)) ** 0.5
    sample_w_tr = class_w[y_clf_tr]

    print("Fitting multiclass congestion classifier...", flush=True)
    clf_model = _fit_multiclass_logistic(X_clf_tr, y_clf_tr, n_classes=3, reg=2.0, sample_weights=sample_w_tr)

    X_clf_te = _build_clf_features(clf_te)
    y_clf_te = clf_te["y"].to_numpy(dtype=int)
    pred_clf_te, probs_clf_te = _predict_multiclass(clf_model, X_clf_te)
    clf_metrics = _classification_metrics(y_clf_te, pred_clf_te)
    print(f"[Congestion Classification Oct-Dec Test] acc={clf_metrics['accuracy']} macro_f1={clf_metrics['macro_f1']}", flush=True)

    # Save held-out test set evaluation sample
    clf_te_out = clf_te[["sensor_id", "dow", "hour", "flow", "occupancy", "speed", "speed_ratio", "level", "osm_name", "district"]].copy()
    clf_te_out["predicted_level"] = [CLASSES[i] for i in pred_clf_te]
    clf_te_out["prob_normal"] = np.round(probs_clf_te[:, 0] * 100.0, 1)
    clf_te_out["prob_moderate"] = np.round(probs_clf_te[:, 1] * 100.0, 1)
    clf_te_out["prob_heavy"] = np.round(probs_clf_te[:, 2] * 100.0, 1)
    clf_te_out.to_parquet(os.path.join(DASHBOARD_DATA, "congestion_clf_eval.parquet"), index=False)

    # Classify peak-hour state across ALL 4,769 sensors in the network (weekday 08:00 & 18:00 peak)
    peak_rows = full_sdh[(full_sdh["dow"] <= 5) & (full_sdh["hour"].isin([8, 18]))].copy()
    peak_net = (
        peak_rows.groupby("sensor_id")
        .agg(
            flow=("predicted_intensity", "mean"),
            occupancy=("observed_occ", "mean"),
            hour=("hour", "first"),
            lanes_clean=("lanes_clean", "first"),
            max_speed_clean=("max_speed_clean", "first"),
            is_m30=("is_m30", "first"),
            observed_speed=("observed_speed", "mean"),
            observed_pct_cong=("observed_pct_cong", "mean"),
        )
        .reset_index()
    )
    peak_net["is_weekend"] = 0.0
    peak_net = peak_net.merge(cap_df, on="sensor_id", how="left")
    peak_net = peak_net.merge(meta_df[["sensor_id", "osm_name", "district", "latitude", "longitude"]], on="sensor_id", how="left")
    peak_net["capacity_clean"] = peak_net["capacity"].fillna(peak_net["lanes_clean"] * 1800.0).clip(lower=400.0)

    X_peak = _build_clf_features(peak_net)
    p_cls, p_probs = _predict_multiclass(clf_model, X_peak)
    peak_net["predicted_class"] = [CLASSES[i] for i in p_cls]
    peak_net["prob_normal"] = np.round(p_probs[:, 0] * 100.0, 1)
    peak_net["prob_moderate"] = np.round(p_probs[:, 1] * 100.0, 1)
    peak_net["prob_heavy"] = np.round(p_probs[:, 2] * 100.0, 1)
    peak_net["peak_flow_veh_h"] = peak_net["flow"].round(1)
    peak_net["peak_occ_pct"] = peak_net["occupancy"].round(2)
    peak_net.to_parquet(os.path.join(DASHBOARD_DATA, "network_sensor_classification.parquet"), index=False)

    # Save metrics + serialized classifier weights for real-time dashboard inference
    summary = {
        "intensity_prediction": {
            "train_period": "Jan-Sep 2024",
            "test_period": "Oct-Dec 2024",
            "train_rows": int(len(tr_feat)),
            "test_rows": int(len(te_feat)),
            "sensors_covered": int(full_sdh["sensor_id"].nunique()),
            "test_metrics": int_metrics,
        },
        "congestion_classification": {
            "train_period": "Jan-Sep 2024 (stratified cong_eval)",
            "test_period": "Oct-Dec 2024 (stratified cong_eval)",
            "train_rows": int(len(clf_tr)),
            "test_rows": int(len(clf_te)),
            "classes": CLASSES,
            "feature_names": CLF_FEATURE_NAMES,
            "test_metrics": clf_metrics,
            "model": clf_model,
        },
    }
    with open(os.path.join(REPORTS, "prediction_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"All prediction & classification marts built in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
