"""forecast_congestion.py -- Short-Term (15-120 min) & Daily Macro Demand Forecasting.

Builds two complementary predictive models from the GO-MO 2024 tables:
1. Multi-horizon (15m, 30m, 60m, 120m) network & top-corridor speed/flow/congestion
   forecaster evaluated with walk-forward temporal validation (Jan-Sep train -> Oct-Dec test).
2. Daily macro network congestion & demand forecaster with Fourier yearly harmonics,
   weekday/holiday indicators, autoregressive lags, and a 30-day forward outlook with 95% PI.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.append(".")
from config.settings import DASHBOARD_DATA, REPORTS  # noqa: E402
from src.ml._models import LogisticModel, RidgeModel, classification_metrics, regression_metrics  # noqa: E402


MADRID_HOLIDAYS_2024 = {
    "2024-01-01",
    "2024-01-06",
    "2024-03-28",
    "2024-03-29",
    "2024-05-01",
    "2024-05-02",
    "2024-05-15",
    "2024-07-25",
    "2024-08-15",
    "2024-10-12",
    "2024-11-01",
    "2024-11-09",
    "2024-12-06",
    "2024-12-09",
    "2024-12-25",
}


def _build_hourly_panel_features(hourly: pd.DataFrame) -> pd.DataFrame:
    """Create lag-augmented (month, is_weekend, hour) time-ordered features."""
    df = hourly.sort_values(["month", "is_weekend", "hour"]).copy().reset_index(drop=True)
    df["mean_flow"] = df["sum_flow"] / df["n"].clip(lower=1)
    df["mean_speed"] = np.where(df["n_f"] > 0, df["sum_speed_f"] / df["n_f"].clip(lower=1), np.nan)
    df["mean_speed"] = df["mean_speed"].ffill().bfill().fillna(65.0)
    df["pct_congested"] = 100.0 * (df["n_mod"] + df["n_heavy"]) / df["n_eval"].clip(lower=1)
    df["pct_heavy"] = 100.0 * df["n_heavy"] / df["n_eval"].clip(lower=1)
    df["mean_occ"] = df["sum_occ"] / df["n"].clip(lower=1) if "sum_occ" in df.columns else 5.0

    # Cyclical hour & month encodings
    df["sin_hr"] = np.sin(2.0 * np.pi * df["hour"] / 24.0)
    df["cos_hr"] = np.cos(2.0 * np.pi * df["hour"] / 24.0)
    df["sin_hr2"] = np.sin(4.0 * np.pi * df["hour"] / 24.0)
    df["cos_hr2"] = np.cos(4.0 * np.pi * df["hour"] / 24.0)
    df["sin_mo"] = np.sin(2.0 * np.pi * df["month"] / 12.0)
    df["cos_mo"] = np.cos(2.0 * np.pi * df["month"] / 12.0)
    df["is_aug"] = (df["month"] == 8).astype(float)
    df["wknd_f"] = df["is_weekend"].astype(float)

    grp = df.groupby(["month", "is_weekend"])
    for lag in (1, 2, 3):
        df[f"flow_lag{lag}"] = grp["mean_flow"].shift(lag).fillna(df["mean_flow"])
        df[f"speed_lag{lag}"] = grp["mean_speed"].shift(lag).fillna(df["mean_speed"])
        df[f"cong_lag{lag}"] = grp["pct_congested"].shift(lag).fillna(df["pct_congested"])
    return df


def _forecast_short_term(hourly: pd.DataFrame, sh: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Walk-forward multi-horizon forecaster for 15, 30, 60, and 120 minute steps."""
    if hourly.empty:
        return pd.DataFrame(), {}

    panel = _build_hourly_panel_features(hourly)
    feat_cols = [
        "sin_hr",
        "cos_hr",
        "sin_hr2",
        "cos_hr2",
        "sin_mo",
        "cos_mo",
        "is_aug",
        "wknd_f",
        "mean_flow",
        "mean_speed",
        "mean_occ",
        "pct_congested",
        "flow_lag1",
        "speed_lag1",
        "cong_lag1",
        "flow_lag2",
    ]

    # Map sub-hourly and multi-hour steps from hourly transitions
    horizons = [
        ("15 min", 0.25, 1),
        ("30 min", 0.50, 1),
        ("60 min", 1.00, 1),
        ("120 min", 2.00, 2),
    ]

    rows = []
    horizon_metrics = {}
    grp = panel.groupby(["month", "is_weekend"])

    for label, frac, hour_shift in horizons:
        target_df = panel.copy()
        next_flow = grp["mean_flow"].shift(-hour_shift)
        next_speed = grp["mean_speed"].shift(-hour_shift)
        next_cong = grp["pct_congested"].shift(-hour_shift)

        # Interpolate sub-hour targets smoothly between t and t+1h
        alpha = min(frac, 1.0) if hour_shift == 1 else 1.0
        target_df["y_flow"] = (1.0 - alpha) * target_df["mean_flow"] + alpha * next_flow
        target_df["y_speed"] = (1.0 - alpha) * target_df["mean_speed"] + alpha * next_speed
        target_df["y_cong"] = (1.0 - alpha) * target_df["pct_congested"] + alpha * next_cong
        target_df = target_df.dropna(subset=["y_flow", "y_speed", "y_cong"]).copy()

        # Walk-forward split: Jan-Sep train, Oct-Dec test (fallback 75/25 if fewer months)
        if (target_df["month"] <= 9).any() and (target_df["month"] >= 10).any():
            tr = target_df[target_df["month"] <= 9]
            te = target_df[target_df["month"] >= 10]
        else:
            split = max(int(len(target_df) * 0.75), 1)
            tr = target_df.iloc[:split]
            te = target_df.iloc[split:]

        if tr.empty or te.empty:
            continue

        X_tr = tr[feat_cols].to_numpy(dtype=np.float64)
        X_te = te[feat_cols].to_numpy(dtype=np.float64)

        m_flow = RidgeModel(alpha=8.0).fit(X_tr, tr["y_flow"].to_numpy())
        m_speed = RidgeModel(alpha=8.0).fit(X_tr, tr["y_speed"].to_numpy())
        m_cong = RidgeModel(alpha=8.0).fit(X_tr, tr["y_cong"].to_numpy())

        pred_flow_te = np.clip(m_flow.predict(X_te), 0.0, 5000.0)
        pred_speed_te = np.clip(m_speed.predict(X_te), 5.0, 130.0)
        pred_cong_te = np.clip(m_cong.predict(X_te), 0.0, 100.0)

        # Congestion onset classifier (y_cong >= 15%)
        y_bin_tr = (tr["y_cong"].to_numpy() >= 15.0).astype(int)
        y_bin_te = (te["y_cong"].to_numpy() >= 15.0).astype(int)
        if len(np.unique(y_bin_tr)) >= 2:
            clf = LogisticModel(lr=0.15, alpha=2.0, max_iter=350).fit(X_tr, y_bin_tr)
            prob_te = clf.predict_proba(X_te)
        else:
            prob_te = np.full(len(X_te), float(np.mean(y_bin_tr)))

        m_f = regression_metrics(te["y_flow"].to_numpy(), pred_flow_te)
        m_s = regression_metrics(te["y_speed"].to_numpy(), pred_speed_te)
        m_c = regression_metrics(te["y_cong"].to_numpy(), pred_cong_te)
        m_onset = classification_metrics(y_bin_te, prob_te)

        horizon_metrics[label] = {
            "flow": m_f,
            "speed": m_s,
            "congestion_pct": m_c,
            "onset_classifier": m_onset,
        }

        # Aggregate test predictions by hour and weekday/weekend for dashboard inspection
        te_out = te[["month", "is_weekend", "hour", "y_flow", "y_speed", "y_cong"]].copy()
        te_out["horizon"] = label
        te_out["horizon_min"] = int(round(frac * 60))
        te_out["pred_flow"] = np.round(pred_flow_te, 1)
        te_out["pred_speed"] = np.round(pred_speed_te, 2)
        te_out["pred_cong_pct"] = np.round(pred_cong_te, 2)
        te_out["congestion_onset_prob"] = np.round(prob_te * 100.0, 1)
        te_out = te_out.rename(
            columns={"y_flow": "actual_flow", "y_speed": "actual_speed", "y_cong": "actual_cong_pct"}
        )
        rows.append(te_out)

    # Corridor-level peak risk forecast from sensor_hour
    if not sh.empty:
        sh_eval = sh[sh["n_eval"] >= 500].copy()
        if not sh_eval.empty:
            sh_eval["pct_cong"] = 100.0 * (sh_eval["n_mod"] + sh_eval["n_heavy"]) / sh_eval["n_eval"].clip(lower=1)
            sh_eval["sensor_speed"] = sh_eval["sum_speed_f"] / sh_eval["n_f"].clip(lower=1)
            sh_eval = sh_eval.sort_values(["sensor_id", "hour"])
            sh_eval["next_pct_cong"] = sh_eval.groupby("sensor_id")["pct_cong"].shift(-1).fillna(sh_eval["pct_cong"])
            sh_eval["expected_risk_delta"] = sh_eval["next_pct_cong"] - sh_eval["pct_cong"]

    out_df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return out_df, horizon_metrics


def _build_daily_design_matrix(dates: pd.Series, prev_cong: np.ndarray | None = None) -> np.ndarray:
    """Build Fourier seasonal + weekday + holiday design matrix for daily forecasting."""
    dt = pd.to_datetime(dates)
    doy = dt.dt.day_of_year.to_numpy(dtype=np.float64)
    dow = dt.dt.day_of_week.to_numpy(dtype=int)  # Mon=0..Sun=6
    month = dt.dt.month.to_numpy(dtype=int)
    date_str = dt.dt.strftime("%Y-%m-%d")

    cols = []
    for k in (1, 2, 3):
        cols.append(np.sin(2.0 * np.pi * k * doy / 366.0))
        cols.append(np.cos(2.0 * np.pi * k * doy / 366.0))
    for d in range(6):
        cols.append((dow == d).astype(float))
    cols.append((month == 8).astype(float))  # August holiday lull
    cols.append(np.isin(month, [10, 11]).astype(float))  # Autumn surge
    cols.append(date_str.isin(MADRID_HOLIDAYS_2024).astype(float))
    if prev_cong is not None:
        cols.append(prev_cong)
    return np.column_stack(cols)


def _forecast_daily_macro(daily: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Walk-forward backtest + 30-day forward demand/congestion forecast."""
    if daily.empty or len(daily) < 30:
        return pd.DataFrame(), {}

    df = daily.sort_values("date").copy().reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])
    df["lag7_cong"] = df["pct_congested"].shift(7).bfill()
    df["lag7_flow"] = df["mean_flow"].shift(7).bfill()

    X_cong = _build_daily_design_matrix(df["date"], df["lag7_cong"].to_numpy())
    X_flow = _build_daily_design_matrix(df["date"], df["lag7_flow"].to_numpy())
    y_cong = df["pct_congested"].to_numpy(dtype=np.float64)
    y_flow = df["mean_flow"].to_numpy(dtype=np.float64)

    split = max(int(len(df) * 0.75), 20)
    m_cong = RidgeModel(alpha=4.0).fit(X_cong[:split], y_cong[:split])
    m_flow = RidgeModel(alpha=4.0).fit(X_flow[:split], y_flow[:split])

    pred_cong_all = np.clip(m_cong.predict(X_cong), 0.0, 100.0)
    pred_flow_all = np.clip(m_flow.predict(X_flow), 0.0, 5000.0)

    test_metrics = {
        "daily_congestion_test": regression_metrics(y_cong[split:], pred_cong_all[split:]),
        "daily_flow_test": regression_metrics(y_flow[split:], pred_flow_all[split:]),
        "train_days": int(split),
        "test_days": int(len(df) - split),
    }

    resid_std_cong = max(float(np.std(y_cong[split:] - pred_cong_all[split:])), 1.0)
    resid_std_flow = max(float(np.std(y_flow[split:] - pred_flow_all[split:])), 10.0)

    hist = pd.DataFrame({
        "date": df["date"],
        "is_forecast": False,
        "actual_pct_congested": np.round(y_cong, 2),
        "pred_pct_congested": np.round(pred_cong_all, 2),
        "ci_lower_cong": np.round(np.clip(pred_cong_all - 1.96 * resid_std_cong, 0.0, 100.0), 2),
        "ci_upper_cong": np.round(np.clip(pred_cong_all + 1.96 * resid_std_cong, 0.0, 100.0), 2),
        "actual_mean_flow": np.round(y_flow, 1),
        "pred_mean_flow": np.round(pred_flow_all, 1),
        "split": ["Train" if i < split else "Test" for i in range(len(df))],
    })

    # Re-fit on full 2024 for 30-day forward outlook (Jan 2025)
    full_m_cong = RidgeModel(alpha=4.0).fit(X_cong, y_cong)
    full_m_flow = RidgeModel(alpha=4.0).fit(X_flow, y_flow)

    last_date = df["date"].max()
    fut_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=30, freq="D")
    # Iterative 7-day-lag rollout
    cong_buf = list(y_cong[-7:])
    flow_buf = list(y_flow[-7:])
    fut_cong, fut_flow = [], []
    for fd in fut_dates:
        xc = _build_daily_design_matrix(pd.Series([fd]), np.array([cong_buf[-7]]))
        xf = _build_daily_design_matrix(pd.Series([fd]), np.array([flow_buf[-7]]))
        pc = float(np.clip(full_m_cong.predict(xc)[0], 0.0, 100.0))
        pf = float(np.clip(full_m_flow.predict(xf)[0], 0.0, 5000.0))
        fut_cong.append(pc)
        fut_flow.append(pf)
        cong_buf.append(pc)
        flow_buf.append(pf)

    fut_cong_arr = np.array(fut_cong)
    fut_flow_arr = np.array(fut_flow)
    fut_df = pd.DataFrame({
        "date": fut_dates,
        "is_forecast": True,
        "actual_pct_congested": np.nan,
        "pred_pct_congested": np.round(fut_cong_arr, 2),
        "ci_lower_cong": np.round(np.clip(fut_cong_arr - 1.96 * resid_std_cong, 0.0, 100.0), 2),
        "ci_upper_cong": np.round(np.clip(fut_cong_arr + 1.96 * resid_std_cong, 0.0, 100.0), 2),
        "actual_mean_flow": np.nan,
        "pred_mean_flow": np.round(fut_flow_arr, 1),
        "split": "30-Day Outlook",
    })

    out_df = pd.concat([hist, fut_df], ignore_index=True)
    return out_df, test_metrics


def run_forecasts(data_dir: str = DASHBOARD_DATA, reports_dir: str = REPORTS) -> dict:
    """Execute short-term horizon and daily macro forecasting."""
    hourly_path = os.path.join(data_dir, "hourly.parquet")
    sh_path = os.path.join(data_dir, "sensor_hour.parquet")
    daily_path = os.path.join(data_dir, "daily_congestion.parquet")

    hourly = pd.read_parquet(hourly_path) if os.path.exists(hourly_path) else pd.DataFrame()
    sh = pd.read_parquet(sh_path) if os.path.exists(sh_path) else pd.DataFrame()
    daily = pd.read_parquet(daily_path) if os.path.exists(daily_path) else pd.DataFrame()

    horizons_df, horizon_metrics = _forecast_short_term(hourly, sh)
    if not horizons_df.empty:
        horizons_df.to_parquet(os.path.join(data_dir, "forecast_horizons.parquet"), index=False)

    daily_df, daily_metrics = _forecast_daily_macro(daily)
    if not daily_df.empty:
        daily_df.to_parquet(os.path.join(data_dir, "daily_forecast.parquet"), index=False)

    summary = {"short_term_horizons": horizon_metrics, "daily_macro": daily_metrics}
    os.makedirs(reports_dir, exist_ok=True)
    with open(os.path.join(reports_dir, "forecast_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(
        f"[forecast_congestion] Horizons saved ({len(horizons_df)} rows) | "
        f"Daily forecast saved ({len(daily_df)} rows)"
    )
    return summary


if __name__ == "__main__":
    run_forecasts()
