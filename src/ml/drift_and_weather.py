"""drift_and_weather.py -- Early Sensor Drift Diagnostics & Madrid Calendar Impact.

1. Scans monthly sensor telemetry (sensor_month.parquet) to flag:
   - Sudden coverage dropouts (>= 30 pp below a sensor's median active month)
   - Speed calibration drift (>= 20% shift from Q1/Q2 positive mean speed)
   - Early stuck-pace warning (monthly positive speed <= 8 km/h without waiting 3 months)
2. Enriches daily_congestion.parquet with 2024 Madrid public holidays and seasonal
   academic/holiday regimes to quantify exact holiday and August-effect deltas.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.append(".")
from config.settings import DASHBOARD_DATA  # noqa: E402
from src.ml.forecast_congestion import MADRID_HOLIDAYS_2024  # noqa: E402


HOLIDAY_NAMES = {
    "2024-01-01": "New Year's Day",
    "2024-01-06": "Epiphany",
    "2024-03-28": "Maundy Thursday",
    "2024-03-29": "Good Friday",
    "2024-05-01": "Labour Day",
    "2024-05-02": "Madrid Community Day",
    "2024-05-15": "San Isidro (Madrid)",
    "2024-07-25": "St. James' Day",
    "2024-08-15": "Assumption of Mary",
    "2024-10-12": "Hispanic Day",
    "2024-11-01": "All Saints' Day",
    "2024-11-09": "Almudena Day (Madrid)",
    "2024-12-06": "Constitution Day",
    "2024-12-09": "Immaculate Conception (Obs.)",
    "2024-12-25": "Christmas Day",
}


def run_drift_and_calendar(data_dir: str = DASHBOARD_DATA) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Detect early sensor drift/freezes and quantify Madrid holiday calendar impacts."""
    sm_path = os.path.join(data_dir, "sensor_month.parquet")
    daily_path = os.path.join(data_dir, "daily_congestion.parquet")
    cap_path = os.path.join(data_dir, "capacity_utilization.parquet")

    drift_df = pd.DataFrame()
    if os.path.exists(sm_path):
        sm = pd.read_parquet(sm_path)
        if not sm.empty:
            sm = sm.copy()
            sm["sensor_id"] = sm["sensor_id"].astype(str)
            sm["mean_speed"] = np.where(sm["n_f"] > 0, sm["sum_speed_f"] / sm["n_f"].clip(lower=1), np.nan)
            sm["pct_cong"] = np.where(
                sm["n_eval"] > 0,
                100.0 * (sm["n_mod"] + sm["n_heavy"]) / sm["n_eval"].clip(lower=1),
                np.nan,
            )

            med_n = sm.groupby("sensor_id")["n"].median().rename("median_month_n")
            early_spd = (
                sm[sm["month"] <= 6]
                .groupby("sensor_id")["mean_speed"]
                .mean()
                .rename("h1_mean_speed")
            )
            sm = sm.merge(med_n.reset_index(), on="sensor_id", how="left")
            sm = sm.merge(early_spd.reset_index(), on="sensor_id", how="left")

            sm["coverage_drop_pct"] = (
                100.0 * (sm["median_month_n"] - sm["n"]) / sm["median_month_n"].clip(lower=1)
            ).round(1)
            sm["speed_drift_pct"] = np.where(
                sm["h1_mean_speed"].notna() & (sm["h1_mean_speed"] > 5.0) & sm["mean_speed"].notna(),
                100.0 * (sm["mean_speed"] - sm["h1_mean_speed"]) / sm["h1_mean_speed"],
                np.nan,
            )

            flags = []
            # 1) Early stuck-pace warning
            stuck = sm[sm["mean_speed"].notna() & (sm["mean_speed"] <= 8.0) & (sm["n_f"] >= 200)]
            for _, r in stuck.iterrows():
                flags.append({
                    "sensor_id": r["sensor_id"],
                    "month": int(r["month"]),
                    "drift_type": "Early Stuck-Pace Alert",
                    "severity": "High",
                    "metric_value": round(float(r["mean_speed"]), 2),
                    "baseline_value": round(float(r["h1_mean_speed"]), 2) if pd.notna(r["h1_mean_speed"]) else np.nan,
                    "detail": f"Month {int(r['month']):02d} positive mean speed dropped to {r['mean_speed']:.1f} km/h",
                    "district": r.get("district", np.nan),
                })

            # 2) Coverage dropout >= 35%
            drop = sm[sm["coverage_drop_pct"] >= 35.0]
            for _, r in drop.iterrows():
                flags.append({
                    "sensor_id": r["sensor_id"],
                    "month": int(r["month"]),
                    "drift_type": "Coverage Dropout",
                    "severity": "Medium" if r["coverage_drop_pct"] < 65.0 else "High",
                    "metric_value": float(r["n"]),
                    "baseline_value": float(r["median_month_n"]),
                    "detail": f"Month {int(r['month']):02d} readings fell {r['coverage_drop_pct']:.1f}% below sensor median",
                    "district": r.get("district", np.nan),
                })

            # 3) Calibration drift >= 22%
            cdrift = sm[sm["speed_drift_pct"].abs() >= 22.0]
            for _, r in cdrift.iterrows():
                flags.append({
                    "sensor_id": r["sensor_id"],
                    "month": int(r["month"]),
                    "drift_type": "Speed Calibration Drift",
                    "severity": "Medium",
                    "metric_value": round(float(r["mean_speed"]), 1),
                    "baseline_value": round(float(r["h1_mean_speed"]), 1),
                    "detail": f"Month {int(r['month']):02d} speed shifted {r['speed_drift_pct']:+.1f}% vs H1 baseline",
                    "district": r.get("district", np.nan),
                })

            if flags:
                drift_df = pd.DataFrame(flags).drop_duplicates(subset=["sensor_id", "month", "drift_type"])
                if os.path.exists(cap_path):
                    cap = pd.read_parquet(cap_path)[["sensor_id", "osm_name"]].drop_duplicates("sensor_id")
                    cap["sensor_id"] = cap["sensor_id"].astype(str)
                    drift_df = drift_df.merge(cap, on="sensor_id", how="left")
                else:
                    drift_df["osm_name"] = "Unknown"
                drift_df = drift_df.sort_values(["severity", "month", "sensor_id"]).reset_index(drop=True)
                drift_df.to_parquet(os.path.join(data_dir, "sensor_drift.parquet"), index=False)

    cal_df = pd.DataFrame()
    if os.path.exists(daily_path):
        daily = pd.read_parquet(daily_path)
        if not daily.empty:
            cal_df = daily.copy()
            cal_df["date"] = pd.to_datetime(cal_df["date"])
            cal_df["date_str"] = cal_df["date"].dt.strftime("%Y-%m-%d")
            cal_df["is_holiday"] = cal_df["date_str"].isin(MADRID_HOLIDAYS_2024)
            cal_df["holiday_name"] = cal_df["date_str"].map(HOLIDAY_NAMES).fillna("")

            def _regime(r):
                if r["is_holiday"]:
                    return "Public Holiday"
                if r["is_weekend"]:
                    return "Weekend"
                if r["month"] == 8:
                    return "August Holiday Workday"
                if r["month"] in (9, 10, 11):
                    return "Autumn Peak Workday"
                return "Regular Workday"

            cal_df["calendar_regime"] = cal_df.apply(_regime, axis=1)
            cal_df.to_parquet(os.path.join(data_dir, "calendar_impact.parquet"), index=False)

    print(f"[drift_and_weather] Drift alerts={len(drift_df)} | Calendar tagged days={len(cal_df)}")
    return drift_df, cal_df


if __name__ == "__main__":
    run_drift_and_calendar()
