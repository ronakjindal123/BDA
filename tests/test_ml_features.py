"""Unit and integration tests for src/ml predictive models and enrichment pipeline."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.ml._models import (
    KMeansModel,
    LogisticModel,
    RidgeModel,
    classification_metrics,
    haversine_km,
    regression_metrics,
)
from src.ml.run_all import main as run_all_ml


def _create_synthetic_marts(data_dir: str) -> None:
    """Create realistic synthetic dashboard Parquet marts matching GO-MO schema."""
    rng = np.random.default_rng(2024)
    os.makedirs(data_dir, exist_ok=True)

    # 1. hourly.parquet (12 months x 2 daytypes x 24 hours = 576 rows)
    hr_rows = []
    for m in range(1, 13):
        seas = 0.65 if m == 8 else (1.18 if m in (10, 11) else 1.0)
        for wknd in (False, True):
            for h in range(24):
                diurnal = (
                    1.5 * np.exp(-((h - 8) ** 2) / 6.0) + 1.3 * np.exp(-((h - 19) ** 2) / 7.0)
                    if not wknd
                    else 1.2 * np.exp(-((h - 13) ** 2) / 14.0)
                )
                flow = max(40.0, (90.0 + 280.0 * diurnal) * seas + rng.normal(0, 10))
                speed = np.clip(75.0 - 15.0 * diurnal * seas + rng.normal(0, 1.5), 25.0, 90.0)
                n = 50000
                n_eval = 4500
                cong_rate = np.clip(0.05 + 0.16 * diurnal * seas * (0.45 if wknd else 1.0), 0.01, 0.65)
                n_mod = int(n_eval * cong_rate * 0.8)
                n_heavy = int(n_eval * cong_rate * 0.2)
                hr_rows.append({
                    "month": m,
                    "is_weekend": wknd,
                    "hour": h,
                    "n": n,
                    "sum_flow": flow * n,
                    "sum_occ": (flow / 55.0) * n,
                    "n_mod": n_mod,
                    "n_heavy": n_heavy,
                    "n_eval": n_eval,
                    "sum_speed_f": speed * n_eval,
                    "n_f": n_eval,
                })
    pd.DataFrame(hr_rows).to_parquet(os.path.join(data_dir, "hourly.parquet"), index=False)

    # 2. daily_congestion.parquet (366 days of leap year 2024)
    dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    d_rows = []
    for dt in dates:
        wknd = dt.day_of_week >= 5
        seas = 0.45 if dt.month == 8 else (1.35 if dt.month in (10, 11) else 1.0)
        pct_c = np.clip((7.0 if wknd else 17.0) * seas + rng.normal(0, 1.5), 1.0, 45.0)
        flow = np.clip((210.0 if wknd else 330.0) * (0.7 if dt.month == 8 else 1.05) + rng.normal(0, 15), 80.0, 600.0)
        spd = np.clip(69.0 - 0.35 * pct_c + rng.normal(0, 1.0), 40.0, 85.0)
        d_rows.append({
            "month": dt.month,
            "day": dt.day,
            "dow": dt.day_of_week + 1,
            "is_weekend": bool(wknd),
            "n": 400000,
            "sum_flow": flow * 400000,
            "sum_occ": 5.0 * 400000,
            "n_mod": int(35000 * pct_c / 100.0 * 0.8),
            "n_heavy": int(35000 * pct_c / 100.0 * 0.2),
            "n_eval": 35000,
            "sum_speed_f": spd * 35000,
            "n_f": 35000,
            "date": dt,
            "pct_congested": pct_c,
            "congested_sensor_hours": pct_c * 80.0,
            "mean_flow": flow,
            "mean_speed": spd,
            "mean_occ": 5.0,
        })
    pd.DataFrame(d_rows).to_parquet(os.path.join(data_dir, "daily_congestion.parquet"), index=False)

    # 3. sensor_hour, sensor_month, capacity_utilization (24 sensors: 12 metered, 12 flow-only)
    sensors = []
    for i in range(24):
        sid = str(1000 + i)
        is_metered = i < 12
        elem = "M30" if i % 4 == 0 else "URB"
        max_spd = 90.0 if elem == "M30" else 50.0
        lanes = 3.0 if elem == "M30" else 2.0
        lat = 40.415 + (i % 6) * 0.004
        lon = -3.705 + (i // 6) * 0.004
        road = "Calle de Alcalá" if i < 8 else ("M-30" if i % 4 == 0 else "Paseo de la Castellana")
        sensors.append({
            "sensor_id": sid,
            "is_metered": is_metered,
            "element_type": elem,
            "max_speed": max_spd,
            "lanes": lanes,
            "district": (i % 4) + 1,
            "osm_name": road,
            "latitude": lat,
            "longitude": lon,
            "ref_speed": max_spd * 0.95 if is_metered else np.nan,
            "occ_crit": 14.0 if is_metered else np.nan,
            "empirical_capacity": lanes * 1700.0 if is_metered else np.nan,
            "theoretical_capacity": lanes * 1800.0,
            "capacity": lanes * 1700.0 if is_metered else lanes * 1800.0,
            "mean_flow": 450.0 if elem == "M30" else 260.0,
            "peak_flow": 1400.0 if elem == "M30" else 850.0,
            "mean_utilization_pct": 25.0,
            "peak_utilization_pct": 75.0,
            "is_calculable": True,
        })
    cap_df = pd.DataFrame(sensors)
    cap_df.to_parquet(os.path.join(data_dir, "capacity_utilization.parquet"), index=False)

    sh_rows, sm_rows = [], []
    for s in sensors:
        sid = s["sensor_id"]
        for h in range(24):
            peak = np.exp(-((h - (8 if int(sid) % 2 == 0 else 18)) ** 2) / 10.0)
            flow = s["mean_flow"] * (0.4 + 1.5 * peak)
            occ = np.clip((flow / (s["lanes"] * 1800.0)) * 45.0, 0.5, 45.0)
            spd = np.clip(s["max_speed"] * (1.0 - occ / 65.0) + rng.normal(0, 1.5), 10.0, s["max_speed"] * 1.1)
            n = 360
            n_eval = 340 if s["is_metered"] else 0
            n_f = 340 if s["is_metered"] else 0
            cong_share = 0.25 * peak if s["is_metered"] else 0.0
            sh_rows.append({
                "sensor_id": sid,
                "hour": h,
                "n": n,
                "sum_flow": flow * n,
                "sum_occ": occ * n,
                "n_mod": int(n_eval * cong_share * 0.8),
                "n_heavy": int(n_eval * cong_share * 0.2),
                "n_eval": n_eval,
                "sum_speed_f": spd * n_f if n_f > 0 else 0.0,
                "n_f": n_f,
            })

        for m in range(1, 13):
            n_m = 2800
            # Inject coverage dropout & stuck speed on specific sensors for drift detection
            if sid == "1001" and m == 11:
                n_m = 500
            spd_m = 4.5 if (sid == "1002" and m == 10) else s["max_speed"] * (0.65 if (sid == "1003" and m == 12) else 0.85)
            n_f_m = 2600 if s["is_metered"] else 0
            n_eval_m = 2600 if s["is_metered"] else 0
            sm_rows.append({
                "sensor_id": sid,
                "month": m,
                "n": n_m,
                "sum_flow": s["mean_flow"] * n_m,
                "sum_occ": 6.0 * n_m,
                "n_mod": int(n_eval_m * 0.12),
                "n_heavy": int(n_eval_m * 0.03),
                "n_eval": n_eval_m,
                "sum_speed_f": spd_m * n_f_m if n_f_m > 0 else 0.0,
                "n_f": n_f_m,
                "lat": s["latitude"],
                "lon": s["longitude"],
                "district": s["district"],
                "element_type": s["element_type"],
            })

    pd.DataFrame(sh_rows).to_parquet(os.path.join(data_dir, "sensor_hour.parquet"), index=False)
    pd.DataFrame(sm_rows).to_parquet(os.path.join(data_dir, "sensor_month.parquet"), index=False)


def test_numpy_ml_primitives():
    """Verify Ridge, Logistic, KMeans, and Haversine math primitives."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(120, 3))
    y = 3.0 * X[:, 0] - 2.0 * X[:, 1] + 5.0 + rng.normal(scale=0.1, size=120)

    reg = RidgeModel(alpha=0.1).fit(X, y)
    m = regression_metrics(y, reg.predict(X))
    assert m["r2"] > 0.98
    assert m["rmse"] < 0.25

    yb = (X[:, 0] - X[:, 1] > 0).astype(int)
    clf = LogisticModel(lr=0.3, alpha=0.5, max_iter=300).fit(X, yb)
    cm = classification_metrics(yb, clf.predict_proba(X))
    assert cm["roc_auc"] > 0.95
    assert cm["accuracy"] > 0.90

    Xc = np.vstack([rng.normal(loc=-4.0, size=(30, 2)), rng.normal(loc=4.0, size=(30, 2))])
    km = KMeansModel(n_clusters=2, random_state=42)
    labels = km.fit_predict(Xc)
    assert len(np.unique(labels)) == 2
    assert km.silhouette_score(Xc) > 0.7

    # Sol Madrid to Atocha is roughly ~1.5-2.0 km
    d = haversine_km(40.4168, -3.7038, 40.4065, -3.6910)
    assert 1.2 < d < 2.2


def test_full_ml_pipeline_end_to_end(tmp_path):
    """Run all 5 ML & enrichment stages end-to-end on synthetic marts."""
    data_dir = str(tmp_path / "dashboard_data")
    reports_dir = str(tmp_path / "reports")
    _create_synthetic_marts(data_dir)

    run_all_ml(data_dir=data_dir, reports_dir=reports_dir)

    expected_parquets = [
        "virtual_speed_network.parquet",
        "forecast_horizons.parquet",
        "daily_forecast.parquet",
        "sensor_clusters.parquet",
        "cluster_profiles.parquet",
        "spillback_edges.parquet",
        "corridor_metrics.parquet",
        "sensor_drift.parquet",
        "calendar_impact.parquet",
    ]
    for fname in expected_parquets:
        p = os.path.join(data_dir, fname)
        assert os.path.exists(p), f"Missing output parquet: {fname}"
        df = pd.read_parquet(p)
        assert not df.empty, f"Empty output parquet: {fname}"

    # Virtual speed checks: all 24 sensors covered (12 metered + 12 imputed)
    vs = pd.read_parquet(os.path.join(data_dir, "virtual_speed_network.parquet"))
    assert len(vs) == 24
    assert (vs["speed_source"] == "Direct Metered").sum() == 12
    assert (vs["speed_source"] == "ML Imputed").sum() == 12
    assert vs["effective_speed"].between(5.0, 120.0).all()
    assert vs["unified_pct_congested"].between(0.0, 100.0).all()

    with open(os.path.join(reports_dir, "virtual_speed_metrics.json"), encoding="utf-8") as fh:
        vs_m = json.load(fh)
    assert vs_m["speed_regression_cv"]["r2"] > 0.5

    # Forecast checks: 4 horizons + 366 historical + 30 outlook days = 396 rows
    fc_h = pd.read_parquet(os.path.join(data_dir, "forecast_horizons.parquet"))
    assert set(fc_h["horizon"].unique()) == {"15 min", "30 min", "60 min", "120 min"}
    fc_d = pd.read_parquet(os.path.join(data_dir, "daily_forecast.parquet"))
    assert len(fc_d) == 396
    assert (fc_d["is_forecast"]).sum() == 30
    assert (fc_d["ci_upper_cong"] >= fc_d["ci_lower_cong"]).all()

    # Corridor TTI / VHD / CO2 checks
    corr_m = pd.read_parquet(os.path.join(data_dir, "corridor_metrics.parquet"))
    assert (corr_m["tti"] >= 1.0).all()
    assert (corr_m["daily_vhd"] >= 0.0).all()
    assert (corr_m["daily_excess_co2_kg"] >= 0.0).all()

    # Drift detection checks: injected stuck-pace (1002), coverage drop (1001), calibration drift (1003)
    drift = pd.read_parquet(os.path.join(data_dir, "sensor_drift.parquet"))
    assert "Early Stuck-Pace Alert" in set(drift["drift_type"])
    assert "Coverage Dropout" in set(drift["drift_type"])
    assert "Speed Calibration Drift" in set(drift["drift_type"])

    # Calendar holiday tagging check
    cal = pd.read_parquet(os.path.join(data_dir, "calendar_impact.parquet"))
    assert len(cal) == 366
    assert cal["is_holiday"].sum() == 15
    assert "Public Holiday" in set(cal["calendar_regime"])


def test_ml_modules_handle_empty_and_missing_dirs(tmp_path):
    """Verify every ML module fails gracefully when optional marts are absent."""
    empty_dir = str(tmp_path / "empty_marts")
    empty_rep = str(tmp_path / "empty_rep")
    run_all_ml(data_dir=empty_dir, reports_dir=empty_rep)
    assert os.path.exists(empty_dir)
    assert os.path.exists(empty_rep)


def test_prepare_enhanced_data_real_flow_and_anomalies(tmp_path, monkeypatch):
    """Verify prepare_enhanced_data uses observed flows, empirical Z-scores, and benchmarks CSV."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import scripts.prepare_enhanced_data as ped

    data_dir = tmp_path / "dashboard_data"
    raw_dir = tmp_path / "data" / "raw"
    base_lake = tmp_path / "data" / "lake" / "results" / "sensor_baseline"
    rep_dir = tmp_path / "reports"
    data_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    base_lake.mkdir(parents=True)
    rep_dir.mkdir(parents=True)

    _create_synthetic_marts(str(data_dir))

    # Create sensor_flow_stats.parquet with known observed flows
    sfs = pd.DataFrame({
        "sensor_id": [str(1000 + i) for i in range(24)],
        "n_valid": [30000] * 24,
        "mean_flow": [512.5 if i == 0 else 280.0 for i in range(24)],
        "p95_flow": [1620.0 if i == 0 else 920.0 for i in range(24)],
        "max_flow": [2100.0] * 24,
        "mean_occ": [8.0] * 24,
        "p95_occ": [22.0] * 24,
        "mean_speed": [62.0] * 24,
        "p85_speed": [75.0] * 24,
    })
    sfs.to_parquet(data_dir / "sensor_flow_stats.parquet", index=False)

    # Create raw metadata + baseline + benchmarks.csv
    meta = pd.DataFrame({
        "id": [1000 + i for i in range(24)],
        "lanes": [3.0 if i % 4 == 0 else 2.0 for i in range(24)],
        "max_speed": [90.0 if i % 4 == 0 else 50.0 for i in range(24)],
        "osm_name": ["M-30" if i % 4 == 0 else "Calle de Alcalá" for i in range(24)],
        "district": [(i % 4) + 1 for i in range(24)],
        "element_type": ["M30" if i % 4 == 0 else "URB" for i in range(24)],
        "latitude": [40.415 + i * 0.001 for i in range(24)],
        "longitude": [-3.705 + i * 0.001 for i in range(24)],
    })
    meta.to_csv(raw_dir / "traffic_sensors.csv", index=False)

    base_df = pd.DataFrame({
        "sensor_id": [str(1000 + i) for i in range(12)],
        "ref_speed": [80.0 if i % 4 == 0 else 48.0 for i in range(12)],
        "occ_crit": [14] * 12,
        "occ_crit_flow": [4200.0 if i % 4 == 0 else 2100.0 for i in range(12)],
    })
    pq.write_table(pa.Table.from_pandas(base_df), str(base_lake / "part-0.parquet"))

    pd.DataFrame([
        {"experiment": "csv_avg_speed_by_month", "min_seconds": 35.0, "median_seconds": 36.5, "runs": 3},
        {"experiment": "parquet_avg_speed_by_month", "min_seconds": 2.1, "median_seconds": 2.4, "runs": 3},
    ]).to_csv(rep_dir / "benchmarks.csv", index=False)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ped, "D", str(data_dir))
    monkeypatch.setattr(ped, "BASE", tmp_path)

    ped.build_capacity_and_efficiency()
    ped.build_anomalies()
    ped.build_benchmarks()

    cap = pd.read_parquet(data_dir / "capacity_utilization.parquet")
    row0 = cap[cap["sensor_id"] == "1000"].iloc[0]
    assert row0["mean_flow"] == 512.5, "Must use real observed mean_flow instead of 0.45*capacity"
    assert row0["peak_flow"] == 1620.0, "Must use real observed p95_flow instead of 0.88*capacity"

    bench = pd.read_parquet(data_dir / "benchmarks.parquet")
    assert len(bench) == 2
    assert set(bench["experiment"]) == {"csv_avg_speed_by_month", "parquet_avg_speed_by_month"}

    anom = pd.read_parquet(data_dir / "anomalies.parquet")
    assert not anom.empty

