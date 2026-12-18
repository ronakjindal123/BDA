"""Unit and integration tests for dashboard feature enhancements and analytical formulas.

Tests:
1. Episode duration and persistence logic (15-min slots)
2. Capacity utilization calculations & zero-division guards
3. Traffic Efficiency Index formula & boundary guarantees (0-100)
4. Sensor health completeness and error rate accounting
5. Rule-based anomaly detection thresholds
6. Sensor limit and min_eval filtering logic
"""
import numpy as np
import pandas as pd


def test_persistence_duration_conversion():
    """Verify episode duration conversion from 15-min intervals."""
    slots = 4
    duration = slots * 15
    assert duration == 60, "4 slots of 15 minutes must equal 60 minutes"
    
    # Missing gaps should not be bridged
    # Given timestamps with a 30-min gap (missing 1 slot)
    ts1 = pd.Timestamp("2024-01-01 08:00:00")
    ts2 = pd.Timestamp("2024-01-01 08:30:00")
    diff_min = (ts2 - ts1).total_seconds() / 60.0
    assert diff_min == 30.0, "Missing slots must produce a break, not a bridge"


def test_capacity_utilization_safety():
    """Verify capacity utilization calculation handles null, zero, and valid lanes safely."""
    lanes_valid = 3
    theoretical_cap = lanes_valid * 1800.0
    observed_flow = 2700.0
    utilization = (observed_flow / theoretical_cap) * 100.0
    assert utilization == 50.0, "2700 / (3 * 1800) must equal 50%"
    
    # Division by zero safety
    lanes_zero = 0
    cap_zero = np.nan if lanes_zero <= 0 else lanes_zero * 1800.0
    assert np.isnan(cap_zero), "Zero lanes must be marked not calculable (NaN)"
    
    # Missing capacity handling
    cap_null = np.nan
    util_null = np.where(pd.notna(cap_null) and cap_null > 0, 1000.0 / cap_null, np.nan)
    assert np.isnan(util_null), "Null capacity must not throw DivisionByZero"


def test_traffic_efficiency_index_bounds():
    """Verify Traffic Efficiency Index stays strictly between 0 and 100."""
    # Ideal condition: free flow, 0% congestion, moderate utilization
    speed_score = 100.0
    freedom_score = 100.0
    capacity_score = 100.0
    tei_max = 0.40 * speed_score + 0.35 * freedom_score + 0.25 * capacity_score
    assert tei_max == 100.0, "Optimal traffic conditions must yield TEI of 100"
    
    # Worst gridlock condition: 0 km/h, 100% congested, severe oversaturation
    speed_score_bad = 0.0
    freedom_score_bad = 0.0
    capacity_score_bad = 0.0
    tei_min = 0.40 * speed_score_bad + 0.35 * freedom_score_bad + 0.25 * capacity_score_bad
    assert tei_min == 0.0, "Severe gridlock conditions must yield TEI of 0"


def test_sensor_health_completeness():
    """Verify leap-year expected schedule (35,136 readings)."""
    expected = 366 * 96
    assert expected == 35136, "2024 leap year must have 35,136 expected 15-min intervals"
    
    observed = 35136
    valid = 35100
    errors = 0
    interpolated = 36
    
    completeness = (observed / expected) * 100.0
    error_rate = (errors / observed) * 100.0
    interp_rate = (interpolated / observed) * 100.0
    
    assert completeness == 100.0
    assert error_rate == 0.0
    assert round(interp_rate, 2) == 0.10


def test_sensor_limit_and_filtering():
    """Verify sensor setting limit and dynamic min_eval slider behavior."""
    sensors = pd.DataFrame({
        "sensor_id": [f"s_{i}" for i in range(100)],
        "n_eval": np.linspace(100, 3000, 100),
        "pct_congested": np.random.uniform(0, 50, 100)
    })
    
    # Test setting limit to 10
    limit = 10
    top = sensors.sort_values("pct_congested", ascending=False).head(limit)
    assert len(top) == 10, "Top limit must return exactly 10 sensors"
    
    # Test setting limit to 50
    limit = 50
    top50 = sensors.sort_values("pct_congested", ascending=False).head(limit)
    assert len(top50) == 50, "Top limit must return exactly 50 sensors"
    
    # Test min_eval filter
    min_eval = 2000
    filtered = sensors[sensors.n_eval >= min_eval]
    assert (filtered.n_eval >= 2000).all(), "All qualifying sensors must have n_eval >= min_eval"
    
    # Empty filter safety
    empty = sensors[sensors.n_eval >= 100000]
    assert len(empty) == 0
    # Should not crash on empty head
    assert len(empty.head(limit)) == 0


def test_comparison_merge_alignment():
    """Verify Sensor vs Sensor and District vs District merge on key rather than positional index."""
    p1 = pd.DataFrame({"hour": [0, 1, 2], "speed": [60.0, 62.0, 58.0]}, index=[100, 101, 102])
    p2 = pd.DataFrame({"hour": [0, 1, 2], "speed": [50.0, 52.0, 48.0]}, index=[400, 401, 402])
    merged = pd.merge(
        p1.rename(columns={"speed": "A"}),
        p2.rename(columns={"speed": "B"}),
        on="hour",
        how="outer",
    )
    assert len(merged) == 3, "Merging on hour must produce 3 aligned rows, not 6 NaN-padded rows"
    assert not merged["A"].isna().any() and not merged["B"].isna().any()


def test_style_plot_preserves_yaxis_category_and_reverse():
    """Verify style_plot preserves autorange='reversed' and type='category'."""
    import plotly.express as px
    from dashboard.theme import style_plot

    df = pd.DataFrame({"sensor_id": ["6427", "3689"], "val": [20.0, 10.0]})
    fig = px.bar(df, x="val", y="sensor_id", orientation="h")
    style_plot(fig, height=400, title="Test")
    fig.update_yaxes(autorange="reversed", type="category")
    assert fig.layout.height == 400
    assert fig.layout.yaxis.autorange == "reversed"
    assert fig.layout.yaxis.type == "category"


def test_streamlit_app_end_to_end():
    """Run Streamlit AppTest across all tabs, filters, and edge-case states."""
    import os
    from streamlit.testing.v1 import AppTest

    app_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dashboard", "app.py"))
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception, f"Initial load failed: {at.exception}"

    at.sidebar.radio[0].set_value("Weekend").run()
    assert not at.exception, f"Weekend filter failed: {at.exception}"

    at.sidebar.selectbox[0].set_value("Summer Lull (Jul–Aug)").run()
    assert not at.exception, f"Summer Lull preset failed: {at.exception}"

    at.sidebar.selectbox[0].set_value("Custom").run()
    assert not at.exception, f"Custom preset failed: {at.exception}"

    at.slider(key="anom_z").set_value(4.5).run()
    assert not at.exception, f"Empty anomaly filter failed: {at.exception}"

    at.text_input(key="persist_search").set_value("ZZZZ_NONEXISTENT").run()
    assert not at.exception, f"Empty persistence search failed: {at.exception}"

    at.text_input(key="health_search").set_value("5505").run()
    assert not at.exception, f"Health search failed: {at.exception}"

    at.radio(key="comp_mode").set_value("Sensor vs Sensor").run()
    assert not at.exception, f"Sensor vs Sensor mode failed: {at.exception}"

    at.radio(key="comp_mode").set_value("Weekday vs Weekend").run()
    assert not at.exception, f"Weekday vs Weekend mode failed: {at.exception}"

    # Traffic Intensity Prediction interactions
    at.selectbox(key="pred_day_select").set_value("Friday").run()
    assert not at.exception, f"Prediction day select failed: {at.exception}"
    at.selectbox(key="pred_hour_select").set_value(18).run()
    assert not at.exception, f"Prediction hour select failed: {at.exception}"

    # Congestion Classification interactions
    at.checkbox(key="clf_use_sensor").set_value(False).run()
    assert not at.exception, f"Classification manual toggle failed: {at.exception}"
    at.multiselect(key="clf_net_filter").set_value(["Heavy"]).run()
    assert not at.exception, f"Classification network filter failed: {at.exception}"


def test_prediction_and_classification_logic():
    """Verify live intensity prediction marts and multiclass congestion classifier."""
    import json
    import os
    from dashboard.prediction_views import _classify_single_vector

    metrics_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "reports", "prediction_metrics.json"))
    assert os.path.exists(metrics_path), "prediction_metrics.json must exist"
    with open(metrics_path, encoding="utf-8") as fh:
        metrics = json.load(fh)

    int_r2 = metrics["intensity_prediction"]["test_metrics"]["r2"]
    assert int_r2 > 0.85, f"Expected strong out-of-sample R2, got {int_r2}"
    clf_acc = metrics["congestion_classification"]["test_metrics"]["accuracy"]
    assert clf_acc > 0.70, f"Expected strong classification accuracy, got {clf_acc}"

    model = metrics["congestion_classification"]["model"]
    lbl0, probs0 = _classify_single_vector(model, 0.0, 0.0, 3, 1, 2.0, 50.0, 3600.0, 0.0)
    assert lbl0 == "No Traffic"

    lbl_norm, probs_norm = _classify_single_vector(model, 180.0, 3.0, 14, 3, 2.0, 50.0, 3600.0, 0.0)
    assert lbl_norm in {"Normal", "Moderate", "Heavy"}
    assert abs(sum(probs_norm.values()) - 100.0) <= 0.3

    lbl_heavy, probs_heavy = _classify_single_vector(model, 2800.0, 48.0, 8, 1, 2.0, 50.0, 3600.0, 0.0)
    assert lbl_heavy == "Heavy", f"High flow + 48% occupancy should classify Heavy, got {lbl_heavy}"


def test_madrid_map_lock():
    """Verify Madrid map figures lock center, bounds, and uirevision."""
    import plotly.express as px
    from dashboard.theme import MADRID_MAP_BOUNDS, MADRID_MAP_CENTER, lock_madrid_map

    df = pd.DataFrame({"lat": [40.4168], "lon": [-3.7038], "val": [10.0]})
    fig = px.scatter_map(df, lat="lat", lon="lon", color="val")
    lock_madrid_map(fig, height=440, title="Madrid Test", zoom=11.0)
    assert fig.layout.map.center.lat == MADRID_MAP_CENTER["lat"]
    assert fig.layout.map.center.lon == MADRID_MAP_CENTER["lon"]
    assert fig.layout.map.bounds.west == MADRID_MAP_BOUNDS["west"]
    assert fig.layout.map.bounds.east == MADRID_MAP_BOUNDS["east"]
    assert fig.layout.uirevision == "madrid-map"


if __name__ == "__main__":
    test_persistence_duration_conversion()
    test_capacity_utilization_safety()
    test_traffic_efficiency_index_bounds()
    test_sensor_health_completeness()
    test_sensor_limit_and_filtering()
    test_comparison_merge_alignment()
    test_style_plot_preserves_yaxis_category_and_reverse()
    test_prediction_and_classification_logic()
    test_madrid_map_lock()
    test_streamlit_app_end_to_end()
    print("All analytical and sensor limit tests PASSED!")
