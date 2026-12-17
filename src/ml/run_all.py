"""run_all.py -- Orchestrate all predictive analytics and ML enrichment stages."""
from __future__ import annotations

import os
import sys

sys.path.append(".")
from config.settings import DASHBOARD_DATA, REPORTS  # noqa: E402
from src.ml.corridor_clustering import run_corridor_clustering  # noqa: E402
from src.ml.drift_and_weather import run_drift_and_calendar  # noqa: E402
from src.ml.forecast_congestion import run_forecasts  # noqa: E402
from src.ml.spatial_spillback import run_spatial_spillback  # noqa: E402
from src.ml.virtual_speed import run_virtual_speed  # noqa: E402


def main(data_dir: str = DASHBOARD_DATA, reports_dir: str = REPORTS) -> None:
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)
    run_virtual_speed(data_dir=data_dir, reports_dir=reports_dir)
    run_forecasts(data_dir=data_dir, reports_dir=reports_dir)
    run_corridor_clustering(data_dir=data_dir, reports_dir=reports_dir)
    run_spatial_spillback(data_dir=data_dir)
    run_drift_and_calendar(data_dir=data_dir)
    print("[ml.run_all] All predictive & enrichment stages complete.")


if __name__ == "__main__":
    main()
