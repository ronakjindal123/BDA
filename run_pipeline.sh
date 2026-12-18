#!/usr/bin/env bash
# End-to-end pipeline in the guide's practical execution order (section 23.1).
# On Linux/WSL, set GOMO_STORAGE=hdfs + GOMO_HDFS_URI for a real HDFS run.
# On macOS with Homebrew/Corretto, JAVA_HOME is auto-detected below.
set -euo pipefail
export PYTHONPATH=.

# Spark 3.5 supports Java 8/11/17. Pick an installed JDK 11/17 when JAVA_HOME is unset.
if [ -z "${JAVA_HOME:-}" ]; then
  for candidate in \
    "/Library/Java/JavaVirtualMachines/amazon-corretto-11.jdk/Contents/Home" \
    "/Library/Java/JavaVirtualMachines/temurin-17.jdk/Contents/Home" \
    "/usr/lib/jvm/java-11-openjdk-amd64" \
    "/usr/lib/jvm/java-17-openjdk-amd64"; do
    if [ -d "$candidate" ]; then export JAVA_HOME="$candidate"; break; fi
  done
fi

python src/etl/extract_2024.py
python src/etl/clean_validate.py
python src/etl/verify_clean.py
python src/spark_apps/speed_availability.py
python src/spark_apps/build_baseline.py

echo "T01-T03 evidence:"
python src/spark_apps/run_query.py \
  queries/sql/T01.sql queries/sql/T01_mod.sql \
  queries/sql/T02.sql queries/sql/T02_mod.sql \
  queries/sql/T03.sql queries/sql/T03_mod.sql
python src/viz/plot_thresholds.py
echo "Review reports/congestion_decision_record.md; thresholds live in config/settings.py."
if [ "${SKIP_PROMPT:-0}" != "1" ]; then read -r -p "Continue? [Enter]"; fi

python src/spark_apps/build_congestion.py
python src/spark_apps/congestion_report.py
python src/spark_apps/stuck_sensors.py

python src/spark_apps/run_query.py queries/sql/A*.sql queries/sql/B*.sql
python src/spark_apps/run_query.py queries/sql/C*.sql queries/sql/D*.sql
python src/spark_apps/run_query.py queries/sql/E*.sql queries/sql/F*.sql
python queries/pyspark/twins.py

python src/mongo/export_to_mongo.py
python src/mongo/pipelines.py
python src/spark_apps/export_dashboard_data.py
python scripts/prepare_enhanced_data.py --force
python src/spark_apps/build_prediction_marts.py

python src/stats/plot_stats.py
python src/viz/plot_temporal.py
python src/viz/plot_geo.py
python src/hdfs/storage_report.py
python src/benchmark/pandas_memory.py
if [ "${RUN_BENCH:-0}" = "1" ]; then python src/benchmark/bench.py; fi

python src/validation/validate_all.py
python src/report/build_report.py
echo "Pipeline complete. Start the dashboard with: streamlit run dashboard/app.py"
