# End-to-end pipeline for this Windows workstation (bundled JDK 11 + winutils).
# Usage:  powershell -ExecutionPolicy Bypass -File run_pipeline.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "."
$env:JAVA_HOME = (Get-ChildItem tools -Directory | Where-Object Name -like 'jdk-11*' | Select-Object -First 1).FullName
$env:HADOOP_HOME = (Resolve-Path tools\hadoop).Path
$env:PATH = "$env:HADOOP_HOME\bin;$env:JAVA_HOME\bin;$env:PATH"

function Run($script) {
    Write-Host "`n>>> $script" -ForegroundColor Cyan
    python $script
    if ($LASTEXITCODE -ne 0) { throw "$script failed" }
}

Run "src/etl/extract_2024.py"
Run "src/etl/clean_validate.py"
Run "src/etl/verify_clean.py"
Run "src/spark_apps/speed_availability.py"
Run "src/spark_apps/build_baseline.py"

Write-Host "T01-T03 evidence" -ForegroundColor Cyan
python src/spark_apps/run_query.py queries/sql/T01.sql queries/sql/T01_mod.sql queries/sql/T02.sql queries/sql/T02_mod.sql queries/sql/T03.sql queries/sql/T03_mod.sql
python src/viz/plot_thresholds.py
Write-Host "Review reports/congestion_decision_record.md; thresholds live in config/settings.py."
if ($env:SKIP_PROMPT -ne "1") { Read-Host "Press Enter to continue" | Out-Null }

Run "src/spark_apps/build_congestion.py"
Run "src/spark_apps/congestion_report.py"
Run "src/spark_apps/stuck_sensors.py"
python src/spark_apps/run_query.py queries/sql/A*.sql queries/sql/B*.sql
python src/spark_apps/run_query.py queries/sql/C*.sql queries/sql/D*.sql
python src/spark_apps/run_query.py queries/sql/E*.sql queries/sql/F*.sql
Run "queries/pyspark/twins.py"

Run "src/mongo/export_to_mongo.py"
Run "src/mongo/pipelines.py"
Run "src/spark_apps/export_dashboard_data.py"
Run "scripts/prepare_enhanced_data.py"
Run "src/spark_apps/build_prediction_marts.py"

Run "src/stats/plot_stats.py"
Run "src/viz/plot_temporal.py"
Run "src/viz/plot_geo.py"
Run "src/hdfs/storage_report.py"
Run "src/benchmark/pandas_memory.py"
if ($env:RUN_BENCH -eq "1") { Run "src/benchmark/bench.py" }

Run "src/validation/validate_all.py"
Run "src/report/build_report.py"
Write-Host "Pipeline complete. Start the dashboard with: streamlit run dashboard/app.py" -ForegroundColor Green
