# Smart Urban Traffic Congestion Analysis Using Big Data Analytics (GO-MO 2024)

End-to-end Big Data Analytics project on the **GO-MO** Madrid traffic-sensor
dataset for the calendar year **2024**. The pipeline uses Python, Spark 3.5 /
PySpark / Spark SQL, a partitioned Parquet lake (HDFS-ready), MongoDB as a
serving layer, a predictive ML & spatial analytics layer (`src/ml/`), and
Streamlit + Plotly / Matplotlib / Seaborn for the dashboard and report figures.

The core rule-based congestion labels (`normal`, `moderate`, `heavy`) remain
strictly descriptive per sensor's own free-flow speed and critical occupancy,
while the `src/ml/` layer adds **virtual speed imputation** (401 → 4,810 sensors),
**15–120 minute & 30-day demand forecasting**, **K-Means corridor archetyping**,
**spatial spillback & TTI/VHD/CO₂ metrics**, and **early sensor drift detection**.

---

## 1. Verified dataset facts

| Fact | Value | Evidence |
|---|---|---|
| 2024 rows | **166,337,089** | `reports/inspect_02_spark.txt`, `reports/extraction_summary.json` |
| Sensors reporting | **4,810** | same |
| Sensors with at least one usable (valid) reading | **4,769** | `reports/verify_clean.log`, `reports/speed_availability.md` |
| Sensors with a congestion baseline (≥2,000 positive-speed readings) | **401** | `reports/baseline_summary.json` |
| Metadata rows | 5,258 (4,810 with traffic; 448 unused) | `reports/inspect_04_metadata.txt` |
| Time span | 2024-01-01 00:00 → 2024-12-31 23:45 (Madrid wall clock) | same |
| Time step | 15 minutes (96 readings/sensor/day; leap year 35,136 max) | verified |
| Duplicate `(sensor, timestamp)` | 0 | `reports/inspect_02_spark.txt` |
| `read_error` | `N` = 156,290,107; null = 10,046,982; no E/S | `reports/inspect_03_quality.txt` |
| `is_interpolated` | `0` 93.955%, `111` 5.783%, `001` 0.159%, `010` 0.103% | same |
| Coordinates available | 4,695/4,810 traffic sensors (115 metadata rows lack lat/lon) | `reports/inspect_04_metadata.txt` |
| **Speed caveat** | 152,805,005 rows store speed = 0; only **424 sensors** ever report a positive speed (418 ≥ 50% of the time) | `reports/inspect_03_quality.txt` |

The zero-speed majority is an encoding/metering limitation of GO-MO, not
4,386 sensors permanently at a standstill: 148,758,346 of those rows also report
`flow > 0`. All speed statistics therefore use `speed > 0`, and congestion is
evaluated only at sensors that have a valid speed baseline (see
`reports/speed_availability.md`).

## 2. Objectives → implementation map

| Objective | Where it is implemented |
|---|---|
| O1 Distributed processing of sensor data | `src/etl/extract_2024.py`, `clean_validate.py`, Spark `local[*]` over 36 logical cores |
| O2 Extract 2024 only | explicit schema + `year(ts) = 2024` filter; `reports/extraction_report.md` |
| O3 Peak hours and recurring congestion | B01–B10, C02, C05–C09, B09 heat map |
| O4 Congested sensors and geographic hotspots | C01–C10, D01–D05, `src/viz/plot_geo.py` |
| O5 Weekday/weekend/month/interval comparison | B04–B08, E05, F02, F10 |
| O6 Intensity–speed–occupancy relationships | A03–A06, E01–E08, `src/stats/plot_stats.py` |
| O7 Advanced Spark SQL / PySpark | F01–F13 (CTEs, windows, joins, LAG, moving averages) + `queries/pyspark/twins.py` |
| O8 MongoDB document aggregation | `src/mongo/export_to_mongo.py`, `pipelines.py` (M1–M6) |
| O9 Visualizations and dashboard | `src/stats`, `src/viz`, `dashboard/app.py`, `reports/figures/` |
| O10 Performance and scalability evaluation | `src/benchmark/bench.py`, `pandas_memory.py`, `reports/benchmarks.csv` |

## 3. Architecture

```
GO-MO 2024 CSV (6.35 GB)
        │  explicit schema, 2024 filter
        ▼
raw2024 Parquet ──► clean Parquet, month=01..12
                     (flags, dedup, metadata join, validity)
                             │
              ┌──────────────┴───────────────┐
              ▼                              ▼
      Spark SQL queries A–F,T          sensor baseline (P85 speed,
      (120 files, CSV outputs)          critical occupancy)
              │                              │
              │                    congestion labels + episodes
              │                              │
      ┌───────┴────────┬──────────────┬──────┴─────────┐
      ▼                ▼              ▼                ▼
 Matplotlib/      dashboard/data   MongoDB          validation
 Seaborn figures  (additive        (gomo_db,        (test matrix)
                   Parquet)         M1–M6)
```

Storage is a **local Parquet lake** (`GOMO_STORAGE=local`, `file:///`),
partitioned by month and written with Snappy. The guide allows this fallback;
`config/settings.py` switches to real HDFS with `GOMO_STORAGE=hdfs` and the
scripts/templates in `src/hdfs/` and `config/hadoop/`. No code path differs.

## 4. Repository layout

```
config/settings.py            schema names, paths, thresholds (single source of truth)
config/hadoop/                core-site.xml / hdfs-site.xml templates + migration note
src/common.py                 Spark session bootstrap (bundled JDK11 + winutils)
src/etl/                      extract_2024.py, clean_validate.py, verify_clean.py
src/spark_apps/               views, query harness, baseline, congestion, dashboard export
src/ml/                       virtual speed imputation, forecasting, clustering, spillback, drift
src/mongo/                    export_to_mongo.py, pipelines.py (M1–M6)
src/stats/, src/viz/          static figures and maps
src/benchmark/                bench.py, pandas_memory.py
src/validation/               validate_all.py
src/hdfs/                     setup_hdfs.sh, hdfs_report.sh, storage_report.py
queries/sql/                  A01–A10, B01–B10, C01–C10, D01–D05, E01–E08, F01–F13, T01–T03
queries/pyspark/twins.py      SQL-vs-DataFrame equality checks
dashboard/app.py              Streamlit app (reads dashboard/data/*.parquet)
reports/                      inspection, quality, query outputs, figures, benchmarks, validation
```

## 5. How to run

Prerequisites: Python 3.12, Java 11 or 17 for Spark 3.5, and the GO-MO files in
`data/raw/` (`traffic_data_2024.csv`, `traffic_sensors.csv`). On Windows the
bundled `tools/jdk-11*` and `tools/hadoop` are detected automatically.

### macOS / Linux

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
export JAVA_HOME=/Library/Java/JavaVirtualMachines/amazon-corretto-11.jdk/Contents/Home  # or JDK 17
export GOMO_DRIVER_MEMORY=10g GOMO_SHUFFLE_PARTS=32 GOMO_MASTER='local[8]'  # size to the host
SKIP_PROMPT=1 bash run_pipeline.sh
```

`run_pipeline.sh` auto-detects a JDK 11/17 when `JAVA_HOME` is unset. The
memory/shuffle overrides are optional; the defaults (48 GB / 96) target a
large workstation.

### Windows (PowerShell)

```powershell
python -m pip install -r requirements.txt
powershell -ExecutionPolicy Bypass -File run_pipeline.ps1
```

Or stage by stage:

```powershell
$env:JAVA_HOME=(Get-ChildItem tools -Directory | Where-Object Name -like 'jdk-11*' | Select-Object -First 1).FullName
$env:HADOOP_HOME=(Resolve-Path tools\hadoop).Path
$env:PATH="$env:HADOOP_HOME\bin;$env:JAVA_HOME\bin;$env:PATH"

python src/etl/extract_2024.py
python src/etl/clean_validate.py
python src/etl/verify_clean.py
python src/spark_apps/speed_availability.py
python src/spark_apps/build_baseline.py
python src/spark_apps/run_query.py queries/sql/T01.sql ... queries/sql/T03_mod.sql
python src/viz/plot_thresholds.py
python src/spark_apps/build_congestion.py
python src/spark_apps/congestion_report.py
python src/spark_apps/stuck_sensors.py
python src/spark_apps/run_query.py queries/sql/A*.sql queries/sql/B*.sql
...
python src/mongo/export_to_mongo.py
python src/mongo/pipelines.py
python src/spark_apps/export_dashboard_data.py
python scripts/prepare_enhanced_data.py --force
python src/ml/run_all.py
streamlit run dashboard/app.py
```

On Linux/WSL with Hadoop installed: `export GOMO_STORAGE=hdfs`,
`export GOMO_HDFS_URI=hdfs://localhost:9000`, run `src/hdfs/setup_hdfs.sh`,
then `bash run_pipeline.sh`.

## 6. Congestion method

1. Baseline per sensor from clean, non-interpolated, positive-speed readings
   with `flow > 0` and at least 2,000 rows:
   - `ref_speed` = 85th percentile of speed (free-flow proxy);
   - `occ_crit` = occupancy bin (whole percent, ≥30 rows/bin) with maximum mean
     flow (capacity point of the flow–occupancy curve).
2. `speed_ratio = speed / ref_speed`.
3. Labels: `no_traffic` (flow=0), `unknown` (no baseline), `no_speed`
   (speed≤0 at a baseline sensor), `heavy` (ratio < T_HEAVY and occupancy ≥
   occ_crit), `moderate` (ratio < T_MODERATE), else `normal`.
4. Episodes: consecutive 15-minute congested slots per sensor, with duration.

Thresholds `T_MODERATE=0.75` and `T_HEAVY=0.50` are hypotheses; T01–T03
evidence and the final choice are recorded in
`reports/congestion_decision_record.md`.

## 7. Deviations from the guide

| Guide expectation | Executed here | Reason |
|---|---|---|
| HDFS pseudo-distributed | Local Parquet lake; HDFS templates/scripts + config switch included | WSL2 not installed and no native Hadoop on the Windows host |
| Full 150M-row Pandas avoided | Aggregations stay in Spark; Pandas receives query outputs and additive tables only | Memory (see `reports/pandas_memory.txt`) |
| Speed averages | `AVG(CASE WHEN speed > 0 THEN speed END)` | 91.9% of rows encode unavailable speed as 0 |
| Zero-speed readings | Labelled `no_speed`, excluded from congestion evaluation | 0 is the missing-value encoding for 4,386 sensors |
| Timestamps | Madrid wall clock stored naively; JVM/session timezone forced to UTC | Prevent the host's +05:30 offset from shifting hours/months |
| CSV benchmark | The original 6.35 GB CSV is benchmarked directly | It already is the 2024 subset; writing a twin 6 GB file adds no information |

## 8. Results

All numbers are generated by executed code; see:

- `reports/query_outputs/*.csv` and `timings.csv` — every query result/runtime
- `reports/figures/` — all report figures and maps
- `reports/benchmarks.csv`, `reports/storage_sizes.txt` — performance evidence
- `reports/validation_report.md` — pass/fail test matrix
- `reports/observations.md` — interpretation of the findings
- `reports/final_report.docx` — final written report

## 9. Data licence

GO-MO dataset (Hugging Face `dmariaa70/GO-MO`), CC-BY 4.0. Analysis window:
calendar year 2024, Madrid local time.
