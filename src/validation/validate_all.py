"""validate_all.py -- automated test matrix from guide section 22.

Every check prints PASS/FAIL with its evidence, writes
reports/validation_report.csv and reports/validation_report.md, and samples 10
congestion rows per level for manual re-derivation (reports/manual_label_checks.csv).

Run after build_congestion.py, the query catalogue, the MongoDB export and the
dashboard export.
"""
import csv
import os
import sys

sys.path.append(".")
from pyspark.sql import functions as F  # noqa: E402
from config.settings import (COL, HDFS_RAW24, YEAR, T_HEAVY, T_MODERATE,  # noqa: E402
                             OCC_MAX, MONGO_URI, MONGO_DB, DASHBOARD_DATA,
                             QUERY_OUTPUTS, REPORTS)
from src.common import get_spark  # noqa: E402
from src.spark_apps.views import load_views  # noqa: E402

ROWS = []


def check(name, ok, detail=""):
    ROWS.append((name, "PASS" if ok else "FAIL", detail))
    print(f"{'PASS' if ok else 'FAIL':4s} | {name} | {detail}", flush=True)


def main():
    spark = get_spark("validate")
    spark.sparkContext.setLogLevel("ERROR")
    load_views(spark)

    raw = spark.read.parquet(HDFS_RAW24)
    t = spark.table("traffic")
    tv = spark.table("traffic_valid")
    c = spark.table("congestion")
    b = spark.table("sensor_baseline")

    n_raw, n_clean, n_valid, n_cong = raw.count(), t.count(), tv.count(), c.count()
    check("clean rows <= raw rows", n_clean <= n_raw, f"{n_clean} <= {n_raw}")
    r = t.agg(F.date_format(F.min("ts"), "yyyy-MM-dd HH:mm:ss").alias("a"),
              F.date_format(F.max("ts"), "yyyy-MM-dd HH:mm:ss").alias("b")).first()
    check("dates inside 2024", r.a.startswith(str(YEAR)) and r.b.startswith(str(YEAR)),
          f"{r.a} .. {r.b}")
    check("12 months present", t.select("month").distinct().count() == 12)
    check("sensor count raw == clean",
          raw.select(COL["sensor"]).distinct().count() == t.select("sensor_id").distinct().count(),
          f"{raw.select(COL['sensor']).distinct().count()}")
    n_clean_sensors = t.select("sensor_id").distinct().count()
    n_valid_sensors = tv.select("sensor_id").distinct().count()
    n_cong_sensors = c.select("sensor_id").distinct().count()
    check("sensor count valid == congestion",
          n_valid_sensors == n_cong_sensors,
          f"{n_valid_sensors} valid vs {n_cong_sensors} congestion ({n_clean_sensors - n_valid_sensors} all-invalid excluded)")
    check("no null keys", t.filter("sensor_id IS NULL OR ts IS NULL").count() == 0)
    check("no duplicate (sensor, ts)",
          n_clean == t.dropDuplicates(["sensor_id", "ts"]).count())

    dt = dict(t.dtypes)
    check("types (ts timestamp, metrics double)",
          dt["ts"] == "timestamp" and dt["speed"] == "double"
          and dt["flow"] == "double" and dt["occupancy"] == "double",
          f"{dt['ts']}, {dt['speed']}")

    m_total = t.groupBy("month").count().agg(F.sum("count")).first()[0]
    check("monthly counts sum to total", m_total == n_clean, f"{m_total}")
    check("level counts sum to valid rows", n_cong == n_valid, f"{n_cong} vs {n_valid}")

    # SQL vs PySpark twin (B01 with the project's positive-speed convention).
    sql_b01 = spark.sql("""
      SELECT hour, ROUND(AVG(flow), 2) AS avg_flow,
             ROUND(AVG(CASE WHEN speed > 0 THEN speed END), 2) AS avg_speed,
             ROUND(AVG(occupancy), 3) AS avg_occ
      FROM traffic_valid GROUP BY hour""")
    df_b01 = tv.groupBy("hour").agg(
        F.round(F.avg("flow"), 2).alias("avg_flow"),
        F.round(F.avg(F.when(F.col("speed") > 0, F.col("speed"))), 2).alias("avg_speed"),
        F.round(F.avg("occupancy"), 3).alias("avg_occ"))
    check("SQL == PySpark (B01 hourly)",
          sql_b01.exceptAll(df_b01).count() == 0 and df_b01.exceptAll(sql_b01).count() == 0)

    # Congestion rule consistency.
    j = c.join(b, "sensor_id", "left")
    check("heavy rule holds",
          j.filter(f"""level = 'heavy' AND NOT (speed_ratio < {T_HEAVY}
                     AND occupancy * 100.0 / {OCC_MAX} >= occ_crit)""").count() == 0)
    check("moderate rule holds",
          c.filter(f"level = 'moderate' AND NOT (speed_ratio < {T_MODERATE})").count() == 0)
    check("no congestion when flow = 0",
          c.filter("flow = 0 AND level IN ('moderate','heavy')").count() == 0)
    check("normal only above moderate threshold",
          c.filter(f"level = 'normal' AND speed_ratio < {T_MODERATE}").count() == 0)

    # MongoDB M2 vs Spark (summer hourly mean speed; both include zero speeds).
    try:
        from pymongo import MongoClient
        db = MongoClient(MONGO_URI)[MONGO_DB]
        mg = {d["hour"]: d["avg_speed"] for d in db.hourly_stats.aggregate([
            {"$match": {"month": {"$in": [6, 7, 8]}}},
            {"$group": {"_id": "$hour", "n": {"$sum": "$n"}, "s": {"$sum": "$sum_speed"}}},
            {"$project": {"_id": 0, "hour": "$_id", "avg_speed": {"$divide": ["$s", "$n"]}}}])}
        sp = {row.hour: row.a for row in
              c.filter("month IN (6, 7, 8)").groupBy("hour").agg(F.avg("speed").alias("a")).collect()}
        check("Mongo == Spark (M2 summer hourly speed)",
              set(mg) == set(sp) and all(abs(mg[h] - sp[h]) < 1e-9 for h in sp),
              f"{len(sp)} hours compared")
    except Exception as e:  # noqa: BLE001
        check("Mongo == Spark (M2 summer hourly speed)", False,
              f"could not run: {type(e).__name__}: {e}")

    # Dashboard totals equal Spark totals for the same filter (month = 7).
    try:
        import pandas as pd
        h = pd.read_parquet(os.path.join(DASHBOARD_DATA, "hourly.parquet"))
        h7 = h[h.month == 7]
        sp7 = c.filter("month = 7").agg(F.count("*").alias("n"),
                                        F.sum("flow").alias("f"),
                                        F.sum(F.when(F.col("speed") > 0, F.col("speed"))).alias("s"),
                                        F.sum(F.when(F.col("speed") > 0, 1).otherwise(0)).alias("nf"),
                                        F.sum(F.when(F.col("level") == "heavy", 1).otherwise(0)).alias("heavy")).first()
        check("dashboard == Spark (month 7 totals)",
              int(h7.n.sum()) == sp7.n and abs(h7.sum_flow.sum() - sp7.f) < 1e-6
              and abs(h7.sum_speed_f.sum() - sp7.s) < 1e-6 and int(h7.n_f.sum()) == sp7.nf
              and int(h7.n_heavy.sum()) == sp7.heavy,
              f"n={int(h7.n.sum())}, flow={h7.sum_flow.sum():.0f}")
    except Exception as e:  # noqa: BLE001
        check("dashboard == Spark (month 7 totals)", False,
              f"could not run: {type(e).__name__}: {e}")

    # Histogram bins sum to the Spark row count for the same filter.
    try:
        import pandas as pd
        e06 = pd.read_csv(os.path.join(QUERY_OUTPUTS, "E06.csv"))
        n_pos = tv.filter("flow > 0 AND speed > 0").count()
        check("E06 histogram bins sum to row count", int(e06.n.sum()) == n_pos,
              f"{int(e06.n.sum())} vs {n_pos}")
    except Exception as e:  # noqa: BLE001
        check("E06 histogram bins sum to row count", False,
              f"could not run: {type(e).__name__}")

    # Metadata join coverage is measured and documented.
    meta_sensors = t.filter("latitude IS NOT NULL AND longitude IS NOT NULL") \
        .select("sensor_id").distinct().count()
    check("metadata join coverage reported", True,
          f"{meta_sensors}/{t.select('sensor_id').distinct().count()} sensors with coordinates")

    # Manual re-derivation: sample 10 rows per level and recompute by hand in pandas.
    samples = []
    for level in ("normal", "moderate", "heavy"):
        rows = (c.filter(f"level = '{level}'")
                .join(b, "sensor_id", "left")
                .select(F.date_format("ts", "yyyy-MM-dd HH:mm:ss").alias("ts"),
                        "sensor_id", "flow", "speed", "occupancy", "speed_ratio",
                        "ref_speed", "occ_crit", "level")
                .orderBy(F.rand(2024)).limit(10).toPandas())
        for row in rows.itertuples(index=False):
            if row.flow == 0:
                expected = "no_traffic"
            elif row.ref_speed is None or row.ref_speed <= 0:
                expected = "unknown"
            elif row.speed_ratio < T_HEAVY and row.occ_crit is not None \
                    and row.occupancy * 100.0 / OCC_MAX >= row.occ_crit:
                expected = "heavy"
            elif row.speed_ratio < T_MODERATE:
                expected = "moderate"
            else:
                expected = "normal"
            samples.append({"sensor_id": row.sensor_id, "ts": row.ts, "flow": row.flow,
                            "speed": row.speed, "occupancy": row.occupancy,
                            "ref_speed": row.ref_speed, "occ_crit": row.occ_crit,
                            "speed_ratio": row.speed_ratio, "stored_level": row.level,
                            "hand_derived_level": expected,
                            "match": expected == row.level})
    mismatches = sum(not s["match"] for s in samples)
    check("manual 10-per-level re-derivation", mismatches == 0,
          f"{len(samples)} rows, {mismatches} mismatches")

    # Write reports.
    with open(os.path.join(REPORTS, "validation_report.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["test", "result", "detail"])
        w.writerows(ROWS)

    passed = sum(r[1] == "PASS" for r in ROWS)
    failed = len(ROWS) - passed
    md = ["# Validation Report", "",
          f"**{passed} passed, {failed} failed**", "",
          "| Test | Result | Detail |", "|---|---|---|"]
    md += [f"| {n} | {res} | {d} |" for n, res, d in ROWS]
    with open(os.path.join(REPORTS, "validation_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(REPORTS, "manual_label_checks.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(samples[0]) if samples else ["sensor_id"])
        w.writeheader()
        w.writerows(samples)

    print(f"\n{passed} passed, {failed} failed -> reports/validation_report.csv")
    spark.stop()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
