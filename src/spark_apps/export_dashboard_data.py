"""export_dashboard_data.py -- Spark runs once; Streamlit reads tiny Parquet.

Every table stores additive counts/sums so the dashboard can recompute exact
weighted averages for any month/day/sensor filter without touching the fact
table (guide section 20.2).
"""
import os
import sys

sys.path.append(".")
from config.settings import DASHBOARD_DATA  # noqa: E402
from src.common import get_spark, banner  # noqa: E402
from src.spark_apps.views import load_views  # noqa: E402

OUT = DASHBOARD_DATA

LV = """SUM(CASE WHEN level = 'moderate' THEN 1 ELSE 0 END) AS n_mod,
        SUM(CASE WHEN level = 'heavy' THEN 1 ELSE 0 END) AS n_heavy,
        SUM(CASE WHEN level IN ('normal','moderate','heavy') THEN 1 ELSE 0 END) AS n_eval,
        SUM(CASE WHEN speed > 0 THEN speed END) AS sum_speed_f,
        SUM(CASE WHEN speed > 0 THEN 1 ELSE 0 END) AS n_f"""


def main() -> None:
    spark = get_spark("export_dashboard")
    load_views(spark)
    os.makedirs(OUT, exist_ok=True)

    def save(name, sql):
        df = spark.sql(sql).toPandas()
        assert len(df) < 2_000_000, f"{name} too large for a dashboard table"
        df.to_parquet(f"{OUT}/{name}.parquet", index=False)
        print(f"{name}: {len(df)} rows")
        return df

    save("hourly", f"""
      SELECT month, is_weekend, hour, COUNT(*) AS n,
             SUM(flow) AS sum_flow, SUM(occupancy) AS sum_occ, {LV}
      FROM congestion GROUP BY month, is_weekend, hour""")

    save("dow_hour", f"""
      SELECT month, dow, hour, COUNT(*) AS n, {LV}
      FROM congestion GROUP BY month, dow, hour""")

    save("sensor_hour", f"""
      SELECT sensor_id, hour, COUNT(*) AS n,
             SUM(flow) AS sum_flow, SUM(occupancy) AS sum_occ, {LV}
      FROM congestion GROUP BY sensor_id, hour""")

    sm = save("sensor_month", f"""
      SELECT sensor_id, month, COUNT(*) AS n,
             SUM(flow) AS sum_flow, SUM(occupancy) AS sum_occ, {LV}
      FROM congestion GROUP BY sensor_id, month""")

    save("sensor_flow_stats", """
      SELECT sensor_id,
             COUNT(*) AS n_valid,
             AVG(flow) AS mean_flow,
             percentile_approx(flow, 0.95, 2000) AS p95_flow,
             MAX(flow) AS max_flow,
             AVG(occupancy) AS mean_occ,
             percentile_approx(occupancy, 0.95, 2000) AS p95_occ,
             AVG(CASE WHEN speed > 0 THEN speed END) AS mean_speed,
             percentile_approx(CASE WHEN speed > 0 THEN speed END, 0.85, 2000) AS p85_speed
      FROM traffic_valid
      GROUP BY sensor_id""")

    has_geo = ("sensors" in [t.name for t in spark.catalog.listTables()]
               and "lat" in spark.table("sensors").columns)
    if has_geo:
        geo = (spark.sql("SELECT sensor_id, lat, lon, district, element_type FROM sensors")
               .toPandas().drop_duplicates("sensor_id"))
        sm.merge(geo, on="sensor_id", how="left").to_parquet(f"{OUT}/sensor_month.parquet", index=False)
        print("sensor_month enriched with coordinates")

        spark.sql("""
          SELECT CAST(m.district AS INT) AS district, c.month,
                 COUNT(*) AS n, SUM(c.flow) AS sum_flow, SUM(c.occupancy) AS sum_occ,
                 SUM(CASE WHEN c.level='moderate' THEN 1 ELSE 0 END) AS n_mod,
                 SUM(CASE WHEN c.level='heavy' THEN 1 ELSE 0 END) AS n_heavy,
                 SUM(CASE WHEN c.level IN ('normal','moderate','heavy') THEN 1 ELSE 0 END) AS n_eval
          FROM congestion c JOIN sensors m ON c.sensor_id = m.sensor_id
          WHERE m.district IS NOT NULL
          GROUP BY CAST(m.district AS INT), c.month""").toPandas().to_parquet(
              f"{OUT}/district_month.parquet", index=False)

    for col, where in [("speed", "flow > 0 AND speed > 0"), ("flow", "TRUE"),
                       ("occupancy", "TRUE")]:
        p99 = spark.sql(f"SELECT percentile_approx({col}, 0.99) FROM traffic_valid WHERE {where}").first()[0]
        w = max(float(p99) / 40.0, 1e-6)
        save(f"dist_{col}", f"""
          SELECT FLOOR({col} / {w}) * {w} AS bin, COUNT(*) AS n
          FROM traffic_valid WHERE {where} GROUP BY 1 ORDER BY 1""")

    save("corr", """
      SELECT corr(flow, speed) AS r_flow_speed,
             corr(occupancy, speed) AS r_occ_speed,
             corr(flow, occupancy) AS r_flow_occ,
             COUNT(*) AS n
      FROM traffic_valid WHERE flow > 0 AND speed > 0""")

    save("daytype_hour", f"""
      SELECT is_weekend, hour, COUNT(*) AS n,
             SUM(flow) AS sum_flow, SUM(occupancy) AS sum_occ, {LV}
      FROM congestion GROUP BY is_weekend, hour""")

    banner("DASHBOARD TABLES")
    for f in sorted(os.listdir(OUT)):
        print(f, os.path.getsize(os.path.join(OUT, f)))
    spark.stop()


if __name__ == "__main__":
    main()
