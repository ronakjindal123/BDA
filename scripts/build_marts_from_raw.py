"""build_marts_from_raw.py -- Low-memory streaming processor for GO-MO 2024 (166.3M rows).

Computes exact baselines, congestion labels, episodes, additive dashboard marts,
enhanced analytics, and ML predictions directly from data/raw/traffic_data_2024.csv
and data/raw/traffic_sensors.csv using PyArrow C++ CSV streaming + NumPy/Pandas.

Matches the exact analytical definitions in config/settings.py, build_baseline.py,
build_congestion.py, and export_dashboard_data.py without requiring a JVM/Spark cluster.
"""
from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pv
import pyarrow.parquet as pq

sys.path.append(".")
from config.settings import (  # noqa: E402
    BASE,
    CONG_MIN_BASE,
    DASHBOARD_DATA,
    OCC_MAX,
    RAW_META_PATH,
    RAW_TRAFFIC_PATH,
    REPORTS,
    T_HEAVY,
    T_MODERATE,
    YEAR,
)


SLIM_LAKE = Path(BASE) / "data" / "lake" / "clean_slim"
BASELINE_OUT = Path(BASE) / "data" / "lake" / "results" / "sensor_baseline"
EPISODES_OUT = Path(BASE) / "data" / "lake" / "results" / "episodes"


def _log(msg: str) -> None:
    print(f"[build_marts_from_raw] {msg}", flush=True)


def _pass1_stream_csv(meta_map: dict[str, int], sensor_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Single C++ streaming pass over 6.35 GB CSV: write month Parquet & collect Pass-1 stats."""
    t0 = time.perf_counter()
    if SLIM_LAKE.exists():
        shutil.rmtree(SLIM_LAKE)
    for m in range(1, 13):
        (SLIM_LAKE / f"month={m}").mkdir(parents=True, exist_ok=True)

    n_sensors = len(sensor_ids)
    # Speed & flow histograms for exact integer quantiles per sensor
    # Speed in GO-MO is integer km/h; clamp 0..250 for exact P50/P85
    speed_hist = np.zeros((n_sensors, 251), dtype=np.int32)
    # Occupancy 0..100 bins for occ_crit (sum of flow + count per whole-% occ bin)
    occ_flow_sum = np.zeros((n_sensors, 101), dtype=np.float64)
    occ_flow_cnt = np.zeros((n_sensors, 101), dtype=np.int32)

    # Per-sensor health & flow stats
    h_obs = np.zeros(n_sensors, dtype=np.int64)
    h_valid = np.zeros(n_sensors, dtype=np.int64)
    h_err = np.zeros(n_sensors, dtype=np.int64)
    h_interp = np.zeros(n_sensors, dtype=np.int64)

    f_cnt = np.zeros(n_sensors, dtype=np.int64)
    f_sum = np.zeros(n_sensors, dtype=np.float64)
    f_max = np.zeros(n_sensors, dtype=np.float64)
    o_sum = np.zeros(n_sensors, dtype=np.float64)
    s_pos_sum = np.zeros(n_sensors, dtype=np.float64)
    s_pos_cnt = np.zeros(n_sensors, dtype=np.int64)
    # Flow bins (width 50 veh/h up to 10000 -> 201 bins) for fast P95 flow per sensor
    flow_hist_sensor = np.zeros((n_sensors, 201), dtype=np.int32)

    # Global distributions & Pearson correlation accumulators
    glob_speed_bins = np.zeros(251, dtype=np.int64)
    glob_flow_bins = np.zeros(401, dtype=np.int64)  # width 25 veh/h up to 10,000
    glob_occ_bins = np.zeros(101, dtype=np.int64)

    corr_n = 0
    sx = sy = sz = sxx = syy = szz = sxy = sxz = syz = 0.0

    read_opts = pv.ReadOptions(block_size=64 * 1024 * 1024, use_threads=True)
    conv_opts = pv.ConvertOptions(
        column_types={
            "sensor_id": pa.string(),
            "entry_date": pa.timestamp("s"),
            "traffic_intensity": pa.float64(),
            "sensor_occupancy": pa.float64(),
            "avg_speed": pa.float64(),
            "read_error": pa.string(),
            "is_interpolated": pa.string(),
        },
        timestamp_parsers=["%Y-%m-%d %H:%M:%S"],
    )

    writers: dict[int, pq.ParquetWriter] = {}
    slim_schema = pa.schema([
        ("s_idx", pa.int32()),
        ("ts_sec", pa.int64()),
        ("day", pa.int8()),
        ("hour", pa.int8()),
        ("slot", pa.int8()),
        ("dow", pa.int8()),
        ("is_weekend", pa.bool_()),
        ("flow", pa.float32()),
        ("occupancy", pa.float32()),
        ("speed", pa.float32()),
        ("is_interpolated", pa.int8()),
        ("read_error", pa.int8()),
    ])

    total_rows = 0
    batch_num = 0
    reader = pv.open_csv(RAW_TRAFFIC_PATH, read_options=read_opts, convert_options=conv_opts)

    for batch in reader:
        batch_num += 1
        df = batch.to_pandas()
        total_rows += len(df)

        # Map sensor_id -> integer index (grow dynamically if unseen sensor appears)
        s_str = df["sensor_id"].astype(str)
        s_idx = s_str.map(meta_map)
        if s_idx.isna().any():
            for sid_new in s_str[s_idx.isna()].unique():
                if sid_new not in meta_map:
                    meta_map[sid_new] = len(sensor_ids)
                    sensor_ids.append(sid_new)
            # Extend arrays if needed
            new_n = len(sensor_ids)
            if new_n > n_sensors:
                pad = new_n - n_sensors
                speed_hist = np.pad(speed_hist, ((0, pad), (0, 0)))
                occ_flow_sum = np.pad(occ_flow_sum, ((0, pad), (0, 0)))
                occ_flow_cnt = np.pad(occ_flow_cnt, ((0, pad), (0, 0)))
                h_obs = np.pad(h_obs, (0, pad))
                h_valid = np.pad(h_valid, (0, pad))
                h_err = np.pad(h_err, (0, pad))
                h_interp = np.pad(h_interp, (0, pad))
                f_cnt = np.pad(f_cnt, (0, pad))
                f_sum = np.pad(f_sum, (0, pad))
                f_max = np.pad(f_max, (0, pad))
                o_sum = np.pad(o_sum, (0, pad))
                s_pos_sum = np.pad(s_pos_sum, (0, pad))
                s_pos_cnt = np.pad(s_pos_cnt, (0, pad))
                flow_hist_sensor = np.pad(flow_hist_sensor, ((0, pad), (0, 0)))
                n_sensors = new_n
            s_idx = s_str.map(meta_map)

        s_arr = s_idx.to_numpy(dtype=np.int32)
        ts = pd.to_datetime(df["entry_date"])
        yr_mask = ts.dt.year.to_numpy() == YEAR
        if not np.all(yr_mask):
            df = df[yr_mask].copy()
            s_arr = s_arr[yr_mask]
            ts = ts[yr_mask]
        if len(df) == 0:
            continue

        flow = df["traffic_intensity"].to_numpy(dtype=np.float64)
        occ = df["sensor_occupancy"].to_numpy(dtype=np.float64)
        spd = df["avg_speed"].to_numpy(dtype=np.float64)

        err_s = df["read_error"].fillna("N").astype(str).str.strip().str.upper()
        read_err = err_s.isin({"E", "S", "1", "TRUE", "T", "YES", "Y"}).to_numpy(dtype=np.int8)

        interp_s = df["is_interpolated"].fillna("0").astype(str).str.strip()
        is_interp = (
            (interp_s != "0") & (interp_s != "000") & (interp_s != "") & (interp_s.str.lower() != "false")
        ).to_numpy(dtype=np.int8)

        notnull = np.isfinite(flow) & np.isfinite(occ) & np.isfinite(spd)
        in_range = (flow >= 0) & (spd >= 0) & (occ >= 0) & (occ <= OCC_MAX)
        is_valid = notnull & in_range & (read_err == 0)

        # Accumulate sensor health
        np.add.at(h_obs, s_arr, 1)
        np.add.at(h_valid, s_arr, is_valid.astype(np.int64))
        np.add.at(h_err, s_arr, (read_err == 1).astype(np.int64))
        np.add.at(h_interp, s_arr, (is_interp == 1).astype(np.int64))

        # Valid analytics subset
        v_mask = is_valid
        if np.any(v_mask):
            sv = s_arr[v_mask]
            fv = flow[v_mask]
            ov = occ[v_mask]
            spv = spd[v_mask]
            iv = is_interp[v_mask]

            np.add.at(f_cnt, sv, 1)
            np.add.at(f_sum, sv, fv)
            np.maximum.at(f_max, sv, fv)
            np.add.at(o_sum, sv, ov)

            fb_s = np.clip((fv / 50.0).astype(np.int32), 0, 200)
            np.add.at(flow_hist_sensor, (sv, fb_s), 1)

            # Global flow & occ histograms
            np.add.at(glob_flow_bins, np.clip((fv / 25.0).astype(np.int32), 0, 400), 1)
            np.add.at(glob_occ_bins, np.clip(np.round(ov).astype(np.int32), 0, 100), 1)

            # Positive speed stats & correlation
            pos_m = (fv > 0) & (spv > 0)
            if np.any(pos_m):
                sp_pos = spv[pos_m]
                fl_pos = fv[pos_m]
                oc_pos = ov[pos_m]
                sv_pos = sv[pos_m]
                iv_pos = iv[pos_m]

                np.add.at(s_pos_sum, sv_pos, sp_pos)
                np.add.at(s_pos_cnt, sv_pos, 1)
                np.add.at(glob_speed_bins, np.clip(np.round(sp_pos).astype(np.int32), 0, 250), 1)

                # Online correlation sums
                corr_n += int(len(sp_pos))
                sx += float(np.sum(fl_pos))
                sy += float(np.sum(sp_pos))
                sz += float(np.sum(oc_pos))
                sxx += float(np.sum(fl_pos * fl_pos))
                syy += float(np.sum(sp_pos * sp_pos))
                szz += float(np.sum(oc_pos * oc_pos))
                sxy += float(np.sum(fl_pos * sp_pos))
                sxz += float(np.sum(fl_pos * oc_pos))
                syz += float(np.sum(sp_pos * oc_pos))

                # Baseline speed histogram (non-interpolated, flow > 0, speed > 0)
                base_sp_m = iv_pos == 0
                if np.any(base_sp_m):
                    sp_b = np.clip(np.round(sp_pos[base_sp_m]).astype(np.int32), 0, 250)
                    np.add.at(speed_hist, (sv_pos[base_sp_m], sp_b), 1)

            # Baseline occ_crit (non-interpolated, flow > 0)
            base_occ_m = (iv == 0) & (fv > 0)
            if np.any(base_occ_m):
                ob = np.clip(np.round(ov[base_occ_m] * 100.0 / OCC_MAX).astype(np.int32), 0, 100)
                np.add.at(occ_flow_sum, (sv[base_occ_m], ob), fv[base_occ_m])
                np.add.at(occ_flow_cnt, (sv[base_occ_m], ob), 1)

            # Write valid rows to month-partitioned slim Parquet
            ts_v = ts[v_mask]
            ts_sec = ts_v.dt.as_unit("s").astype("int64").to_numpy()
            month_v = ts_v.dt.month.to_numpy(dtype=np.int8)
            day_v = ts_v.dt.day.to_numpy(dtype=np.int8)
            hour_v = ts_v.dt.hour.to_numpy(dtype=np.int8)
            slot_v = (hour_v.astype(np.int16) * 4 + (ts_v.dt.minute.to_numpy(dtype=np.int16) // 15)).astype(np.int8)
            dow_v = (ts_v.dt.day_of_week.to_numpy(dtype=np.int8) + 1)
            wknd_v = dow_v >= 6

            for m_val in np.unique(month_v):
                mm = month_v == m_val
                tbl = pa.Table.from_arrays(
                    [
                        pa.array(sv[mm], type=pa.int32()),
                        pa.array(ts_sec[mm], type=pa.int64()),
                        pa.array(day_v[mm], type=pa.int8()),
                        pa.array(hour_v[mm], type=pa.int8()),
                        pa.array(slot_v[mm], type=pa.int8()),
                        pa.array(dow_v[mm], type=pa.int8()),
                        pa.array(wknd_v[mm], type=pa.bool_()),
                        pa.array(fv[mm].astype(np.float32), type=pa.float32()),
                        pa.array(ov[mm].astype(np.float32), type=pa.float32()),
                        pa.array(spv[mm].astype(np.float32), type=pa.float32()),
                        pa.array(iv[mm], type=pa.int8()),
                        pa.array(read_err[v_mask][mm], type=pa.int8()),
                    ],
                    schema=slim_schema,
                )
                m_int = int(m_val)
                if m_int not in writers:
                    writers[m_int] = pq.ParquetWriter(
                        str(SLIM_LAKE / f"month={m_int}" / "part-0.parquet"),
                        slim_schema,
                        compression="snappy",
                    )
                writers[m_int].write_table(tbl)

        if batch_num % 25 == 0:
            _log(f"Pass 1: {total_rows:,} rows streamed ({time.perf_counter() - t0:.1f}s)")

    for w in writers.values():
        w.close()

    _log(f"Pass 1 complete: {total_rows:,} rows in {time.perf_counter() - t0:.1f}s")

    # Compute exact baseline (P85 ref_speed, P50 median_speed, occ_crit)
    base_rows = []
    for idx in range(n_sensors):
        n_b = int(speed_hist[idx].sum())
        if n_b < CONG_MIN_BASE:
            continue
        cdf = np.cumsum(speed_hist[idx])
        p85 = float(np.searchsorted(cdf, 0.85 * n_b))
        p50 = float(np.searchsorted(cdf, 0.50 * n_b))

        # occ_crit: bin > 0 with >= 30 rows maximizing mean flow
        cnts = occ_flow_cnt[idx, 1:]
        sums = occ_flow_sum[idx, 1:]
        valid_bins = np.where(cnts >= 30)[0]
        if len(valid_bins) > 0:
            means = sums[valid_bins] / cnts[valid_bins]
            best_pos = int(np.argmax(means))
            occ_crit = float(valid_bins[best_pos] + 1)
            occ_crit_flow = float(means[best_pos])
            n_occ = int(cnts[valid_bins[best_pos]])
        else:
            occ_crit = np.nan
            occ_crit_flow = np.nan
            n_occ = 0

        base_rows.append({
            "sensor_id": sensor_ids[idx],
            "s_idx": idx,
            "ref_speed": p85,
            "median_speed": p50,
            "n_base": n_b,
            "occ_crit": occ_crit,
            "occ_crit_flow": occ_crit_flow,
            "n_occ": n_occ,
        })
    base_df = pd.DataFrame(base_rows)

    # Save sensor_baseline Parquet for prepare_enhanced_data.py
    BASELINE_OUT.mkdir(parents=True, exist_ok=True)
    base_df.drop(columns=["s_idx"]).to_parquet(BASELINE_OUT / "part-0.parquet", index=False)

    # Sensor health table
    EXPECTED = 35136
    active_mask = h_obs > 0
    health_df = pd.DataFrame({
        "sensor_id": np.array(sensor_ids)[active_mask],
        "n_observed": h_obs[active_mask],
        "n_valid": h_valid[active_mask],
        "n_error": h_err[active_mask],
        "n_interp": h_interp[active_mask],
    })
    health_df["expected_readings"] = EXPECTED
    health_df["completeness_pct"] = (100.0 * health_df["n_observed"] / EXPECTED).clip(upper=100.0).round(2)
    health_df["valid_pct"] = (100.0 * health_df["n_valid"] / health_df["n_observed"].clip(lower=1)).round(2)
    health_df["error_rate_pct"] = (100.0 * health_df["n_error"] / health_df["n_observed"].clip(lower=1)).round(4)
    health_df["interp_rate_pct"] = (100.0 * health_df["n_interp"] / health_df["n_observed"].clip(lower=1)).round(2)
    health_df["missing_readings"] = np.maximum(0, EXPECTED - health_df["n_observed"])

    # Sensor flow stats table (with P95 flow from histogram)
    p95_flow = np.zeros(n_sensors, dtype=np.float64)
    for idx in range(n_sensors):
        tot_f = int(flow_hist_sensor[idx].sum())
        if tot_f > 0:
            b_idx = int(np.searchsorted(np.cumsum(flow_hist_sensor[idx]), 0.95 * tot_f))
            p95_flow[idx] = float(b_idx * 50.0)
    flow_stats_df = pd.DataFrame({
        "sensor_id": np.array(sensor_ids)[active_mask],
        "n_valid": f_cnt[active_mask],
        "mean_flow": f_sum[active_mask] / np.maximum(f_cnt[active_mask], 1),
        "p95_flow": p95_flow[active_mask],
        "max_flow": f_max[active_mask],
        "mean_occ": o_sum[active_mask] / np.maximum(f_cnt[active_mask], 1),
        "mean_speed": np.where(
            s_pos_cnt[active_mask] > 0,
            s_pos_sum[active_mask] / np.maximum(s_pos_cnt[active_mask], 1),
            np.nan,
        ),
    })

    # Global distributions + correlation
    def _corr_pair(sa: float, sb: float, saa: float, sbb: float, sab: float, n_val: int) -> float:
        if n_val <= 1:
            return 0.0
        num = n_val * sab - sa * sb
        den = np.sqrt(max(n_val * saa - sa * sa, 1e-12) * max(n_val * sbb - sb * sb, 1e-12))
        return float(num / den)

    corr_df = pd.DataFrame([{
        "r_flow_speed": _corr_pair(sx, sy, sxx, syy, sxy, corr_n),
        "r_occ_speed": _corr_pair(sz, sy, szz, syy, syz, corr_n),
        "r_flow_occ": _corr_pair(sx, sz, sxx, szz, sxz, corr_n),
        "n": corr_n,
    }])

    extra = {
        "glob_speed_bins": glob_speed_bins,
        "glob_flow_bins": glob_flow_bins,
        "glob_occ_bins": glob_occ_bins,
        "corr_df": corr_df,
        "flow_stats_df": flow_stats_df,
    }
    return base_df, health_df, flow_stats_df, extra


def _pass2_label_and_export(
    meta: pd.DataFrame,
    sensor_ids: list[str],
    base_df: pd.DataFrame,
    health_df: pd.DataFrame,
    extra: dict,
) -> None:
    """Pass 2: read slim month Parquet partitions, label congestion, extract episodes & marts."""
    t0 = time.perf_counter()
    os.makedirs(DASHBOARD_DATA, exist_ok=True)
    n_sensors = len(sensor_ids)

    ref_speed_arr = np.full(n_sensors, np.nan, dtype=np.float64)
    occ_crit_arr = np.full(n_sensors, np.nan, dtype=np.float64)
    for _, r in base_df.iterrows():
        idx = int(r["s_idx"])
        ref_speed_arr[idx] = float(r["ref_speed"])
        occ_crit_arr[idx] = float(r["occ_crit"]) if pd.notna(r["occ_crit"]) else np.nan

    # Metadata lookup arrays aligned to s_idx
    meta_idx = meta.set_index("sensor_id")
    dist_arr = np.full(n_sensors, -1, dtype=np.int32)
    for idx, sid in enumerate(sensor_ids):
        if sid in meta_idx.index:
            dv = meta_idx.loc[sid, "district"]
            if pd.notna(dv):
                dist_arr[idx] = int(dv)

    hourly_parts, dh_parts, sh_parts, sm_parts, dm_parts, daily_parts = [], [], [], [], [], []
    ep_records = []
    # Track ongoing episode state per sensor across month boundaries
    prev_state: dict[int, tuple[int, int, int, float]] = {}  # s_idx -> (last_ts_sec, start_ts_sec, slots, worst_ratio)

    for m in range(1, 13):
        p = SLIM_LAKE / f"month={m}" / "part-0.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        if df.empty:
            continue

        s_arr = df["s_idx"].to_numpy(dtype=np.int32)
        flow = df["flow"].to_numpy(dtype=np.float64)
        occ = df["occupancy"].to_numpy(dtype=np.float64)
        spd = df["speed"].to_numpy(dtype=np.float64)

        rs = ref_speed_arr[s_arr]
        oc = occ_crit_arr[s_arr]
        has_base = np.isfinite(rs) & (rs > 0)
        ratio = np.where(has_base, spd / np.where(has_base, rs, 1.0), np.nan)

        occ_pct = occ * 100.0 / OCC_MAX
        is_eval = (flow > 0) & has_base & (spd > 0)
        is_heavy = is_eval & (ratio < T_HEAVY) & np.isfinite(oc) & (occ_pct >= oc)
        is_mod = is_eval & (~is_heavy) & (ratio < T_MODERATE)
        is_cong = is_heavy | is_mod

        df["month"] = m
        df["district"] = dist_arr[s_arr]
        df["n_eval"] = is_eval.astype(np.int32)
        df["n_mod"] = is_mod.astype(np.int32)
        df["n_heavy"] = is_heavy.astype(np.int32)
        df["n_f"] = (spd > 0).astype(np.int32)
        df["sum_speed_f"] = np.where(spd > 0, spd, 0.0)
        df["n"] = 1

        # Aggregations
        hourly_parts.append(
            df.groupby(["month", "is_weekend", "hour"], as_index=False)
            .agg(
                n=("n", "sum"),
                sum_flow=("flow", "sum"),
                sum_occ=("occupancy", "sum"),
                n_mod=("n_mod", "sum"),
                n_heavy=("n_heavy", "sum"),
                n_eval=("n_eval", "sum"),
                sum_speed_f=("sum_speed_f", "sum"),
                n_f=("n_f", "sum"),
            )
        )
        dh_parts.append(
            df.groupby(["month", "dow", "hour"], as_index=False)
            .agg(
                n=("n", "sum"),
                n_mod=("n_mod", "sum"),
                n_heavy=("n_heavy", "sum"),
                n_eval=("n_eval", "sum"),
                sum_speed_f=("sum_speed_f", "sum"),
                n_f=("n_f", "sum"),
            )
        )
        sh_parts.append(
            df.groupby(["s_idx", "hour"], as_index=False)
            .agg(
                n=("n", "sum"),
                sum_flow=("flow", "sum"),
                sum_occ=("occupancy", "sum"),
                n_mod=("n_mod", "sum"),
                n_heavy=("n_heavy", "sum"),
                n_eval=("n_eval", "sum"),
                sum_speed_f=("sum_speed_f", "sum"),
                n_f=("n_f", "sum"),
            )
        )
        sm_parts.append(
            df.groupby(["s_idx", "month"], as_index=False)
            .agg(
                n=("n", "sum"),
                sum_flow=("flow", "sum"),
                sum_occ=("occupancy", "sum"),
                n_mod=("n_mod", "sum"),
                n_heavy=("n_heavy", "sum"),
                n_eval=("n_eval", "sum"),
                sum_speed_f=("sum_speed_f", "sum"),
                n_f=("n_f", "sum"),
            )
        )
        dm_df = df[df["district"] >= 0]
        if not dm_df.empty:
            dm_parts.append(
                dm_df.groupby(["district", "month"], as_index=False)
                .agg(
                    n=("n", "sum"),
                    sum_flow=("flow", "sum"),
                    sum_occ=("occupancy", "sum"),
                    n_mod=("n_mod", "sum"),
                    n_heavy=("n_heavy", "sum"),
                    n_eval=("n_eval", "sum"),
                )
            )
        daily_parts.append(
            df.groupby(["month", "day", "dow", "is_weekend"], as_index=False)
            .agg(
                n=("n", "sum"),
                sum_flow=("flow", "sum"),
                sum_occ=("occupancy", "sum"),
                n_mod=("n_mod", "sum"),
                n_heavy=("n_heavy", "sum"),
                n_eval=("n_eval", "sum"),
                sum_speed_f=("sum_speed_f", "sum"),
                n_f=("n_f", "sum"),
            )
        )

        # Episode tracking on congested rows only (fast vectorized run-length over sorted congested timestamps)
        if np.any(is_cong):
            c_idx = np.where(is_cong)[0]
            c_s = s_arr[c_idx]
            c_ts = df["ts_sec"].to_numpy(dtype=np.int64)[c_idx]
            c_rat = ratio[c_idx]
            order = np.lexsort((c_ts, c_s))
            c_s = c_s[order]
            c_ts = c_ts[order]
            c_rat = c_rat[order]

            # Identify sensor boundaries and >900s breaks
            same_s = np.empty(len(c_s), dtype=bool)
            same_s[0] = False
            same_s[1:] = c_s[1:] == c_s[:-1]

            dt_diff = np.empty(len(c_ts), dtype=np.int64)
            dt_diff[0] = 0
            dt_diff[1:] = c_ts[1:] - c_ts[:-1]

            new_run = (~same_s) | (dt_diff != 900)
            run_starts = np.where(new_run)[0]
            run_ends = np.append(run_starts[1:] - 1, len(c_s) - 1)

            for rs_i, re_i in zip(run_starts, run_ends):
                sid_i = int(c_s[rs_i])
                st_ts = int(c_ts[rs_i])
                en_ts = int(c_ts[re_i])
                slots_i = int(re_i - rs_i + 1)
                w_rat = float(np.nanmin(c_rat[rs_i : re_i + 1]))

                if sid_i in prev_state:
                    p_end, p_start, p_slots, p_w = prev_state[sid_i]
                    if st_ts - p_end == 900:
                        # Stitch seamlessly across month boundary
                        prev_state[sid_i] = (en_ts, p_start, p_slots + slots_i, min(p_w, w_rat))
                        continue
                    else:
                        ep_records.append((sid_i, p_start, p_end, p_slots, round(p_w, 3)))
                prev_state[sid_i] = (en_ts, st_ts, slots_i, w_rat)

        _log(f"Pass 2: processed month {m:02d}/12 ({time.perf_counter() - t0:.1f}s)")

    # Flush final ongoing episodes
    for sid_i, (p_end, p_start, p_slots, p_w) in prev_state.items():
        ep_records.append((sid_i, p_start, p_end, p_slots, round(p_w, 3)))

    # Save additive marts
    hourly = pd.concat(hourly_parts, ignore_index=True)
    hourly.to_parquet(os.path.join(DASHBOARD_DATA, "hourly.parquet"), index=False)

    dh = pd.concat(dh_parts, ignore_index=True)
    dh.to_parquet(os.path.join(DASHBOARD_DATA, "dow_hour.parquet"), index=False)

    daytype = (
        hourly.groupby(["is_weekend", "hour"], as_index=False)[
            ["n", "sum_flow", "sum_occ", "n_mod", "n_heavy", "n_eval", "sum_speed_f", "n_f"]
        ]
        .sum()
    )
    daytype.to_parquet(os.path.join(DASHBOARD_DATA, "daytype_hour.parquet"), index=False)

    sh = (
        pd.concat(sh_parts, ignore_index=True)
        .groupby(["s_idx", "hour"], as_index=False)
        .sum()
    )
    sh["sensor_id"] = [sensor_ids[i] for i in sh["s_idx"]]
    sh = sh.drop(columns=["s_idx"])
    sh.to_parquet(os.path.join(DASHBOARD_DATA, "sensor_hour.parquet"), index=False)

    sm = pd.concat(sm_parts, ignore_index=True)
    sm["sensor_id"] = [sensor_ids[i] for i in sm["s_idx"]]
    sm = sm.drop(columns=["s_idx"])
    geo = meta[["sensor_id", "lat", "lon", "district", "element_type"]].drop_duplicates("sensor_id")
    sm = sm.merge(geo, on="sensor_id", how="left")
    sm.to_parquet(os.path.join(DASHBOARD_DATA, "sensor_month.parquet"), index=False)

    if dm_parts:
        dm = pd.concat(dm_parts, ignore_index=True)
        dm.to_parquet(os.path.join(DASHBOARD_DATA, "district_month.parquet"), index=False)

    daily = (
        pd.concat(daily_parts, ignore_index=True)
        .groupby(["month", "day", "dow", "is_weekend"], as_index=False)
        .sum()
    )
    daily["date"] = pd.to_datetime({"year": YEAR, "month": daily["month"], "day": daily["day"]})
    daily = daily.sort_values("date").reset_index(drop=True)
    daily["pct_congested"] = 100.0 * (daily["n_mod"] + daily["n_heavy"]) / daily["n_eval"].clip(lower=1)
    daily["congested_sensor_hours"] = (daily["n_mod"] + daily["n_heavy"]) * 15.0 / 60.0
    daily["mean_flow"] = daily["sum_flow"] / daily["n"].clip(lower=1)
    daily["mean_speed"] = daily["sum_speed_f"] / daily["n_f"].clip(lower=1)
    daily["mean_occ"] = daily["sum_occ"] / daily["n"].clip(lower=1)
    daily.to_parquet(os.path.join(DASHBOARD_DATA, "daily_congestion.parquet"), index=False)

    # Save sensor_health enriched with metadata
    health_df = health_df.merge(
        meta[["sensor_id", "osm_name", "district", "element_type", "lanes", "latitude", "longitude"]],
        on="sensor_id",
        how="left",
    ).sort_values("completeness_pct", ascending=False).reset_index(drop=True)
    health_df.to_parquet(os.path.join(DASHBOARD_DATA, "sensor_health.parquet"), index=False)

    # Save flow_stats & distributions & corr
    extra["flow_stats_df"].to_parquet(os.path.join(DASHBOARD_DATA, "sensor_flow_stats.parquet"), index=False)
    extra["corr_df"].to_parquet(os.path.join(DASHBOARD_DATA, "corr.parquet"), index=False)

    # Histograms (40 bins matching export_dashboard_data.py)
    def _save_hist(counts_arr: np.ndarray, bin_step: float, name: str) -> None:
        nz = np.where(counts_arr > 0)[0]
        if len(nz) == 0:
            pd.DataFrame(columns=["bin", "n"]).to_parquet(os.path.join(DASHBOARD_DATA, f"{name}.parquet"), index=False)
            return
        max_x = float(nz.max() * bin_step)
        w = max(max_x / 40.0, 1e-6)
        x_vals = nz * bin_step
        b_vals = np.floor(x_vals / w) * w
        hdf = pd.DataFrame({"bin": b_vals, "n": counts_arr[nz]}).groupby("bin", as_index=False)["n"].sum().sort_values("bin")
        hdf.to_parquet(os.path.join(DASHBOARD_DATA, f"{name}.parquet"), index=False)

    _save_hist(extra["glob_speed_bins"], 1.0, "dist_speed")
    _save_hist(extra["glob_flow_bins"], 25.0, "dist_flow")
    _save_hist(extra["glob_occ_bins"], 1.0, "dist_occupancy")

    # Episodes summary & top 2000
    if ep_records:
        ep_df = pd.DataFrame(ep_records, columns=["s_idx", "start_sec", "end_sec", "slots", "worst_ratio"])
        ep_df["sensor_id"] = [sensor_ids[i] for i in ep_df["s_idx"]]
        ep_df["duration_min"] = ep_df["slots"] * 15
        ep_df["start_ts"] = pd.to_datetime(ep_df["start_sec"], unit="s")
        ep_df["end_ts"] = pd.to_datetime(ep_df["end_sec"], unit="s")
        ep_df["episode_id"] = ep_df.groupby("sensor_id").cumcount() + 1

        EPISODES_OUT.mkdir(parents=True, exist_ok=True)
        ep_df[["sensor_id", "episode_id", "start_ts", "end_ts", "slots", "duration_min", "worst_ratio"]].to_parquet(
            EPISODES_OUT / "part-0.parquet", index=False
        )

        ep_sum = ep_df.groupby("sensor_id", as_index=False).agg(
            episode_count=("episode_id", "count"),
            total_congested_min=("duration_min", "sum"),
            avg_episode_min=("duration_min", "mean"),
            max_episode_min=("duration_min", "max"),
            worst_ratio=("worst_ratio", "min"),
            total_slots=("slots", "sum"),
        )
        ep_sum["total_congested_hours"] = (ep_sum["total_congested_min"] / 60.0).round(1)
        ep_sum["avg_episode_min"] = ep_sum["avg_episode_min"].round(1)
        ep_sum = ep_sum.merge(base_df.drop(columns=["s_idx"]), on="sensor_id", how="left")
        ep_sum = ep_sum.merge(
            meta[["sensor_id", "lanes", "max_speed", "osm_name", "element_type", "district", "latitude", "longitude"]],
            on="sensor_id",
            how="left",
        )
        ep_sum["pct_observed_time_congested"] = (
            100.0 * ep_sum["total_congested_min"] / (ep_sum["n_base"] * 15.0).clip(lower=1)
        ).clip(upper=100.0).round(2)
        ep_sum = ep_sum.sort_values("total_congested_hours", ascending=False).reset_index(drop=True)
        ep_sum.to_parquet(os.path.join(DASHBOARD_DATA, "sensor_episodes.parquet"), index=False)

        ep_top = ep_df.sort_values("duration_min", ascending=False).head(2000).copy()
        ep_top = ep_top.merge(meta[["sensor_id", "osm_name", "district", "element_type"]], on="sensor_id", how="left")
        ep_top[["sensor_id", "episode_id", "start_ts", "end_ts", "slots", "duration_min", "worst_ratio", "osm_name", "district", "element_type"]].to_parquet(
            os.path.join(DASHBOARD_DATA, "episodes_top.parquet"), index=False
        )
        _log(f"Episodes saved: {len(ep_df):,} episodes across {len(ep_sum):,} sensors")

    # Clean up temporary slim lake partitions
    if SLIM_LAKE.exists():
        shutil.rmtree(SLIM_LAKE)

    _log(f"Pass 2 complete in {time.perf_counter() - t0:.1f}s")


def main() -> None:
    if not os.path.exists(RAW_TRAFFIC_PATH) or not os.path.exists(RAW_META_PATH):
        raise FileNotFoundError("data/raw/traffic_data_2024.csv and traffic_sensors.csv are required.")

    meta = pd.read_csv(RAW_META_PATH)
    meta["sensor_id"] = meta["id"].astype(str)
    meta["lat"] = pd.to_numeric(meta["latitude"], errors="coerce")
    meta["lon"] = pd.to_numeric(meta["longitude"], errors="coerce")
    meta = meta.drop_duplicates("sensor_id").reset_index(drop=True)

    sensor_ids = meta["sensor_id"].tolist()
    meta_map = {sid: i for i, sid in enumerate(sensor_ids)}

    base_df, health_df, _, extra = _pass1_stream_csv(meta_map, sensor_ids)
    _pass2_label_and_export(meta, sensor_ids, base_df, health_df, extra)

    _log("Running prepare_enhanced_data (capacity, efficiency, anomalies, benchmarks)...")
    import scripts.prepare_enhanced_data as ped

    ped.build_capacity_and_efficiency()
    ped.build_anomalies()
    ped.build_benchmarks()

    _log("Running src/ml/run_all.py (virtual speed, forecasting, clustering, spillback, drift)...")
    from src.ml.run_all import main as run_ml

    run_ml(data_dir=DASHBOARD_DATA, reports_dir=REPORTS)
    _log("ALL REAL 2024 GO-MO MARTS & PREDICTIONS BUILT SUCCESSFULLY!")


if __name__ == "__main__":
    main()
