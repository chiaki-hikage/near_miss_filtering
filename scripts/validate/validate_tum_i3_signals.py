#!/usr/bin/env python3
"""TUM の BMW i3 の信号の意味・単位・符号・時刻・欠けを確かめる (skill signal-verify、cold_regen)。

使い方:
  uv run python scripts/validate/validate_tum_i3_signals.py --out out/cold_regen/<run_id>

確かめること (走行ごと):
  T  時刻: 刻み・欠け・逆行
  V  車速の分解能
  A  前後加速度と車速の微分 (傾き・相関・時刻のずれ)。差が勾配 (標高の微分) と相関するか
     (相関すれば、前後加速度は重力の成分を含む比力の可能性。相関しなければ車速から作った値の可能性)
  E  標高の分解能
  Q  モーターのトルクの符号 (駆動の区間・アクセルを離した減速の区間)
  P  電池の電圧 × 電流と、トルク × 車速の関係 (符号と線形性。係数は当てはめで、物理の値は決めない)
  R  回生の信号の値と、トルク・アクセルとの関係
  B  電池の温度・SoC・外気温を Overview.xlsx の始めと終わりの値と照合
  H  暖房の電力の 3 つの列 (CAN の kW・LIN の W・ヒーターの電圧 × 電流) の関係
  L  アクセルを離した事象の数 (電池の温度の層ごと)。観測できるかの見積もり用で、指標ではない

元データは書き換えない。補完しない (欠けは数えるだけ)。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from near_miss.config import REPO_ROOT, load_yaml
from near_miss.io.tum_i3 import DEFAULT_DIR, load_overview, load_trip, trip_files

G = 9.80665
DEFAULT_CONFIG = REPO_ROOT / "configs" / "cold_regen" / "tum_i3_verify.yaml"


def moving_mean(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return x.astype(float)
    k = np.ones(n) / n
    return np.convolve(x, k, mode="same")


def corr(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 30 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def fit_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 30 or np.std(x[m]) == 0:
        return float("nan"), float("nan")
    b, a = np.polyfit(x[m], y[m], 1)
    return float(b), float(a)


def resolution(x: np.ndarray) -> float:
    u = np.unique(np.round(x[np.isfinite(x)], 6))
    d = np.diff(u)
    d = d[d > 0]
    return float(np.min(d)) if d.size else float("nan")


def check_time(t: np.ndarray, nominal: float, gap_factor: float) -> dict:
    dt = np.diff(t)
    return {
        "n_rows": int(t.size),
        "duration_min": round(float(t[-1] - t[0]) / 60, 2),
        "dt_median_s": round(float(np.median(dt)), 4),
        "frac_dt_off_nominal": round(float(np.mean(np.abs(dt - nominal) > 1e-6)), 5),
        "n_gaps": int(np.sum(dt > gap_factor * nominal)),
        "max_gap_s": round(float(dt.max()), 3),
        "n_non_increasing": int(np.sum(dt <= 0)),
    }


def check_accel(df: pd.DataFrame, cfg: dict, dt: float) -> dict:
    n = max(1, int(round(cfg["smoothing"]["window_s"] / dt)))
    v = df["v_kmh"].to_numpy(float) / 3.6
    ax = df["ax_mps2"].to_numpy(float)
    dvdt = np.gradient(v, dt)
    vs, axs, dvs = moving_mean(v, n), moving_mean(ax, n), moving_mean(dvdt, n)
    moving = vs * 3.6 >= cfg["accel_check"]["min_speed_kmh"]
    max_lag = int(round(cfg["accel_check"]["max_lag_s"] / dt))
    best = (float("nan"), 0)
    for lag in range(-max_lag, max_lag + 1):
        a = np.roll(axs, -lag)  # lag > 0: 前後加速度が車速の微分より遅れている
        r = corr(a[moving], dvs[moving])
        if np.isfinite(r) and (not np.isfinite(best[0]) or r > best[0]):
            best = (r, lag)
    slope, icpt = fit_line(dvs[moving], axs[moving])
    out = {
        "ax_vs_dvdt_corr_lag0": round(corr(axs[moving], dvs[moving]), 4),
        "ax_vs_dvdt_best_corr": round(best[0], 4),
        "ax_lag_s_at_best": round(best[1] * dt, 2),
        "ax_vs_dvdt_slope": round(slope, 4),
        "ax_vs_dvdt_intercept": round(icpt, 4),
        "ax_minus_dvdt_mean": round(float(np.nanmean((axs - dvs)[moving])), 4),
        "ax_minus_dvdt_std": round(float(np.nanstd((axs - dvs)[moving])), 4),
        "ax_resolution": resolution(ax),
        "ax_min": round(float(np.nanmin(ax)), 3),
        "ax_max": round(float(np.nanmax(ax)), 3),
    }
    # 勾配: 走行距離に対する標高の変化 (基線の前後の差)
    s = np.cumsum(v) * dt
    h = df["elev_m"].to_numpy(float)
    base = cfg["grade_check"]["baseline_m"]
    lo = np.searchsorted(s, s - base / 2)
    hi = np.clip(np.searchsorted(s, s + base / 2), 0, s.size - 1)
    ds = s[hi] - s[lo]
    grade = np.where(ds > 0.8 * base, (h[hi] - h[lo]) / np.where(ds > 0, ds, np.nan), np.nan)
    m2 = vs * 3.6 >= cfg["grade_check"]["min_speed_kmh"]
    resid = axs - dvs
    out["resid_vs_g_grade_corr"] = round(corr(resid[m2], G * grade[m2]), 4)
    out["resid_vs_g_grade_slope"] = round(fit_line(G * grade[m2], resid[m2])[0], 4)
    out["grade_abs_p95_pct"] = round(float(np.nanpercentile(np.abs(grade[m2]), 95) * 100), 2) if np.isfinite(grade[m2]).any() else float("nan")
    out["elev_resolution_m"] = resolution(h)
    out["v_resolution_kmh"] = resolution(df["v_kmh"].to_numpy(float))
    return out


def check_power(df: pd.DataFrame, cfg: dict) -> dict:
    pc = cfg["power_check"]
    v = df["v_kmh"].to_numpy(float) / 3.6
    T = df["torque_nm"].to_numpy(float)
    thr = df["throttle_pct"].to_numpy(float)
    ax = df["ax_mps2"].to_numpy(float)
    P = df["batt_v"].to_numpy(float) * df["batt_a"].to_numpy(float)
    I = df["batt_a"].to_numpy(float)
    mv = v * 3.6 >= pc["min_speed_kmh"]
    drive = mv & (thr >= pc["drive_throttle_min_pct"])
    coast = mv & (thr <= pc["coast_throttle_max_pct"])
    Tv = T * v
    out = {
        "torque_median_drive": round(float(np.nanmedian(T[drive])), 2) if drive.any() else float("nan"),
        "torque_median_coast_decel": round(float(np.nanmedian(T[coast & (ax < -0.3)])), 2) if (coast & (ax < -0.3)).any() else float("nan"),
        "torque_min": round(float(np.nanmin(T)), 1),
        "torque_max": round(float(np.nanmax(T)), 1),
        "torque_resolution": resolution(T),
        "current_median_drive_a": round(float(np.nanmedian(I[drive])), 2) if drive.any() else float("nan"),
        "current_median_coast_a": round(float(np.nanmedian(I[coast & (T < 0)])), 2) if (coast & (T < 0)).any() else float("nan"),
        "current_resolution_a": resolution(I),
        "vi_vs_tv_corr": round(corr(P[mv], Tv[mv]), 4),
    }
    k_d, c_d = fit_line(Tv[drive], P[drive])
    k_c, c_c = fit_line(Tv[coast & (T < 0)], P[coast & (T < 0)])
    out.update({"vi_per_tv_drive": round(k_d, 3), "vi_offset_drive_w": round(c_d, 0),
                "vi_per_tv_coast": round(k_c, 3), "vi_offset_coast_w": round(c_c, 0)})
    # 停車中 (トルク 0 付近) の電池の電力 = 補機の消費の目安 (符号の確認にも使う)
    still = (v < 0.1) & (np.abs(T) < 1)
    out["vi_median_standstill_w"] = round(float(np.nanmedian(P[still])), 0) if still.any() else float("nan")
    # 回生の信号
    r = df["regen_signal"].to_numpy(float)
    out.update({
        "regen_sig_max": round(float(np.nanmax(r)), 4),
        "regen_sig_resolution": resolution(r),
        "regen_sig_frac_pos_coast": round(float(np.mean(r[coast] > 0)), 4) if coast.any() else float("nan"),
        "regen_sig_frac_pos_drive": round(float(np.mean(r[drive] > 0)), 4) if drive.any() else float("nan"),
        "regen_sig_vs_neg_torque_corr_coast": round(corr(r[coast], -T[coast]), 4),
        "regen_sig_vs_neg_ax_corr_coast": round(corr(r[coast], -ax[coast]), 4),
        "regen_sig_frac_pos_when_torque_pos": round(float(np.mean(r[mv & (T > 5)] > 0)), 4) if (mv & (T > 5)).any() else float("nan"),
    })
    return out


def check_battery(df: pd.DataFrame, ov: pd.Series | None) -> dict:
    out = {}
    for c in ("batt_temp_c", "batt_temp_max_c", "soc_pct", "soc_disp_pct", "soc_min_pct", "soc_max_pct", "ambient_c", "ambient_sensor_c"):
        if c not in df:
            out[f"{c}_present"] = False
            continue
        x = df[c].to_numpy(float)
        out[f"{c}_present"] = True
        out[f"{c}_first"] = float(x[np.isfinite(x)][0]) if np.isfinite(x).any() else float("nan")
        out[f"{c}_last"] = float(x[np.isfinite(x)][-1]) if np.isfinite(x).any() else float("nan")
        out[f"{c}_min"] = float(np.nanmin(x))
        out[f"{c}_max"] = float(np.nanmax(x))
        out[f"{c}_resolution"] = resolution(x)
        out[f"{c}_nan_frac"] = round(float(np.mean(~np.isfinite(x))), 4)
    if "batt_temp_c" in df and "batt_temp_max_c" in df:
        d = (df["batt_temp_max_c"] - df["batt_temp_c"]).to_numpy(float)
        out["batt_temp_max_minus_temp_min"] = float(np.nanmin(d))
        out["batt_temp_max_minus_temp_max"] = float(np.nanmax(d))
    if ov is not None:
        out["ov_batt_temp_start"] = ov.get("Battery Temperature (Start) [°C]")
        out["ov_batt_temp_end"] = ov.get("Battery Temperature (End)")
        out["ov_soc_start_pct"] = round(100 * ov.get("Battery State of Charge (Start)"), 1)
        out["ov_soc_end_pct"] = round(100 * ov.get("Battery State of Charge (End)"), 1)
        out["ov_ambient_start"] = ov.get("Ambient Temperature (Start) [°C]")
        out["ov_duration_min"] = ov.get("Duration [min]")
        out["ov_distance_km"] = ov.get("Distance [km]")
    return out


def check_heating(df: pd.DataFrame) -> dict:
    out = {}
    if {"heat_can_kw", "heat_lin_w"} <= set(df):
        a, b = df["heat_can_kw"].to_numpy(float) * 1000, df["heat_lin_w"].to_numpy(float)
        out["heat_can_w_vs_lin_w_corr"] = round(corr(a, b), 4)
        out["heat_lin_per_can_w"] = round(fit_line(a, b)[0], 3)
        out["heat_can_kw_max"] = float(np.nanmax(df["heat_can_kw"]))
        out["heat_lin_w_max"] = float(np.nanmax(df["heat_lin_w"]))
    if {"heater_v", "heater_a", "heat_lin_w"} <= set(df):
        vi = (df["heater_v"] * df["heater_a"]).to_numpy(float)
        out["heater_vi_vs_lin_w_corr"] = round(corr(vi, df["heat_lin_w"].to_numpy(float)), 4)
        out["heat_lin_per_heater_vi"] = round(fit_line(vi, df["heat_lin_w"].to_numpy(float))[0], 3)
    if "aircon_kw" in df:
        out["aircon_kw_max"] = float(np.nanmax(df["aircon_kw"]))
    return out


def liftoff_events(df: pd.DataFrame, cfg: dict, dt: float, trip: str) -> list[dict]:
    lc = cfg["liftoff"]
    thr = df["throttle_pct"].to_numpy(float)
    v = df["v_kmh"].to_numpy(float)
    idx = np.where((thr[:-1] > 0) & (thr[1:] <= 0) & (v[1:] >= lc["min_speed_kmh"]))[0] + 1
    w0, w1 = (int(round(x / dt)) for x in lc["window_s"])
    ev = []
    for i in idx:
        j0, j1 = i + w0, i + w1
        if j1 >= len(df) or np.any(thr[i:j1] > 0):
            continue  # 窓の中でアクセルを踏み直したものは数えない
        seg = df.iloc[j0:j1]
        ev.append({
            "trip": trip, "t_s": float(df["t_s"].iloc[i]), "v_kmh": float(v[i]),
            "ax_mean": float(seg["ax_mps2"].mean()), "torque_mean": float(seg["torque_nm"].mean()),
            "regen_sig_mean": float(seg["regen_signal"].mean()),
            "batt_temp_c": float(df["batt_temp_c"].iloc[i]) if "batt_temp_c" in df else float("nan"),
            "soc_pct": float(df["soc_pct"].iloc[i]) if "soc_pct" in df else float("nan"),
        })
    return ev


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", default=str(DEFAULT_DIR))
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} が既にある (上書きしない)")
    out.mkdir(parents=True)
    cfg = load_yaml(args.config)
    ov = load_overview(args.data_dir).set_index("Trip")
    rows, events = [], []
    for f in trip_files(args.data_dir):
        trip = f.stem
        df = load_trip(f)
        dt = cfg["time"]["nominal_dt_s"]
        r = {"trip": trip, "season": trip[4], "n_columns": df.shape[1]}
        r.update(check_time(df["t_s"].to_numpy(float), dt, cfg["time"]["gap_factor"]))
        r.update(check_accel(df, cfg, dt))
        r.update(check_power(df, cfg))
        r.update(check_battery(df, ov.loc[trip] if trip in ov.index else None))
        r.update(check_heating(df))
        rows.append(r)
        events += liftoff_events(df, cfg, dt, trip)
    per = pd.DataFrame(rows)
    per.to_csv(out / "per_trip.csv", index=False)
    ev = pd.DataFrame(events)
    ev.to_csv(out / "liftoff_events.csv", index=False)
    bins = cfg["battery_temp_bins_c"]
    ev["temp_bin"] = pd.cut(ev["batt_temp_c"], bins)
    counts = ev.groupby(["temp_bin"], observed=False).agg(n=("trip", "size"), n_trips=("trip", "nunique")).reset_index()
    counts["temp_bin"] = counts["temp_bin"].astype(str)

    def agg(col: str, fn) -> dict:
        return {s: (round(float(fn(g[col].dropna())), 4) if g[col].notna().any() else None) for s, g in per.groupby("season")}

    summary = {
        "data_dir": args.data_dir, "config": args.config, "config_values": cfg,
        "n_trips": {s: int(n) for s, n in per.groupby("season").size().items()},
        "columns_per_trip": {s: sorted(set(g["n_columns"])) for s, g in per.groupby("season")},
        "time": {"dt_median": agg("dt_median_s", np.median), "frac_off_nominal_max": agg("frac_dt_off_nominal", np.max),
                 "n_gaps_total": agg("n_gaps", np.sum), "max_gap_s": agg("max_gap_s", np.max),
                 "n_non_increasing_total": agg("n_non_increasing", np.sum)},
        "accel": {k: agg(k, np.median) for k in ("ax_vs_dvdt_best_corr", "ax_lag_s_at_best", "ax_vs_dvdt_slope",
                                                  "ax_minus_dvdt_mean", "resid_vs_g_grade_corr", "resid_vs_g_grade_slope",
                                                  "ax_resolution", "elev_resolution_m", "v_resolution_kmh", "grade_abs_p95_pct")},
        "power": {k: agg(k, np.median) for k in ("torque_median_drive", "torque_median_coast_decel", "current_median_drive_a",
                                                  "current_median_coast_a", "vi_vs_tv_corr", "vi_per_tv_drive", "vi_per_tv_coast",
                                                  "vi_median_standstill_w", "torque_resolution", "current_resolution_a",
                                                  "regen_sig_max", "regen_sig_frac_pos_coast", "regen_sig_frac_pos_drive",
                                                  "regen_sig_vs_neg_torque_corr_coast", "regen_sig_vs_neg_ax_corr_coast",
                                                  "regen_sig_frac_pos_when_torque_pos")},
        "heating": {k: agg(k, np.median) for k in ("heat_can_w_vs_lin_w_corr", "heat_lin_per_can_w", "heater_vi_vs_lin_w_corr",
                                                    "heat_lin_per_heater_vi") if k in per},
        "liftoff_counts_by_batt_temp": counts.to_dict(orient="records"),
        "n_liftoff_events": int(len(ev)),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    print(json.dumps({k: summary[k] for k in summary if k not in ("config_values",)}, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
