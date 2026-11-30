#!/usr/bin/env python3
"""TUM の BMW i3 の、電力の傾きと前後加速度の意味の確認 (physics-reviewer の S1〜S4、2026-11-27)。

使い方:
  uv run python scripts/validate/check_tum_i3_power_grade.py --out out/cold_regen/<run_id>

  S1 電池の電力 (+ 補機) を [T·v, T², v, v², 1] に当てはめる。車速の層ごとの傾き、T·v と P の時刻のずれ
     T² の係数が 0 と区別できず、傾きが車速によらないなら「T は電気の側から推定した値」が有力
  S2 停車中の前後加速度 ax の平均と、停車点の前後の勾配 (比力なら停車中の ax ≈ g·sinθ、車速から作った値なら 0)
  S3 停車から次の停車までの区間で ∫(ax − dv/dt)·v dt / g と標高の差 Δh を比べる (比力なら傾き ≈ 1)
  S4 走行中の ax と単純な差分 dv/dt のコヒーレンス、停車中の ax の揺れ
補機: B は Heating Power LIN [W] + AirCon Power [kW]×1000 を足し戻す。12 V 系は足し戻せない。A は暖房の CAN が使えない
ので、LIN があればそれ、無ければ足し戻さない (列ごとに記録する)。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal as sps

import _bootstrap  # noqa: F401

from near_miss.config import REPO_ROOT, load_yaml
from near_miss.io.tum_i3 import DEFAULT_DIR, load_trip, trip_files

G = 9.80665
DEFAULT_CONFIG = REPO_ROOT / "configs" / "cold_regen" / "tum_i3_verify.yaml"


def mm(x: np.ndarray, n: int) -> np.ndarray:
    return np.convolve(x, np.ones(n) / n, mode="same") if n > 1 else x


def ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """最小二乗。係数・標準誤差・残差の標準偏差。"""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    dof = max(1, len(y) - X.shape[1])
    s2 = r @ r / dof
    cov = s2 * np.linalg.pinv(X.T @ X)
    return beta, np.sqrt(np.diag(cov)), float(np.sqrt(s2))


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def s1(df, cfg, dt, season):
    pm, pc = cfg["power_model"], cfg["power_check"]
    v = df.v_kmh.to_numpy(float) / 3.6
    T = df.torque_nm.to_numpy(float)
    P = (df.batt_v * df.batt_a).to_numpy(float)
    aux_cols = []
    aux = np.zeros_like(P)
    if "heat_lin_w" in df:
        aux += df.heat_lin_w.to_numpy(float); aux_cols.append("heat_lin_w")
    if "aircon_kw" in df:
        aux += 1000 * df.aircon_kw.to_numpy(float); aux_cols.append("aircon_kw")
    Pm = P + aux  # 補機を足し戻した電力 (正 = 充電)。モーターの電気の側の値に近い
    thr = df.throttle_pct.to_numpy(float)
    base = v * 3.6 >= pc["min_speed_kmh"]
    modes = {"drive": base & (thr >= pc["drive_throttle_min_pct"]), "coast": base & (thr <= pc["coast_throttle_max_pct"]) & (T < 0)}
    out = {"aux_cols": "+".join(aux_cols)}
    # 時刻のずれ: T·v と Pm の相関が最大になるずれ
    Tv = T * v
    L = int(round(pm["max_lag_s"] / dt))
    best = max(range(-L, L + 1), key=lambda k: abs(np.corrcoef(np.roll(Tv, k)[base], Pm[base])[0, 1]))
    out["lag_s_Tv_to_P"] = best * dt
    for mname, m in modes.items():
        if m.sum() < 200:
            continue
        X = np.c_[Tv[m], T[m] ** 2, v[m], v[m] ** 2, np.ones(m.sum())]
        b, se, sres = ols(X, Pm[m])
        for k, nm in enumerate(["Tv", "T2", "v", "v2", "c"]):
            out[f"{mname}_{nm}"] = float(b[k]); out[f"{mname}_{nm}_se"] = float(se[k])
        out[f"{mname}_resid_std_w"] = sres
        # ずれを直した後の単純な傾き
        Tvs = np.roll(Tv, best)
        out[f"{mname}_slope_lagfixed"] = float(np.polyfit(Tvs[m], Pm[m], 1)[0])
        out[f"{mname}_slope_raw_P"] = float(np.polyfit(Tv[m], P[m], 1)[0])
        out[f"{mname}_slope_aux"] = float(np.polyfit(Tv[m], Pm[m], 1)[0])
        bins = pm["speed_bins_kmh"]
        for lo, hi in zip(bins[:-1], bins[1:]):
            mb = m & (v * 3.6 >= lo) & (v * 3.6 < hi)
            if mb.sum() >= 100 and np.std(Tv[mb]) > 0:
                out[f"{mname}_slope_v{lo}_{hi}"] = float(np.polyfit(Tv[mb], Pm[mb], 1)[0])
    return out


def s2_s3_s4(df, cfg, dt, trip):
    st, sg, co = cfg["standstill"], cfg["stop_segments"], cfg["coherence"]
    v = df.v_kmh.to_numpy(float) / 3.6
    ax = df.ax_mps2.to_numpy(float)
    h = df.elev_m.to_numpy(float)
    s = np.cumsum(v) * dt
    dvdt_c = mm(np.gradient(v, dt), int(round(cfg["smoothing"]["window_s"] / dt)))
    ax_s = mm(ax, int(round(cfg["smoothing"]["window_s"] / dt)))
    stops = [(a, b) for a, b in runs(v < st["max_speed_mps"]) if (b - a) * dt >= st["min_duration_s"]]
    s2rows = []
    hb = st["grade_half_baseline_m"]
    for a, b in stops:
        i0 = np.searchsorted(s, s[a] - hb); i1 = min(np.searchsorted(s, s[b - 1] + hb), len(s) - 1)
        ds = s[i1] - s[i0]
        grade = (h[i1] - h[i0]) / ds if ds > 1.5 * hb else np.nan
        s2rows.append({"trip": trip, "t0": float(df.t_s.iloc[a]), "dur_s": (b - a) * dt, "ax_mean": float(ax[a:b].mean()),
                       "ax_std": float(ax[a:b].std()), "ax_frac_nonzero": float(np.mean(ax[a:b] != 0)),
                       "g_grade": float(G * grade) if np.isfinite(grade) else np.nan})
    s3rows = []
    for (a0, b0), (a1, b1) in zip(stops[:-1], stops[1:]):
        if s[a1] - s[b0] < sg["min_length_m"]:
            continue
        sl = slice(b0, a1)
        I = float(np.sum((ax_s[sl] - dvdt_c[sl]) * v[sl]) * dt / G)
        s3rows.append({"trip": trip, "length_m": float(s[a1] - s[b0]), "I_m": I, "dh_m": float(h[a1] - h[b0])})
    # S4
    mv = v * 3.6 >= co["min_speed_kmh"]
    dvdt_raw = np.r_[np.diff(v) / dt, np.nan]
    coh = np.nan
    seg = [(a, b) for a, b in runs(mv) if b - a >= 4 * co["nperseg"]]
    vals = []
    for a, b in seg:
        f, c = sps.coherence(ax[a:b - 1], dvdt_raw[a:b - 1], fs=1 / dt, nperseg=co["nperseg"])
        band = (f >= co["band_hz"][0]) & (f <= co["band_hz"][1])
        vals.append(np.mean(c[band]))
    coh = float(np.mean(vals)) if vals else np.nan
    return s2rows, s3rows, {"coh_ax_dvdt_band": coh, "ax_mean_minus_dvdt": float(np.nanmean((ax_s - dvdt_c)[v > 1.4]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DEFAULT_DIR))
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} が既にある (上書きしない)")
    out.mkdir(parents=True)
    cfg = load_yaml(a.config)
    dt = cfg["time"]["nominal_dt_s"]
    r1, r2, r3, r4 = [], [], [], []
    for f in trip_files(a.data_dir):
        df = load_trip(f)
        season = f.stem[4]
        r1.append({"trip": f.stem, "season": season, **s1(df, cfg, dt, season)})
        x2, x3, x4 = s2_s3_s4(df, cfg, dt, f.stem)
        r2 += x2; r3 += x3; r4.append({"trip": f.stem, "season": season, **x4})
    d1, d2, d3, d4 = (pd.DataFrame(x) for x in (r1, r2, r3, r4))
    for d, n in ((d1, "s1_power_model"), (d2, "s2_standstill"), (d3, "s3_stop_segments"), (d4, "s4_coherence")):
        d.to_csv(out / f"{n}.csv", index=False)
    summ = {"config": a.config, "config_values": {k: cfg[k] for k in ("power_model", "standstill", "stop_segments", "coherence", "power_check", "smoothing")}}
    # S1 のまとめ (季節ごとの中央値、T² の係数が 2 SE を超える走行の割合)
    s1s = {}
    for sea, g in d1.groupby("season"):
        e = {}
        for c in g.columns:
            if c in ("trip", "season", "aux_cols") or c.endswith("_se"):
                continue
            e[c] = round(float(g[c].median()), 4) if g[c].notna().any() else None
        for m in ("drive", "coast"):
            if f"{m}_T2" in g:
                z = (g[f"{m}_T2"] / g[f"{m}_T2_se"]).abs()
                e[f"{m}_T2_frac_|z|>2"] = round(float((z > 2).mean()), 3)
        e["aux_cols"] = sorted(set(g.aux_cols))
        s1s[sea] = e
    summ["S1"] = s1s
    d2v = d2.dropna(subset=["g_grade"])
    summ["S2"] = {"n_stops": int(len(d2)), "ax_mean_abs_median": round(float(d2.ax_mean.abs().median()), 4),
                  "ax_frac_nonzero_median": round(float(d2.ax_frac_nonzero.median()), 4),
                  "ax_std_median": round(float(d2.ax_std.median()), 4),
                  "n_with_grade": int(len(d2v)),
                  "corr_ax_mean_vs_g_grade": round(float(np.corrcoef(d2v.ax_mean, d2v.g_grade)[0, 1]), 4) if len(d2v) > 10 and d2v.ax_mean.std() > 0 else None,
                  "g_grade_abs_p95": round(float(d2v.g_grade.abs().quantile(0.95)), 4) if len(d2v) else None}
    if len(d3) > 10:
        b = np.polyfit(d3.dh_m, d3.I_m, 1)
        summ["S3"] = {"n_segments": int(len(d3)), "slope_I_vs_dh": round(float(b[0]), 4), "intercept_m": round(float(b[1]), 3),
                      "corr": round(float(np.corrcoef(d3.dh_m, d3.I_m)[0, 1]), 4),
                      "dh_abs_p95_m": round(float(d3.dh_m.abs().quantile(0.95)), 2), "I_abs_p95_m": round(float(d3.I_m.abs().quantile(0.95)), 2)}
    summ["S4"] = {s: {"coh_median": round(float(g.coh_ax_dvdt_band.median()), 4), "ax_mean_minus_dvdt_median": round(float(g.ax_mean_minus_dvdt.median()), 4),
                      "ax_mean_minus_dvdt_abs_p90": round(float(g.ax_mean_minus_dvdt.abs().quantile(0.9)), 4)} for s, g in d4.groupby("season")}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=str))
    print(json.dumps({k: summ[k] for k in ("S1", "S2", "S3", "S4") if k in summ}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
