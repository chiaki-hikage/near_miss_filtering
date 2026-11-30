#!/usr/bin/env python3
"""TUM の BMW i3 で、電池の温度と回生の上限 (層 1 → 2)、アクセルを離したときの減速 (層 2 → 3) を確かめる。

設計: docs/cold_regen_tum_physics.md §2 (physics-reviewer の設計の確認 2026-11-27 を反映)。
設定: configs/cold_regen/tum_i3_physics.yaml。符号: T の負 = 回生、電流の正 = 充電、ax は比力 (勾配を引かない)。

使い方:
  uv run python scripts/cold_regen/tum_physics.py --out out/cold_regen/<run_id>

手順:
  1 行: v ≥ 10 km/h、アクセル 0、-T > 5 Nm、離してから rise_time_s 以降。SoC は B の温度の層で重なる範囲
  2 基準: 暖かい (>20 °C) 走行の、5 km/h 刻みの T_ref(v)・I_ref(v)・P_ref(v)・(P+aux)_ref(v)・ax_ref(v) (中央値)
  3 量: r_I = I/I_ref(v) (主)、r_P、r_T、r_Paux
  4 事象 (アクセル 0 の連続区間) ごとに r の中央値と log|I|・log(-T) の log v に対する傾き → 走行 × 1 °C の段
  5・6 主な問い: B、v ≥ 30 km/h、走行ごとの r_I の中央値と電池の温度の Spearman (並べ替え)。補助: 層の比の区間 (走行のブートストラップ、目安)、
       走行の中で温度が上がった走行の前半と後半の比較
  7 層 3: 30 km/h 以上で離した事象の Δax = ax − ax_ref(v) と k·ΔT。k は暖かく積載の無い B の行で ax = k·T − c0 − c2·v² を当てはめる
  8 食い違いの読み方は文書 §3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

import _bootstrap  # noqa: F401

from near_miss.common.stats import cluster_bootstrap, spearman_permutation
from near_miss.config import REPO_ROOT, load_yaml
from near_miss.io.tum_i3 import DEFAULT_DIR, load_overview, load_trip, trip_files

DEFAULT_CONFIG = REPO_ROOT / "configs" / "cold_regen" / "tum_i3_physics.yaml"


def load_all(data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    ov = load_overview(data_dir).set_index("Trip")
    frames = []
    for f in trip_files(data_dir):
        d = load_trip(f)
        d["trip"], d["series"] = f.stem, f.stem[4]
        d["P"] = d.batt_v * d.batt_a
        d["aux_w"] = (d["heat_lin_w"] if "heat_lin_w" in d else np.nan) + (1000 * d["aircon_kw"] if "aircon_kw" in d else 0)
        d["Tb"] = d.batt_temp_c.round()
        keep = ["trip", "series", "t_s", "v_kmh", "throttle_pct", "torque_nm", "ax_mps2", "batt_a", "P", "aux_w", "Tb", "soc_pct", "regen_signal"]
        frames.append(d[keep])
    trips = pd.DataFrame({"trip": ov.index, "weather": ov["Weather"].values, "note": ov["Note"].fillna("").values})
    trips["loaded"] = trips.note.str.contains("kg")
    trips["wet"] = trips.weather.str.contains("rain|snow", case=False)
    return pd.concat(frames, ignore_index=True), trips


def mark_segments(D: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rc = cfg["rows"]
    a0 = (D.throttle_pct <= rc["throttle_max_pct"]) & (D.v_kmh >= rc["min_speed_kmh"])
    new = (a0 != a0.shift()) | (D.trip != D.trip.shift())
    D = D.assign(seg=new.cumsum(), a0=a0)
    D["tsl"] = D.t_s - D.groupby("seg").t_s.transform("min")   # 離してからの時間
    D["seg_dur"] = D.groupby("seg").t_s.transform(lambda t: t.max() - t.min())
    D["seg_drive_frac"] = (D.torque_nm > rc["min_regen_torque_nm"]).groupby(D.seg).transform("mean")
    # 離した事象とみなす区間: 短く、駆動を含まない (アクセルを使わない走行・クルーズ制御の可能性を除く)
    D["seg_ok"] = D.a0 & (D.seg_dur <= rc["max_segment_s"]) & (D.seg_drive_frac <= rc["max_drive_frac"])
    return D


def ref_curves(R: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rf = cfg["reference"]
    vb = (R.v_kmh // rf["speed_bin_kmh"]) * rf["speed_bin_kmh"]
    g = R.assign(vb=vb).groupby("vb")
    out = g.agg(n=("trip", "size"), n_trips=("trip", "nunique"), T_ref=("torque_nm", "median"), I_ref=("batt_a", "median"),
                P_ref=("P", "median"), Paux_ref=("Paux", "median"), ax_ref=("ax_mps2", "median"),
                T_p90=("torque_nm", lambda s: s.quantile(0.10)), I_p90=("batt_a", lambda s: s.quantile(0.90)))
    return out[out.n >= rf["min_rows_per_bin"]]


def add_ratios(X: pd.DataFrame, ref: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    vb = (X.v_kmh // cfg["reference"]["speed_bin_kmh"]) * cfg["reference"]["speed_bin_kmh"]
    X = X.assign(vb=vb)
    for q, r in (("torque_nm", "T_ref"), ("batt_a", "I_ref"), ("P", "P_ref"), ("Paux", "Paux_ref")):
        X["r_" + {"torque_nm": "T", "batt_a": "I", "P": "P", "Paux": "Paux"}[q]] = X[q] / X.vb.map(ref[r])
    X["dax"] = X.ax_mps2 - X.vb.map(ref["ax_ref"])
    X["dT"] = X.torque_nm - X.vb.map(ref["T_ref"])
    return X


def loglog_slope(v: np.ndarray, q: np.ndarray, min_frac: float) -> float:
    m = np.isfinite(v) & np.isfinite(q) & (v > 0) & (np.abs(q) > 0)
    if m.sum() < 5 or (v[m].max() - v[m].min()) / v[m].max() < min_frac:
        return np.nan
    return float(np.polyfit(np.log(v[m]), np.log(np.abs(q[m])), 1)[0])


def temp_layer(t: pd.Series, cfg: dict) -> pd.Series:
    return pd.cut(t, cfg["layers"]["temp_edges_c"]).astype(str)


def main() -> None:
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
    rc, lc, ec, tc = cfg["rows"], cfg["layers"], cfg["events"], cfg["tests"]
    summ: dict = {"config": a.config, "config_values": cfg}

    D, trips = load_all(a.data_dir)
    D = mark_segments(D, cfg)
    D["Paux"] = D.P + D.aux_w   # aux が無い走行は NaN
    tinfo = trips.set_index("trip")
    D["loaded"] = D.trip.map(tinfo.loaded)
    D["wet"] = D.trip.map(tinfo.wet)

    # --- 1 行 ---
    summ["segments_filter"] = {"a0_segments": int(D[D.a0].seg.nunique()), "ok_segments": int(D[D.seg_ok].seg.nunique()),
                               "a0_rows": int(D.a0.sum()), "ok_rows": int(D.seg_ok.sum()),
                               "regen_signal_note": "回生の信号は除いた区間の確かめにだけ使う (意味が不明)",
                               "regen_signal_median_ok_regen_rows": float(D[D.seg_ok & (D.torque_nm < -5)].regen_signal.median()),
                               "regen_signal_median_excluded_regen_rows": float(D[D.a0 & ~D.seg_ok & (D.torque_nm < -5)].regen_signal.median())}
    R = D[D.seg_ok & (-D.torque_nm > rc["min_regen_torque_nm"]) & (D.tsl >= rc["rise_time_s"])].copy()
    R["layer"] = temp_layer(R.Tb, cfg)
    # 立ち上がりの確認 (暖かい行。rise_time_s を決めた根拠を残す)
    W0 = D[D.seg_ok & (-D.torque_nm > rc["min_regen_torque_nm"]) & (D.Tb > lc["warm_min_c"])]
    rise = W0.groupby((W0.tsl * 10).round() / 10).torque_nm.median().head(31)
    rise.to_csv(out / "rise_warm_median_torque.csv", header=["torque_median_nm"])
    # SoC の重なり (B の層)
    qs = lc["soc_overlap_quantiles"]
    B = R[R.series == "B"]
    big = B.groupby("layer").trip.nunique()
    Bb = B[B.layer.isin(big[big >= lc["soc_overlap_min_trips"]].index)]
    qlo = Bb.groupby("layer").soc_pct.quantile(qs[0]); qhi = Bb.groupby("layer").soc_pct.quantile(qs[1])
    soc_lo, soc_hi = float(qlo.max()), float(qhi.min())
    summ["soc_range_pct"] = [round(soc_lo, 1), round(soc_hi, 1)]
    summ["soc_quantiles_by_layer_B"] = {k: [round(float(qlo[k]), 1), round(float(qhi[k]), 1)] for k in qlo.index}
    R["soc_ok"] = R.soc_pct.between(soc_lo, soc_hi)
    summ["rows_by_layer"] = R.groupby(["series", "layer"]).agg(n=("trip", "size"), trips=("trip", "nunique"),
                                                               soc_ok=("soc_ok", "mean")).round(3).reset_index().to_dict("records")

    # --- 2 基準 ---
    warm = R[(R.Tb > lc["warm_min_c"]) & R.soc_ok & ~R.loaded]
    warmB = warm[warm.series == "B"]
    use_B = warmB.trip.nunique() >= cfg["reference"]["min_ref_trips"]
    summ["reference"] = {"main": "B" if use_B else "A+B", "warm_B_trips": int(warmB.trip.nunique()), "warm_AB_trips": int(warm.trip.nunique())}
    refs = {"B": ref_curves(warmB, cfg), "AB": ref_curves(warm, cfg)}
    for k, r in refs.items():
        r.to_csv(out / f"ref_curve_{k}.csv")
    main_ref = refs["B"] if use_B else refs["AB"]
    # 暖かい基準の -T の log の傾き (v* の有無)
    for k, r in refs.items():
        rr = r[r.index >= 30]
        summ.setdefault("ref_loglog_slope_ge30", {})[k] = {
            "T": loglog_slope(rr.index.values + 2.5, rr.T_ref.values, 0), "I": loglog_slope(rr.index.values + 2.5, rr.I_ref.values, 0)}

    # --- 3・4 量と事象 ---
    for name, ref in (("refB", refs["B"]), ("refAB", refs["AB"])):
        X = add_ratios(R, ref, cfg)
        ev = X.groupby("seg").agg(trip=("trip", "first"), series=("series", "first"), Tb=("Tb", "median"), soc=("soc_pct", "median"),
                                  v_start=("v_kmh", "first"), v_med=("v_kmh", "median"), n=("trip", "size"),
                                  r_I=("r_I", "median"), r_P=("r_P", "median"), r_T=("r_T", "median"), r_Paux=("r_Paux", "median"),
                                  soc_ok=("soc_ok", "all"), loaded=("loaded", "first"), wet=("wet", "first"))
        sl = X.groupby("seg").apply(lambda g: pd.Series({
            "slope_logI": loglog_slope(g.v_kmh.values, g.batt_a.values, ec["min_dv_frac_for_slope"]),
            "slope_logT": loglog_slope(g.v_kmh.values, g.torque_nm.values, ec["min_dv_frac_for_slope"])}), include_groups=False)
        ev = ev.join(sl)
        ev["layer"] = temp_layer(ev.Tb, cfg)
        ev.to_csv(out / f"segments_{name}.csv")
        if name == ("refB" if use_B else "refAB"):
            EV, XM = ev, X

    # --- 5・6 主な問い ---
    m = (EV.series == "B") & (EV.v_med >= lc["main_min_speed_kmh"]) & EV.soc_ok
    E = EV[m]
    pts = E.groupby(["trip", "Tb"]).agg(r_I=("r_I", "median"), r_T=("r_T", "median"), r_P=("r_P", "median"), n_seg=("r_I", "size")).reset_index()
    pts.to_csv(out / "trip_temp_points.csv", index=False)
    per_trip = E.groupby("trip").agg(Tb=("Tb", "median"), r_I=("r_I", "median"), r_T=("r_T", "median"), n_seg=("r_I", "size")).reset_index()
    per_trip.to_csv(out / "per_trip_main.csv", index=False)
    summ["main_question"] = {
        "definition": "B、v_med ≥ main_min_speed_kmh、SoC の重なりの範囲、事象の r の中央値 → 走行ごとの中央値と、走行の電池の温度 (事象の中央値) の Spearman",
        "n_segments": int(len(E)),
        "r_I": spearman_permutation(per_trip.Tb, per_trip.r_I, tc["n_perm"], tc["seed"]),
        "r_T": spearman_permutation(per_trip.Tb, per_trip.r_T, tc["n_perm"], tc["seed"]),
    }
    # 層の比 (走行のブートストラップ、目安)
    lay = {}
    warm_lab = [l for l in E.layer.unique() if l.startswith(f"({lc['temp_edges_c'][-2]}")]
    for l in sorted(E.layer.unique()):
        sub = E[E.layer == l]
        lay[l] = {"n_seg": int(len(sub)), "n_trips": int(sub.trip.nunique()),
                  "r_I": cluster_bootstrap(sub, "trip", lambda s: float(s.r_I.median()), tc["n_boot"], tc["seed"]),
                  "r_T": cluster_bootstrap(sub, "trip", lambda s: float(s.r_T.median()), tc["n_boot"], tc["seed"]),
                  "slope_logI_median": float(sub.slope_logI.median()), "slope_logT_median": float(sub.slope_logT.median()),
                  "n_slope": int(sub.slope_logT.notna().sum())}
    summ["layers_main"] = lay
    # 走行の中の前半と後半 (温度が上がった走行)
    wt = []
    for t, g in E.groupby("trip"):
        if g.Tb.max() - g.Tb.min() >= tc["within_trip_min_rise_c"]:
            mid = g.Tb.median()
            lo, hi = g[g.Tb <= g.Tb.min() + 1], g[g.Tb >= g.Tb.max() - 1]
            wt.append({"trip": t, "Tb_lo": float(lo.Tb.median()), "Tb_hi": float(hi.Tb.median()),
                       "r_I_lo": float(lo.r_I.median()), "r_I_hi": float(hi.r_I.median()),
                       "r_T_lo": float(lo.r_T.median()), "r_T_hi": float(hi.r_T.median()), "n_lo": len(lo), "n_hi": len(hi)})
    wt = pd.DataFrame(wt)
    wt.to_csv(out / "within_trip.csv", index=False)
    if len(wt) >= 5:
        summ["within_trip"] = {"n_trips_rise": int(len(wt))}
        for q in ("r_I", "r_T"):
            dd = (wt[f"{q}_hi"] - wt[f"{q}_lo"]).dropna()
            summ["within_trip"][q] = {"n": int(len(dd)), "hi_minus_lo_median": float(dd.median()) if len(dd) else None,
                                      "n_positive": int((dd > 0).sum()),
                                      "wilcoxon_p": float(sps.wilcoxon(dd).pvalue) if len(dd) >= 5 else None}
    # 回生が始まってからの時間ごとの r (時間で決まる上限の候補、#15)
    XM_m = XM[(XM.series == "B") & (XM.v_kmh >= lc["main_min_speed_kmh"]) & XM.soc_ok]
    XM_m = XM_m.assign(layer=temp_layer(XM_m.Tb, cfg), tbin=(XM_m.tsl // 1).clip(upper=8))
    XM_m.groupby(["layer", "tbin"]).agg(r_I=("r_I", "median"), r_T=("r_T", "median"), n=("r_I", "size")).reset_index().to_csv(out / "r_by_time_since_liftoff.csv", index=False)

    # --- 7 層 3 ---
    kref = D[(D.series == "B") & (D.Tb > lc["warm_min_c"] - 5) & ~D.loaded & (D.v_kmh >= 10)]
    out_k = {}
    for side, mm in (("regen", kref.seg_ok & (kref.torque_nm < -rc["min_regen_torque_nm"]) & (kref.tsl >= rc["rise_time_s"])),
                     ("drive", (kref.throttle_pct >= 10) & (kref.torque_nm > 5))):
        s = kref[mm]
        v = s.v_kmh / 3.6
        Xk = np.c_[s.torque_nm, -np.ones(len(s)), -(v ** 2)]
        beta, *_ = np.linalg.lstsq(Xk, s.ax_mps2.values, rcond=None)
        out_k[side] = {"k": float(beta[0]), "c0": float(beta[1]), "c2": float(beta[2]), "n": int(len(s)), "n_trips": int(s.trip.nunique())}
    summ["k_fit"] = {"rows": f"B、電池の温度 > {lc['warm_min_c'] - 5} °C、積載の注記なし", **out_k}
    k = out_k[ec["k_side"]]["k"]
    summ["k_fit"]["used"] = ec["k_side"]
    XE = add_ratios(D[D.seg_ok].copy(), main_ref, cfg)
    evs = []
    for seg, g in XE.groupby("seg"):
        if g.v_kmh.iloc[0] < ec["min_start_speed_kmh"]:
            continue
        w = g[(g.tsl >= rc["rise_time_s"]) & (g.tsl <= ec["window_end_s"])]
        if len(w) * 0.1 < ec["min_window_s"] or (w.torque_nm >= 0).mean() > 0.5:
            continue
        evs.append({"seg": seg, "trip": g.trip.iloc[0], "series": g.series.iloc[0], "v0": float(g.v_kmh.iloc[0]), "Tb": float(w.Tb.median()),
                    "soc": float(w.soc_pct.median()), "dax": float(w.dax.mean()), "dT": float(w.dT.mean()), "ax": float(w.ax_mps2.mean()),
                    "T": float(w.torque_nm.mean()), "loaded": bool(g.loaded.iloc[0]), "wet": bool(g.wet.iloc[0])})
    L3 = pd.DataFrame(evs)
    L3["k_dT"] = k * L3.dT
    L3["resid"] = L3.dax - L3.k_dT
    L3["friction_candidate"] = L3.resid < ec["friction_resid_mps2"]
    L3["layer"] = temp_layer(L3.Tb, cfg)
    L3.to_csv(out / "liftoff_layer3.csv", index=False)
    l3 = {}
    for l, g in L3.dropna(subset=["k_dT", "dax"]).query("series == 'B'").groupby("layer"):
        gk = g[~g.friction_candidate]
        l3[l] = {"n": int(len(g)), "n_trips": int(g.trip.nunique()), "n_friction_candidate": int(g.friction_candidate.sum()),
                 "dax_median_all": float(g.dax.median()), "k_dT_median_all": float(g.k_dT.median()),
                 "dax_median_excl": float(gk.dax.median()) if len(gk) else None, "k_dT_median_excl": float(gk.k_dT.median()) if len(gk) else None,
                 "dax": cluster_bootstrap(g, "trip", lambda s: float(s.dax.median()), tc["n_boot"], tc["seed"]) if g.trip.nunique() >= 3 else None}
    summ["layer3_B"] = l3
    L3f = L3.dropna(subset=["k_dT", "dax"])
    summ["layer3_n_events"] = {"all": int(len(L3)), "with_reference": int(len(L3f))}
    if len(L3f) > 10:
        b = np.polyfit(L3f.k_dT, L3f.dax, 1)
        summ["layer3_dax_vs_kdT"] = {"slope": float(b[0]), "intercept": float(b[1]), "corr": float(np.corrcoef(L3f.k_dT, L3f.dax)[0, 1]), "n": int(len(L3f))}

    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=str))
    show = {k: summ[k] for k in summ if k not in ("config_values",)}
    print(json.dumps(show, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
