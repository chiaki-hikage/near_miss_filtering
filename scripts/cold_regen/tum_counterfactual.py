"""TUM の BMW i3: 暖かい走行のアクセルを離した事象に、低温時の回生の上限を当てた反実仮想 (cold_regen)。

    uv run python scripts/cold_regen/tum_counterfactual.py --out out/cold_regen/<run>

上限のモデル (r12、physics-reviewer の確認を反映):
  モーター側の電力 = a·|T|·v + b (暖かい基準の曲線から当てはめる)
  上限のある回生トルク |T_lim|(t) = (P_bat_lim + aux(t) − b) / (a·v_cf(t))
  反実仮想のトルク |T_cf| = min(|T|, |T_lim|) (離してから onset_delay_s の後だけ)
  減速の不足 Δa = k·(|T| − |T_cf|) (正 = 減速が弱い)。速度の差 Δv = ∫Δa、v_cf = v + Δv、余分に進んだ距離 Δs = ∫Δv = ∫∫Δa
運転者がブレーキで補わない仮定の物理の量で、危険度ではない。止まるまでの外挿はしない (事象の長さで切る)。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from near_miss.config import REPO_ROOT, load_yaml

import tum_physics as TP

DEFAULT_CONFIG = REPO_ROOT / "configs" / "cold_regen" / "tum_i3_counterfactual.yaml"


def power_fit(ref: pd.DataFrame, lo: float, hi: float) -> tuple[float, float]:
    w = ref[(ref.vb >= lo) & (ref.vb <= hi - 5)]
    vm = (w.vb + 2.5) / 3.6
    a, b = np.polyfit(w.T_ref.abs() * vm, w.Paux_ref, 1)
    return float(a), float(b)


def simulate(ev: pd.DataFrame, p_bat_w: float, k: float, delay: float, a: float, b: float) -> pd.DataFrame:
    """事象の時系列 (t_s, tsl, v_kmh, torque_nm, aux_w) に上限を当てる。v_cf を逐次に更新して T_lim を求める。"""
    t = ev.t_s.values
    dt = np.r_[np.diff(t), np.median(np.diff(t)) if len(t) > 1 else 0.1]
    v = ev.v_kmh.values / 3.6
    T = np.abs(np.minimum(ev.torque_nm.values, 0))           # 回生のトルクの大きさ (駆動は 0)
    aux = ev.aux_w.values
    dv, ds = 0.0, 0.0
    out = np.zeros((len(t), 5))
    for i in range(len(t)):
        vcf = max(v[i] + dv, 0.1)                            # 反実仮想は減速が弱いので速い: v_cf = v + Δv (Δv ≥ 0)
        if ev.tsl.values[i] >= delay and T[i] > 0:
            Tlim = max(0.0, (p_bat_w + aux[i] - b) / (a * vcf))
            Tcf = min(T[i], Tlim)
        else:
            Tcf = T[i]
        da = k * (T[i] - Tcf)
        out[i] = (vcf, Tcf, da, dv, ds)
        dv += da * dt[i]
        ds += dv * dt[i]
    return pd.DataFrame(out, columns=["v_cf_mps", "Tcf", "da", "dv", "ds"], index=ev.index)


def at(series_t: np.ndarray, x: np.ndarray, s: float) -> float:
    return float(x[np.searchsorted(series_t, s, side="right") - 1]) if series_t[-1] >= s else np.nan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--out", required=True)
    a_ = ap.parse_args()
    out = Path(a_.out)
    if out.exists():
        raise SystemExit(f"{out} が既にある (上書きしない)")
    out.mkdir(parents=True)
    cfg = load_yaml(a_.config)
    pcfg = load_yaml(REPO_ROOT / cfg["physics_config"])
    ec = cfg["events"]
    r6, r12 = REPO_ROOT / cfg["r6_dir"], REPO_ROOT / cfg["r12_dir"]
    ref = pd.read_csv(r6 / "ref_curve_AB.csv")
    k_drive = float(json.loads((r6 / "summary.json").read_text())["k_fit"]["drive"]["k"])
    a, b = power_fit(ref, *cfg["power_model"]["fit_speed_kmh"])
    ref_v = ref.vb.values + 2.5

    D, _ = TP.load_all(str(TP.DEFAULT_DIR))
    D = TP.mark_segments(D, pcfg)
    D = D[D.seg_ok].copy()
    D["T_ref"] = np.interp(D.v_kmh, ref_v, ref.T_ref.values)
    D["rT"] = D.torque_nm / D.T_ref
    g = D.groupby("seg")
    info = pd.DataFrame({"trip": g.trip.first(), "series": g.series.first(), "v0_kmh": g.v_kmh.first(), "dur": g.tsl.max(),
                         "Tb": g.Tb.median(), "aux_ok": g.aux_w.apply(lambda x: x.notna().all()),
                         "rT_med": D[D.tsl >= ec["rise_time_s"]].groupby("seg").rT.median(), "soc": g.soc_pct.median()})
    base = info.v0_kmh.between(*ec["v0_kmh"]) & (info.dur >= ec["min_duration_s"]) & info.aux_ok
    warm = info[base & (info.Tb >= ec["warm_min_tb_c"]) & (info.rT_med >= ec["unlimited_min_rT"])]
    warm.to_csv(out / "warm_events.csv")

    # --- 当てる前の確かめ: 上限が効いた寒い事象で、1 走行ずつ除いた上限の値から T を予測する
    L = pd.read_csv(r12 / "limited_events.csv")
    bytrip = L.groupby("trip").Pbat_kw.median()
    val = []
    for _, r in L.iterrows():
        ev = D[(D.seg == r.seg) & (D.tsl >= ec["rise_time_s"])]
        if ev.empty or ev.aux_w.isna().any():
            continue
        Tobs = float(np.median(np.abs(np.minimum(ev.torque_nm, 0))))
        for label, p in (("loto_median", float(bytrip.drop(r.trip).median()) * 1000), ("own_trip (形の確認、独立でない)", float(bytrip[r.trip]) * 1000)):
            Tp = np.minimum(np.abs(ev.T_ref), (p + ev.aux_w - b) / (a * ev.v_kmh / 3.6))
            val.append({"trip": r.trip, "seg": r.seg, "Tb": r.Tb, "v_med": r.v_med, "p_kw": p / 1000, "case": label,
                        "T_obs_med": Tobs, "T_pred_med": float(np.median(Tp)), "ratio": float(np.median(Tp)) / Tobs if Tobs > 0 else np.nan})
    V = pd.DataFrame(val)
    V.to_csv(out / "validation_limited_events.csv", index=False)

    # --- 反実仮想
    rows, keep = [], {}
    for seg in warm.index:
        ev = D[D.seg == seg].sort_values("t_s")
        tt = ev.tsl.values
        for sc in cfg["scenes"]:
            for kn, kf in cfg["k_values"].items():
                for dl in cfg["onset_delay_s"]:
                    S = simulate(ev, sc["p_bat_kw"] * 1000, kf * k_drive, dl, a, b)
                    r = {"seg": seg, "trip": warm.loc[seg, "trip"], "v0_kmh": warm.loc[seg, "v0_kmh"], "dur_s": float(tt[-1]),
                         "scene": sc["name"], "p_bat_kw": sc["p_bat_kw"], "k": kn, "delay_s": dl,
                         "da_max": float(S.da.max()), "da_mean": float(S.da.mean()), "frac_limited": float((S.da > 1e-6).mean()),
                         "dv_end_kmh": float(S.dv.iloc[-1] * 3.6), "ds_end_m": float(S.ds.iloc[-1])}
                    for s in cfg["report_at_s"]:
                        r[f"ds_{s:g}s_m"] = at(tt, S.ds.values, s)
                        r[f"dv_{s:g}s_kmh"] = at(tt, S.dv.values * 3.6, s)
                    rows.append(r)
                    keep[(seg, sc["p_bat_kw"], kn, dl)] = S
    X = pd.DataFrame(rows)
    X.to_csv(out / "counterfactual_events.csv", index=False)
    X["v0_bin"] = pd.cut(X.v0_kmh, [30, 50, 70, 90]).astype(str)
    agg = X.groupby(["p_bat_kw", "k", "delay_s", "v0_bin"]).agg(
        n=("seg", "size"), n_trips=("trip", "nunique"), dur_med=("dur_s", "median"), da_max_med=("da_max", "median"),
        da_max_p90=("da_max", lambda x: x.quantile(.9)), ds_3s_med=("ds_3s_m", "median"), ds_5s_med=("ds_5s_m", "median"),
        ds_end_med=("ds_end_m", "median"), ds_end_p90=("ds_end_m", lambda x: x.quantile(.9)), dv_end_med=("dv_end_kmh", "median")).reset_index()
    agg.round(3).to_csv(out / "counterfactual_summary.csv", index=False)

    # --- 図 (例): 中央値の場面・2 つの k・遅れ 0
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
    figd = out / "figures"
    figd.mkdir()
    rng = np.random.default_rng(cfg["seed"])
    wb = warm.assign(vb=pd.cut(warm.v0_kmh, [30, 50, 70, 90]))
    picks = [int(rng.choice(g.index)) for _, g in wb[wb.dur >= 5].groupby("vb", observed=True)][: cfg["n_example_figures"]]
    pm = cfg["scenes"][1]["p_bat_kw"]
    for j, seg in enumerate(picks):
        ev = D[D.seg == seg].sort_values("t_s")
        tt = ev.tsl.values
        fig, axs = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
        axs[0].plot(tt, ev.v_kmh, label="実際 (暖かい走行)")
        axs[1].plot(tt, np.abs(np.minimum(ev.torque_nm, 0)), label="実際の回生トルク")
        for kn, ls in (("model_k_drive", "--"), ("observed_0.35", ":")):
            S = keep[(seg, pm, kn, 0.0)]
            axs[0].plot(tt, S.v_cf_mps * 3.6, ls, label=f"反実仮想 (上限 {pm} kW、k={kn})")
            axs[2].plot(tt, S.da, ls, label=f"減速の不足 Δa (k={kn})")
            axs[3].plot(tt, S.ds, ls, label=f"余分に進んだ距離 (k={kn})")
        axs[1].plot(tt, keep[(seg, pm, "model_k_drive", 0.0)].Tcf, "--", label=f"上限 {pm} kW のときのトルク")
        axs[0].set_ylabel("車速 [km/h]"); axs[1].set_ylabel("[Nm]"); axs[2].set_ylabel("[m/s²]"); axs[3].set_ylabel("[m]")
        axs[3].set_xlabel("アクセルを離してからの時間 [s]")
        for ax in axs:
            ax.legend(fontsize=7)
        w = warm.loc[seg]
        fig.suptitle(f"反実仮想の例 {j + 1}: {w.trip} (電池 {w.Tb:.0f} °C、離した車速 {w.v0_kmh:.0f} km/h)\n"
                     f"運転者がブレーキで補わない仮定の物理の量 (危険度ではない)。r6 で観測された減速の不足は、モデルの予測の約 1/3", fontsize=8)
        fig.tight_layout()
        fig.savefig(figd / f"example_{j + 1}.png", dpi=110)
        plt.close(fig)

    summ = {"config": a_.config, "power_model": {"a_W_per_Nm_mps": round(a, 2), "b_kW": round(b / 1000, 2)}, "k_drive": k_drive,
            "n_warm_events": int(len(warm)), "n_warm_trips": int(warm.trip.nunique()),
            "warm_events_v0_bins": warm.groupby(pd.cut(warm.v0_kmh, [30, 50, 70, 90]), observed=True).size().astype(int).rename(str).to_dict() if len(warm) else {},
            "warm_events_dur_quantiles": warm.dur.quantile([.1, .5, .9]).round(1).tolist(),
            "validation": {c: {"n": int(len(g)), "ratio_med": round(float(g.ratio.median()), 3), "ratio_p10_p90": g.ratio.quantile([.1, .9]).round(3).tolist(),
                               "abs_err_nm_med": round(float((g.T_pred_med - g.T_obs_med).abs().median()), 1)} for c, g in V.groupby("case")},
            "figures": [int(s) for s in picks]}
    summ["warm_events_v0_bins"] = {str(k): v for k, v in summ["warm_events_v0_bins"].items()}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=str))
    print(agg.round(3).to_string())


if __name__ == "__main__":
    main()
