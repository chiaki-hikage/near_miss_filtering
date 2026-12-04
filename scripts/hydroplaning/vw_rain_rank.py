#!/usr/bin/env python3
"""VW の雨の輪速のずれの事象 46 件を、同じ車両の類似の運転操作の窓と比べ、ハイドロプレーニング (部分を含む) の可能性と危険度の点で並べる。

  uv run python scripts/hydroplaning/vw_rain_rank.py --config configs/hydroplaning/vw_rain_rank.yaml \\
      --features out/hydroplaning/20261203_r14_vw_rain_features --out out/hydroplaning/<run>

- 除外はしない (旋回・加減速・ブレーキ・介入は評価の情報)。雨の率が高いことは採用の条件にしない
- ずれの量 dev = max(|前後の比のずれ|, 幾何を引いた 1 輪のずれ) [%]
- 同じ車両のほかのセグメントのワイパー停止の窓のうち、操作 (車速・|ヨー|・縦加速度・ブレーキ・トルクの水準と変化) が最も近い k 窓 (許容幅で割った距離の最近傍) と比べる:
    p_op   = (候補以上の窓の数 + 1) / (窓の数 + 1)           ← この操作で、このずれがどれだけまれか
    det_rate = 1% を超えた窓の割合                              ← この操作で 1% 超えがまれか
    p_det  = (1% を超えた窓のうち候補以上の数 + 1) / (その数 + 1) ← 選択の偏りをそろえた比較 (physics-reviewer #4)
- 可能性と危険度の点は別々に持ち、並べ替えは (形: 遅い変化が先, 可能性, 危険度, p_op) の順。速い揺れ (約 2 Hz 以上が主) は
  ハイドロプレーニングの空転・落ち込み (0.2〜数 s) の形ではないので、点にかかわらず後ろに置く。点の内訳と、観測・解釈・危険性・代替説明の文を残す
原因は確定しない (水の観測はワイパーだけ、映像なし、独立した車体速度なし)。
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
import vw_rain_features as VF  # noqa: E402
plt.rcParams["font.family"] = ["Hiragino Sans", "YuGothic", "DejaVu Sans"]


def dev(df, raw=False):
    return np.fmax(df.fr_absmax, df.wraw_max if raw else df.wgeo_max)


def match(R, c, mc):
    """同じ車両のほかのセグメントの、ブレーキの有無が同じ窓のうち、操作が最も近い k 窓 (最近傍)。
    距離は、各次元の差を許容幅 (設定の match) で割った値の最大 (≤ 1 なら全次元で許容幅の中)。
    厳しい一致では窓がほぼ残らない (1 台の 50 km/h 以上の窓は約 2,300) ため、2026-12-03 に最近傍に変えた"""
    R = R[(R.segment != c.segment) & (R.brake == c.brake)].dropna(subset=["v", "yaw_abs", "ax", "T", "dT"])
    D = [(R.v - c.v).abs() / mc["dv_kmh"],
         (R.yaw_abs - c.yaw_abs).abs() / max(mc["yaw"]["abs_dps"], mc["yaw"]["rel"] * c.yaw_abs),
         (R.ax - c.ax).abs() / max(mc["ax"]["abs"], mc["ax"]["rel"] * abs(c.ax)),
         (R["T"] - c["T"]).abs() / max(mc["T"]["abs_nm"], mc["T"]["rel"] * abs(c["T"])),
         (np.log(np.maximum(R.dT, mc["dT_floor_nm"]) / max(c.dT, mc["dT_floor_nm"]))).abs() / np.log(mc["dT_ratio"][1])]
    if c.brake: D.append((R.brake_p - c.brake_p).abs() / max(mc["brake_p"]["abs_bar"], mc["brake_p"]["rel"] * c.brake_p))
    R = R.assign(dist=np.max(np.vstack([d.to_numpy() for d in D]), 0))
    return R.nsmallest(mc["k_nearest"], "dist")


def shape_metrics(seg, t_peak, k, sig, sc, hz, half_rel):
    """ピークの前後 1 s の前後の比 (較正後) の形と、旋回の左右の差の続き方。
    hp / lp: 0.5 s 平均より速い成分 (約 1.5 Hz 以上) と遅い成分の標準偏差 [%] (physics-reviewer #3)
    n_swing: 速い成分が、自分の最大の half_rel 倍を越えて向きを変えた回数 (単発の山は約 2 回、2 周期以上の揺れは 4 回以上。#11:
             0.2〜0.3 s の単発の山も hp/lp ≥ 1 になるので、回数を足して見分ける)
    lr_run_s: 幾何を引いた左右の差 (VL+HL−VR−HR)/4 が、ピークの値の半分以上で続いた時間 [s] (曲線の間ずっと続けば幾何の残り、
              1 s 未満の過渡なら片側の水たまりとも整合。#3)
    lr_lag_s: 同じ側の前輪と後輪のずれの相互相関の遅れ [s] (片側の水たまりなら L/v ≈ 0.1 s 前後、前が先)"""
    d = VF.load(seg, sig, sc, hz)
    if d is None: return dict(osc_hp=np.nan, osc_lp=np.nan, n_swing=np.nan, lr_run_s=np.nan, lr_lag_s=np.nan)
    m = (d["tt"] >= t_peak - 1) & (d["tt"] <= t_peak + 1); hp = d["osc"][m]; lp = (d["fr_raw"] - d["osc"])[m]
    h = hp[np.isfinite(hp)]; thr = half_rel * np.max(np.abs(h)) if len(h) else np.inf
    st = np.sign(np.where(np.abs(h) >= thr, h, 0)); st = st[st != 0]
    geo = np.vstack([s_ * (k[0] * d["rv"] + k[1] * d["ay"]) * 100 for s_ in (1, -1, 1, -1)]); wg = d["wdev"] - geo
    lr = (wg[0] + wg[2] - wg[1] - wg[3]) / 4; kp = int(np.searchsorted(d["tt"], t_peak)); ok = np.isfinite(lr) & (np.abs(lr) >= 0.5 * abs(lr[kp]))
    a = kp
    while a > 0 and ok[a - 1]: a -= 1
    b = kp
    while b < len(ok) - 1 and ok[b + 1]: b += 1
    side = 0 if abs(wg[0, kp]) + abs(wg[2, kp]) >= abs(wg[1, kp]) + abs(wg[3, kp]) else 1   # ずれの大きい側 (0 左・1 右)
    f_, r_ = np.nan_to_num(wg[side][m]), np.nan_to_num(wg[side + 2][m]); lags = range(-hz // 2, hz // 2 + 1)
    cc = [np.corrcoef(np.roll(f_, L), r_)[0, 1] if np.std(f_) > 0 and np.std(r_) > 0 else np.nan for L in lags]
    lag = list(lags)[int(np.nanargmax(cc))] / hz if np.isfinite(cc).any() else np.nan
    return dict(osc_hp=float(np.nanstd(hp)), osc_lp=float(np.nanstd(lp)), n_swing=int((np.diff(st) != 0).sum()) if len(st) else 0,
                lr_run_s=float((b - a + 1) / hz) if ok[kp] else 0.0, lr_lag_s=lag)


def texts(e, pc):
    fwd = e.quattro == 0
    obs = (("" if pd.isna(e.get("note_obs")) else e.note_obs + "。") + f"前後の輪速の比 {e.fr_ext:+.2f}% (前輪が相対的に{'速い' if e.fr_ext > 0 else '遅い'})、旋回の幾何を引いた 1 輪のずれ 最大 {e.wgeo_max:.2f}%、"
           f"{e.duration_s:.2f} s 続いた。{e.v:.0f} km/h、ax {e.ax_peak:+.2f} m/s²、ay {e.ay_peak:+.2f} m/s²、トルク {e['T']:.0f} Nm (1 s の変化 {e.dT:.0f} Nm)"
           + (f"、ブレーキ {e.brake_p:.0f} bar" if e.brake else "、ブレーキなし")
           + "".join(f"、{n}" for n, f_ in (("ASR 作動", e.asr), ("ESC 作動", e.esp), ("ABS 作動", e.get("abs"))) if f_))
    cmp_ = (f"同じ車両の操作が最も近い {int(e.n_ref)} 窓 (ワイパー停止、操作の差は許容幅の中央 {e.ref_dist_med:.1f} 倍) のうち、候補以上のずれは {int(e.n_ge)} 窓 (p = {e.p_op:.3f})。"
            f"1% を超えた窓は {int(e.n_det)} ({e.det_rate * 100:.1f}%)" + (f"、その中での順位の p = {e.p_det:.2f}" if e.n_det > 0 else "")
            if e.n_ref > 0 else "類似の操作の窓が無く、比べられない")
    if e.n_ref > 0 and e.p_op <= 0.011:
        cmp_ += "。ただし 1% 超えで選んだ事象は近い窓より大きく出やすい (46 件中 26 件が同じ)" + ("、操作も一致していない" if e.ref_dist_med > pc["max_dist_med"] else "")
    if e.n_ref > 0 and e.det_rate >= 0.1:
        cmp_ += "。すべりの大きさは同じ車両の似た操作と区別できない"
    if e.brake:
        phys = "制動中の輪速の落ち込み。普段の同じ圧力の制動より大きければ、制動のすべりの増加 (接地力の低下・減速の不足) と整合"
    elif fwd and e.fr_ext > 0 and pc["steady"]:
        phys = "定常に近い状態 (トルク一定・加減速小) で前輪が相対的に速くなった。駆動輪 (前) の空転 (spin-up) か、自由転動の後輪の回転の落ち込み (spin-down) の形で、部分的なハイドロプレーニングで起きうる (どちらの軸かは分けられない)"
    elif fwd and e.fr_ext > 0:
        phys = "駆動輪 (前) が相対的に速い。加速・トルクの変化の中の空転で、普段より大きければ駆動の接地力の低下と整合"
    elif fwd:
        phys = "前輪 (駆動輪) が相対的に遅い。エンジンブレーキ・トルクの低下による負のすべり、または後輪の回転の上がり (通常は起きにくい)"
    else:
        phys = "4 輪駆動 (印 1) か不明: 前後の比の向きから軸を決められない。1 輪・前後のずれが普段の同じ操作より大きいかだけ"
    if e.yaw_abs >= 3 and not e.brake:
        phys += "。旋回中で、幾何を引いた後のずれは横の摩擦を使う所での接地力の低下とも整合"
    dang = [f"{e.v:.0f} km/h"]
    if e.ay_abs_max >= 2: dang.append(f"横加速度 {e.ay_abs_max:.1f} m/s² の旋回中")
    if e.brake: dang.append(f"制動中 ({e.brake_p:.0f} bar)")
    if e.esp or e.get("abs"): dang.append("ESC・ABS が作動")
    if e.duration_s >= 1: dang.append(f"1% 超えが {e.duration_s:.1f} s")
    alt = ["水の観測はワイパーだけ (霧雨でも動く、水膜の深さは不明)、映像なし", "独立した車体速度が無く、前後同時のすべりは見えない"]
    if pd.notna(e.get("note_alt")): alt.append(e.note_alt)
    if e.dT >= 30: alt.append(f"駆動トルクの過渡 ({e.dT:.0f} Nm/1 s) による駆動系の応答")
    if e.vib: alt.append(f"約 1.5 Hz より速い揺れが遅い変化の {e.osc_ratio:.1f} 倍で {int(e.n_swing)} 回切り返す (駆動系の振動・段差・荒れた路面)")
    if (not e.vib) and e.osc_ratio >= 1 and e.duration_s <= 0.5: alt.append("0.2〜0.5 s の単発の山: 段差・くぼみの通過や輪速の一時の乱れでも同じ形")
    if e.yaw_abs >= 3: alt.append("旋回の幾何・荷重の移動の補正の残り")
    if e.asr or e.esp or e.get("abs"): alt.append("介入は段差・白線・マンホールでも起きる")
    if e.temp <= 3: alt.append(f"外気温 {e.temp:.1f} ℃: 雪・凍結を除けない")
    if e.ref_dist_med > pc["max_dist_med"]: alt.append(f"同じ操作の窓が少なく、近い窓でも操作の差が許容幅の {e.ref_dist_med:.1f} 倍")
    if e.k1_geo == 0: alt.append("この車両は旋回の幾何を当てはめられず、補正していない")
    elif e.yaw_abs >= 3 and not (pc["k1_plausible_m"][0] <= abs(e.k1_geo) <= pc["k1_plausible_m"][1]):
        alt.append(f"幾何の当てはめ |k1| = {abs(e.k1_geo):.2f} m がトレッドの桁から外れ、補正が信用できない (#4)")
    return obs, cmp_, phys, "、".join(dang), " / ".join(alt)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--features", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out)
    if out.exists(): raise SystemExit(f"{out} が既にある")
    (out / "plots").mkdir(parents=True)
    cfg = yaml.safe_load(open(a.config)); mc, pc, dc = cfg["match"], cfg["possibility"], cfg["danger"]
    sc = yaml.safe_load(open("configs/hydroplaning/vw_screen.yaml")); sig = yaml.safe_load(open(sc["signals_config"]))["signals"]; hz = sc["grid_hz"]
    F = pd.read_csv(Path(a.features) / "rain_event_features.csv"); Wn = pd.read_csv(Path(a.features) / "windows.csv.gz")
    Wn["dev"] = dev(Wn); Wn["det"] = dev(Wn, raw=True) >= mc["detect_thr_pct"]
    rows = []
    for _, e in F.iterrows():
        e = e.copy(); e["dev"] = max(e.fr_absmax, e.wgeo_max)
        R = Wn[Wn.dongle == e.dongle]; ref = match(R[R.wiper == mc["ref_wiper"]], e, mc); ref_rain = match(R[R.wiper != mc["ref_wiper"]], e, mc)
        det = ref[ref.det]
        e["n_ref"], e["n_ref_rain"] = len(ref), len(ref_rain)
        e["ref_dist_med"] = float(ref.dist.median()) if len(ref) else np.nan; e["ref_dist_max"] = float(ref.dist.max()) if len(ref) else np.nan
        e["p_op_rain"] = (int((ref_rain.dev >= e.dev).sum()) + 1) / (len(ref_rain) + 1) if len(ref_rain) else np.nan
        good = len(ref) >= mc["min_ref_p"] and e.ref_dist_med <= mc["max_dist_med"]
        e["n_ge"] = int((ref.dev >= e.dev).sum()); e["p_op"] = (e.n_ge + 1) / (len(ref) + 1)
        e["n_det"] = len(det); e["det_rate"] = len(det) / len(ref) if len(ref) else np.nan
        e["p_det"] = (int((det.dev >= e.dev).sum()) + 1) / (len(det) + 1)
        e["p_lat"] = (int((ref.ayres_max >= e.ayres_max).sum()) + 1) / (len(ref) + 1)
        for k_, v_ in shape_metrics(e.segment, e.t_peak, (e.k1_geo, e.k2_geo), sig, sc, hz, pc["osc_swing_rel"]).items(): e[k_] = v_
        e["osc_ratio"] = e.osc_hp / max(e.osc_lp, 1e-6)
        vib = e.osc_hp >= pc["osc_hp_min_pct"] and e.osc_ratio >= pc["osc_ratio"] and e.n_swing >= pc["osc_min_swings"]
        e["vib"] = bool(vib)
        e["n_ref_segments"] = int(ref.segment.nunique())
        nt = [n for n in cfg.get("notes", []) if n["segment"] == e.segment and abs(n["t"] - e.t_peak) <= 2]
        e["note_obs"] = nt[0].get("observed") if nt else np.nan; e["note_alt"] = nt[0].get("alternative") if nt else np.nan
        e["ref_dev_p50"] = float(ref.dev.median()) if len(ref) else np.nan; e["ref_dev_max"] = float(ref.dev.max()) if len(ref) else np.nan
        steady = (not e.brake) and abs(e.ax_peak) <= pc["steady"]["ax"] and abs(e.ay_peak) <= pc["steady"]["ay"] and e.T_std <= pc["steady"]["T_std_nm"]
        nob = not e.brake
        wv = np.array([e[f"wgeo_{w}"] for w in ("VL", "VR", "HL", "HR")]); lr_a = (wv[0] + wv[2] - wv[1] - wv[3]) / 4
        e["lr_antisym"] = float(lr_a); e["resid_after_lr"] = float(np.max(np.abs(wv - lr_a * np.array([1, -1, 1, -1]))))
        tl = pc["turn_lr"]
        turn_geo = (e.yaw_abs >= tl["yaw_dps"] and e.resid_after_lr < tl["resid_pct"] and e.fr_absmax < tl["fr_pct"]
                    and e.lr_run_s >= tl["min_run_s"])   # 曲線の間続く左右の差だけ (片側の水たまりの過渡は減点しない。#3)
        outside = (good and e.p_op <= pc["rare_operation_p"]) or (len(det) >= mc["min_ref_det"] and e.p_det <= pc["extreme_among_detected_p"])
        P = {"類似の操作でまれ (1% 超えもまれ)": int(good and e.p_op <= pc["rare_operation_p"] and e.det_rate <= pc["rare_detect_rate"]),   # 同じ比較なので 1 点 (B #5)
             "1% 超えの中でも大きい": int(len(det) >= mc["min_ref_det"] and e.p_det <= pc["extreme_among_detected_p"]),
             "定常に近い状態で前後の比が変化": int(steady and e.fr_absmax >= mc["detect_thr_pct"]),
             "ブレーキなしで介入 (低 μ と整合)": int(nob and bool(e.asr or e.esp or e.get("abs"))),
             "高速": int(e.v >= pc["high_speed_kmh"]),
             "横の応答の残差もまれ": int(good and e.p_lat <= pc["lateral_p"]),
             "速い揺れ (振動の代替)": -int(vib),
             "幾何で説明できる": pc["geometry_explained"] * int(e.wgeo_max < 1 and e.fr_absmax < 1),
             "旋回中の左右の差が曲線の間続く (幾何の残りと区別できない)": -int(turn_geo)}
        D = {"車速": max([pt for th, pt in dc["speed_kmh"].items() if e.v >= th] + [0]),
             "横の要求": int(e.ay_abs_max >= dc["lateral_ay"]), "制動中": int(e.brake_p >= dc["braking_bar"]),
             "ESC・ABS": int(any(bool(e[k]) for k in dc["intervention"])),
             "継続 (普段の外の事象だけ)": int(e.duration_s >= dc["duration_s"] and outside)}   # #2
        e["steady"] = steady; pc_ = dict(pc, steady=steady, max_dist_med=mc["max_dist_med"])
        e["pattern"] = ("速い揺れ (段差・駆動系の振動の形)" if vib else
                        "単発の短い山 (空転とも段差とも整合)" if e.osc_ratio >= pc["osc_ratio"] else "遅い変化 (空転・落ち込みの形)")
        e["possibility"] = sum(P.values()); e["danger"] = sum(D.values()); e["possibility_wo_speed"] = e.possibility - P["高速"]   # #14
        e["possibility_detail"] = " / ".join(f"{k} {v:+d}" for k, v in P.items() if v); e["danger_detail"] = " / ".join(f"{k} {v:+d}" for k, v in D.items() if v)
        e["observed"], e["comparison"], e["interpretation"], e["danger_text"], e["alternatives"] = texts(e, pc_)
        rows.append(e)
    K = pd.DataFrame(rows).sort_values(["vib", "possibility", "danger", "p_op"], ascending=[True, False, False, True]).reset_index(drop=True)
    K.insert(0, "rank", np.arange(1, len(K) + 1))
    cols = ["rank", "pattern", "possibility", "danger", "platform", "segment", "t_peak", "v", "dev", "fr_ext", "wgeo_max", "duration_s", "ax_peak", "ay_peak", "brake", "brake_p",
            "T", "dT", "asr", "esp", "abs", "temp", "quattro", "n_ref", "n_ge", "p_op", "n_det", "det_rate", "p_det", "p_lat", "osc_ratio", "n_swing", "resid_after_lr", "lr_run_s", "lr_lag_s", "ref_dist_med", "n_ref_segments", "possibility_wo_speed", "n_ref_rain", "p_op_rain",
            "possibility_detail", "danger_detail", "observed", "comparison", "interpretation", "danger_text", "alternatives"]
    K[cols].to_csv(out / "rain_events_ranked.csv", index=False)
    K.to_csv(out / "rain_events_ranked_full.csv", index=False)
    summ = dict(events=len(K), pattern_counts=K.pattern.value_counts().to_dict(), possibility_counts=K.possibility.value_counts().sort_index().to_dict(), danger_counts=K.danger.value_counts().sort_index().to_dict(),
                n_ref_ge100=int((K.n_ref >= 100).sum()), p_op_le_0_01=int(((K.n_ref >= 100) & (K.p_op <= 0.01)).sum()),
                expected_p_op_le_0_01_if_null=round(0.01 * int((K.n_ref >= 100).sum()), 2),
                top=K.head(cfg["plot_top"])[["rank", "platform", "segment", "t_peak", "v", "possibility", "danger"]].to_dict("records"))
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=str))
    print(K[["rank", "vib", "possibility", "danger", "platform", "v", "dev", "fr_ext", "brake", "yaw_abs", "n_ref", "p_op", "ref_dist_med", "det_rate", "p_det", "osc_ratio", "n_swing", "lr_run_s", "possibility_detail"]].round(3).to_string())
    # 散布図: 46 件の可能性 × 危険度
    fig, ax = plt.subplots(figsize=(7, 5))
    jit = np.random.default_rng(0).uniform(-0.15, 0.15, (2, len(K)))
    ax.scatter(K.danger + jit[0], K.possibility + jit[1], c=K.v, cmap="Blues", edgecolor="#1F2A44", s=40)
    for _, r in K.head(cfg["plot_top"]).iterrows():
        ax.annotate(str(r["rank"]), (r.danger, r.possibility), fontsize=8, color="#C0392B")
    ax.set_xlabel("危険度の点"); ax.set_ylabel("ハイドロプレーニング (部分を含む) の可能性の点"); ax.set_title("VW 雨の輪速のずれ 46 件 (色: 車速)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "plots" / "possibility_vs_danger.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
