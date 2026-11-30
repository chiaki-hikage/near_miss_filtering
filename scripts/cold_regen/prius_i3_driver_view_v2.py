"""運転者目線の合成の映像 (CG) 第 2 版: 暖かいときと、低温で「衝突ぎりぎり」になる条件の 2 画面 + 回生の時系列 (cold_regen)。

    uv run python scripts/cold_regen/prius_i3_driver_view_v2.py --out out/cold_regen/<run>

r15 (prius_i3_driver_view.py) と同じ場面・仮定。違い:
- 低温の画面の「気づくまでの時間」を、低温の最小の車間が target_min_gap_m になるように探す (衝突ぎりぎりの条件を作る)
- 時系列: 車間、回生トルク (暖かい・低温・低温の上限)、モーター側の回生の電力 (と上限)、減速度 (回生の分・摩擦ブレーキの分)
回生トルク・電力は i3 のモデルから計算した値 (暖かい基準の曲線と上限のモデル)。測った値ではない。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from near_miss.config import REPO_ROOT, load_yaml

import prius_screen as PS
import prius_signal_check as PSC
import prius_i3_virtual_scene as V
import prius_i3_driver_view as DV

DEFAULT_CONFIG = REPO_ROOT / "configs" / "cold_regen" / "prius_i3_driver_view_v2.yaml"


def regen_series(R: dict, S: dict, m: V.I3Model, cold: dict | None, ir: int) -> dict:
    """回生トルク [Nm]・モーター側の電力 [kW]・回生による減速 [m/s²]・摩擦ブレーキの減速 [m/s²] (モデルの値)。"""
    v = R["v"]
    active = np.isin(R["mode"], ["coast", "brake"])
    inner = active & np.r_[False, active[:-1]] & np.r_[active[1:], False]   # 前後の点も走行中 (差分の端の跳びを描かない)
    Tw = np.interp(v, m.v, m.T)                                              # 暖かいときの回生トルク (基準の曲線)
    if cold is None:
        T, Tlim = Tw, np.full(len(v), np.nan)
    else:
        Tlim = np.maximum(0.0, (cold["p_bat_w"] + cold["aux_w"] - m.b) / (m.a * np.maximum(v, 0.5)))
        T = np.minimum(Tw, Tlim)
    P = (m.a * T * v + m.b) / 1000                                           # モーター側の電力 = a·|T|·v + b
    a_coast = -(np.array([m.accel(x, cold) for x in v]) - S["gs"])          # 回生 (と走行抵抗) による減速 (勾配の分を含む)
    dvdt = np.gradient(v, S["dt"])
    fric = np.where((R["mode"] == "brake") & inner, np.clip(-dvdt - a_coast, 0, None), 0.0)
    mask = lambda x: np.where(active, x, np.nan)
    return {"T": mask(T), "Tw_same_v": mask(Tw), "Tlim": mask(Tlim), "P_kw": mask(P), "a_regen": mask(a_coast), "a_fric": mask(fric),
            "a_total": np.where(inner, -dvdt, np.nan)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--out", required=True)
    a_ = ap.parse_args()
    out = Path(a_.out)
    if out.exists():
        raise SystemExit(f"{out} が既にある (上書きしない)")
    out.mkdir(parents=True)
    cfg2 = load_yaml(a_.config)
    cfg = load_yaml(REPO_ROOT / cfg2["base_config"])
    vcfg = load_yaml(REPO_ROOT / cfg["scene_config"])
    scfg, sig = PS.load_cfg(str(REPO_ROOT / vcfg["screen_config"]))
    m = V.I3Model(REPO_ROOT / vcfg["r6_dir"], vcfg["power_model_fit_speed_kmh"])
    signs = pd.read_csv(PSC.SIGN_CSV).set_index("dongle_id")
    names = {n.rsplit("/", 1)[0]: n for n in json.load(open(PSC.DB))["TOYOTA_PRIUS"]}
    E = pd.read_csv(REPO_ROOT / vcfg["pilot_run"] / "e1_events.csv.gz")
    S = V.load_scene(E[E.event == cfg["event"]].iloc[0], vcfg, scfg, sig, names, signs)
    ir, _ = V.choose_release(S, m, vcfg)
    W = V.simulate(S, m, ir, None, None)
    g_plan = float(np.min(W["gap"][ir:]))
    cold = {"p_bat_w": cfg["cold"]["p_bat_kw"] * 1000, "aux_w": vcfg["cold"]["aux_kw"] * 1000, "k": vcfg["cold"]["k_factor"][cfg["cold"]["k"]] * m.k}
    nm = cfg2["near_miss"]
    search = []
    for tr in np.arange(nm["reaction_search_s"][0], nm["reaction_search_s"][1] + 1e-9, nm["step_s"]):
        C = V.simulate(S, m, ir, cold, float(tr), cfg["brake_max_decel_mps2"], g_plan, cfg["brake_fallback_gap_m"])
        search.append({"reaction_s": round(float(tr), 3), "min_gap_m": float(np.min(C["gap"][ir:])), "gap0": bool((C["mode"] == "gap0").any()),
                       "need_peak": float(np.nanmax(C["areq"])) if np.isfinite(C["areq"]).any() else 0.0})
    SR = pd.DataFrame(search)
    SR.to_csv(out / "reaction_search.csv", index=False)
    ok = SR[~SR.gap0]
    pick = ok.iloc[(ok.min_gap_m - nm["target_min_gap_m"]).abs().argsort().iloc[0]]
    tr = float(pick.reaction_s)
    C = V.simulate(S, m, ir, cold, tr, cfg["brake_max_decel_mps2"], g_plan, cfg["brake_fallback_gap_m"])

    cases = []
    for name, R, cd, is_cold in (("暖かいとき (いつもの回生)", W, None, False), (f"低温・{tr:.2f} s で気づいてブレーキ (衝突ぎりぎり)", C, cold, True)):
        dvdt = np.gradient(R["v"], S["dt"])
        o = {"name": name, "cold": is_cold, "R": R, "decel": -dvdt, "min_gap": float(np.min(R["gap"][ir:])),
             "need_peak": float(np.nanmax(R["areq"])) if np.isfinite(R["areq"]).any() else 0.0, "gap0": bool((R["mode"] == "gap0").any()),
             "rs": regen_series(R, S, m, cd, ir)}
        o["brake"] = o["rs"]["a_fric"]
        o["usual_decel"] = -(np.array([m.accel(v, None) for v in R["v"]]) - S["gs"])
        cases.append(o)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation
    plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
    t = S["t"] - S["t"][ir]
    obs = vcfg["cold"]["observed_max_s"]
    cap = cfg["brake_max_decel_mps2"]
    lo = max(0, ir - int(cfg["t_before_s"] / S["dt"]))
    i_min = ir + int(np.argmin(C["gap"][ir:]))
    end = min(len(t), i_min + int(cfg2["t_after_min_gap_s"] / S["dt"]))
    idx = np.arange(lo, end)
    tt = t[idx]
    fig = plt.figure(figsize=(14, 12.5))
    gs = fig.add_gridspec(5, 2, height_ratios=[3.3, 1, 1, 1, 1], hspace=0.38, wspace=0.04, top=0.9, bottom=0.05, left=0.07, right=0.98)
    axs = [fig.add_subplot(gs[0, j]) for j in range(2)]
    ts = [fig.add_subplot(gs[k, :]) for k in range(1, 5)]
    for a in ts[1:]:
        a.sharex(ts[0])
    fig.text(0.5, 0.988, f"いつもの感覚でアクセルを離したら — 暖かいときと、低温で回生が弱いとき (電池の側の上限 {cfg['cold']['p_bat_kw']:g} kW、TUM i3 の電池 0〜2 °C の走行 相当)",
             ha="center", va="top", fontsize=12, weight="bold")
    fig.text(0.5, 0.962, DV.BANNER, ha="center", va="top", fontsize=8, color="#a33")
    fig.text(0.5, 0.944, f"どちらも同じ時刻・同じ車間 ({S['xl'][ir] - S['xp'][ir]:.0f} m、{S['vp'][ir] * 3.6:.0f} km/h) でアクセルを離す。暖かいときは回生だけで足り、ブレーキは踏まない。"
             f"低温の運転者が不足に気づくまでの時間 ({tr:.2f} s) は、最小の車間が約 {nm['target_min_gap_m']} m になるように選んだ仮定",
             ha="center", va="top", fontsize=8)
    col = {False: "#1f5fbf", True: "#c0392b"}
    Wc, Cc = cases
    gC = np.where(C["mode"] == "gap0", np.nan, C["gap"])
    ts[0].plot(tt, W["gap"][idx], color=col[False], label=f"暖かいとき (最小 {Wc['min_gap']:.1f} m)")
    ts[0].plot(tt, gC[idx], color=col[True], label=f"低温 (最小 {Cc['min_gap']:.1f} m)")
    ts[0].set_ylabel("車間 [m]"); ts[0].axhline(0, color="k", lw=0.5)
    ts[1].plot(tt, Wc["rs"]["T"][idx], color=col[False], label="回生トルク (暖かいとき)")
    ts[1].plot(tt, Cc["rs"]["T"][idx], color=col[True], label="回生トルク (低温)")
    ts[1].plot(tt, Cc["rs"]["Tlim"][idx].clip(max=100), ":", color=col[True], label="低温の上限 (電力の上限 ÷ 車速)")
    ts[1].set_ylabel("回生トルク [Nm]\n(モデルの値)"); ts[1].set_ylim(0, 100)
    ts[2].plot(tt, Wc["rs"]["P_kw"][idx], color=col[False], label="回生の電力 (暖かいとき)")
    ts[2].plot(tt, Cc["rs"]["P_kw"][idx], color=col[True], label="回生の電力 (低温)")
    ts[2].axhline((cold["p_bat_w"] + cold["aux_w"]) / 1000, color=col[True], ls=":", lw=1, label="低温の上限 (電池 11 kW + 補機 1.4 kW)")
    ts[2].set_ylabel("回生の電力 [kW]\n(モーター側、モデル)")
    ts[3].plot(tt, Wc["rs"]["a_total"][idx], color=col[False], label="減速度 (暖かいとき、回生だけ)")
    ts[3].plot(tt, Cc["rs"]["a_regen"][idx], color=col[True], ls="--", label="低温: 回生による減速")
    ts[3].fill_between(tt, Cc["rs"]["a_regen"][idx], Cc["rs"]["a_regen"][idx] + Cc["rs"]["a_fric"][idx], where=np.isfinite(Cc["rs"]["a_fric"][idx]) & (Cc["rs"]["a_fric"][idx] > 0),
                       color="#f5a623", alpha=0.6, label="低温: 摩擦ブレーキの分")
    ts[3].set_ylabel("減速度 [m/s²]"); ts[3].set_xlabel("アクセルを離してからの時間 [s]")
    ib = np.where(C["mode"] == "brake")[0]
    for a in ts:
        a.axvspan(obs, tt[-1], color="#ddd", alpha=0.6, lw=0)
        a.axvline(0, color="k", lw=0.5)
        if ib.size:
            a.axvline(t[ib[0]], color=col[True], lw=0.8, ls="-.")
        a.legend(fontsize=7, loc="upper right")
    ts[0].text(obs + 0.05, ts[0].get_ylim()[1] * 0.95, "i3 のモデルの観測の範囲の外 (外挿)", fontsize=7, va="top")
    if ib.size:
        ts[0].text(t[ib[0]] + 0.05, ts[0].get_ylim()[1] * 0.6, "低温の運転者がブレーキ", fontsize=7, color=col[True])
    cur = [a.axvline(tt[0], color="k", lw=1) for a in ts]
    clock = fig.text(0.5, 0.925, "", ha="center", fontsize=10)

    def upd(k):
        i = idx[k]
        for ax, o in zip(axs, cases):
            DV.draw_panel(ax, S, i, o, cfg, o["R"]["x"][i], cap)
        for c in cur:
            c.set_xdata([t[i], t[i]])
        clock.set_text(f"t = {t[i]:+.1f} s" + ("   [外挿: i3 のモデルの観測の範囲 (5 s) の外]" if t[i] > obs else ""))
        return []

    ani = animation.FuncAnimation(fig, upd, frames=len(idx), interval=1000 / cfg["fps"])
    ani.save(out / "driver_view_v2.mp4", writer=animation.FFMpegWriter(fps=cfg["fps"], bitrate=3500))
    shots = sorted({0.5, round(tr, 1), float(t[i_min])})
    for s in shots:
        upd(int(np.argmin(np.abs(tt - s))))
        fig.savefig(out / f"driver_view_v2_t{s:+.1f}s.png", dpi=85)
    plt.close(fig)
    jb = ib[0] if ib.size else None
    summ = {"config": a_.config, "event": cfg["event"], "reaction_s_picked": tr, "target_min_gap_m": nm["target_min_gap_m"],
            "release": {"v_kmh": float(S["vp"][ir] * 3.6), "v_lead_kmh": float(S["vl"][ir] * 3.6), "gap_m": float(S["xl"][ir] - S["xp"][ir])},
            "warm": {"min_gap_m": round(Wc["min_gap"], 2), "brake": False, "t_min_gap_s": float(t[ir + int(np.argmin(W["gap"][ir:]))])},
            "cold": {"min_gap_m": round(Cc["min_gap"], 2), "need_peak_mps2": round(Cc["need_peak"], 2), "t_min_gap_s": float(t[i_min]),
                     "brake_start_s": float(t[jb]) if jb is not None else None, "gap_at_brake_m": float(C["gap"][jb]) if jb is not None else None,
                     "v_at_brake_kmh": float(C["v"][jb] * 3.6) if jb is not None else None,
                     "warm_gap_same_time_m": float(W["gap"][jb]) if jb is not None else None, "warm_v_same_time_kmh": float(W["v"][jb] * 3.6) if jb is not None else None},
            "regen_at_t1s": {"warm_T_nm": float(Wc["rs"]["T"][ir + 10]), "cold_T_nm": float(Cc["rs"]["T"][ir + 10]),
                             "warm_P_kw": float(Wc["rs"]["P_kw"][ir + 10]), "cold_P_kw": float(Cc["rs"]["P_kw"][ir + 10]),
                             "warm_decel": float(Wc["rs"]["a_regen"][ir + 10]), "cold_decel": float(Cc["rs"]["a_regen"][ir + 10])},
            "duration_s": float(len(idx) / cfg["fps"]), "stills": [f"driver_view_v2_t{s:+.1f}s.png" for s in shots]}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
