"""仮想の場面: Prius のレーダーで記録した先行車の動きの中を、TUM の i3 型の仮想の自車 (暖かい・低温) が走ったら (cold_regen)。

    uv run python scripts/cold_regen/prius_i3_virtual_scene.py --out out/cold_regen/<run>

設定: configs/cold_regen/prius_i3_virtual_scene.yaml (仮定の値と根拠)。
- 先行車: x_lead = x_prius + 距離、v_lead = v_prius + 相対速度 (Prius の記録)。先行車は後ろの車に反応しないと仮定する
- 仮想の自車: 離すまでは Prius と同じ位置・速度。離した後は i3 の惰行 dv/dt = ax_ref_i3(v) + k·ΔT(v) − g·sinθ
  (ΔT は低温の上限による回生トルクの不足。暖かい i3 型では 0。g·sinθ = Prius の ACCEL_X − dv/dt)
- 離す時刻 t0': 暖かい i3 型が回生だけで先行車の速度に合うとき、最小の車間が Prius のその事象の最小の車間に合うように選ぶ
- 低温の i3 型: 同じ t0' に離し、反応の時間 t_r は補わない。その後は一定の減速 a_b でブレーキ。どちらも先行車の速度まで下がったら追従する
危険度の評価でも、Prius の実際のリスクの主張でもない。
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

DEFAULT_CONFIG = REPO_ROOT / "configs" / "cold_regen" / "prius_i3_virtual_scene.yaml"
DISCLAIMER = ("仮想の場面: 先行車の動きは Prius の記録。自車は TUM の BMW i3 1 台のモデルによる仮想の車で、Prius ではない。"
              "運転者の反応は仮定。危険度・Prius のリスクの評価ではない")


class I3Model:
    def __init__(self, r6: Path, fit_kmh: list[float]):
        ref = pd.read_csv(r6 / "ref_curve_AB.csv")
        self.v = (ref.vb.values + 2.5) / 3.6
        self.ax = ref.ax_ref.values
        self.T = np.abs(ref.T_ref.values)
        w = ref[(ref.vb >= fit_kmh[0]) & (ref.vb <= fit_kmh[1] - 5)]
        self.a, self.b = np.polyfit(w.T_ref.abs() * (w.vb + 2.5) / 3.6, w.Paux_ref, 1)
        self.k = float(json.loads((r6 / "summary.json").read_text())["k_fit"]["drive"]["k"])

    def accel(self, v: float, cold: dict | None) -> float:
        a = float(np.interp(v, self.v, self.ax))          # 比力 (負 = 減速)。10 km/h 未満は 10 km/h の値
        if cold is None:
            return a
        Tw = float(np.interp(v, self.v, self.T))
        Tl = max(0.0, (cold["p_bat_w"] + cold["aux_w"] - self.b) / (self.a * max(v, 0.5)))
        return a + cold["k"] * max(0.0, Tw - Tl)


def load_scene(ev: pd.Series, cfg: dict, scfg: dict, sig: dict, names: dict, signs: pd.DataFrame) -> dict | None:
    f = cfg["scene_filter"]
    df, tr = PS.frame(PSC.seg_path(names[ev.segment]), scfg, sig, float(signs.loc[ev.dongle, "accel_x_sign"]))
    hz = scfg["grid_hz"]
    lead = PSC.lead_series(df, tr, {"check": {"lead_max_lat_m": scfg["candidate"]["lead_max_lat_m"]}})
    i0, i1 = int(ev.i0), int(ev.i1)
    lo, hi = i0 - int(f["pre_s"] * hz), min(len(df), i1 + int(f["post_s"] * hz))
    if lo < 0:
        return None
    # 先行車の距離の欠けが max_interp_samples を超えて続くところで、窓の両端を切る (t0 の前は探索の始め、t1 の後は終わり)
    miss = lead.lead_long.isna().values
    def long_miss(j):
        return miss[j:j + f["max_interp_samples"] + 1].all()
    for j in range(i1, hi):
        if long_miss(j):
            hi = j; break
    for j in range(i0, lo - 1, -1):
        if long_miss(max(lo, j - f["max_interp_samples"])):
            lo = j + 1; break
    if hi < i1 + int(f["min_post_s"] * hz) or lo > i0:
        return {"reason": "lead_gap_missing"}
    w = df.iloc[lo:hi].reset_index(drop=True)
    gap = lead.lead_long.iloc[lo:hi].reset_index(drop=True)
    rel = lead.lead_rel.iloc[lo:hi].reset_index(drop=True)
    nan_run = gap.isna().astype(int).groupby(gap.notna().cumsum()).sum().max()
    reason = None
    if nan_run > f["max_interp_samples"]:
        reason = "lead_gap_missing"
    elif (w.YAW_RATE.abs() > f["max_abs_yaw_dps"]).any():
        reason = "curve"
    elif (w.CRUISE_ACTIVE.fillna(0) != 0).any():
        reason = "acc_active"
    n_interp = int(gap.isna().sum())
    gap, rel = gap.interpolate(limit_area="inside"), rel.interpolate(limit_area="inside")
    if reason is None and (gap.isna().any() or rel.isna().any() or w.v.isna().any() or w.ax.isna().any()):
        reason = "edge_missing"
    if reason is None and (gap.diff().abs() > f["max_gap_jump_m"]).any():
        reason = "lead_track_jump"
    if reason:
        return {"reason": reason}
    dt = 1.0 / hz
    vp = w.v.values
    xp = np.r_[0.0, np.cumsum(vp[:-1] * dt)]
    ns = max(1, int(f["grade_smooth_s"] * hz))
    gs = pd.Series(w.ax.values - w.dvdt.values).rolling(ns, center=True, min_periods=1).mean().values
    vl = vp + rel.values
    al = np.gradient(pd.Series(vl).rolling(5, center=True, min_periods=1).mean().values, dt)
    return {"reason": None, "t": np.arange(len(w)) * dt, "xp": xp, "vp": vp, "xl": xp + gap.values, "vl": vl, "al": al, "gs": gs,
            "i0": i0 - lo, "i1": i1 - lo, "n_interp": n_interp, "segment": ev.segment, "event": ev.event, "dongle": ev.dongle, "dt": dt}


def simulate(S: dict, m: I3Model, i_rel: int, cold: dict | None, reaction_s, a_max: float = 0.0, g_target: float = 0.0,
             g_fallback: float | None = None) -> dict:
    """reaction_s が None なら、気づかず補わない (追従に入るまで回生だけ)。気づいた後は、車間 g_target で先行車の速度に合うのに要る減速 (a_max で頭打ち)。"""
    n, dt = len(S["t"]), S["dt"]
    x, v = S["xp"].copy(), S["vp"].copy()
    mode = np.array(["prius"] * n, dtype=object)
    areq = np.full(n, np.nan)
    xi, vi, md = S["xp"][i_rel], S["vp"][i_rel], "coast"
    for i in range(i_rel, n):
        x[i], v[i], mode[i] = xi, vi, md
        if md not in ("follow", "gap0") and S["xl"][i] - xi <= 0:
            md = "gap0"                                      # 仮定のもとで車間 0。この先は計算しない (先行車に重ねて止める)
        if md == "gap0":
            x[i], v[i], mode[i] = S["xl"][i], S["vl"][i], md
            continue
        if md != "follow" and vi <= S["vl"][i]:
            md = "follow"
        if md == "follow":
            vi = S["vl"][i]
            xi += vi * dt
            continue
        a = m.accel(vi, cold) - S["gs"][i]
        if cold is not None and reaction_s is not None and md == "coast" and S["t"][i] - S["t"][i_rel] >= reaction_s:
            md = "brake"
        if md == "brake":
            gap_i, cl = S["xl"][i] - xi, vi - S["vl"][i]
            tgt = g_target
            if g_fallback is not None and gap_i - g_target < 1.0:   # 目標の車間を割ったら、目標を最小の車間に切り替える (要る減速が発散しないように)
                tgt = g_fallback
            need = cl ** 2 / (2 * max(gap_i - tgt, 0.1)) + max(0.0, -S["al"][i])
            areq[i] = need
            a = min(a, -min(need, a_max))
        vi = max(0.0, vi + a * dt)
        xi += vi * dt
    gap = S["xl"] - x
    clos = v - S["vl"]
    ttc = np.where(clos > 0.05, gap / np.where(clos > 0.05, clos, 1), np.nan)
    return {"x": x, "v": v, "mode": mode, "gap": gap, "ttc": ttc, "thw": np.where(v > 1, gap / np.maximum(v, 1e-3), np.nan), "areq": areq}


def choose_release(S: dict, m: I3Model, cfg: dict) -> tuple[int | None, float]:
    g_star = float(np.min((S["xl"] - S["xp"])[S["i0"]:]))
    best, bi = np.inf, None
    for i in range(0, S["i1"] + 1):
        if S["vp"][i] <= S["vl"][i] + 0.5:
            continue
        W = simulate(S, m, i, None, None)
        e = abs(float(np.min(W["gap"][i:])) - g_star)
        if e < best:
            best, bi = e, i
    return (bi if best <= cfg["driver"]["release_match_tol_m"] else None), g_star


def metrics(S: dict, W: dict, C: dict, i_rel: int, reaction_s, gmin: float) -> dict:
    j = min(len(S["t"]) - 1, i_rel + int(round((reaction_s if reaction_s is not None else 1.5) / S["dt"])))
    def areq(R, k):
        cl = R["v"][k] - S["vl"][k]
        return float(cl ** 2 / (2 * max(R["gap"][k] - gmin, 0.1)) + max(0.0, -S["al"][k])) if cl > 0 else 0.0
    sl = slice(i_rel, None)
    return {"dgap_at_reaction_m": float(W["gap"][j] - C["gap"][j]), "dv_at_reaction_kmh": float((C["v"][j] - W["v"][j]) * 3.6),
            "areq_warm_at_reaction": areq(W, j), "areq_cold_at_reaction": areq(C, j),
            "min_gap_warm_m": float(np.min(W["gap"][sl])), "min_gap_cold_m": float(np.min(C["gap"][sl])),
            "min_ttc_warm_s": float(np.nanmin(W["ttc"][sl])) if np.isfinite(W["ttc"][sl]).any() else np.nan,
            "min_ttc_cold_s": float(np.nanmin(C["ttc"][sl])) if np.isfinite(C["ttc"][sl]).any() else np.nan,
            "min_thw_cold_s": float(np.nanmin(C["thw"][sl])), "gap_zero_cold": bool(np.min(C["gap"][sl]) <= 0),
            "brake_need_peak_cold": float(np.nanmax(C["areq"])) if np.isfinite(C["areq"]).any() else 0.0}


def make_video(S: dict, W: dict, C: dict, i_rel: int, label: str, cfg: dict, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation
    from matplotlib.patches import Rectangle
    plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
    vc = cfg["video"]
    t = S["t"] - S["t"][i_rel]
    lo = max(0, i_rel - 20)
    idx = np.arange(lo, len(t))
    obs_end = cfg["cold"]["observed_max_s"]
    fig = plt.figure(figsize=(12, 8.5))
    gsp = fig.add_gridspec(4, 1, height_ratios=[1.6, 1, 1, 1], hspace=0.45)
    ax0 = fig.add_subplot(gsp[0]); ax1 = fig.add_subplot(gsp[1]); ax2 = fig.add_subplot(gsp[2], sharex=ax1); ax3 = fig.add_subplot(gsp[3], sharex=ax1)
    fig.text(0.5, 0.975, title, ha="center", va="top", fontsize=10, weight="bold")
    fig.text(0.5, 0.945, DISCLAIMER, ha="center", va="top", fontsize=7.5, color="#a33")
    L, Wd = vc["car_len_m"], vc["car_w_m"]
    lanes = {"warm": 1.6, "cold": -1.6}
    ax0.set_xlim(-vc["view_back_m"], vc["view_front_m"]); ax0.set_ylim(-3.4, 3.4); ax0.set_yticks([])
    ax0.set_xlabel("先行車からの距離 [m] (縮尺は固定。横の位置は模式で、データではない)")
    for y in (0, 3.2, -3.2):
        ax0.axhline(y, color="#999", lw=0.8, ls="--" if y == 0 else "-")
    ax0.text(-vc["view_back_m"] + 1, 0.35, "暖かい i3 型 (仮想)", fontsize=8, va="bottom", color="#1f5fbf")
    ax0.text(-vc["view_back_m"] + 1, -3.0, f"低温の i3 型 (仮想、{label})", fontsize=8, va="bottom", color="#c0392b")
    leadW = Rectangle((0, lanes["warm"] - Wd / 2), L, Wd, color="#777"); leadC = Rectangle((0, lanes["cold"] - Wd / 2), L, Wd, color="#777")
    egoW = Rectangle((0, lanes["warm"] - Wd / 2), L, Wd, color="#1f5fbf"); egoC = Rectangle((0, lanes["cold"] - Wd / 2), L, Wd, color="#c0392b")
    for p in (leadW, leadC, egoW, egoC):
        ax0.add_patch(p)
    txtW = ax0.text(0, lanes["warm"] + 1.25, "", fontsize=8, ha="center"); txtC = ax0.text(0, lanes["cold"] + 1.25, "", fontsize=8, ha="center")
    lnW = ax0.plot([], [], color="#1f5fbf", lw=1)[0]; lnC = ax0.plot([], [], color="#c0392b", lw=1)[0]
    phase = ax0.set_title("", fontsize=9, loc="left")
    tt = t[idx]
    g0 = C["mode"] == "gap0"                                  # 車間 0 の後は描かない (最初の 1 点だけ残す)
    if g0.any():
        g0[np.argmax(g0)] = False
    Cg, Ct = [np.where(g0, np.nan, C[k]) for k in ("gap", "ttc")]
    Cv = np.where(C["mode"] == "gap0", np.nan, C["v"])         # 車速は車間 0 の時点から描かない
    ax1.plot(tt, W["gap"][idx], color="#1f5fbf", label="車間 (暖かい i3 型)"); ax1.plot(tt, Cg[idx], color="#c0392b", label="車間 (低温の i3 型)")
    ax1.set_ylabel("車間 [m]"); ax1.axhline(0, color="k", lw=0.5)
    ax2.plot(tt, S["vl"][idx] * 3.6, color="#777", label="先行車 (記録)"); ax2.plot(tt, W["v"][idx] * 3.6, color="#1f5fbf", label="暖かい i3 型")
    ax2.plot(tt, Cv[idx] * 3.6, color="#c0392b", label="低温の i3 型"); ax2.set_ylabel("車速 [km/h]")
    ax3.plot(tt, np.clip(W["ttc"][idx], 0, 15), color="#1f5fbf", label="TTC (暖かい)"); ax3.plot(tt, np.clip(Ct[idx], 0, 15), color="#c0392b", label="TTC (低温)")
    ax3.set_ylabel("TTC [s]\n(接近時だけ、15 で頭打ち)"); ax3.set_xlabel("自車がアクセルを離してからの時間 [s]")
    for a in (ax1, ax2, ax3):
        a.axvspan(obs_end, tt[-1], color="#ddd", alpha=0.6, lw=0)
        a.axvline(0, color="k", lw=0.5)
        a.legend(fontsize=7, loc="upper right")
    ax1.text(obs_end + 0.1, ax1.get_ylim()[1], "i3 のモデルの観測の範囲の外 (外挿)", fontsize=7, va="top")
    cur = [a.axvline(tt[0], color="k", lw=1) for a in (ax1, ax2, ax3)]
    names = {"gap0": "仮定のもとで車間 0 (この先は計算しない)", "prius": "離す前", "coast": "アクセルを離した (回生だけ)", "brake": "不足に気づいてブレーキ (仮定、上限 %.1f m/s²)" % cfg["driver"]["brake_max_decel_mps2"], "follow": "先行車に追従"}

    def upd(k):
        i = idx[k]
        for ego, lead, txt, ln, R, lane in ((egoW, leadW, txtW, lnW, W, lanes["warm"]), (egoC, leadC, txtC, lnC, C, lanes["cold"])):
            xe = R["x"][i] - S["xl"][i]          # 先行車の後端を 0 にとる
            ego.set_x(xe - L); lead.set_x(0)
            g = R["gap"][i]
            ttc = R["ttc"][i]
            txt.set_position(((xe + 0) / 2, lane + 1.25))
            txt.set_text(f"車間 {g:.1f} m" + (f" / TTC {ttc:.1f} s" if np.isfinite(ttc) else "") + (" (仮定のもとで車間 0)" if g <= 0 else ""))
            ln.set_data([xe, 0], [lane, lane])
        ph = names.get(C["mode"][i], C["mode"][i])
        phase.set_text(f"t = {t[i]:+.1f} s   低温の i3 型: {ph}" + ("   [外挿]" if t[i] > obs_end else ""))
        for c in cur:
            c.set_xdata([t[i], t[i]])
        return []

    ani = animation.FuncAnimation(fig, upd, frames=len(idx), interval=1000 / vc["fps"], blit=False)
    ani.save(path, writer=animation.FFMpegWriter(fps=vc["fps"], bitrate=1800))
    upd(int(np.argmin(np.abs(t[idx] - min(obs_end, t[idx][-1] * 0.6)))))
    fig.savefig(path.with_suffix(".png"), dpi=100)
    plt.close(fig)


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
    scfg, sig = PS.load_cfg(str(REPO_ROOT / cfg["screen_config"]))
    m = I3Model(REPO_ROOT / cfg["r6_dir"], cfg["power_model_fit_speed_kmh"])
    signs = pd.read_csv(PSC.SIGN_CSV).set_index("dongle_id")
    names = {n.rsplit("/", 1)[0]: n for n in json.load(open(PSC.DB))["TOYOTA_PRIUS"]}
    f = cfg["scene_filter"]
    E = pd.read_csv(REPO_ROOT / cfg["pilot_run"] / "e1_events.csv.gz")
    E = E[(E.lead_frac >= f["min_lead_frac"]) & E.v0.between(f["v0_kmh"][0] / 3.6, f["v0_kmh"][1] / 3.6) & (E.end == f["end"])]
    dcfg, ccfg = cfg["driver"], cfg["cold"]
    rows, log, scenes = [], [], {}
    for _, ev in E.iterrows():
        S = load_scene(ev, cfg, scfg, sig, names, signs)
        if S is None or S["reason"]:
            log.append({"event": ev.event, "reason": "window_before_segment" if S is None else S["reason"]}); continue
        ir, g_star = choose_release(S, m, cfg)
        if ir is None:
            log.append({"event": ev.event, "reason": "release_not_matched", "g_star": g_star}); continue
        W = simulate(S, m, ir, None, None)
        log.append({"event": ev.event, "reason": "ok", "g_star": g_star, "t_release_minus_prius_t0_s": (ir - S["i0"]) * S["dt"], "n_interp": S["n_interp"]})
        scenes[ev.event] = (S, ir, W)
        for p in ccfg["p_bat_kw"]:
            for kn, kf in ccfg["k_factor"].items():
                cold = {"p_bat_w": p * 1000, "aux_w": ccfg["aux_kw"] * 1000, "k": kf * m.k}
                for tr0 in dcfg["reaction_s"]:
                    tr_ = None if tr0 in (None, "none") else float(tr0)
                    C = simulate(S, m, ir, cold, tr_, dcfg["brake_max_decel_mps2"], g_star)
                    rows.append({"event": ev.event, "dongle": ev.dongle, "v_release_kmh": S["vp"][ir] * 3.6, "v_lead_kmh": S["vl"][ir] * 3.6,
                                 "gap_release_m": S["xl"][ir] - S["xp"][ir], "g_star_m": g_star, "p_bat_kw": p, "k": kn, "reaction_s": "none" if tr_ is None else tr_,
                                 **metrics(S, W, C, ir, tr_, dcfg["min_gap_for_areq_m"])})
    pd.DataFrame(log).to_csv(out / "scene_log.csv", index=False)
    X = pd.DataFrame(rows)
    X.to_csv(out / "scene_metrics.csv", index=False)
    X["reaction_s"] = X.reaction_s.astype(str)
    agg = X.groupby(["p_bat_kw", "k", "reaction_s"]).agg(
        n=("event", "size"), n_vehicles=("dongle", "nunique"), dgap_med=("dgap_at_reaction_m", "median"), dgap_p90=("dgap_at_reaction_m", lambda x: x.quantile(.9)),
        dv_med_kmh=("dv_at_reaction_kmh", "median"), areq_warm_med=("areq_warm_at_reaction", "median"), areq_cold_med=("areq_cold_at_reaction", "median"),
        min_gap_warm_med=("min_gap_warm_m", "median"), min_gap_cold_med=("min_gap_cold_m", "median"), frac_gap_zero=("gap_zero_cold", "mean"),
        min_ttc_cold_med=("min_ttc_cold_s", "median"), brake_need_peak_med=("brake_need_peak_cold", "median"),
        brake_need_peak_p90=("brake_need_peak_cold", lambda x: x.quantile(.9)), frac_need_over_max=("brake_need_peak_cold", lambda x: (x > dcfg["brake_max_decel_mps2"]).mean())).reset_index()
    agg.round(3).to_csv(out / "scene_summary.csv", index=False)

    # 動画: 主の条件で、反応の終わりの車間の差の分位に最も近い場面 + 低温の車間が最も詰まった場面 (選び方を表題に書く)
    vc = cfg["video"]
    viddir = out / "videos"
    viddir.mkdir()
    mm = X[(X.p_bat_kw == vc["main"]["p_bat_kw"]) & (X.k == vc["main"]["k"]) & (X.reaction_s == str(vc["main"]["reaction_s"]))]
    picks = []
    for q in vc["pick_quantiles"]:
        target = mm.dgap_at_reaction_m.quantile(q)
        e = mm.iloc[(mm.dgap_at_reaction_m - target).abs().argsort().iloc[0]].event
        picks.append((e, vc["main"], f"車間の差 (反応の終わり) の {int(q * 100)} % 点に最も近い場面"))
    picks.append((picks[-1][0], vc["add_no_reaction"], picks[-1][2] + "、強い制限で気づかず補わない場合 (上限の側)"))
    vids = []
    for j, (e, pr, why) in enumerate(picks):
        S, ir, W = scenes[e]
        cold = {"p_bat_w": pr["p_bat_kw"] * 1000, "aux_w": ccfg["aux_kw"] * 1000, "k": ccfg["k_factor"][pr["k"]] * m.k}
        trv = None if pr["reaction_s"] in (None, "none") else float(pr["reaction_s"])
        C = simulate(S, m, ir, cold, trv, dcfg["brake_max_decel_mps2"], float(np.min(W["gap"][ir:])))
        lab = f"上限 {pr['p_bat_kw']:g} kW、k={pr['k']}、" + ("気づかず補わない" if trv is None else f"反応 {trv:g} s")
        title = f"仮想の場面 {j + 1}: {why}  ({lab})"
        p = viddir / f"scene_{j + 1}.mp4"
        make_video(S, W, C, ir, lab, cfg, p, title)
        vids.append({"file": p.name, "event": e, "why": why, **pr, **metrics(S, W, C, ir, trv, dcfg["min_gap_for_areq_m"])})
    pd.DataFrame(vids).to_csv(viddir / "videos.csv", index=False)
    L = pd.DataFrame(log)
    summ = {"config": a_.config, "i3_power_model": {"a": round(float(m.a), 2), "b_kW": round(float(m.b) / 1000, 2)}, "k_drive": m.k,
            "n_events_filtered": int(len(E)), "scene_log": L.reason.value_counts().to_dict(), "n_scenes": int(len(scenes)),
            "release_shift_s_quantiles": L[L.reason == "ok"].t_release_minus_prius_t0_s.quantile([.1, .5, .9]).round(2).tolist() if (L.reason == "ok").any() else None,
            "videos": vids}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=str))
    print(agg.round(3).to_string())


if __name__ == "__main__":
    main()
