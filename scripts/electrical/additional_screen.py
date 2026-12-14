"""電気・電子系の追加調査の P2: P1 の本ごとのファイル (seg/*.npz) だけから、§8.1〜8.5 の候補を抽出し、比べる時刻と並べる。

計画: docs/electrical_additional_plan.md §3.3・§3.5・§3.7。rlog は読まない。
出力 (--out):
  bus_events.csv        §8.1 0.1 s の窓の負荷のスパイク (続いた窓を 1 つにまとめた事象)
  bus_txlost.csv        §8.1 dos の totalTxLostCnt の増加と負荷の同時性 (本ごと)
  volt_act.csv          §8.2 作動 (EPS のトルク・操舵の指令の立ち上がり・制動・始動・ABS・PCS・同時) の前後の電圧の落ち込み
  volt_ctrl.csv         §8.2 作動の無い比べる時刻の同じ指標
  volt_spikes.csv       §8.2 生の電圧のスパイク (隣どうしの差・1 標本の外れ)
  vw_pgen.csv           §8.2 VW の発電の電力の急増と電圧の変化。vw_pgen_seg.csv は本ごとの発電の電力の性質 (エンジン停止中の値など)
  drv_events.csv        §8.3 運転者の操作の繰り返し (ペダル・踏み替え・ACC の作動・メイン・VW のボタン・操舵の切り返し) と安全の文脈
  conflict_events.csv   §8.4 同時の対立 (操舵)
  reversal_events.csv   §8.4 時間方向の反転 (操舵・前後)
  req_events.csv        §8.4 操舵の要求の切れの繰り返し・LKA の一時的な故障
  op_spec_seg.csv       §8.4 openpilot の指令の制限がデータで効いているか (本ごと)
  manual_base.csv       §8.4 応答の比べる相手 (手動の操舵の、運転者のトルク・車速ごとの舵角の速さ)
  ctrl_times.csv        比べる時刻 (本ごとに乱数) の文脈・安全の文脈・反転の有無
  sec85_seg.csv         §8.5 FVSCM・ABS の印の本ごとの集計
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from near_miss.features import count_reversals, time_to_collision  # noqa: E402


# ---------------------------------------------------------------- 読み出し
class Seg:
    def __init__(self, path: Path):
        z = np.load(path)
        self.d = {k: z[k] for k in z.files}
        self.dur = float(max((self.d[k][-1] for k in self.d if k.startswith("s_") and k.endswith("_t") and self.d[k].size), default=0.0))

    def has(self, name):
        return f"s_{name}_t" in self.d

    def sig(self, name):
        if not self.has(name):
            return np.empty(0), np.empty(0)
        return self.d[f"s_{name}_t"].astype(float), self.d[f"s_{name}_v"].astype(float)


def hold(t, v, g, max_age):
    out = np.full(g.size, np.nan)
    if t.size == 0:
        return out
    j = np.searchsorted(t, g, side="right") - 1
    ok = j >= 0
    jj = np.clip(j, 0, None)
    ok &= (g - t[jj]) <= max_age
    out[ok] = v[jj[ok]]
    return out


def runs(mask):
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def merge_runs(rr, gap):
    out = []
    for a, b in rr:
        if out and a - out[-1][1] <= gap:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def nmax(x):
    x = x[np.isfinite(x)]
    return float(x.max()) if x.size else np.nan


def nmin(x):
    x = x[np.isfinite(x)]
    return float(x.min()) if x.size else np.nan


def local_slope(t, v, win):
    """元の周期の値に、長さ win の窓で直線を当てはめた傾き (各標本を窓の終わりとする)。"""
    n = t.size
    out = np.full(n, np.nan)
    if n < 3:
        return out
    j0 = np.searchsorted(t, t - win, side="left")
    c = np.concatenate([[0], np.cumsum(t)]); c2 = np.concatenate([[0], np.cumsum(t * t)])
    cv = np.concatenate([[0], np.cumsum(v)]); ctv = np.concatenate([[0], np.cumsum(t * v)])
    k = np.arange(n) + 1
    m = k - j0
    st, st2, sv, stv = c[k] - c[j0], c2[k] - c2[j0], cv[k] - cv[j0], ctv[k] - ctv[j0]
    den = m * st2 - st * st
    ok = (m >= 3) & (den > 1e-12)
    out[ok] = (m[ok] * stv[ok] - st[ok] * sv[ok]) / den[ok]
    return out


def onsets(t, v, thr, min_on, min_off):
    """v > thr の続き (min_on 以上) の始まりの時刻。間の OFF が min_off 未満のものは 1 つにまとめる。"""
    if t.size == 0:
        return np.empty(0), np.empty(0)
    rr = runs(v > thr)
    rr2 = []
    for a, b in rr:
        if rr2 and t[a] - t[rr2[-1][1] - 1] < min_off:
            rr2[-1] = (rr2[-1][0], b)
        else:
            rr2.append((a, b))
    s = [(t[a], t[b - 1]) for a, b in rr2 if t[b - 1] - t[a] >= min_on]
    return np.array([x[0] for x in s]), np.array([x[1] for x in s])


# ---------------------------------------------------------------- 文脈 (20 Hz の格子)
def context_grid(S: Seg, make: str, cfg):
    p2 = cfg["p2"]
    dt = 1.0 / p2["grid_hz"]
    g = np.arange(0.0, S.dur, dt)
    G = {"g": g}
    h = lambda n, age=0.25: hold(*S.sig(n), g, age)  # noqa: E731
    G["spd"] = h("speed_kmh") / 3.6
    vs = pd.Series(G["spd"]).rolling(int(0.5 / dt), center=True, min_periods=3).mean().to_numpy()
    G["dec"] = -np.gradient(vs, dt)
    if make == "TOYOTA":
        G["ay_abs"] = np.abs(h("ay")); G["yaw"] = h("yaw"); G["rate"] = h("rate_37"); G["angle"] = h("angle_37")
        G["drv"] = h("drv_torque"); G["eps"] = h("eps_torque"); G["cmd"] = h("steer_cmd_tx"); G["req"] = h("steer_req_tx")
        G["lka"] = h("lka_state", 0.3); G["ca"] = h("cruise_active"); G["main"] = h("main_on")
        b5, b4 = h("brake_550"), h("brake_548")
        G["brake"] = np.where(np.isfinite(b4), b4, b5)
        g1, g2 = h("gas_hyb"), h("gas_ice")
        G["gas"] = np.where(np.isfinite(g1), g1, g2)
        bl = h("blinker", 1.2)   # TURN_SIGNALS: 3 none、2 right、1 left (DBC の値の表)
        G["blinker"] = np.where(np.isfinite(bl), np.isin(bl, [1, 2]).astype(float), np.nan)
        acc = next((x for x in ("accel_cmd_tx", "accel_cmd_cam", "accel_cmd_bus0") if S.has(x) and S.sig(x)[0].size > 100), None)
        G["acc_cmd"] = h(acc) if acc else np.full(g.size, np.nan)
        G["acc_src"] = acc or "none"
        if "lead_stk_d" in S.d:
            lt = float(S.d["lead_t0"]) + np.arange(S.d["lead_stk_d"].size) * float(S.d["lead_dt"])
            G["lead_d"] = hold(lt, S.d["lead_stk_d"].astype(float), g, 0.1)
            G["lead_v"] = hold(lt, S.d["lead_stk_v"].astype(float), g, 0.1)
            G["lead_id"] = hold(lt, S.d["lead_trk_id"].astype(float), g, 0.1)
        else:
            G["lead_d"] = G["lead_v"] = G["lead_id"] = np.full(g.size, np.nan)
    else:
        G["ay_abs"] = np.abs(h("ay_g") * 9.81); G["yaw"] = h("yaw"); G["rate"] = h("angle_rate"); G["angle"] = h("angle")
        G["drv"] = h("drv_torque"); G["cmd"] = h("hca_cmd_tx"); G["req"] = h("hca_req_tx")
        G["brake"] = h("brake_driver"); G["gas"] = h("gas_pct") / 100.0
        G["blinker"] = np.fmax(h("blinker_l", 1.2), h("blinker_r", 1.2))
        st = h("tsk_status")
        G["ca"] = np.where(np.isfinite(st), np.isin(st, [3, 4]).astype(float), np.nan)
        G["acc_cmd"] = h("acc_cmd_tx") if S.has("acc_cmd_tx") else h("acc_cmd_2")
        G["lead_d"] = G["lead_v"] = G["lead_id"] = np.full(g.size, np.nan)
        G["lka"] = h("hca_status", 0.3); G["eps"] = np.full(g.size, np.nan); G["main"] = np.full(g.size, np.nan)
    pt = S.d.get("p_t", np.empty(0)).astype(float)
    G["op"] = hold(pt, S.d.get("p_controlsAllowed", np.empty(0)).astype(float), g, 0.25)
    sf = p2["safety"]
    G["ttc"] = time_to_collision(G["lead_d"], G["lead_v"], ego_v=G["spd"], min_ego_speed=sf["min_ego_mps"])
    gap = G["lead_d"] - sf["d0_m"]
    G["a_req"] = np.where((G["lead_v"] < 0) & (gap > 0.5), G["lead_v"] ** 2 / (2 * np.maximum(gap, 0.5)), np.nan)
    return G


def safety(G, ia, ib, cfg, prefix="sc_"):
    sf = cfg["p2"]["safety"]; n = int(sf["context_s"] * cfg["p2"]["grid_hz"])
    a, b = max(ia - n, 0), min(ib + n + 1, G["g"].size)
    r = {f"{prefix}ttc_min": nmin(G["ttc"][a:b]), f"{prefix}a_req_max": nmax(G["a_req"][a:b]), f"{prefix}decel_max": nmax(G["dec"][a:b]),
         f"{prefix}ay_max": nmax(G["ay_abs"][a:b]), f"{prefix}rate_max": nmax(np.abs(G["rate"][a:b]))}
    r[f"{prefix}flag_ttc3"] = float(r[f"{prefix}ttc_min"] <= max(sf["ttc_s"])) if np.isfinite(r[f"{prefix}ttc_min"]) else 0.0
    r[f"{prefix}flag_ttc15"] = float(r[f"{prefix}ttc_min"] <= min(sf["ttc_s"])) if np.isfinite(r[f"{prefix}ttc_min"]) else 0.0
    r[f"{prefix}flag_any"] = float(r[f"{prefix}flag_ttc3"] or (r[f"{prefix}a_req_max"] >= sf["a_req"]) or (r[f"{prefix}decel_max"] >= sf["decel"])
                                   or (r[f"{prefix}ay_max"] >= sf["ay_abs"]) or (r[f"{prefix}rate_max"] >= sf["steer_rate_abs"]))
    return r


def state_at(G, i):
    return dict(spd_kmh=float(G["spd"][i] * 3.6), ca=float(G["ca"][i]), op=float(G["op"][i]), req=float(G["req"][i]),
                blinker=float(G["blinker"][i]) if np.isfinite(G["blinker"][i]) else np.nan)


# ---------------------------------------------------------------- §8.1 バス
def bus_events(S: Seg, G, base, cfg, out_ev, out_tx):
    bc = cfg["p2"]["bus"]
    if "p_t" not in S.d or "b_n_0" not in S.d:
        return
    pt = S.d["p_t"].astype(float)
    dtp = np.diff(pt)                     # 窓ごとの実際の間隔 (要対応 #5)
    mid = 0.5 * (pt[1:] + pt[:-1])
    keys, cnt = S.d.get("id_keys"), S.d.get("id_counts")
    for src in (0, 1, 2):
        n = S.d[f"b_n_{src}"].astype(float); bits = S.d[f"b_bitmin_{src}"].astype(float); bmax = S.d[f"b_bitmax_{src}"].astype(float)
        ok = dtp > 0.05
        rate = np.where(ok, n / np.where(ok, dtp, 1), np.nan)
        util = np.where(ok, bits / np.where(ok, dtp, 1) / bc["bitrate"], np.nan)
        utilx = np.where(ok, bmax / np.where(ok, dtp, 1) / bc["bitrate"], np.nan)
        if not np.isfinite(util).any():
            continue
        med_u, med_r = np.nanmedian(util), np.nanmedian(rate)
        ratio = rate / med_r if med_u >= bc["min_util_for_ratio"] and med_r > 0 else np.full(rate.size, np.nan)
        rise = np.concatenate([[np.nan], np.diff(util)])
        flag = (ratio >= bc["ratio_thr"]) | (util >= bc["util_thr"]) | (rise >= bc["rise_thr"])
        for a, b in merge_runs(runs(np.nan_to_num(flag, nan=0) > 0), bc["merge_gap_bins"]):
            t = float(mid[a]); i = int(np.clip(round(t * cfg["p2"]["grid_hz"]), 0, G["g"].size - 1))
            # 増えた ID: 事象の窓の平均の数 − 本の中央値
            top = ""
            if keys is not None and cnt is not None and cnt.shape[0] == n.size:
                sel = (keys // 4096) == src
                if sel.any():
                    c = cnt[:, sel].astype(float); med = np.median(c, axis=0)
                    inc = c[a:b].mean(axis=0) - med
                    o = np.argsort(-inc)[:3]
                    top = ";".join(f"{int(keys[sel][j] % 4096)}:+{inc[j]:.1f}" for j in o if inc[j] > 0.5)
            w = int(bc["state_window_s"] * cfg["p2"]["grid_hz"])
            ia, ib = max(i - w, 0), min(i + w + 1, G["g"].size)
            chg = {f"chg_{k}": float(np.nanmax(G[k][ia:ib]) != np.nanmin(G[k][ia:ib])) if np.isfinite(G[k][ia:ib]).any() else np.nan
                   for k in ("ca", "req", "lka", "op", "brake")}
            out_ev.append(dict(base, src=src, t=t, n_bins=b - a, dur_s=float(pt[b] - pt[a]) if b < pt.size else np.nan,
                               ratio_max=nmax(ratio[a:b]), util_max=nmax(util[a:b]), util_max_stuff=nmax(utilx[a:b]),
                               rise_max=nmax(rise[a:b]), med_util=med_u, med_rate=med_r, dt_bin=float(np.median(dtp[a:b])),
                               flag_ratio=float(np.nanmax(ratio[a:b]) >= bc["ratio_thr"]) if np.isfinite(ratio[a:b]).any() else 0.0,
                               flag_util=float(nmax(util[a:b]) >= bc["util_thr"]), flag_rise=float(nmax(rise[a:b]) >= bc["rise_thr"]),
                               top_ids=top, **chg, **state_at(G, i), **safety(G, i, i, cfg)))
    # dos の totalTxLostCnt: 本の中で、負荷 (車側・カメラ側) と同じ窓で増えるか (要対応 #3。負荷の指標には使わない)
    harness = base.get("harness", "")
    for c in range(3):
        lost = np.diff(S.d[f"p_c{c}_totalTxLostCnt"].astype(float))
        reset = np.diff(S.d[f"p_c{c}_canCoreResetCnt"].astype(float))
        err = np.diff(S.d[f"p_c{c}_totalErrorCnt"].astype(float))
        src = c if c == 1 else ((c if harness == "normal" else 2 - c))
        n = S.d[f"b_n_{src}"].astype(float)
        if lost.sum() <= 0 or n.size != lost.size:
            continue
        r = n / np.maximum(dtp, 0.05)
        hi = r >= np.nanpercentile(r, 90)
        out_tx.append(dict(base, canstate=c, src=src, lost=float(lost.sum()), bins_lost=int((lost > 0).sum()), resets=float(reset.sum()),
                           err=float(err.sum()), lost_with_err=float(((lost > 0) & (err > 0)).sum()),
                           frac_lost_in_top10_load=float(lost[hi].sum() / lost.sum()),
                           spearman=float(pd.Series(lost).corr(pd.Series(r), method="spearman"))))


# ---------------------------------------------------------------- §8.2 電圧
def volt_metric(pt, pv, t, cfg):
    vc = cfg["p2"]["voltage"]
    mb = (pt >= t + vc["base_s"][0]) & (pt <= t + vc["base_s"][1])
    md = (pt >= t + vc["dip_s"][0]) & (pt <= t + vc["dip_s"][1])
    if mb.sum() < 5 or md.sum() < 3:
        return dict(v_base=np.nan, v_min=np.nan, dip_mv=np.nan, t_min=np.nan, n_dip=int(md.sum()))
    base = float(np.median(pv[mb])); j = np.flatnonzero(md)[np.argmin(pv[md])]
    return dict(v_base=base, v_min=float(pv[j]), dip_mv=base - float(pv[j]), t_min=float(pt[j] - t), n_dip=int(md.sum()))


def peaks(t, x, min_sep, top):
    """x の極大 (min_sep 秒以上離れた) の上位 top 個 (時刻, 値)。"""
    if t.size == 0:
        return []
    o = np.argsort(-np.nan_to_num(x, nan=-np.inf))
    sel = []
    for j in o:
        if not np.isfinite(x[j]) or len(sel) >= top:
            break
        if all(abs(t[j] - t[k]) >= min_sep for k in sel):
            sel.append(j)
    return [(float(t[j]), float(x[j])) for j in sel]


def voltage_items(S: Seg, G, make, base, cfg, out_act, out_ctrl, out_sp, rng, ctrl_idx):
    vc = cfg["p2"]["voltage"]
    if "p_t" not in S.d:
        return []
    pt = S.d["p_t"].astype(float); pv = S.d["p_voltage"].astype(float)
    if pv.size < 50 or np.all(pv == 0):
        return []
    acts = []  # (kind, t, value)
    win = cfg["p2"]["slope_win_s"]
    mv = lambda tt: hold(G["g"], G["spd"], tt, 0.1) * 3.6 >= cfg["p2"]["moving_kmh"]  # noqa: E731
    if make == "TOYOTA":
        t, v = S.sig("eps_torque")
        for tt, x in peaks(t, np.abs(v), 2.0, 5):
            acts.append(("eps_abs", tt, x))
        t, v = S.sig("steer_cmd_tx")
        if t.size:
            for tt, x in peaks(t, np.abs(local_slope(t, v, win)), 2.0, 5):
                acts.append(("cmd_slope", tt, x))
        t, v = S.sig("brake_force")
        if t.size:
            for tt, x in peaks(t, v, 2.0, 3):
                acts.append(("brake_force", tt, x))
            for tt, x in peaks(t, local_slope(t, v, win), 2.0, 3):
                acts.append(("brake_force_slope", tt, x))
        t, v = S.sig("brake_pos_550")
        if t.size:
            for tt, x in peaks(t, local_slope(t, v, win), 2.0, 3):
                acts.append(("brake_pos_slope", tt, x))
        if G["acc_src"] != "none":
            t, v = S.sig(G["acc_src"])
            for tt, x in peaks(t, -v, 2.0, 3):
                if -x <= vc["accel_cmd_min"]:
                    acts.append(("acc_cmd_min", tt, -x))
        for name, kind in (("engine_running", "engine_start"), ("abs", "abs_on")):
            t, v = S.sig(name)
            if t.size > 1:
                for j in np.flatnonzero(np.diff(v) > 0.5):
                    acts.append((kind, float(t[j + 1]), 1.0))
        for name in ("pcs_state_bus0", "pcs_state_cam"):
            t, v = S.sig(name)
            if t.size > 1:
                for j in np.flatnonzero((v[1:] == 3) & (v[:-1] != 3)):   # STATE 3 emergency_braking (1 は ACC)
                    acts.append(("pcs_on", float(t[j + 1]), float(v[j + 1])))
    else:
        t, v = S.sig("drv_torque")
        for tt, x in peaks(t, np.abs(v), 2.0, 5):
            acts.append(("drv_abs_vw", tt, x))
        t, v = S.sig("brake_bar")
        if t.size:
            for tt, x in peaks(t, v, 2.0, 3):
                acts.append(("brake_bar", tt, x))
            for tt, x in peaks(t, local_slope(t, v, win), 2.0, 3):
                acts.append(("brake_bar_slope", tt, x))
        for name, kind in (("engine_running", "engine_start"), ("abs_active", "abs_on")):
            t, v = S.sig(name)
            if t.size > 1:
                for j in np.flatnonzero(np.diff(v) > 0.5):
                    acts.append((kind, float(t[j + 1]), 1.0))
    # 同時の作動: 操舵の上位と制動の上位が simul_s 以内
    st = [a for a in acts if a[0] in ("eps_abs", "cmd_slope", "drv_abs_vw")]
    br = [a for a in acts if a[0] in ("brake_force", "brake_force_slope", "brake_pos_slope", "acc_cmd_min", "brake_bar", "brake_bar_slope", "abs_on")]
    simul = []
    for a in st:
        for b in br:
            if abs(a[1] - b[1]) <= vc["simul_s"]:
                simul.append(("simul_" + a[0] + "+" + b[0], min(a[1], b[1]), a[2]))
    acts += simul
    for kind, tt, x in acts:
        i = int(np.clip(round(tt * cfg["p2"]["grid_hz"]), 0, G["g"].size - 1))
        out_act.append(dict(base, kind=kind, t=tt, value=x, moving=float(mv(np.array([tt]))[0]), **state_at(G, i), **volt_metric(pt, pv, tt, cfg)))
    at = np.array([a[1] for a in acts]) if acts else np.empty(0)
    for i in ctrl_idx:
        tt = float(G["g"][i])
        if at.size and np.min(np.abs(at - tt)) < vc["quiet_s"]:
            continue
        out_ctrl.append(dict(base, t=tt, moving=float(G["spd"][i] * 3.6 >= cfg["p2"]["moving_kmh"]), **state_at(G, i), **volt_metric(pt, pv, tt, cfg)))
    # 生のスパイク
    dv = np.diff(pv)
    sig = 1.4826 * np.median(np.abs(dv - np.median(dv))) if dv.size > 10 else np.nan
    if np.isfinite(sig) and sig > 0:
        k = vc["spike_k"]
        out1 = np.flatnonzero((np.abs(pv[1:-1] - pv[:-2]) >= k * sig) & (np.abs(pv[1:-1] - pv[2:]) >= k * sig)
                              & (np.sign(pv[1:-1] - pv[:-2]) == np.sign(pv[1:-1] - pv[2:]))) + 1
        big = np.flatnonzero(np.abs(dv) >= k * sig) + 1
        for j in np.union1d(out1, big):
            tt = float(pt[j]); i = int(np.clip(round(tt * cfg["p2"]["grid_hz"]), 0, G["g"].size - 1))
            near = float(np.min(np.abs(at - tt))) if at.size else np.nan
            out_sp.append(dict(base, t=tt, v=float(pv[j]), dv_prev=float(pv[j] - pv[j - 1]), single=float(j in set(out1.tolist())),
                               sigma_mv=float(sig), k=float(abs(pv[j] - pv[j - 1]) / sig), nearest_act_s=near,
                               dt_prev=float(pt[j] - pt[j - 1]), **state_at(G, i)))
    return acts


def vw_pgen(S: Seg, G, base, cfg, out, out_seg):
    vc = cfg["p2"]["voltage"]
    t, p = S.sig("bem_p_gen")
    if t.size < 10:
        return
    pt = S.d["p_t"].astype(float); pv = S.d["p_voltage"].astype(float)
    eng = hold(*S.sig("engine_running"), t, 0.5)
    ss = hold(*S.sig("ss_engine_stop"), t, 0.5)
    v_at = hold(pt, pv, t, 0.15)
    out_seg.append(dict(base, n=int(t.size), p_med=float(np.median(p)), p_max=float(p.max()), p_min=float(p.min()),
                        n_engine_off=int((eng == 0).sum()), p_med_engine_off=float(np.median(p[eng == 0])) if (eng == 0).any() else np.nan,
                        n_ss_stop=int((ss == 1).sum()), p_med_ss_stop=float(np.median(p[ss == 1])) if (ss == 1).any() else np.nan,
                        corr_p_v=float(pd.Series(p).corr(pd.Series(v_at))) if np.isfinite(v_at).sum() > 20 else np.nan))
    # 急増: jump_s 以内の増加が jump_w 以上 (始まりの時刻ごとに 1 つ)
    j0 = np.searchsorted(t, t - vc["vw_pgen_jump_s"], side="left")
    rise = p - p[j0]
    last = -1e9
    for j in np.flatnonzero(rise >= vc["vw_pgen_jump_w"]):
        if t[j] - last < 2.0:
            continue
        last = t[j]; ta = float(t[j0[j]])
        vb = pv[(pt >= ta - 1.0) & (pt <= ta)]; va = pv[(pt >= t[j]) & (pt <= t[j] + 1.0)]
        i = int(np.clip(round(ta * cfg["p2"]["grid_hz"]), 0, G["g"].size - 1))
        vbase = float(np.median(vb)) if vb.size else np.nan
        vafter = float(np.median(va)) if va.size else np.nan
        out.append(dict(base, t=ta, p_before=float(p[j0[j]]), p_after=float(p[j]), dp_w=float(rise[j]), dur_s=float(t[j] - ta),
                        v_before=vbase, v_after=vafter, dv_mv=vafter - vbase,
                        di_a_approx=float(rise[j] / (vafter / 1000.0)) if np.isfinite(vafter) and vafter > 0 else np.nan,
                        engine=float(eng[j]) if np.isfinite(eng[j]) else np.nan, brake=float(G["brake"][i]), dec=float(G["dec"][i]),
                        **state_at(G, i)))


# ---------------------------------------------------------------- §8.3 運転者の操作の繰り返し
def driver_items(S: Seg, G, make, base, cfg, out):
    dc = cfg["p2"]["driver"]; hz = cfg["p2"]["grid_hz"]; g = G["g"]

    def emit(kind, ts, te, n, extra=None):
        ia = int(np.clip(round(ts * hz), 0, g.size - 1)); ib = int(np.clip(round(te * hz), 0, g.size - 1))
        out.append(dict(base, kind=kind, t=ts, t_end=te, count=n, **state_at(G, ia), **safety(G, ia, ib, cfg), **(extra or {})))

    def repeat(times, k, win):
        """times の中で、win の中に k 回以上の始まりが入る区間 (まとめて 1 つ)。"""
        res, i = [], 0
        times = np.sort(times)
        while i < times.size:
            j = np.searchsorted(times, times[i] + win, side="right")
            if j - i >= k:
                e = j
                while e < times.size and times[e] - times[e - 1] <= win / (k - 1):
                    e += 1
                res.append((times[i], times[e - 1], e - i)); i = e
            else:
                i += 1
        return res

    # ブレーキ・アクセルの踏み込み (0.1 s 未満の ON/OFF は数えない)
    if make == "TOYOTA":
        bs = "brake_548" if S.has("brake_548") and S.sig("brake_548")[0].size > 100 else "brake_550"
        bt, bv = S.sig(bs)
        gt, gv = S.sig("gas_hyb") if S.has("gas_hyb") and S.sig("gas_hyb")[0].size > 100 else S.sig("gas_ice")
    else:
        bt, bv = S.sig("brake_driver"); gt, gv = S.sig("gas_pct"); gv = gv / 100.0
    b_on, b_off = onsets(bt, bv, 0.5, dc["min_on_s"], dc["min_off_s"])
    g_on, g_off = onsets(gt, gv, dc["gas_on"], dc["min_on_s"], dc["min_off_s"])
    for ts, te, n in repeat(b_on, dc["pedal_presses"], dc["window_s"]):
        emit("brake_repeat", ts, te, n)
    for ts, te, n in repeat(g_on, dc["pedal_presses"], dc["window_s"]):
        emit("gas_repeat", ts, te, n)
    # アクセル↔ブレーキの踏み替え
    ev = sorted([(x, "B") for x in b_on] + [(x, "G") for x in g_on])
    sw = [ev[k][0] for k in range(1, len(ev)) if ev[k][1] != ev[k - 1][1]]
    for ts, te, n in repeat(np.array(sw), dc["alt_switches"], dc["window_s"]):
        ov = 0.0
        if b_on.size and g_on.size:  # 同時に踏んだ時間 (20 Hz の格子)
            ia, ib = int(ts * hz), int(te * hz) + 1
            ov = float(np.nansum((G["brake"][ia:ib] > 0.5) & (G["gas"][ia:ib] > dc["gas_on"])) / hz)
        emit("gas_brake_alternation", ts, te, n, {"overlap_s": ov})
    # ACC の作動の繰り返し (状態) とメインの切り替え
    if make == "TOYOTA":
        ct, cv = S.sig("cruise_active")
        if ct.size > 1:
            ups = ct[1:][np.diff(cv) > 0.5]; downs = ct[1:][np.diff(cv) < -0.5]
            for ts, te, n in repeat(ups, 2, dc["acc_cycle_s"]):
                causes = []
                for d in downs[(downs >= ts - 0.1) & (downs <= te + dc["acc_cycle_s"])]:
                    causes.append(disengage_cause(S, G, d, cfg))
                emit("acc_engage_repeat", ts, te, n, {"disengage_causes": ";".join(causes)})
        mt, mv = S.sig("main_on")
        if mt.size > 1:
            tog = mt[1:][np.abs(np.diff(mv)) > 0.5]
            for ts, te, n in repeat(tog, 3, dc["acc_cycle_s"]):
                emit("main_toggle_repeat", ts, te, n)
    else:
        prs = []
        for nm in ("gra_cancel", "gra_main", "gra_set", "gra_resume"):
            t, v = S.sig(nm)
            if t.size > 1:
                prs += list(t[1:][np.diff(v) > 0.5])
        for ts, te, n in repeat(np.array(prs), dc["vw_button_presses"], dc["window_s"]):
            emit("vw_button_repeat", ts, te, n)
        ud = []
        for nm in ("gra_up", "gra_down"):
            t, v = S.sig(nm)
            if t.size > 1:
                ud += list(t[1:][np.diff(v) > 0.5])
        for ts, te, n in repeat(np.array(ud), dc["vw_updown_presses"], dc["window_s"]):
            emit("vw_updown_repeat", ts, te, n)
        t, v = S.sig("tsk_status")
        if t.size > 1:
            act = np.isin(v, [3, 4]).astype(float)
            ups = t[1:][np.diff(act) > 0.5]
            for ts, te, n in repeat(ups, 2, dc["acc_cycle_s"]):
                emit("acc_engage_repeat", ts, te, n)
    # 操舵の切り返しの繰り返し (舵角の速さの符号の反転。count_reversals を使う)
    rt, rv = S.sig("rate_37") if make == "TOYOTA" else S.sig("angle_rate")
    if rt.size > 10:
        c = count_reversals(rt, rv, dc["steer_rev_rate"], dc["steer_rev_window_s"])
        for a, b in runs(c >= dc["steer_revs"]):
            ts = float(rt[a]) - dc["steer_rev_window_s"]; te = float(rt[b - 1])
            emit("steer_reversal_repeat", max(ts, 0.0), te, int(c[a:b].max()))


def disengage_cause(S: Seg, G, d, cfg):
    """ACC の解除の原因の候補 (順に外す: physics-reviewer #12)。どれでもなければ「不明 (スイッチの操作の可能性を含む)」。"""
    w = cfg["p2"]["driver"]["explain_s"]; hz = cfg["p2"]["grid_hz"]
    ia, ib = max(int((d - w) * hz), 0), int((d + w) * hz) + 1

    def any_on(name, thr=0.5):
        t, v = S.sig(name)
        m = (t >= d - w) & (t <= d + w)
        return bool(m.any() and np.nanmax(v[m]) >= thr)
    if np.nanmax(G["brake"][ia:ib], initial=0) > 0.5:
        return "brake"
    if any_on("cancel_req_tx") or any_on("cancel_req_cam") or any_on("cancel_req_bus0"):
        return "cancel_req"
    if np.nanmax(G["gas"][ia:ib], initial=0) > cfg["p2"]["driver"]["gas_on"]:
        return "gas"
    if any_on("low_speed_lockout", 2) or nmin(G["spd"][ia:ib]) * 3.6 < 5:
        return "low_speed"
    if any_on("acc_faulted") or any_on("abs") or any_on("vsc_m"):
        return "fault_or_vsc"
    return "unknown_maybe_switch"


# ---------------------------------------------------------------- §8.4 対立・反転・要求の切れ
def conflict_items(S: Seg, G, make, base, cfg, out_c, out_r, out_q, out_spec, out_man):
    cc = cfg["p2"]["conflict"]; hz = cfg["p2"]["grid_hz"]; g = G["g"]; n = g.size
    scale = cfg["p2"]["eps_scale"].get(base["key"], cfg["p2"]["eps_scale"]["default"]) / 100.0 if make == "TOYOTA" else np.nan
    epsN = G["eps"] * scale if make == "TOYOTA" else G["eps"]
    lim = (np.abs(G["cmd"] - epsN) >= cc["limit_err"]) if make == "TOYOTA" else np.zeros(n, bool)
    mov = G["spd"] * 3.6 >= cfg["p2"]["moving_kmh"]
    # 手動の操舵の比べる相手 (2 Hz に間引く)
    man = mov & (np.nan_to_num(G["req"]) < 0.5) & (np.abs(np.nan_to_num(G["drv"])) >= 100)
    for i in np.flatnonzero(man)[:: int(hz / 2)]:
        out_man.append(dict(dongle=base["dongle"], key=base["key"], panda_type=base.get("panda_type"), spd_kmh=float(G["spd"][i] * 3.6),
                            drv_abs=float(abs(G["drv"][i])), rate_drv_dir=float(G["rate"][i] * np.sign(G["drv"][i])), ay_abs=float(G["ay_abs"][i])))
    if make == "TOYOTA":
        # openpilot の指令の制限がデータで効いているか (要求中、元の周期の送信の並び)
        t, cmd = S.sig("steer_cmd_tx"); _, req = S.sig("steer_req_tx")
        if t.size > 100 and req.size == cmd.size:
            # 連続した要求中のフレームの組。|指令| の増え (同じ符号のときだけ)、±350 の制限を越えて増やした割合
            m = (req[1:] > 0.5) & (req[:-1] > 0.5)
            c0, c1 = cmd[:-1][m], cmd[1:][m]
            same = (np.sign(c0) == np.sign(c1)) & (c1 != 0)
            inc = (np.abs(c1) - np.abs(c0))[same]
            et, ev = S.sig("eps_torque")
            e1 = hold(et, ev * scale, t, 0.05)[1:][m]
            hi = np.maximum(e1 + cc["limit_err"] + 10, cc["limit_err"] + 10); lo = np.minimum(e1 - cc["limit_err"] - 10, -cc["limit_err"] - 10)
            grew_out = ((c1 > hi) & (c1 > c0)) | ((c1 < lo) & (c1 < c0))
            outside = (c1 > hi) | (c1 < lo)
            if c1.size:
                out_spec.append(dict(base, n=int(c1.size), inc_max=float(inc.max()) if inc.size else np.nan,
                                     dec_max=float(-inc.min()) if inc.size else np.nan,
                                     frac_inc_gt15=float((inc > 15.5).mean()) if inc.size else np.nan,
                                     frac_dec_gt25=float((inc < -25.5).mean()) if inc.size else np.nan,
                                     frac_outside_350=float(np.nanmean(outside[np.isfinite(e1)])) if np.isfinite(e1).any() else np.nan,
                                     frac_grew_outside_350=float(np.nanmean(grew_out[np.isfinite(e1)])) if np.isfinite(e1).any() else np.nan,
                                     cmd_abs_max=float(np.nanmax(np.abs(cmd)))))
    # 同時の対立 (操舵)
    on = (np.nan_to_num(G["req"]) > 0.5) & (np.abs(np.nan_to_num(G["cmd"])) >= cc["steer_cmd_min"]) & \
         (np.abs(np.nan_to_num(G["drv"])) >= cc["drv_min"]) & (np.sign(np.nan_to_num(G["cmd"])) != np.sign(np.nan_to_num(G["drv"])))
    if make == "VW":   # VW の指令は cNm。r27 の閾値はトヨタの単位なので、VW は 100 cNm・100 cNm で数える (暫定)
        on = (np.nan_to_num(G["req"]) > 0.5) & (np.abs(np.nan_to_num(G["cmd"])) >= 100) & (np.abs(np.nan_to_num(G["drv"])) >= 100) & \
             (np.sign(np.nan_to_num(G["cmd"])) != np.sign(np.nan_to_num(G["drv"])))
    for a, b in merge_runs([r for r in runs(on) if (r[1] - r[0]) / hz >= cc["min_s"]], int(cc["merge_s"] * hz)):
        sd = np.sign(np.nanmedian(G["drv"][a:b]))
        pe = min(b + int(cc["post_s"] * hz), n)
        yw = G["yaw"]; ymed = pd.Series(yw).rolling(int(5 * hz), center=True, min_periods=10).median().to_numpy()
        rt, rv = S.sig("rate_37") if make == "TOYOTA" else S.sig("angle_rate")
        ta, tb = g[b - 1], g[pe - 1]
        rm = (rt >= ta) & (rt <= ta + 2.0)
        revs = float(count_reversals(rt[rm], rv[rm], 90.0, 2.0).max()) if rm.sum() > 5 else 0.0
        out_c.append(dict(base, t=float(g[a]), t_end=float(g[b - 1]), dur_s=(b - a) / hz, on_frac=float(on[a:b].mean()),
                          drv_abs_max=nmax(np.abs(G["drv"][a:b])), cmd_abs_max=nmax(np.abs(G["cmd"][a:b])),
                          limit_frac=float(lim[a:b].mean()), driver_wins_frac=float(np.nanmean(np.sign(G["rate"][a:b]) == sd)),
                          rate_drv_dir_med=float(np.nanmedian(G["rate"][a:b] * sd)), ay_max_during=nmax(G["ay_abs"][a:b]),
                          post_rate_drv_dir_max=nmax(G["rate"][b:pe] * sd), post_yaw_dev_max=nmax(np.abs(yw[b:pe] - ymed[b:pe])),
                          post_angle_change=float(np.nanmax(G["angle"][b:pe] * sd) - G["angle"][b - 1] * sd) if pe > b else np.nan,
                          post_reversals_2s=revs, released_after=float(np.nanmin(G["req"][b:pe]) < 0.5) if pe > b else np.nan,
                          blinker_any=nmax(G["blinker"][max(a - hz_int(hz), 0):min(b + hz_int(hz), n)]),
                          **state_at(G, a), **safety(G, a, b, cfg)))
    # 時間方向の反転 (操舵): 指令の立ち上がりの後に、運転者の逆向きのトルク
    qn = int(cc["onset_quiet_s"] * hz); r0, r1 = int(cc["react_s"][0] * hz), int(cc["react_s"][1] * hz)
    cmd, drv = np.nan_to_num(G["cmd"]), np.nan_to_num(G["drv"])
    req = np.nan_to_num(G["req"]) > 0.5
    quiet_c = pd.Series(np.abs(cmd)).rolling(qn, min_periods=qn).max().to_numpy() <= cc["onset_cmd_quiet"]
    quiet_d = pd.Series(np.abs(drv)).rolling(qn, min_periods=qn).max().to_numpy() <= cc["drv_quiet"]
    req_q = pd.Series(req.astype(float)).rolling(qn, min_periods=qn).min().to_numpy() > 0.5
    last = -10**9
    thr = cc["onset_cmd_rise"] if make == "TOYOTA" else 100
    opp_thr = cc["drv_opp"] if make == "TOYOTA" else 100
    for i in range(qn, n - int(0.5 * hz) - 1):
        if i - last < 2 * hz or not (quiet_c[i - 1] and quiet_d[i - 1] and req_q[i - 1] and mov[i]):
            continue
        j = i + int(0.5 * hz)
        if abs(cmd[j]) < thr:
            continue
        s = np.sign(cmd[j]); last = i
        seg = drv[i + r0:min(i + r1 + 1, n)] * (-s)
        k = np.flatnonzero(seg >= opp_thr)
        out_r.append(dict(base, axis="steer", t=float(g[i]), adas_dir=float(s), limit_in_onset=float(lim[i:j + 1].any()),
                          reversed=float(k.size > 0), delay_s=float((k[0] + r0) / hz) if k.size else np.nan,
                          drv_opp_max=nmax(seg), **state_at(G, i), **safety(G, i, j, cfg)))
    # 時間方向の反転 (前後): ACC の指令の 1 s の変化の後に、運転者の逆向きのペダル
    ac = G["acc_cmd"]; ca = np.nan_to_num(G["ca"]) > 0.5
    br = np.nan_to_num(G["brake"]) > 0.5; gs = np.nan_to_num(G["gas"]) > cfg["p2"]["driver"]["gas_on"]
    last = -10**9
    for i in range(hz_int(hz), n - r1 - 1):
        if i - last < 3 * hz or not (ca[i] and mov[i]) or not np.isfinite(ac[i]) or not np.isfinite(ac[i - hz_int(hz)]):
            continue
        dlt = ac[i] - ac[i - hz_int(hz)]
        if abs(dlt) < cc["long_cmd_change"]:
            continue
        if br[i - hz_int(hz):i + 1].any() or gs[i - hz_int(hz):i + 1].any():
            continue
        last = i
        opp = br if dlt > 0 else gs
        k = np.flatnonzero(opp[i + r0:i + r1 + 1])
        lid = G["lead_id"][max(i - hz_int(hz), 0):i + r1]
        out_r.append(dict(base, axis="long", t=float(g[i]), adas_dir=float(np.sign(dlt)), cmd_change=float(dlt), cmd_now=float(ac[i]),
                          reversed=float(k.size > 0), delay_s=float((k[0] + r0) / hz) if k.size else np.nan,
                          lead_id_changed=float(np.unique(lid[np.isfinite(lid)]).size > 1),
                          **state_at(G, i), **safety(G, i, i + r1, cfg)))
    # 要求の切れの繰り返しと LKA の一時的な故障 (元の周期)
    t, rq = S.sig("steer_req_tx") if make == "TOYOTA" else S.sig("hca_req_tx")
    if t.size > 10:
        drops = []
        for a, b in runs(rq < 0.5):
            if a > 0 and b < rq.size and t[b] - t[a] < cc["req_gap_s"]:
                drops.append(t[a])
        drops = np.array(drops)
        k = 0
        while k < drops.size:
            e = k + 1
            while e < drops.size and drops[e] - drops[e - 1] <= cc["req_gap_s"]:
                e += 1
            if e - k >= 2:
                ia = int(np.clip(round(drops[k] * hz), 0, n - 1)); ib = int(np.clip(round(drops[e - 1] * hz), 0, n - 1))
                lt, lv = S.sig("lka_state")
                lm = (lt >= drops[k]) & (lt <= drops[e - 1] + 2.0)
                out_q.append(dict(base, kind="req_drop_repeat", t=float(drops[k]), t_end=float(drops[e - 1]), count=e - k,
                                  rate_max=nmax(np.abs(G["rate"][max(ia - hz_int(hz), 0):ib + hz_int(hz)])),
                                  lka_tmp_fault_2s=float(np.isin(lv[lm], cc["lka_tmp_fault"]).any()) if lm.any() else 0.0,
                                  **state_at(G, ia), **safety(G, ia, ib, cfg)))
            k = e
    if make == "TOYOTA":
        lt, lv = S.sig("lka_state")
        if lt.size > 1:
            f = np.isin(lv, cc["lka_tmp_fault"]).astype(float)
            for j in np.flatnonzero(np.diff(f) > 0.5):
                ia = int(np.clip(round(lt[j + 1] * hz), 0, n - 1))
                out_q.append(dict(base, kind="lka_tmp_fault", t=float(lt[j + 1]), t_end=float(lt[j + 1]), count=1,
                                  rate_max=nmax(np.abs(G["rate"][max(ia - hz_int(hz), 0):ia + 1])), lka_tmp_fault_2s=1.0,
                                  **state_at(G, ia), **safety(G, ia, ia, cfg)))


def hz_int(hz):
    return int(round(hz))


# ---------------------------------------------------------------- 比べる時刻
def ctrl_items(S: Seg, G, make, base, cfg, idx, out):
    cc = cfg["p2"]["conflict"]; hz = cfg["p2"]["grid_hz"]; n = G["g"].size
    r0, r1 = int(cc["react_s"][0] * hz), int(cc["react_s"][1] * hz)
    drv = np.nan_to_num(G["drv"]); qn = int(cc["onset_quiet_s"] * hz)
    br = np.nan_to_num(G["brake"]) > 0.5; gs = np.nan_to_num(G["gas"]) > cfg["p2"]["driver"]["gas_on"]
    for i in idx:
        row = dict(base, t=float(G["g"][i]), **state_at(G, i), **safety(G, i, i, cfg))
        w = int(cfg["p2"]["bus"]["state_window_s"] * hz); ia, ib = max(i - w, 0), min(i + w + 1, n)
        row.update({f"chg_{k}": float(np.nanmax(G[k][ia:ib]) != np.nanmin(G[k][ia:ib])) if np.isfinite(G[k][ia:ib]).any() else np.nan
                    for k in ("ca", "req", "lka", "op", "brake")})
        # 操舵の反転の比べる相手: 要求中・運転者が静かな時刻で、向きを乱数で決めたときの逆向きのトルク
        if i >= qn and i + r1 < n:
            quiet = np.nanmax(np.abs(drv[i - qn:i])) <= cc["drv_quiet"]
            s = 1.0 if (int(G["g"][i] * 1000) % 2 == 0) else -1.0
            seg = drv[i + r0:i + r1 + 1] * (-s)
            row.update(c_steer_quiet=float(quiet), c_steer_rev=float((seg >= (cc["drv_opp"] if make == "TOYOTA" else 100)).any()))
            pre = br[i - hz_int(hz):i + 1].any() or gs[i - hz_int(hz):i + 1].any()
            row.update(c_long_ok=float(not pre), c_brake_after=float(br[i + r0:i + r1 + 1].any()), c_gas_after=float(gs[i + r0:i + r1 + 1].any()))
        out.append(row)


# ---------------------------------------------------------------- §8.5
def sec85(S: Seg, G, make, base, out):
    if make != "TOYOTA":
        t, v = S.sig("abs_active")
        out.append(dict(base, abs_rises=int((np.diff(v) > 0.5).sum()) if t.size > 1 else 0))
        return
    r = dict(base)
    for nm in ("vsc_m", "abs"):
        t, v = S.sig(nm)
        r[f"{nm}_rises"] = int((np.diff(v) > 0.5).sum()) if t.size > 1 else 0
        r[f"{nm}_on_frac"] = float(v.mean()) if t.size else np.nan
        if nm == "vsc_m" and t.size and v.mean() > 0:
            on = hold(t, v, G["g"], 0.2) > 0.5
            r["vsc_m_brake_frac"] = float(np.nanmean(G["brake"][on] > 0.5)) if on.any() else np.nan
            r["vsc_m_dec_mean"] = float(np.nanmean(G["dec"][on])) if on.any() else np.nan
            r["vsc_m_spd_mean"] = float(np.nanmean(G["spd"][on] * 3.6)) if on.any() else np.nan
    out.append(r)


# ---------------------------------------------------------------- 本体
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--p1", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / a.config)); p2 = cfg["p2"]
    p1 = REPO / a.p1; out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    segs = pd.read_csv(p1 / "segments.csv", low_memory=False)
    segs = segs[segs.status.astype(str).str.startswith("ok")]
    if a.limit:
        segs = pd.concat([segs[segs.make == "TOYOTA"].head(a.limit), segs[segs.make == "VW"].head(max(1, a.limit // 4))])
    rng = np.random.default_rng(p2["seed"])
    L = {k: [] for k in ("bus", "tx", "act", "vctrl", "sp", "pg", "pgs", "drv", "conf", "rev", "req", "spec", "man", "ctrl", "s85")}
    t0 = time.time()
    for k, r in enumerate(segs.itertuples(index=False)):
        f = p1 / r.file
        if not f.exists():
            continue
        S = Seg(f)
        if S.dur < 5:
            continue
        base = dict(idx=r.idx, make=r.make, key=r.key, dongle=r.dongle, seg=r.seg, panda_type=getattr(r, "panda_type", ""), harness=getattr(r, "harness", ""))
        G = context_grid(S, r.make, cfg)
        mov = np.flatnonzero(G["spd"] * 3.6 >= p2["moving_kmh"])
        idx = np.sort(rng.choice(mov, size=min(p2["ctrl_per_segment"], mov.size), replace=False)) if mov.size else np.empty(0, int)
        bus_events(S, G, base, cfg, L["bus"], L["tx"])
        voltage_items(S, G, r.make, base, cfg, L["act"], L["vctrl"], L["sp"], rng, idx)
        if r.make == "VW":
            vw_pgen(S, G, base, cfg, L["pg"], L["pgs"])
        driver_items(S, G, r.make, base, cfg, L["drv"])
        conflict_items(S, G, r.make, base, cfg, L["conf"], L["rev"], L["req"], L["spec"], L["man"])
        ctrl_items(S, G, r.make, base, cfg, idx, L["ctrl"])
        sec85(S, G, r.make, base, L["s85"])
        if (k + 1) % 500 == 0:
            print(f"{k + 1}/{len(segs)} {(time.time() - t0) / 60:.1f} min", flush=True)
    names = dict(bus="bus_events", tx="bus_txlost", act="volt_act", vctrl="volt_ctrl", sp="volt_spikes", pg="vw_pgen", pgs="vw_pgen_seg",
                 drv="drv_events", conf="conflict_events", rev="reversal_events", req="req_events", spec="op_spec_seg", man="manual_base",
                 ctrl="ctrl_times", s85="sec85_seg")
    for k, v in L.items():
        pd.DataFrame(v).to_csv(out / f"{names[k]}.csv", index=False)
    print(f"done {len(segs)} segments in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
