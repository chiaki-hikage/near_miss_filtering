#!/usr/bin/env python3
"""電気・電子系の一次抽出の改善版 (標本 6,066 本での実装と検証)。rlog は読まない。

  uv run python scripts/electrical/stage1_screen.py --config configs/electrical/stage1.yaml --out out/electrical/<run>

計画: docs/electrical_full_plan.md §2 (2 つの経路: 安全の余裕 / 機能の異常・喪失)。設定: configs/electrical/stage1.yaml
1. P1 の特徴量 (seg/*.npz) を 1 回ずつ読み、ACC の項目 (必要減速度・上限への到達・上書き・割り込み・故障) と、
   運転者の操作で説明できない制御の機能の変化 (fchg) の時刻を出す
2. 既存の P2 (r50) などの事象の表に、現象ごとの規則を当てる (電圧・負荷は印の後 window_s の fchg を条件にする)
3. 項目ごとの抽出率・和集合・既知の事象の捕捉・境の近くの除外の一覧・処理時間を出す
出力: events_all.csv (印の候補と規則の判定、境の近く)、fchg_events.csv、seg_stats.csv、item_rates.csv、union_rates.csv、
      known_capture.csv、near_threshold.csv、timing.csv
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
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from near_miss import headway as H  # noqa: E402
from electrical.additional_screen import Seg, context_grid, hold, runs, merge_runs, nmax, nmin  # noqa: E402,F401

TYPES = ("a", "b", "c")


# ---------------------------------------------------------------- 格子の上の補助
def persist_runs(mask, n_min, gap_n):
    """mask の続き (n_min 刻み以上) を、間が gap_n 刻み以内ならまとめて返す。"""
    rr = [(a, b) for a, b in runs(mask) if b - a >= n_min]
    return merge_runs(rr, gap_n)


def trailing_any(x, n):
    """x (0/1) が過去 n 刻みのどこかで 1 だったか。"""
    return pd.Series(np.nan_to_num(x, nan=0.0)).rolling(n, min_periods=1).max().to_numpy() > 0.5


# ---------------------------------------------------------------- 1. P1 の特徴量から
def acc_grid(S: Seg, G, make, cfg, hz):
    """ACC の項目に要る格子の量を G に足す。"""
    A = cfg["acc"]; M = cfg["lead_config_metrics"]; g = G["g"]
    h = lambda n, age=0.25: hold(*S.sig(n), g, age)  # noqa: E731
    G["mov"] = G["spd"] * 3.6 >= A["moving_kmh"]
    if make == "TOYOTA":
        G["act"] = G["ca"] == 1
        gr = h("gas_released")     # PCM_CRUISE の GAS_RELEASED (0 でアクセルが踏まれている。PCM の判断)
        G["gas_on"] = np.where(np.isfinite(gr), gr == 0, G["gas"] > cfg["screen"]["p2"]["driver"]["gas_on"])
        G["gas_src"] = "gas_released" if np.isfinite(gr).any() else "pedal"   # 無い本はペダルの値に戻る (制御の状態ではない。physics-reviewer #7)
        G["acc_braking"] = h("acc_braking"); G["acc_faulted"] = h("acc_faulted", 1.0)
        G["cmd_src"] = G["acc_src"]
    else:
        st = h("tsk_status"); G["tsk"] = st
        G["act"] = np.isin(st, A["vw_tsk"]["active"])
        G["gas_on"] = np.isin(st, A["vw_tsk"]["override"])           # 制御の状態での上書き
        G["gas_src"] = "tsk_status"
        G["acc_braking"] = np.full(g.size, np.nan); G["acc_faulted"] = np.isin(st, A["vw_tsk"]["fault"]).astype(float)
        G["cmd_src"] = "acc_cmd_tx" if S.has("acc_cmd_tx") else "acc_cmd_2"
    G["act_recent"] = trailing_any(G["act"].astype(float), int(A["active_lookback_s"] * hz))
    d, vr, v = G["lead_d"], G["lead_v"], G["spd"]
    if np.isfinite(d).any():
        n_s = int(round(M["smooth_s"] * hz))
        b_raw = H.lead_decel(v, vr, hz, n_s)
        bc = A["b_clean"]
        # 跳びは距離だけで見る (追跡の番号は同じ物体でも付け直されるので使わない: S036 で本物の急減速を落とした 2026-12-16)
        b_cl = H.clean_lead_decel(b_raw, d, None, hz, bc["cap"], bc["jump_m"], bc["excl_s"], bc["persist_s"])
        G["a_raw"] = H.required_decel_tau(v, vr, d, np.nan_to_num(b_raw), M["d0_m"], 0.0)
        G["a_clean"] = H.required_decel_tau(v, vr, d, np.nan_to_num(b_cl), M["d0_m"], 0.0)
        G["a_b0"] = H.required_decel_tau(v, vr, d, np.zeros(g.size), M["d0_m"], 0.0)
        G["a_star"] = np.fmax(G["a_clean"], G["a_b0"])
        G["thw"] = np.where(G["mov"], d / np.maximum(v, 0.1), np.nan)
        if "lead_any_d" in S.d:          # 止まった物も含む前方の物 (v2 の acc_static)
            lt = float(S.d["lead_t0"]) + np.arange(S.d["lead_any_d"].size) * float(S.d["lead_dt"])
            G["any_d"] = hold(lt, S.d["lead_any_d"].astype(float), g, 0.1); G["any_v"] = hold(lt, S.d["lead_any_v"].astype(float), g, 0.1)
    else:
        for k in ("a_raw", "a_clean", "a_b0", "a_star", "thw"):
            G[k] = np.full(g.size, np.nan)


def ev_metrics(G, ia, ib, hz, ctx_s=3.0):
    n = int(ctx_s * hz); a, b = max(ia - n, 0), min(ib + n, G["g"].size)
    return dict(spd_kmh=float(G["spd"][ia] * 3.6), a_star_max=nmax(G["a_star"][a:b]), a_clean_max=nmax(G["a_clean"][a:b]),
                a_b0_max=nmax(G["a_b0"][a:b]), a_raw_max=nmax(G["a_raw"][a:b]), cmd_min=nmin(G["acc_cmd"][a:b]),
                thw_min=nmin(G["thw"][a:b]), decel_max=nmax(G["dec"][a:b]), brake_any=float(np.nanmax(G["brake"][a:b], initial=0) > 0.5),
                act_at=float(G["act"][ia]), acc_braking_max=nmax(G["acc_braking"][a:b]))


def acc_items(S, G, make, base, cfg, hz):
    """ACC の項目の事象 (印の候補 + 規則の判定 + 境の近く)。"""
    A = cfg["acc"]; out = []; gap = int(A["merge_gap_s"] * hz); g = G["g"]

    def add(item, typ, path, ia, ib, flagged, near, score, **kw):
        out.append(dict(base, item=item, type=typ, path=path, t=float(g[ia]), t_end=float(g[min(ib, g.size) - 1]), flagged=bool(flagged),
                        near=bool(near and not flagged), score=score, **ev_metrics(G, ia, ib, hz), **kw))
    ok = G["mov"] & G["act_recent"]
    # 必要減速度が上限を越える (余裕の経路)
    if np.isfinite(G["a_star"]).any():
        n_p = int(A["need_persist_s"] * hz)
        for ia, ib in persist_runs(ok & (np.nan_to_num(G["a_star"]) >= A["need_near"]), n_p, gap):
            fl = bool(persist_runs(np.nan_to_num(G["a_star"][ia:ib]) >= A["need_thr"], n_p, 0))
            # 瞬間に上限を越え、運転者がブレーキを踏んだ (ACC で足りずに運転者が補った。S036 のように継続が短い場面を拾う)
            # 運転者のブレーキの始まりは、越えの始まりの −pre 〜 +post s に限る (越えが先。physics-reviewer #4)
            ex = np.flatnonzero(np.nan_to_num(G["a_star"][ia:ib]) >= A.get("need_brake_thr", A["need_thr"])); bo = np.nan
            if ex.size:
                ie = ia + ex[0]; br = np.nan_to_num(G["brake"]) > 0.5
                on = np.flatnonzero(br[1:] & ~br[:-1]) + 1
                if br[max(ie - int(A["need_brake_pre_s"] * hz), 0)]:
                    on = on[on > ie]          # 越えの前から踏んでいたものは数えない
                on = on[(on >= ie - int(A["need_brake_pre_s"] * hz)) & (on <= ie + int(A["need_brake_post_s"] * hz))]
                if on.size:
                    bo = float((on[0] - ie) / hz)
            fl = fl or np.isfinite(bo)
            cm = nmin(G["acc_cmd"][max(ia - int(1 * hz), 0):min(ib + int(1 * hz), g.size)])
            kind = "limit_reached" if np.isfinite(cm) and cm <= -3.45 else "lag" if np.isfinite(cm) and cm > -3.0 else "near_limit"   # physics-reviewer v2 要6
            add("acc_need", "b", "margin", ia, ib, fl, True, nmax(G["a_star"][ia:ib]), brake_onset_rel=bo, need_kind=kind)
        # 跳びの除去の前の b でだけ越える (除去で落ちたもの。境の近くの一覧に出す)
        for ia, ib in persist_runs(ok & (np.nan_to_num(G["a_raw"]) >= A["need_thr"]) & (np.nan_to_num(G["a_star"]) < A["need_near"]), n_p, gap):
            add("acc_need", "b", "margin", ia, ib, False, True, nmax(G["a_raw"][ia:ib]), why_near="removed_by_clean")
    # 指令の上限への到達 (機能の経路。上限は確認できた車種・制御だけ)
    lim = A["limit"].get(make)
    if make == "VW" and G["cmd_src"] == "acc_cmd_tx":
        lim = A["limit_vw_openpilot"]
    if lim is not None and np.isfinite(G["acc_cmd"]).any():
        n_p = int(A["cmd_limit_persist_s"] * hz)
        for ia, ib in persist_runs(G["mov"] & G["act"] & (np.nan_to_num(G["acc_cmd"], nan=0) <= lim + A["cmd_limit_tol"] + 0.5), n_p, gap):
            fl = bool(persist_runs(np.nan_to_num(G["acc_cmd"][ia:ib], nan=0) <= lim + A["cmd_limit_tol"], n_p, 0))
            add("acc_cmd_limit", "b", "function", ia, ib, fl, True, nmin(G["acc_cmd"][ia:ib]), limit=lim)
    # 上書き (型 c、余裕の経路)。制御の状態: ACC の作動中のアクセル (トヨタ GAS_RELEASED、VW TSK_Status = 4)
    O = A["override"]; n_p = int(O["gas_persist_s"] * hz); n_i = int(O["brake_intent_s"] * hz)
    raw = [(ia, ib) for ia, ib in runs(G["mov"] & G["act"] & G["gas_on"]) if ib - ia >= n_p]
    # 踏み込みごとに、直前の指令で ACC の減速の意図を見てから、まとめる (S041 のような短い踏み込みの繰り返しを 1 つにする)
    keep = [(ia, ib) for ia, ib in raw if nmin(G["acc_cmd"][max(ia - n_i, 0):ia + 1]) <= O["brake_intent_cmd"] * 0.8]
    for ia, ib in merge_runs(keep, gap):
        intent = min(nmin(G["acc_cmd"][max(a - n_i, 0):a + 1]) for a, b in keep if ia <= a < ib)
        n_rep = sum(1 for a, b in keep if ia <= a < ib)
        thw, ar = nmin(G["thw"][ia:ib]), nmax(G["a_star"][ia:ib])
        margin = (np.isfinite(thw) and thw <= O["thw_max_s"]) or (np.isfinite(ar) and ar >= O["a_req_min"])
        lead_obs = bool(np.isfinite(G["lead_d"][ia:ib]).any())
        fl = intent <= O["brake_intent_cmd"] and (margin or (make == "VW"))    # VW は先行車の距離が取れないので、余裕の条件を課せない
        add("acc_override", "c", "margin", ia, ib, fl, True, intent, intent_cmd=intent, n_presses=n_rep, gas_src=G["gas_src"], lead_observable=lead_obs,
            cmd_during_max=nmax(G["acc_cmd"][ia:ib]))
    # 割り込み (型 b の候補。応答の評価は二次)
    C = A["cutin"]
    if np.isfinite(G["lead_d"]).any():
        d, li = G["lead_d"], G["lead_id"]
        k = int(C["id_pair_n"]); n = d.size
        idc = np.zeros(n, bool); idc[1:] = np.isfinite(li[1:]) & np.isfinite(li[:-1]) & (li[1:] != li[:-1])
        idn = pd.Series(idc.astype(float)).rolling(2 * k + 1, center=True, min_periods=1).max().to_numpy() > 0.5   # 番号の変化を ±k 刻みで対に
        dp = np.r_[np.nan, d[:-1]]
        drop = np.isfinite(d) & np.isfinite(dp) & ((dp - d >= C["d_drop_m"]) | ((dp - d) >= C["d_drop_frac"] * dp)) & idn
        appear = np.isfinite(d) & ~np.isfinite(dp)       # 先行車なしからの出現 (physics-reviewer #1)
        B = C.get("brake_alt"); br = np.nan_to_num(G["brake"]) > 0.5
        bon = np.flatnonzero(br[1:] & ~br[:-1]) + 1
        for j in np.flatnonzero(drop | appear):
            if j == 0 or not ok[j]:
                continue
            on = bon[(bon >= j - int(B["pre_s"] * hz)) & (bon <= j + int(B["post_s"] * hz))] if B else np.empty(0, int)
            kind = "appear" if appear[j] else "drop"
            spd_ref = G["spd"][on[0]] if on.size else G["spd"][j]     # v2: 運転者が先に制動したときは、制動の始まりの車速で見る
            if spd_ref * 3.6 < C["min_kmh"]:
                continue
            thw = d[j] / max(G["spd"][j], 0.1); ap = nmax(G["a_star"][j:j + int(C["post_s"] * hz)])
            ab0 = nmax(G["a_b0"][j:j + int(C["post_s"] * hz)])
            fl = thw <= C["thw_new_max_s"] and np.isfinite(ap) and ap >= C["a_req_min"]
            nr = (thw <= C["thw_new_max_s"] * 1.3) and np.isfinite(ap) and ap >= C["a_req_near"]
            bo_rel = np.nan
            prior_none = not np.isfinite(d[max(j - int(1.0 * hz), 0):j]).any()
            if B and on.size and (kind == "drop" or prior_none):   # v2: 運転者が先に制動した割り込み (M046)。出現は前 1 s に先行車が無いときだけ (physics-reviewer v2 要3)
                dm = nmax(G["dec"][min(on[0], j):j + int(C["post_s"] * hz)])
                if thw <= B["thw_max_s"] and dm >= B["decel"]:
                    fl = True; bo_rel = float((on[0] - j) / hz)
            ib0 = on[0] if on.size else j
            kw_b = dict(brake_onset_rel=bo_rel, thw_at_brake_spd=float(d[j] / max(G["spd"][ib0], 0.1)),
                        cmd_min_pre_brake=nmin(G["acc_cmd"][max(ib0 - int(1 * hz), 0):ib0 + 1]),
                        any_d_before=float(G["any_d"][j - 1]) if "any_d" in G else np.nan)
            add("acc_cutin", "b", "margin", j, j + 1, fl, nr, ap, thw_new=thw, a_star_post=ap, a_b0_post=ab0, cut_kind=kind,
                d_before=float(d[j - 1]), d_after=float(d[j]), **kw_b)
    # v2: 止まった物を含む前方の物への接近 (一次は動く先行車だけだった。見逃しの確認 M012・M017・M039・M043・M053)
    if "static" in A and "any_d" in G:
        St = A["static"]; v = G["spd"]; dd, vv = G["any_d"], G["any_v"]
        T = np.where(np.isfinite(dd) & (vv < -0.1) & (v >= 5.0), dd / np.maximum(-vv, 0.1), np.nan)
        m = ok & (np.nan_to_num(T, nan=99) <= St["ttc_s"]) & (v * 3.6 >= St["min_kmh"])
        for ia, ib in persist_runs(m, int(St["persist_s"] * hz), gap):
            w = slice(max(ia - int(St["pre_s"] * hz), 0), min(ib + int(St["post_s"] * hz), g.size))
            dm = nmax(G["dec"][w])
            kmin = ia + int(np.nanargmin(np.where(np.isfinite(T[ia:ib]), T[ia:ib], np.inf)))
            vk = float(v[kmin]); dk = float(dd[kmin]); yaw = np.deg2rad(G["yaw"][kmin]) if np.isfinite(G["yaw"][kmin]) else np.nan
            br = np.nan_to_num(G["brake"]) > 0.5; on = np.flatnonzero(br[1:] & ~br[:-1]) + 1; on = on[(on >= w.start) & (on < w.stop)]
            ibr = on[0] if on.size else w.stop
            add("acc_static", "b", "margin", ia, ib, dm >= St["decel"], dm >= St["decel_near"], nmin(T[ia:ib]), ttc_any_min=nmin(T[ia:ib]),
                d_any_min=nmin(dd[ia:ib]), dec_resp=dm, v_obj=float(vk + vv[kmin]), a_req_static=vk ** 2 / (2 * max(dk - 2.0, 0.5)),
                y_curv=float(yaw / max(vk, 0.1) * dk ** 2 / 2) if np.isfinite(yaw) else np.nan,       # 曲率の補正なしの横のずれ (physics-reviewer v2 要4。ヨーの符号は使わない量)
                cmd_min_pre_brake=nmin(G["acc_cmd"][w.start:ibr + 1]), driver_brake=bool(on.size))
    # v2: VW の ACC の作動中 (2 s 以内) の強い減速 (先行車の距離が取得できないので、自車の減速で拾う。見逃しの確認 M069〜M076)
    if "vw_decel" in A and make == "VW":
        Vd = A["vw_decel"]
        m = ok & (np.nan_to_num(G["dec"]) >= Vd["decel_near"]) & (G["spd"] * 3.6 >= Vd["min_kmh"])
        for ia, ib in persist_runs(m, int(Vd["persist_s"] * hz), gap):
            fl = bool(persist_runs(np.nan_to_num(G["dec"][ia:ib]) >= Vd["decel"], int(Vd["persist_s"] * hz), 0))
            st0 = G["tsk"][max(ia - int(2 * hz), 0):ib]
            add("vw_acc_decel", "b", "margin", ia, ib, fl, True, nmax(G["dec"][ia:ib]), type_note="b?",   # 現象の根拠が無い (physics-reviewer v2 要5)
                tsk_states=" ".join(str(int(x)) for x in pd.unique(st0[np.isfinite(st0)])))
    return out


def sat_items(S, G, make, base, cfg, hz):
    """v2: 操舵の指令の飽和 (トヨタ・VW)。余裕の指標は飽和の後 post_s までを含めて見る (飽和の区間の中だけで見ると、解除の後の
    横加速度・運転者のトルクの山を落とす: 見逃しの確認 M010・M021・M027・M059・M068)。r27 の表の代わり (rlog を読まない)。"""
    Sa = cfg.get("sat_steer")
    if not Sa or make not in Sa["limit"]:
        return []
    g = G["g"]; out = []
    lim = Sa["limit"][make]; req = np.nan_to_num(G["req"]) >= 0.5
    m = req & (np.abs(np.nan_to_num(G["cmd"])) >= Sa["frac"] * lim) & (G["spd"] * 3.6 >= Sa["min_kmh"])
    for ia, ib in persist_runs(m, int(Sa["min_s"] * hz), int(Sa["merge_s"] * hz)):
        w = slice(ia, min(ib + int(Sa["post_s"] * hz), g.size))
        ay, dv = nmax(G["ay_abs"][w]), nmax(np.abs(G["drv"][w]))
        thr_d = Sa["drv"][make] if isinstance(Sa["drv"], dict) else Sa["drv"]; thr_dn = Sa["drv_near"][make] if isinstance(Sa["drv_near"], dict) else Sa["drv_near"]
        fl = (ay >= Sa["ay"]) or (dv >= thr_d); nr = (ay >= Sa["ay_near"]) or (dv >= thr_dn)
        cs = np.sign(np.nanmedian(G["cmd"][ia:ib])); dd_ = G["drv"][w]; kd = int(np.nanargmax(np.abs(dd_))) if np.isfinite(dd_).any() else None
        same = (np.sign(dd_[kd]) == cs) if kd is not None else np.nan       # 運転者のトルクが指令と同じ向き (補った) か逆 (上書き)。符号の取り決めは未確認 (signal-verify)
        ka = int(np.nanargmax(G["ay_abs"][w])) if np.isfinite(G["ay_abs"][w]).any() else None
        out.append(dict(base, item="sat_steer", type="b", path="margin", t=float(g[ia]), t_end=float(g[min(ib, g.size) - 1]), flagged=bool(fl),
                        near=bool(nr and not fl), score=ay, spd_kmh=float(G["spd"][ia] * 3.6), sat_s=float((ib - ia) / hz), ay_post_max=ay,
                        drv_post_max=dv, limit=lim, ay_in_sat=nmax(G["ay_abs"][ia:ib]), drv_same_sign=same,
                        t_ay_peak_rel=float(ka / hz) if ka is not None else np.nan, yaw_v_ay=nmax(np.abs(np.deg2rad(G["yaw"][w]) * G["spd"][w]))))
    return out


def fchg_items(S, G, make, base, cfg, hz):
    """運転者の操作で説明できない制御の機能の変化の時刻。"""
    F = cfg["function_change"]; w = int(F["explain_s"] * hz); g = G["g"]; out = []
    drv = (np.nan_to_num(G["brake"]) > 0.5) | G["gas_on"] | (np.nan_to_num(G["gas"]) > cfg["screen"]["p2"]["driver"]["gas_on"])
    for nm in ("cancel_req_tx", "cancel_req_cam", "cancel_req_bus0", "gra_cancel", "gra_main"):
        if S.has(nm):
            drv |= np.nan_to_num(hold(*S.sig(nm), g, 0.25)) >= 0.5
    drv_near = pd.Series(drv.astype(float)).rolling(2 * w + 1, center=True, min_periods=1).max().to_numpy() > 0.5
    low = G["spd"] * 3.6 < 5

    def edges(x, val_from, val_to):
        x = np.asarray(x, float); return np.flatnonzero(np.isin(x[:-1], val_from) & np.isin(x[1:], val_to)) + 1
    act = G["act"].astype(float)
    for j in edges(act, [1], [0]):
        if G["mov"][j] and not drv_near[j] and not low[j]:
            out.append(dict(base, kind="acc_off_unexplained", t=float(g[j])))
    for j in edges(G["acc_faulted"], [0], [1]):
        if G["mov"][j]:
            out.append(dict(base, kind="acc_fault", t=float(g[j])))
    if make == "TOYOTA":
        lk = G["lka"]; tf = F["lka_tmp_fault"]
        for j in np.flatnonzero(~np.isin(lk[:-1], tf) & np.isin(lk[1:], tf) & np.isfinite(lk[:-1])) + 1:
            if G["mov"][j]:
                out.append(dict(base, kind="lka_fault", t=float(g[j])))
    for j in edges(G["op"], [1], [0]):
        if G["mov"][j] and not drv_near[j]:
            out.append(dict(base, kind="op_disallow", t=float(g[j])))
    return out


def seg_stats(G, base, hz):
    m = G["mov"]
    return dict(base, mov_s=float(m.sum() / hz), act_s=float((m & G["act"]).sum() / hz),
                lead_act_s=float((m & G["act"] & np.isfinite(G["lead_d"])).sum() / hz),
                has_acc_cmd=bool(np.isfinite(G["acc_cmd"]).any()), cmd_src=G["cmd_src"])


def pass_npz(cfg, segs, hz):
    rows_e, rows_f, rows_s, tim = [], [], [], []
    for r in segs.itertuples(index=False):
        t0 = time.perf_counter(); S = Seg(r.path)
        if S.dur < 5:
            continue
        t1 = time.perf_counter(); G = context_grid(S, r.make, cfg["screen"]); acc_grid(S, G, r.make, cfg, hz)
        base = dict(make=r.make, key=r.key, seg=r.seg, pop=r.pop)
        t2 = time.perf_counter(); rows_e += acc_items(S, G, r.make, base, cfg, hz); rows_e += sat_items(S, G, r.make, base, cfg, hz)
        t3 = time.perf_counter(); rows_f += fchg_items(S, G, r.make, base, cfg, hz)
        t4 = time.perf_counter(); rows_s.append(seg_stats(G, base, hz))
        tim.append(dict(seg=r.seg, pop=r.pop, load_s=t1 - t0, grid_s=t2 - t1, acc_s=t3 - t2, fchg_s=t4 - t3))
    return pd.DataFrame(rows_e), pd.DataFrame(rows_f), pd.DataFrame(rows_s), pd.DataFrame(tim)


# ---------------------------------------------------------------- 2. 既存の表に規則を当てる
def near_fchg(E, F, win, to_end=False):
    """各事象の ±win s に、同じ本の機能の変化があるか (fchg 列と、その種類)。to_end (v2.3) なら、後ろの端を t_end + win[1] にする (長さのある事象)"""
    E = E.copy(); E["fchg"] = 0; E["fchg_kinds"] = ""
    if F.empty:
        return E
    by = {s: g for s, g in F.groupby("seg")}
    te_ = E["t_end"] if (to_end and "t_end" in E) else E.t
    for i, (s, t, te) in enumerate(zip(E.seg, E.t, te_)):
        g = by.get(s)
        if g is None:
            continue
        m = ((g.t - t) >= win[0]) & ((g.t - te) <= win[1])
        if m.any():
            E.iat[i, E.columns.get_loc("fchg")] = 1; E.iat[i, E.columns.get_loc("fchg_kinds")] = ",".join(sorted(set(g.kind[m])))
    return E


def table_items(cfg, F, pop="sample"):
    p2 = REPO / cfg["p2_dir"]; out, tim = [], []
    for T in cfg["tables"]:
        t0 = time.perf_counter()
        try:     # v2.3: dir がある表は、その run から読む (標本調査だった行の事象の表 extra_rows_screen.py)
            E = pd.read_csv((REPO / T["dir"] if "dir" in T else p2) / T["file"], low_memory=False).query(T["base"])
        except pd.errors.EmptyDataError:     # 該当の無い表 (列も無い)。件数 0 として記録する
            tim.append(dict(stage="rules", item=T["id"], s=time.perf_counter() - t0, n_marks=0)); continue
        E = near_fchg(E, F, cfg["function_change"]["window_s"], T.get("fchg_to_end", False))
        eng = T.get("engine")      # v2.3: 文字列の列 (fchg_kinds) を規則に使う表は python (無ければ pandas の既定)
        fl = E.eval(T["rule"], engine=eng).astype(bool); nr = E.eval(T["near"], engine=eng).astype(bool) & ~fl
        out.append(pd.DataFrame(dict(make=E.make, key=E.key, seg=E.seg, pop=pop, item=T["id"], type=T["type"], path=T["path"], t=E.t,
                                     t_end=E.get("t_end", E.t), flagged=fl, near=nr, score=E[T["score"]], fchg_kinds=E.fchg_kinds)))
        tim.append(dict(stage="rules", item=T["id"], s=time.perf_counter() - t0, n_marks=len(E)))
    for k, T in cfg["other_tables"].items():
        t0 = time.perf_counter()
        E = pd.read_csv(REPO / T["file"], low_memory=False).query(T["base"])
        t = E["t"] if "t" in E else E["t_start"]
        fl = E.eval(T["rule"]).astype(bool) if "rule" in T else pd.Series(True, index=E.index)
        nr = (E.eval(T["near"]).astype(bool) & ~fl) if "near" in T else pd.Series(False, index=E.index)
        out.append(pd.DataFrame(dict(make=E.make, key=E.key, seg=E.seg, pop=pop, item=k, type=T["type"], path=T["path"], t=t,
                                     t_end=E.get("t_end", t), flagged=fl, near=nr, score=np.nan, fchg_kinds="")))
        tim.append(dict(stage="rules", item=k, s=time.perf_counter() - t0, n_marks=len(E)))
    return pd.concat(out, ignore_index=True), pd.DataFrame(tim)


# ---------------------------------------------------------------- 3. 評価
DENOM = {  # 項目ごとの分母 (信号を観測できる標本の本)。seg_stats と P1 の segments.csv の n_* から
    "acc_need": "lead_act", "acc_cutin": "lead_act", "acc_cmd_limit": "acc_cmd", "acc_override": "acc_act",
    "conflict": "TOYOTA", "reversal_steer": "all", "reversal_long": "all", "req_lka": "all", "bus_load": "all",
    "volt_dip": "tres_vw", "volt_spike": "tres_vw", "vw_pgen": "VW", "driver_rep": "all", "sat_steer": "sat", "can_loss": "all",
    "fchg_acc_fault": "all", "acc_static": "toyota_acc", "vw_acc_decel": "vw_acc",
}


def denominators(St, P1, pop="sample"):
    s = St[St["pop"] == pop]
    return {"all": set(P1.seg), "TOYOTA": set(P1.seg[P1.make == "TOYOTA"]), "VW": set(P1.seg[P1.make == "VW"]),
            "tres_vw": set(P1.seg[(P1.panda_type == "tres") | (P1.make == "VW")]),
            "tres": set(P1.seg[P1.panda_type == "tres"]),     # v2.3: VW の dos の panda も電圧が読めない (2026-12-18)。tres_vw は v2.2 までの写しのため残す
            "lead_act": set(s.seg[s.lead_act_s >= 1]), "acc_act": set(s.seg[s.act_s >= 1]), "acc_cmd": set(s.seg[s.has_acc_cmd & (s.act_s >= 1)]),
            "sat": set(P1.seg[P1.make.isin(["TOYOTA", "VW"])]),
            "toyota_acc": set(s.seg[(s.act_s >= 1) & (s.make == "TOYOTA")]), "vw_acc": set(s.seg[(s.act_s >= 1) & (s.make == "VW")])}


def observable(E, D, pop):
    """印を、その項目の信号を観測できる本 (分母 DENOM) にそろえる (2026-12-17 v2.2)。
    それまでは率の分母だけが観測できる本で、印は全本に立っていた (dos の電圧は電池の電圧として読めないのに、落ち込みの印が 10 本に立った)。
    元の印は flagged_raw に残す。母集団の外 (known_full) の行は変えない"""
    E = E.copy(); E["flagged_raw"] = E.flagged
    obs = pd.Series(True, index=E.index)
    m = E["pop"] == pop
    for it, idx in E[m].groupby("item").groups.items():
        obs.loc[idx] = E.loc[idx, "seg"].isin(D[DENOM.get(it, "all")])
    E["observable"] = obs
    E["flagged"] = E.flagged.astype(bool) & obs
    return E


def rates(E, D, mov_s, n_all, pop="sample"):
    """項目ごと・車種ごとの率。分子は分母の本の集合と交わす (physics-reviewer #9)。時間の率は走行の時間に対する印の数 (/h)。"""
    rows = []
    S = E[E["pop"] == pop]
    for (it, mk), g in list(S.groupby(["item", "make"])) + [((it, "ALL"), g) for it, g in S.groupby("item")]:
        den = D[DENOM.get(it, "all")]
        if mk != "ALL":
            den = den & D[mk]
        f = g[g.flagged & g.seg.isin(den)]
        rows.append(dict(item=it, make=mk, type=g.type.iloc[0], path=g.path.iloc[0], marks=len(g), flagged=len(f), near=int(g.near.sum()),
                         segs=f.seg.nunique(), denom=len(den), seg_rate=f.seg.nunique() / max(len(den), 1),
                         seg_rate_all=f.seg.nunique() / n_all, per_moving_h=len(f) / (mov_s / 3600)))
    return pd.DataFrame(rows).sort_values(["item", "make"])


def unions(E, n_all, pop="sample"):
    f = E[(E["pop"] == pop) & E.flagged]; rows = []
    for name, ty in [("a", "a"), ("b", "b"), ("c", "c"), ("abc", "abc"), ("abc+x", "abcx")]:
        s = f[f.type.isin(list(ty))].seg.nunique(); rows.append(dict(union=name, segs=s, rate=s / n_all))
    for p in ("margin", "function"):
        s = f[f.type.isin(TYPES) & (f.path == p)].seg.nunique(); rows.append(dict(union=f"abc_{p}", segs=s, rate=s / n_all))
    return pd.DataFrame(rows)


def known_cases(cfg):
    K = cfg["known_cases"]
    C = pd.read_csv(REPO / K["classes"]).merge(pd.read_csv(REPO / K["scenes"])[["scene_id", "seg", "t"]], on="scene_id", how="left")
    C = C[C.seg.notna()][["scene_id", "class", "seg", "t"]]
    r8 = pd.read_csv(REPO / K["r8_scenes"], low_memory=False); r8 = r8.rename(columns={r8.columns[0]: "scene"}).set_index("scene")
    ex = []
    for x in K["extra"]:
        if "r8" in x:
            ex.append(dict(scene_id=x["scene_id"], **{"class": x["class"]}, seg=r8.loc[x["r8"], "seg"].removesuffix("/s"),
                           t=float(r8.loc[x["r8"], "t0_from_seg_start"])))
        else:
            ex.append(dict(scene_id=x["scene_id"], **{"class": x["class"]}, seg=x["seg"], t=x["t"]))
    if "extra_ai" in K:     # v2: 見逃しの確認の AI の有力候補 (場面の本・時刻は r76 の scenes_key.csv)
        M = pd.read_csv(REPO / K["miss_scenes"]).set_index("scene")
        ex += [dict(scene_id=x["scene_id"], **{"class": x["class"]}, seg=M.loc[x["scene_id"], "seg"], t=float(M.loc[x["scene_id"], "t0"])) for x in K["extra_ai"]]
    return pd.concat([C, pd.DataFrame(ex)], ignore_index=True)


def capture(Kc, E, match_s, done):
    rows = []
    f = E[E.flagged]; n = E[E.near]
    for k in Kc.itertuples(index=False):
        hit = f[(f.seg == k.seg) & ((f.t - k.t).abs() <= match_s)]; nh = n[(n.seg == k.seg) & ((n.t - k.t).abs() <= match_s)]
        rows.append(dict(scene_id=k.scene_id, **{"class": k[1]}, seg=k.seg, t=k.t, captured=not hit.empty,
                         items=" ".join(sorted(set(hit.item))), near_items=" ".join(sorted(set(nh.item))),
                         seg_evaluated=k.seg in done))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--p1", default="", help="P1 の特徴量の run (省くと設定の p1_dirs.sample)。全量は r77 (segments.csv は merge_parts.py でまとめたもの)")
    ap.add_argument("--p2", default="", help="P2 の表の run (省くと設定の p2_dir)")
    ap.add_argument("--can-review", default="", help="通信の欠落のエピソードの表 (省くと設定の other_tables.can_loss.file)")
    ap.add_argument("--pop", default="sample", help="率を数える母集団の名前 (sample / full)")
    ap.add_argument("--no-known", action="store_true", help="標本の外の既知の場面の npz を足さない")
    a = ap.parse_args(); cfg = yaml.safe_load(open(REPO / a.config)); out = REPO / a.out
    if a.p2:
        cfg["p2_dir"] = a.p2
    if a.can_review:
        cfg["other_tables"]["can_loss"]["file"] = a.can_review
    if out.exists():
        raise SystemExit(f"{out} が既にある")
    out.mkdir(parents=True)
    cfg["screen"] = yaml.safe_load(open(REPO / cfg["screen_config"])); hz = cfg["screen"]["p2"]["grid_hz"]
    P = REPO / (a.p1 or cfg["p1_dirs"]["sample"]); POP = a.pop
    P1 = pd.read_csv(P / "segments.csv", low_memory=False); P1 = P1[P1.status.astype(str).str.startswith("ok")]
    segs = pd.DataFrame(dict(make=P1.make, key=P1.key, seg=P1.seg, path=[P / f for f in P1.file], pop=POP))
    Kc = known_cases(cfg)
    r8 = pd.read_csv(REPO / cfg["known_cases"]["r8_scenes"], low_memory=False)
    kn = []
    for d in ([] if a.no_known else cfg["p1_dirs"]["known_full"]):
        for f in sorted((REPO / d).glob("*.npz")):
            s = Kc[Kc.scene_id == f.stem]
            if len(s) and s.seg.iloc[0] not in set(P1.seg):
                kn.append(dict(make="TOYOTA", key="", seg=s.seg.iloc[0], path=f, pop="known_full"))
    segs = pd.concat([segs, pd.DataFrame(kn)], ignore_index=True)
    if a.limit:
        segs = pd.concat([segs[segs["pop"] == POP].head(a.limit), segs[segs["pop"] != POP]])
    t0 = time.perf_counter()
    Ea, F, St, Tm = pass_npz(cfg, segs, hz)
    t_pass = time.perf_counter() - t0
    Et, Tr = table_items(cfg, F[F["pop"] == POP] if len(F) else F, POP)
    if a.limit:
        Et = Et[Et.seg.isin(set(segs.seg))]
    fa = F[F.kind == "acc_fault"]
    Ef = pd.DataFrame(dict(make=fa.make, key=fa.key, seg=fa.seg, pop=fa["pop"], item="fchg_acc_fault", type="a", path="function", t=fa.t,
                           t_end=fa.t, flagged=True, near=False, score=np.nan))
    E = pd.concat([Ea, Et, Ef], ignore_index=True)
    P1s = P1[P1.seg.isin(set(segs.seg))]
    n_all = len(P1s); dur = float(P1s.dur_s.sum()) if "dur_s" in P1s else n_all * 60.0
    D = denominators(St, P1s, POP)
    for nm, X in cfg.get("extra_denoms", {}).items():     # v2.3: 観測できる本の一覧 (extra_rows_screen.py の observable.csv)
        O = pd.read_csv(REPO / X["file"], low_memory=False)
        D[nm] = set(O.seg[O[X["column"]].fillna(False).astype(bool)]) & set(P1s.seg)
    DENOM.update(cfg.get("denom_items", {}))              # v2.3: 項目の分母を設定で足す・変える (無ければ v2.2 と同じ)
    E = observable(E, D, POP)
    E.to_csv(out / "events_all.csv", index=False); F.to_csv(out / "fchg_events.csv", index=False); St.to_csv(out / "seg_stats.csv", index=False)
    Tm.to_csv(out / "timing_seg.csv", index=False)
    R = rates(E, D, float(St[St["pop"] == POP].mov_s.sum()), n_all, POP); R.to_csv(out / "item_rates.csv", index=False)
    U = unions(E, n_all, POP); U.to_csv(out / "union_rates.csv", index=False)
    C = capture(Kc, E, cfg["known_cases"]["match_s"], set(St.seg)); C.to_csv(out / "known_capture.csv", index=False)
    E[E.near].to_csv(out / "near_threshold.csv", index=False)
    ts = Tm[Tm["pop"] == POP]
    T = pd.DataFrame([dict(stage="npz_pass_total", item="", s=t_pass, n_marks=len(segs)),
                      *[dict(stage="npz_pass_mean_per_seg", item=c, s=float(ts[c].mean()), n_marks=len(ts)) for c in ("load_s", "grid_s", "acc_s", "fchg_s")]])
    pd.concat([T, Tr]).to_csv(out / "timing.csv", index=False)
    print(R.to_string(), U.to_string(), C.to_string(), sep="\n\n")


if __name__ == "__main__":
    main()
