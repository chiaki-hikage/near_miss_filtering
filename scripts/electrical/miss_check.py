#!/usr/bin/env python3
"""一次抽出 (r74) の見逃しの確認: 層別の無作為の確認と、一次と別の指標による濃縮。rlog は読まない。

  uv run python scripts/electrical/miss_check.py --config configs/electrical/stage1.yaml --out out/electrical/<run>

設定: configs/electrical/stage1.yaml の miss_check。計画: docs/electrical_full_plan.md §2.3・§6
1. 標本のすべての本 (P1 の npz) で、一次と別の指標 (alt) の事象を出す (自車の減速・止まった物を含む TTC・緩い必要減速度・
   操舵の制御中の強い横の挙動・印に依らない機能の変化 + 後の挙動・PCS・ABS/ESP)
2. 各 alt の事象に、一次の候補 (a・b・c) との重なり (covered) と、電気・電子制御の関与 (adas: ACC の作動・操舵の制御・機能の変化) を付ける
3. 除外のデータを 6 層に分け (定義・母数・重なりを出す)、層ごとに 59 件を無作為に選び、自動で評価する
   (範囲に covered でない adas の alt があれば「要詳細」、adas の無い alt だけなら「型 x として自動で外す」、無ければ「自動で問題なし」)
4. 濃縮: 全標本の covered でない adas の alt を詳細確認の一覧にする (見逃し率の推定の材料。層の無作為とは別に数える)
出力: alt_events.csv、strata_def.csv、strata_overlap.csv、strata_sample.csv、review_queue.csv、summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from electrical.additional_screen import Seg, context_grid, hold, nmax, nmin  # noqa: E402
from electrical.stage1_screen import acc_grid, persist_runs, trailing_any  # noqa: E402

ACC_ITEMS = {"acc_need", "acc_cmd_limit", "acc_override", "acc_cutin"}
STEER_ITEMS = {"conflict", "reversal_steer", "reversal_long", "sat_steer"}
FUNC_ITEMS = {"bus_load", "volt_dip", "volt_spike", "req_lka", "vw_pgen", "can_loss"}


def ttc(d, vrel, spd, min_mps=5.0):
    return np.where(np.isfinite(d) & (vrel < -0.1) & (spd >= min_mps), d / np.maximum(-vrel, 0.1), np.nan)


def alt_events(S, G, make, base, cfg, hz, F_seg):
    """一次と別の指標の事象。"""
    M = cfg["miss_check"]; A = M["alt"]; g = G["g"]; out = []; gap = int(M["merge_s"] * hz)
    kmh = G["spd"] * 3.6
    req = np.nan_to_num(G["req"]) >= 0.5
    n_ad = int(M["adas_recent_s"] * hz)
    req_recent = trailing_any(req.astype(float), int(A["steer_dyn"]["after_req_s"] * hz))
    ft = F_seg.t.to_numpy() if F_seg is not None else np.empty(0)

    def add(kind, ia, ib, **kw):
        a0 = max(ia - n_ad, 0)
        acc_inv = bool(G["act"][a0:ib].any())
        st_inv = bool(req[a0:ib].any())
        t0, t1 = float(g[ia]), float(g[min(ib, g.size) - 1])
        fc = bool(((ft >= t0 - M["adas_recent_s"]) & (ft <= t1 + M["adas_recent_s"])).any())
        w = slice(max(ia - int(3 * hz), 0), min(ib + int(3 * hz), g.size))
        out.append(dict(base, kind=kind, t=t0, t_end=t1, spd_kmh=float(kmh[ia]), acc_inv=acc_inv, steer_inv=st_inv, fchg_near=fc,
                        adas=acc_inv or st_inv or fc, dec_max=nmax(G["dec"][w]), ay_max=nmax(G["ay_abs"][w]),
                        rate_max=nmax(np.abs(G["rate"][w])), drv_max=nmax(np.abs(G["drv"][w])), cmd_min=nmin(G["acc_cmd"][w]),
                        a_b0_max=nmax(G["a_b0"][w]), a_star_max=nmax(G["a_star"][w]), thw_min=nmin(G["thw"][w]),
                        brake_any=bool(np.nanmax(np.nan_to_num(G["brake"][w]), initial=0) > 0.5), **kw))

    c = A["hard_decel"]
    for ia, ib in persist_runs((np.nan_to_num(G["dec"]) >= c["decel"]) & (kmh >= c["min_kmh"]), int(c["persist_s"] * hz), gap):
        add("hard_decel", ia, ib, score=nmax(G["dec"][ia:ib]))
    if make == "TOYOTA" and "lead_any_d" in S.d:
        lt = float(S.d["lead_t0"]) + np.arange(S.d["lead_any_d"].size) * float(S.d["lead_dt"])
        da, va = hold(lt, S.d["lead_any_d"].astype(float), g, 0.1), hold(lt, S.d["lead_any_v"].astype(float), g, 0.1)
        for kind, d, v in (("ttc_any", da, va), ("ttc_trk", G["lead_d"], G["lead_v"])):
            c = A[kind]; T = ttc(d, v, G["spd"])
            for ia, ib in persist_runs((np.nan_to_num(T, nan=99) <= c["ttc_s"]) & (kmh >= c["min_kmh"]), int(c["persist_s"] * hz), gap):
                if "resp_decel" in c:   # 物が本物で、運転者・車が応じたこと (路側物・頭上の物を除く)
                    w = slice(max(ia - int(3 * hz), 0), min(ib + int(3 * hz), g.size))
                    if not (nmax(G["dec"][w]) >= c["resp_decel"] or np.nanmax(np.nan_to_num(G["brake"][w]), initial=0) > 0.5):
                        continue
                add(kind, ia, ib, score=nmin(T[ia:ib]), d_min=nmin(d[ia:ib]))
    c = A["a_req_loose"]
    for ia, ib in persist_runs((np.nan_to_num(G["a_b0"]) >= c["a_req"]) & G["mov"], int(c["persist_s"] * hz), gap):
        add("a_req_loose", ia, ib, score=nmax(G["a_b0"][ia:ib]))
    c = A["steer_dyn"]
    m = ((np.nan_to_num(G["ay_abs"]) >= c["ay"]) | (np.abs(np.nan_to_num(G["rate"])) >= c["rate"])) & (kmh >= c["min_kmh"]) & req_recent
    for ia, ib in persist_runs(m, 1, gap):
        add("steer_dyn", ia, ib, score=nmax(G["ay_abs"][ia:ib]))
    c = A["fchg_resp"]
    for t in ft:
        j = int(np.clip(np.searchsorted(g, t), 0, g.size - 1))
        if kmh[j] < c["min_kmh"]:
            continue
        w = slice(j, min(j + int(c["post_s"] * hz), g.size))
        resp = (nmax(G["dec"][w]) >= c["decel"]) or (nmax(G["ay_abs"][w]) >= c["ay"]) or (nmax(np.abs(G["drv"][w])) >= c["drv"]) \
            or bool(np.nanmax(np.nan_to_num(G["brake"][w]), initial=0) > 0.5)
        if resp:
            add("fchg_resp", j, j + 1, score=np.nan, fchg_kinds=",".join(sorted(set(F_seg.kind[(F_seg.t - t).abs() < 0.01]))))
    for nm in ("pcs_state_cam", "pcs_state_bus0"):
        if S.has(nm):
            x = hold(*S.sig(nm), g, 1.0)
            for ia, ib in persist_runs(np.isin(x, A["pcs"]["states"]), 1, gap):
                add("pcs", ia, ib, score=float(np.nanmax(x[ia:ib])), src=nm)
    ab = [n for n in (("abs", "vsc_m") if make == "TOYOTA" else ("abs_active", "esp_active")) if S.has(n)]
    if ab:
        x = np.zeros(g.size, bool)
        for n in ab:
            x |= np.nan_to_num(hold(*S.sig(n), g, 0.25)) >= 0.5
        for ia, ib in persist_runs(x & G["mov"], 1, gap):
            add("abs_esp", ia, ib, score=float((ib - ia) / hz))
    return out


def covered(A, E, cover_s):
    """alt の事象が、同じ本の ±cover_s に一次の候補 (a・b・c) を持つか。x の候補も別に付ける。"""
    f = E[E.flagged & (E["pop"] == "sample")]
    by = {k: g for k, g in f.groupby("seg")}
    cov, items, cov_x = [], [], []
    for s, t0, t1 in zip(A.seg, A.t, A.t_end):
        g = by.get(s)
        if g is None:
            cov.append(False); items.append(""); cov_x.append(False); continue
        m = (g.t <= t1 + cover_s) & (g.t_end.fillna(g.t) >= t0 - cover_s)
        abc = m & g.type.isin(["a", "b", "c"])
        cov.append(bool(abc.any())); items.append(" ".join(sorted(set(g.item[abc])))); cov_x.append(bool((m & (g.type == "x")).any()))
    A = A.copy(); A["covered"] = cov; A["covered_items"] = items; A["covered_x"] = cov_x
    return A


def strata(E, St, segs_all, cfg):
    """除外のデータの 6 層。事象の層は、一次の候補の無い事象 (同じ本の ±cover_s に a・b・c の候補が無い)。"""
    M = cfg["miss_check"]; O = cfg["acc"]["override"]
    S = E[E["pop"] == "sample"]
    union = set(S[S.flagged & S.type.isin(["a", "b", "c"])].seg)
    fl = S[S.flagged & S.type.isin(["a", "b", "c"])]
    by = {k: g for k, g in fl.groupby("seg")}

    def uncovered(df):
        keep = []
        for s, t in zip(df.seg, df.t):
            g = by.get(s)
            keep.append(g is None or not ((g.t - t).abs() <= M["cover_s"]).any())
        return df[np.array(keep, bool)] if len(df) else df
    nf = uncovered(S[~S.flagged])
    st = St[St["pop"] == "sample"]
    excl = set(segs_all) - union
    s1 = set(st.seg[(st.lead_act_s >= 1)]) & excl
    marked = set(S.seg)
    s5 = (excl - s1) - marked
    ov = nf[nf.item == "acc_override"]
    ov6 = ov[(ov.intent_cmd <= O["brake_intent_cmd"])]
    cut6 = nf[(nf.item == "acc_cutin") & nf.near]
    e6 = pd.concat([ov6, cut6])
    e2 = nf[nf.item.isin(ACC_ITEMS) & nf.near & ~nf.index.isin(e6.index)]
    e3 = nf[nf.item.isin(STEER_ITEMS)]
    e4 = nf[nf.item.isin(FUNC_ITEMS)]
    U = {"S1_acc_lead_segs": ("seg", sorted(s1), "ACC 作動中に先行車 1 s 以上の本 (トヨタ) で、一次の候補 (a・b・c) の無い本"),
         "S2_acc_near_events": ("event", e2, "ACC の項目の境の近くで外れた事象 (S6 を除く)"),
         "S3_steer_events": ("event", e3, "操舵の対立・反転 (操舵・前後)・操舵の飽和の印で、余裕の条件で外れた事象"),
         "S4_function_events": ("event", e4, "機能の経路の印 (通信 L2clean・負荷・電圧・要求の切れ・VW の発電) で、機能の変化の条件で外れた事象"),
         "S5_unmarked_segs": ("seg", sorted(s5), "一次の印が 1 つも無い本 (S1 を除く)"),
         "S6_override_cutin": ("event", e6, "上書き (減速の意図あり・余裕の条件で外れた) と、割り込みの境の近く")}
    return U, union, excl


def sample_units(U, n, seed):
    rng = np.random.default_rng(seed); rows = []
    for k, (unit, pop, _) in U.items():
        if unit == "seg":
            pick = rng.choice(len(pop), size=min(n, len(pop)), replace=False)
            rows += [dict(stratum=k, unit="seg", seg=pop[i], t=np.nan, item="") for i in sorted(pick)]
        else:
            pick = rng.choice(len(pop), size=min(n, len(pop)), replace=False)
            P = pop.iloc[sorted(pick)]
            rows += [dict(stratum=k, unit="event", seg=r.seg, t=float(r.t), item=r.item) for r in P.itertuples(index=False)]
    return pd.DataFrame(rows)


def evaluate(Smp, A, win):
    """層の単位ごとに、範囲の alt の事象から自動の評価を出す。"""
    by = {k: g for k, g in A.groupby("seg")}; res = []
    for r in Smp.itertuples(index=False):
        g = by.get(r.seg, A.iloc[:0])
        if r.unit == "event":
            g = g[(g.t <= r.t + win) & (g.t_end >= r.t - win)]
        unc = g[~g.covered]
        ad = unc[unc.adas]; rk = ad[ad.risk]
        ev = ("要詳細" if len(rk) else "自動: 電子制御の関与ありだが余裕の低下なし" if len(ad)
              else "型 x として自動で外す" if len(unc) else "自動で問題なし")
        res.append(dict(auto=ev, n_alt=len(g), n_alt_uncovered=len(unc), n_alt_adas=len(ad), n_alt_risk=len(rk),
                        alt_kinds=" ".join(sorted(set(ad.kind))) if len(ad) else " ".join(sorted(set(unc.kind)))))
    return pd.concat([Smp.reset_index(drop=True), pd.DataFrame(res)], axis=1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); cfg = yaml.safe_load(open(REPO / a.config)); out = REPO / a.out
    if out.exists():
        raise SystemExit(f"{out} が既にある")
    out.mkdir(parents=True)
    cfg["screen"] = yaml.safe_load(open(REPO / cfg["screen_config"])); hz = cfg["screen"]["p2"]["grid_hz"]
    M = cfg["miss_check"]; R = REPO / M["stage1_run"]
    E = pd.read_csv(R / "events_all.csv", low_memory=False); F = pd.read_csv(R / "fchg_events.csv"); St = pd.read_csv(R / "seg_stats.csv")
    P = REPO / cfg["p1_dirs"]["sample"]
    P1 = pd.read_csv(P / "segments.csv", low_memory=False); P1 = P1[P1.status.astype(str).str.startswith("ok")]
    if a.limit:
        P1 = P1.head(a.limit)
    Fs = {k: g for k, g in F[F["pop"] == "sample"].groupby("seg")}
    t0 = time.perf_counter(); rows = []
    for r in P1.itertuples(index=False):
        S = Seg(P / r.file)
        if S.dur < 5:
            continue
        G = context_grid(S, r.make, cfg["screen"]); acc_grid(S, G, r.make, cfg, hz)
        rows += alt_events(S, G, r.make, dict(make=r.make, key=r.key, seg=r.seg), cfg, hz, Fs.get(r.seg))
    t_pass = time.perf_counter() - t0
    A = covered(pd.DataFrame(rows), E, M["cover_s"])
    k = M["risk"]   # 余裕の低下 (自動の判定。詳細確認に回すか)
    A["risk"] = ((A.dec_max >= k["decel"]) | (A.ay_max >= k["ay"]) | (A.a_star_max >= k["a_req"]) | (A.thw_min <= k["thw_s"])
                 | (A.kind.isin(["ttc_any", "ttc_trk"]) & (A.score <= k["ttc_s"])))
    A.to_csv(out / "alt_events.csv", index=False)
    U, union, excl = strata(E, St, list(P1.seg), cfg)
    D = []
    for k, (unit, pop, desc) in U.items():
        segs = set(pop) if unit == "seg" else set(pop.seg)
        D.append(dict(stratum=k, unit=unit, population=len(pop), segs=len(segs), sampled=min(M["n_per_stratum"], len(pop)), definition=desc))
    pd.DataFrame(D).to_csv(out / "strata_def.csv", index=False)
    segsets = {k: (set(p) if u == "seg" else set(p.seg)) for k, (u, p, _) in U.items()}
    pd.DataFrame([{**{"stratum": i}, **{j: len(segsets[i] & segsets[j]) for j in segsets}} for i in segsets]).to_csv(out / "strata_overlap.csv", index=False)
    Smp = evaluate(sample_units(U, M["n_per_stratum"], M["seed"]), A, M["unit_window_s"])
    Smp.to_csv(out / "strata_sample.csv", index=False)
    Q = A[~A.covered & A.adas & A.risk].copy()
    Q["in_excluded_seg"] = ~Q.seg.isin(union)
    Q.to_csv(out / "review_queue.csv", index=False)
    summ = dict(n_segs=int(len(P1)), union_abc=len(union), excluded_segs=len(excl), pass_s=round(t_pass, 1),
                alt_by_kind=A.groupby("kind").agg(n=("seg", "size"), covered=("covered", "sum"), adas=("adas", "sum")).astype(int).to_dict("index"),
                review_queue=int(len(Q)), review_queue_by_kind=Q.kind.value_counts().to_dict(),
                strata_auto=Smp.groupby(["stratum", "auto"]).size().unstack(fill_value=0).to_dict("index"))
    json.dump(summ, open(out / "summary.json", "w"), ensure_ascii=False, indent=1, default=int)
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=int))
    print(pd.DataFrame(D).to_string())


if __name__ == "__main__":
    main()
