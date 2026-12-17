#!/usr/bin/env python3
"""標本の外の見逃しの確認 (physics-reviewer v2 重3)。一次 v2 と重ならない指標で、一次が拾えていない電子制御の関与の場面を探す。

  # 1. 閾値を標本の本だけで決めて固定する (標本の外は読まない)
  uv run python scripts/electrical/miss_check_oos.py calibrate --config configs/electrical/stage1_v2.yaml --out out/electrical/<run>
  # 2. 固定した閾値を標本の外の本に当て、見逃しの候補と一次の場面を無作為に選び、区別を伏せた一覧と図を作る
  uv run python scripts/electrical/miss_check_oos.py apply --config configs/electrical/stage1_v2.yaml --out out/electrical/<run> \
      --stage1 out/electrical/<全量の一次> --stage2 out/electrical/<全量の二次>

設定: configs/electrical/stage1_v2.yaml の miss_check_oos (事前の登録)。計画: docs/electrical_full_plan.md §7
出力 (calibrate): thresholds.json、calib_values.csv
出力 (figs: 図だけを作り直す): figs/Q###.png
出力 (apply): alt_events.csv、review_pool.csv (見逃しの候補の全体)、review_list.csv (伏せた一覧)、review_key.csv (対応表)、figs/Q###.png、summary.json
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
from electrical.miss_check_figs import plot  # noqa: E402
from electrical.stage1_screen import acc_grid, persist_runs, trailing_any  # noqa: E402


def smooth(x, n):
    return pd.Series(x).rolling(max(n, 1), center=True, min_periods=1).mean().to_numpy()


def series(S, G, make, hz, M):
    """指標の元の量。jerk (格子の時刻ごと) と、操舵の要求が切れた時刻ごとの運転者のトルク・ヨーの変化率。"""
    I = M["indicators"]; g = G["g"]; kmh = G["spd"] * 3.6; mv = kmh >= M["min_kmh"]
    dec = smooth(np.nan_to_num(G["dec"], nan=np.nan), int(I["jerk_long"]["smooth_s"] * hz))
    jerk = np.abs(np.gradient(dec) * hz); jerk[~mv] = np.nan
    req = np.nan_to_num(G["req"]) >= 0.5
    drops = np.flatnonzero(req[:-1] & ~req[1:]) + 1
    yawacc = np.abs(np.gradient(smooth(G["yaw"], int(0.2 * hz))) * hz)
    rel = []
    for j in drops:
        if not mv[j]:
            continue
        w1 = slice(j, min(j + int(I["drv_post_release"]["post_s"] * hz), g.size))
        w2 = slice(j, min(j + int(I["yawacc_post_release"]["post_s"] * hz), g.size))
        rel.append((j, nmax(np.abs(G["drv"][w1])), nmax(yawacc[w2])))
    return jerk, rel


def pcs_mask(S, G, make, M):
    g = G["g"]; x = np.zeros(g.size, bool); names = []
    if make != "TOYOTA":
        return x, names
    for b in M["indicators"]["pcs_flag"]["names"]:
        for src in ("cam", "bus0"):
            nm = f"{b}_{src}"
            if S.has(nm):
                x |= np.nan_to_num(hold(*S.sig(nm), g, 1.0)) >= 0.5; names.append(nm)
    return x & (G["spd"] * 3.6 >= M["min_kmh"]), names


def segs(M, which):
    P = REPO / M["p1_full"]
    P1 = pd.read_csv(P / "segments.csv", low_memory=False)
    P1 = P1[P1.status.astype(str).str.startswith("ok")]
    smp = set(pd.read_csv(REPO / M["sample_segments"], usecols=["seg"]).seg)
    P1 = P1[P1.seg.isin(smp)] if which == "sample" else P1[~P1.seg.isin(smp)]
    return P, P1


def grid(P, r, cfg, hz):
    S = Seg(P / r.file)
    if S.dur < 5:
        return S, None
    G = context_grid(S, r.make, cfg["screen"]); acc_grid(S, G, r.make, cfg, hz)
    return S, G


def calibrate(cfg, out, hz, limit):
    M = cfg["miss_check_oos"]; P, P1 = segs(M, "sample")
    if limit:
        P1 = P1.head(limit)
    rows = []
    for r in P1.itertuples(index=False):
        S, G = grid(P, r, cfg, hz)
        if G is None:
            continue
        jerk, rel = series(S, G, r.make, hz, M); pm, nms = pcs_mask(S, G, r.make, M)
        rows.append(dict(seg=r.seg, make=r.make, jerk_long=nmax(jerk), drv_post_release=max([x[1] for x in rel], default=np.nan),
                         yawacc_post_release=max([x[2] for x in rel], default=np.nan), n_release=len(rel), pcs_s=float(pm.sum() / hz),
                         pcs_names=" ".join(nms)))
    C = pd.DataFrame(rows); C.to_csv(out / "calib_values.csv", index=False)
    th = {k: {mk: float(C[C.make == mk][k].quantile(M["quantile"])) for mk in sorted(C.make.unique())}
          for k in ("jerk_long", "drv_post_release", "yawacc_post_release")}
    th["_n_segs"] = {mk: int((C.make == mk).sum()) for mk in sorted(C.make.unique())}
    th["_n_with_release"] = {mk: int(((C.make == mk) & (C.n_release > 0)).sum()) for mk in sorted(C.make.unique())}
    th["_pcs_seg_rate_toyota"] = float((C[C.make == "TOYOTA"].pcs_s > 0).mean())
    th["_quantile"] = M["quantile"]; th["_frozen_at"] = time.strftime("%Y-%m-%d %H:%M")
    json.dump(th, open(out / "thresholds.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(th, ensure_ascii=False, indent=1))


def alt_events(S, G, make, base, M, th, hz, F_seg):
    g = G["g"]; gap = int(M["merge_s"] * hz); n_ad = int(M["adas_recent_s"] * hz); out = []
    req = np.nan_to_num(G["req"]) >= 0.5
    ft = F_seg.t.to_numpy() if F_seg is not None else np.empty(0)
    fam = {k: v["family"] for k, v in M["indicators"].items()}

    def add(kind, ia, ib, score):
        a0 = max(ia - n_ad, 0); t0, t1 = float(g[ia]), float(g[min(ib, g.size) - 1])
        acc_inv = bool(G["act"][a0:ib].any()); st_inv = bool(req[a0:ib].any())
        fc = bool(((ft >= t0 - M["adas_recent_s"]) & (ft <= t1 + M["adas_recent_s"])).any())
        w = slice(max(ia - int(3 * hz), 0), min(ib + int(3 * hz), g.size))
        out.append(dict(base, kind=kind, family=fam[kind], t=t0, t_end=t1, score=score, spd_kmh=float(G["spd"][ia] * 3.6),
                        acc_inv=acc_inv, steer_inv=st_inv, fchg_near=fc, adas=acc_inv or st_inv or fc,
                        dec_max=nmax(G["dec"][w]), ay_max=nmax(G["ay_abs"][w]), drv_max=nmax(np.abs(G["drv"][w])),
                        cmd_min=nmin(G["acc_cmd"][w]), a_star_max=nmax(G["a_star"][w]), thw_min=nmin(G["thw"][w]),
                        brake_any=bool(np.nanmax(np.nan_to_num(G["brake"][w]), initial=0) > 0.5)))

    jerk, rel = series(S, G, make, hz, M)
    for ia, ib in persist_runs(np.nan_to_num(jerk) >= th["jerk_long"][make], 1, gap):
        add("jerk_long", ia, ib, nmax(jerk[ia:ib]))
    for j, dv, ya in rel:
        if np.isfinite(dv) and dv >= th["drv_post_release"][make]:
            add("drv_post_release", j, j + 1, dv)
        if np.isfinite(ya) and ya >= th["yawacc_post_release"][make]:
            add("yawacc_post_release", j, j + 1, ya)
    pm, _ = pcs_mask(S, G, make, M)
    for ia, ib in persist_runs(pm, 1, gap):
        add("pcs_flag", ia, ib, float((ib - ia) / hz))
    ab = [n for n in (("abs", "vsc_m") if make == "TOYOTA" else ("abs_active", "esp_active")) if S.has(n)]
    if ab:
        x = np.zeros(g.size, bool)
        for n in ab:
            x |= np.nan_to_num(hold(*S.sig(n), g, 0.25)) >= 0.5
        for ia, ib in persist_runs(x & G["mov"], 1, gap):
            add("abs_esp", ia, ib, float((ib - ia) / hz))
    return out


def covered(A, E, M):
    """同じ系統の一次の項目 (または型 a) が ±cover_s にあるか。"""
    C = M["cover_items"]; f = E[E.flagged & E.type.isin(["a", "b", "c"])]
    by = {k: g for k, g in f.groupby("seg")}; cov, items, cov_other = [], [], []
    for s, t0, t1, fm in zip(A.seg, A.t, A.t_end, A.family):
        g = by.get(s)
        if g is None:
            cov.append(False); items.append(""); cov_other.append(False); continue
        m = (g.t <= t1 + M["cover_s"]) & (g.t_end.fillna(g.t) >= t0 - M["cover_s"])
        ok_items = set(C["long"]) | set(C["lat"]) if fm == "both" else set(C[fm])
        same = m & (g.item.isin(ok_items) | g.type.isin(C["any_type"]))
        cov.append(bool(same.any())); items.append(" ".join(sorted(set(g.item[m])))); cov_other.append(bool((m & ~same).any()))
    A = A.copy(); A["covered"] = cov; A["near_items"] = items; A["near_other_family_only"] = [o and not c for o, c in zip(cov_other, cov)]
    return A


def merge_scenes(Q, gap_s):
    rows = []
    for seg, g in Q.sort_values("t").groupby("seg", sort=False):
        cur = None
        for r in g.itertuples(index=False):
            if cur is not None and r.t - cur["t1"] <= gap_s:
                cur["t1"] = max(cur["t1"], r.t_end); cur["kinds"].add(r.kind); continue
            if cur is not None:
                rows.append(cur)
            cur = dict(seg=seg, make=r.make, key=r.key, t0=r.t, t1=r.t_end, kinds={r.kind})
        rows.append(cur)
    D = pd.DataFrame(rows)
    if len(D):
        D["kinds"] = [" ".join(sorted(k)) for k in D.kinds]
    return D


def apply(cfg, out, hz, a):
    M = cfg["miss_check_oos"]; th = json.load(open(REPO / a.thresholds)) if a.thresholds else json.load(open(out / "thresholds.json"))
    P, P1 = segs(M, "oos")
    if a.limit:
        P1 = P1.head(a.limit)
    R1 = REPO / a.stage1
    E = pd.read_csv(R1 / "events_all.csv", low_memory=False); F = pd.read_csv(R1 / "fchg_events.csv")
    Fs = {k: g for k, g in F.groupby("seg")}
    t0 = time.perf_counter(); rows = []
    for r in P1.itertuples(index=False):
        S, G = grid(P, r, cfg, hz)
        if G is None:
            continue
        rows += alt_events(S, G, r.make, dict(make=r.make, key=r.key, seg=r.seg, file=r.file), M, th, hz, Fs.get(r.seg))
    t_pass = time.perf_counter() - t0
    A = covered(pd.DataFrame(rows), E, M); k = M["risk"]
    A["risk"] = (A.dec_max >= k["decel"]) | (A.ay_max >= k["ay"]) | (A.a_star_max >= k["a_req"]) | (A.thw_min <= k["thw_s"])
    A.to_csv(out / "alt_events.csv", index=False)
    Q = A[~A.covered & A.adas & A.risk]
    pool = merge_scenes(Q, M["cover_s"]); pool["pool"] = "miss"
    pool.to_csv(out / "review_pool.csv", index=False)
    S2 = pd.read_csv(REPO / a.stage2 / "scenes.csv", low_memory=False)
    S2 = S2[S2.seg.isin(set(P1.seg))]
    rng = np.random.default_rng(M["seed"])
    pm = pool.iloc[sorted(rng.choice(len(pool), size=min(M["n_miss"], len(pool)), replace=False))] if len(pool) else pool
    pd_ = S2.iloc[sorted(rng.choice(len(S2), size=min(M["n_denom"], len(S2)), replace=False))]
    pd_ = pd.DataFrame(dict(seg=pd_.seg, make=pd_.make, key=pd_.key, t0=pd_.t0, t1=pd_.t1, kinds="", pool="denom",
                            s2_cls=pd_.cls, s2_items=pd_["items"]))
    K = pd.concat([pm, pd_], ignore_index=True).sample(frac=1.0, random_state=M["seed"]).reset_index(drop=True)
    K["scene"] = [f"Q{i + 1:03d}" for i in range(len(K))]
    K.to_csv(out / "review_key.csv", index=False)
    figs(cfg, out, hz, K, P, P1)
    L = K[["scene", "make", "key", "seg", "t0", "t1"]].copy(); L["fig"] = [f"figs/{s}.png" for s in K.scene]
    L.to_csv(out / "review_list.csv", index=False)
    summ = dict(n_segs_oos=int(len(P1)), pass_s=round(t_pass, 1), thresholds=th,
                alt_by_kind=A.groupby("kind").agg(n=("seg", "size"), covered=("covered", "sum"), adas=("adas", "sum"), risk=("risk", "sum")).astype(int).to_dict("index"),
                miss_events=int(len(Q)), miss_scenes=int(len(pool)), miss_segs=int(pool.seg.nunique()) if len(pool) else 0,
                stage2_scenes_oos=int(len(S2)), stage2_cls_oos=S2.cls.value_counts().to_dict(),
                sampled=dict(miss=int(len(pm)), denom=int(len(pd_))))
    json.dump(summ, open(out / "summary.json", "w"), ensure_ascii=False, indent=1, default=int)
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=int))


def figs(cfg, out, hz, K, P, P1):
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "YuGothic"
    fmap = P1.set_index("seg").file
    (out / "figs").mkdir(exist_ok=True)
    for r in K.itertuples(index=False):
        S = Seg(P / fmap[r.seg]); G = context_grid(S, r.make, cfg["screen"]); acc_grid(S, G, r.make, cfg, hz)
        if "lead_any_d" in S.d:
            lt = float(S.d["lead_t0"]) + np.arange(S.d["lead_any_d"].size) * float(S.d["lead_dt"])
            G["lead_any_d_g"] = hold(lt, S.d["lead_any_d"].astype(float), G["g"], 0.1)
        plot(S, G, r.make, r.t0, r.t1, f"{r.scene}  {r.key}  {r.seg}  t = {r.t0:.1f} s", out / "figs" / f"{r.scene}.png")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["calibrate", "apply", "figs"])
    ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--stage1"); ap.add_argument("--stage2"); ap.add_argument("--thresholds"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); cfg = yaml.safe_load(open(REPO / a.config)); out = REPO / a.out
    cfg["screen"] = yaml.safe_load(open(REPO / cfg["screen_config"])); hz = cfg["screen"]["p2"]["grid_hz"]
    if a.mode == "calibrate":
        if out.exists():
            raise SystemExit(f"{out} が既にある")
        out.mkdir(parents=True); calibrate(cfg, out, hz, a.limit)
    elif a.mode == "figs":           # 図だけを作り直す (review_key.csv から。抽出・抽選はしない)
        P, P1 = segs(cfg["miss_check_oos"], "oos"); figs(cfg, out, hz, pd.read_csv(out / "review_key.csv"), P, P1)
    else:
        out.mkdir(parents=True, exist_ok=True)
        if (out / "alt_events.csv").exists():
            raise SystemExit(f"{out}/alt_events.csv が既にある")
        apply(cfg, out, hz, a)


if __name__ == "__main__":
    main()
