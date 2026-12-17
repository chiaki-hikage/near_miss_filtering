#!/usr/bin/env python3
"""CAN の通信の限界の調査: r60 のエピソードの見直し。欠落 (L2) の元になった ID のうち、
(1) 診断の要求・応答の範囲 (11 bit の 0x700〜0x7FF。周期の送信ではない)、
(2) 送信のモードの切り替えとみられる ID (途切れの長さが整数秒 ± mode_tol_s に集まる。VW の HCA_01 (2:0x126) が 1.000 s ずつ途切れる例)
を除き、残った欠落のエピソードで、制御の変化 (L4) の割合を乱数の時刻と比べ直す。

  uv run python scripts/electrical/can_comm_review.py --config configs/electrical/can_comm_survey.yaml --out out/electrical/<run>

入力は r60 の episodes.csv・gaps.csv.gz・random_times.csv・l4_events.csv (設定の review.screen_dir)。
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml

REPO = Path(__file__).resolve().parents[2]


def parse_ids(s):
    """bundle_ids の文字列 ("1:0x122,2:0x117[source] | 130:0xb2[forward_loss]") から (src, addr) の組を返す"""
    if not isinstance(s, str):
        return []
    return [(int(a), int(b, 16)) for a, b in re.findall(r"(\d+):0x([0-9a-f]+)", s)]


def mode_ids(G, R):
    """整数秒に集まる途切れの多い ID (make, src, addr)"""
    g = G.assign(near=(G.dur - G.dur.round()).abs() <= R["mode_tol_s"]) if len(G) else G
    g = g[g.dur >= 0.5]
    x = g.groupby(["make", "src", "addr"]).agg(n=("near", "size"), frac=("near", "mean"), segs=("seg", "nunique")).reset_index()
    return x[(x.n >= R["mode_min_gaps"]) & (x.frac >= R["mode_frac"])]


def boot(ep, rd, n, rng):
    if not len(ep) or not len(rd):
        return None
    e1 = ep.groupby("dongle").h.agg(["sum", "size"]); r1 = rd.groupby("dongle").L4.agg(["sum", "size"])
    dg = e1.index.to_numpy(); diffs = []
    for _ in range(n):
        pick = rng.choice(dg, size=len(dg), replace=True)
        ee = e1.loc[pick]; rr = r1.reindex(pick).dropna()
        if ee["size"].sum() and rr["size"].sum():
            diffs.append(ee["sum"].sum() / ee["size"].sum() - rr["sum"].sum() / rr["size"].sum())
    return [round(float(np.quantile(diffs, 0.025)), 4), round(float(np.quantile(diffs, 0.975)), 4)] if diffs else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(REPO / "scripts"))
    from electrical.can_comm_extract import load_cfg  # noqa: E402  base_config を土台にした設定 (全量)。標本の設定はそのまま読める
    cfg = load_cfg(REPO / a.config); C = cfg["screen"]; R = cfg["review"]
    out = REPO / a.out
    if out.exists():
        raise SystemExit(f"{out} が既にある")
    out.mkdir(parents=True)
    d = REPO / R["screen_dir"]
    E = pd.read_csv(d / "episodes.csv"); G = pd.read_csv(d / "gaps.csv.gz"); RD = pd.read_csv(d / "random_times.csv")
    lo, hi = R["diag_range"]
    M = mode_ids(G, R); M.to_csv(out / "mode_ids.csv", index=False)
    mset = {(r.make, int(r.src), int(r.addr)) for r in M.itertuples()}

    def classify(r):
        ids = parse_ids(r.bundle_ids)
        diag = [(s, x) for s, x in ids if lo <= x <= hi]
        mode = [(s, x) for s, x in ids if (r.make, s, x) in mset and not lo <= x <= hi]
        keep = [(s, x) for s, x in ids if not lo <= x <= hi and (r.make, s, x) not in mset]
        return pd.Series(dict(n_ids=len(ids), n_diag=len(diag), n_mode=len(mode), n_keep=len(keep),
                              keep_ids=",".join(f"{s}:0x{x:x}" for s, x in keep)))
    E = pd.concat([E, E.apply(classify, axis=1)], axis=1)
    E["L2_clean"] = (E.n_keep > 0) | (E.cnt_events > 0)
    E["h"] = E.L4.fillna("").astype(str) != ""
    E["kept"] = E.L2_clean | E.L0b | E.L1 | E.L1e
    E["moving"] = (E.spd >= C["min_speed_kmh"]) & ~E.edge
    E.to_csv(out / "episodes_review.csv", index=False)
    RD["key"] = RD.ep_seg + "|" + RD.ep_t.round(6).astype(str); E["key"] = E.seg + "|" + E.t_start.round(6).astype(str)
    rng = np.random.default_rng(C["seed"])
    # r60 と同じく、動いている (min_speed_kmh 以上) かつ本の端でないエピソードだけで乱数の時刻と比べる (乱数の時刻はそのエピソードにだけある)
    subsets = {"all_r60": E.moving, "kept": E.kept & E.moving, "L2_clean": E.L2_clean & E.moving,
               "L2_only_diag_or_mode": E.L2 & ~E.L2_clean, "L1e": E.L1e, "L1": E.L1, "L0b": E.L0b,
               "L2_clean_and_L1e": E.L2_clean & E.L1e, "L2_clean_and_L1": E.L2_clean & E.L1,
               "L2_clean_spread": E.L2_clean & E.spread & (E.n_keep >= 2)}
    summ = dict(n_mode_ids=len(M), mode_ids=M.round(3).to_dict("records"), episodes={})
    summ["n_episodes_all_speeds"] = {mk: int(n) for mk, n in E.groupby("make").size().items()}
    for mk, x in E[E.moving].groupby("make"):
        summ["episodes"][mk] = {}
        for nm, f in subsets.items():
            ee = x[f.loc[x.index]]; rr = RD[RD.key.isin(ee.key)]
            summ["episodes"][mk][nm] = dict(n=int(len(ee)), vehicles=int(ee.dongle.nunique()), with_L4=int(ee.h.sum()),
                                            l2_then_l4=int(ee.l2_then_l4.sum()) if len(ee) else 0,
                                            L4_frac=round(float(ee.h.mean()), 4) if len(ee) else None,
                                            random_L4_frac=round(float(rr.L4.mean()), 4) if len(rr) else None, random_n=int(len(rr)),
                                            diff_ci95_vehicle_boot=boot(ee, rr, C["n_boot"], rng))
    # 欠落の ID の内訳 (除いたもの・残ったもの)
    ids = [(r.make, s, x, "diag" if lo <= x <= hi else "mode" if (r.make, s, x) in mset else "keep")
           for r in E.itertuples() for s, x in parse_ids(r.bundle_ids)]
    I = pd.DataFrame(ids, columns=["make", "src", "addr", "cls"])
    summ["gap_id_class"] = {f"{mk}|{c}": int(n) for (mk, c), n in I.groupby(["make", "cls"]).size().items()}
    top = I[I.cls == "keep"].groupby(["make", "src", "addr"]).size().sort_values(ascending=False).head(30)
    top.rename("n_episodes").reset_index().assign(addr_hex=lambda q: q.addr.map(lambda v: f"0x{v:x}")).to_csv(out / "kept_gap_ids_top.csv", index=False)
    cand = E[E.L2_clean & E.h & E.moving].sort_values(["make", "seg", "t_start"])
    cand.to_csv(out / "candidates_L2clean_L4.csv", index=False)
    summ["n_candidates_L2clean_L4_moving"] = {mk: int(n) for mk, n in cand.groupby("make").size().items()}
    json.dump(summ, open(out / "summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "mode_ids"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
